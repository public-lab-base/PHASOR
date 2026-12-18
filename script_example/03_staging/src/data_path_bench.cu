#include "staging.h"
#include "cpucost.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <future>
#include <vector>

#define CK(c) do { cudaError_t s_=(c); if (s_!=cudaSuccess) { \
  std::fprintf(stderr,"CUDA %d: %s\n",__LINE__,cudaGetErrorString(s_)); exit(1);} } while(0)

__global__ void consume(const uint8_t *const *ptrs, const size_t *lens, int n,
                        unsigned long long *sink, int work) {
    int r = blockIdx.x;
    if (r >= n) return;
    const uint8_t *p = ptrs[r];
    unsigned long long acc = 0;
    for (size_t i = (size_t)threadIdx.x * 64; i < lens[r]; i += (size_t)blockDim.x * 64) {
        float v = (float)p[i];
        for (int k = 0; k < work; ++k) v = fmaf(v, 1.000001f, 0.5f);
        acc += (unsigned long long)v;
    }
    if (acc) atomicAdd(sink, acc);
}

struct Opt {
    const char *path = "random32.bin";
    size_t item = 65536;
    int n = 64, iters = 128, slots = 0, policy = 0, admit = 2;
    size_t slot = 1u << 20;
    uint64_t span = 16ull << 30;
    int reuse = 0;
    int only = -1;

    int pipeline = 0;
    int work = 0;
    int ablate = 0;
    int async = 0;
};

struct Stage {
    staging *g = nullptr;
    const uint8_t **dp = nullptr;
    size_t *dl = nullptr;
    std::vector<staging_range> rs;
    std::vector<void *> outs;
    cudaStream_t stream{};
};

static double run(staging_backend b, const Opt &o, staging_stats *agg) {
    const int nstage = o.pipeline ? 2 : 1;
    staging_config cfg{};
    cfg.backend = b;
    cfg.slot_bytes = o.slot;
    cfg.slots = o.slots ? o.slots : std::max(o.n, 8);
    if (b == STAGING_BACKEND_PHASOR && o.policy >= STAGING_CACHE_HYBRID)
        cfg.slots = std::max(cfg.slots, o.n * 2);
    if (o.async && b == STAGING_BACKEND_PHASOR)
        cfg.slots = std::max(cfg.slots, o.n * STAGING_MAX_INFLIGHT);
    cfg.queue_depth = cfg.slots;
    cfg.merge_gap = 0;
    cfg.cache_policy = o.policy;
    cfg.admit_after = o.admit;
    cfg.max_fetch_ranges = o.n;
    cfg.ablate_copy = o.ablate;

    std::vector<Stage> st(nstage);
    for (int i = 0; i < nstage; ++i) {
        st[i].g = staging_open(o.path, &cfg);
        if (!st[i].g) { for (auto &s2 : st) if (s2.g) staging_close(s2.g); return -1; }
        CK(cudaMallocManaged(&st[i].dp, o.n * sizeof(const uint8_t *)));
        CK(cudaMallocManaged(&st[i].dl, o.n * sizeof(size_t)));
        CK(cudaStreamCreate(&st[i].stream));
        st[i].rs.resize(o.n);
        st[i].outs.resize(o.n);
    }

    unsigned long long *sink; CK(cudaMalloc(&sink, sizeof(*sink)));
    CK(cudaMemset(sink, 0, sizeof(*sink)));

    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    auto gen = [&](std::vector<staging_range> &rs, int it) {
        for (int i = 0; i < o.n; ++i) {
            uint64_t off;
            if (o.reuse > 0) {
                uint64_t blkidx = (uint64_t)((it * o.n + i) % o.reuse);
                off = blkidx * o.slot + (rnd() % (o.slot - o.item));
            } else {
                off = rnd() % (o.span - o.item);
            }
            rs[i] = {off & ~(uint64_t)4095, o.item};
        }
    };

    gen(st[0].rs, 0);
    staging_fetch(st[0].g, st[0].rs.data(), o.n, st[0].outs.data());
    for (auto &s2 : st) staging_reset_stats(s2.g);

    staging_stats tot{};
    auto collect = [&](Stage &s2) {
        staging_stats x; staging_get_stats(s2.g, &x);
        tot.reads_issued += x.reads_issued; tot.bytes_useful += x.bytes_useful;
        tot.bytes_read += x.bytes_read; tot.cache_hits += x.cache_hits;
        tot.cache_misses += x.cache_misses; tot.admitted += x.admitted;
        tot.exact_fetches += x.exact_fetches;
    };

    CpuSnap c0 = CpuSnap::now();
    auto t0 = std::chrono::steady_clock::now();
    if (o.async && b == STAGING_BACKEND_PHASOR && o.policy == STAGING_CACHE_NONE) {

        Stage &s2 = st[0];
        staging_ticket tk[2];
        gen(s2.rs, 0);
        std::vector<staging_range> rs2(s2.rs);
        if (staging_submit(s2.g, rs2.data(), o.n, &tk[0]) != 0) goto fail;
        for (int it = 0; it < o.iters; ++it) {
            int cur = it & 1, nxt = cur ^ 1;
            std::vector<staging_range> rnext(o.n);
            bool have_next = it + 1 < o.iters;
            if (have_next) {
                gen(rnext, it + 1);
                if (staging_submit(s2.g, rnext.data(), o.n, &tk[nxt]) != 0) goto fail;
            }
            if (staging_wait(s2.g, &tk[cur], s2.outs.data()) != 0) goto fail;
            for (int i = 0; i < o.n; ++i) { s2.dp[i] = (const uint8_t *)s2.outs[i]; s2.dl[i] = o.item; }
            consume<<<o.n, 256, 0, s2.stream>>>(s2.dp, s2.dl, o.n, sink, o.work);
            if (cudaStreamSynchronize(s2.stream) != cudaSuccess) goto fail;
            collect(s2);
        }
    } else if (nstage == 1) {
        for (int it = 0; it < o.iters; ++it) {
            Stage &s2 = st[0];
            gen(s2.rs, it);
            if (staging_fetch(s2.g, s2.rs.data(), o.n, s2.outs.data()) != 0) goto fail;
            for (int i = 0; i < o.n; ++i) { s2.dp[i] = (const uint8_t *)s2.outs[i]; s2.dl[i] = o.item; }
            consume<<<o.n, 256, 0, s2.stream>>>(s2.dp, s2.dl, o.n, sink, o.work);
            if (cudaStreamSynchronize(s2.stream) != cudaSuccess) goto fail;
            collect(s2);
        }
    } else {

        std::future<int> inflight;
        int cur = 0;
        gen(st[cur].rs, 0);
        int rc = staging_fetch(st[cur].g, st[cur].rs.data(), o.n, st[cur].outs.data());
        if (rc != 0) goto fail;
        for (int it = 0; it < o.iters; ++it) {
            Stage &s2 = st[cur];
            int nxt = 1 - cur;
            if (it + 1 < o.iters) {
                gen(st[nxt].rs, it + 1);
                Stage *ns = &st[nxt];
                inflight = std::async(std::launch::async, [ns, &o] {
                    return staging_fetch(ns->g, ns->rs.data(), o.n, ns->outs.data());
                });
            }
            for (int i = 0; i < o.n; ++i) { s2.dp[i] = (const uint8_t *)s2.outs[i]; s2.dl[i] = o.item; }
            consume<<<o.n, 256, 0, s2.stream>>>(s2.dp, s2.dl, o.n, sink, o.work);
            if (cudaStreamSynchronize(s2.stream) != cudaSuccess) goto fail;
            collect(s2);
            if (it + 1 < o.iters && inflight.get() != 0) goto fail;
            cur = nxt;
        }
    }
    {
        double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CpuSnap c1 = CpuSnap::now();
        cpu_report(staging_backend_name(b), o.item, (double)tot.bytes_useful / (1ull << 30), c0, c1);
        tot.seconds = t;
        *agg = tot;
        cudaFree(sink);
        for (auto &s2 : st) { cudaFree(s2.dp); cudaFree(s2.dl);
                              cudaStreamDestroy(s2.stream); staging_close(s2.g); }
        return (double)tot.bytes_useful / (1ull << 30) / t;
    }
fail:
    cudaFree(sink);
    for (auto &s2 : st) { if (s2.dp) cudaFree(s2.dp); if (s2.dl) cudaFree(s2.dl);
                          if (s2.g) staging_close(s2.g); }
    return -1;
}

int main(int argc, char **argv) {
    Opt o;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i]; auto nx = [&] { return argv[++i]; };
        if (s == "--file") o.path = nx();
        else if (s == "--item") o.item = strtoull(nx(), 0, 10);
        else if (s == "--n") o.n = atoi(nx());
        else if (s == "--iters") o.iters = atoi(nx());
        else if (s == "--slot") o.slot = strtoull(nx(), 0, 10);
        else if (s == "--policy") o.policy = atoi(nx());
        else if (s == "--admit") o.admit = atoi(nx());
        else if (s == "--pipeline") o.pipeline = atoi(nx());
        else if (s == "--work") o.work = atoi(nx());
        else if (s == "--ablate-copy") o.ablate = atoi(nx());
        else if (s == "--async") o.async = atoi(nx());
        else if (s == "--reuse") o.reuse = atoi(nx());
        else if (s == "--span") o.span = strtoull(nx(), 0, 10) << 30;
        else if (s == "--only") o.only = atoi(nx());
        else if (s == "--quiet") {   }
    }
    if (o.only < 0) {
        std::printf("file=%s item=%zuB n=%d slot=%zuKiB policy=%d reuse=%d iters=%d\n",
                    o.path, o.item, o.n, o.slot >> 10, o.policy, o.reuse, o.iters);
        std::printf("%-12s %10s %8s %8s %10s %8s %8s\n", "backend", "useful", "amp", "reads", "hitrate", "admit", "exact");
    }
    for (int b = 0; b < STAGING_BACKEND_COUNT; ++b) {
        if (o.only >= 0 && b != o.only) continue;
        staging_stats s{};
        double bw = run((staging_backend)b, o, &s);
        if (bw < 0) { std::printf("%-12s %10s\n", staging_backend_name((staging_backend)b), "n/a"); continue; }
        double amp = s.bytes_useful ? (double)s.bytes_read / s.bytes_useful : 0;
        double hr = (s.cache_hits + s.cache_misses)
                        ? 100.0 * s.cache_hits / (s.cache_hits + s.cache_misses) : 0;
        std::printf("%-12s %7.3f GiB/s %7.2fx %8.1f %9.1f%% %8.1f %8.1f\n",
                    staging_backend_name((staging_backend)b), bw, amp,
                    (double)s.reads_issued / o.iters, hr,
                    (double)s.admitted / o.iters, (double)s.exact_fetches / o.iters);
    }
    return 0;
}
