#include "staging.h"

#include <cuda_runtime.h>
#include <cufile.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <list>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <vector>

struct Plan { uint64_t off; size_t len; std::vector<int> members; };

namespace {
constexpr size_t kAlign = 4096;
inline uint64_t adown(uint64_t x) { return x & ~(uint64_t)(kAlign - 1); }
inline uint64_t aup(uint64_t x) { return (x + kAlign - 1) & ~(uint64_t)(kAlign - 1); }
inline double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

const char *staging_backend_name(staging_backend b) {
    switch (b) {
        case STAGING_BACKEND_PHASOR:      return "phasor";
        case STAGING_BACKEND_MMAP_GPU:   return "mmap-gpu";
        case STAGING_BACKEND_MMAP_CPU:   return "mmap-cpu";
        case STAGING_BACKEND_PREAD_COPY: return "pread+copy";
        case STAGING_BACKEND_CUFILE:     return "cufile";
        case STAGING_BACKEND_UVM:        return "uvm";
        case STAGING_BACKEND_MMAP_HINT:  return "mmap-hint";
        default:                       return "?";
    }
}

struct staging {
    staging_config cfg{};
    int fd = -1;
    off_t file_bytes = 0;
    std::vector<int> extra_fds;
    staging_stats st{};

    io_uring ring{};
    bool ring_ready = false;
    std::vector<uint8_t *> host, dev;
    uint8_t *win = nullptr, *win_reg = nullptr; size_t win_bytes = 0;
    std::vector<uint8_t *> devbuf;
    CUfileHandle_t cufh{};
    bool cufile_ready = false;

    uint8_t *map = nullptr;
    uint8_t *map_dev = nullptr;

    uint8_t *uvm = nullptr;

    std::unordered_map<uint64_t, int> cache;
    std::list<uint64_t> lru;
    std::vector<uint64_t> slot_block;
    std::vector<std::list<uint64_t>::iterator> slot_lru;
    std::unordered_map<uint64_t, int> seen;
    int cache_slots = 0;

    struct Inflight {
        bool open = false;
        int outstanding = 0;
        int slot_base = 0;
        std::vector<Plan> plans;

        std::vector<std::array<uint64_t, 3>> placement;
        uint64_t useful = 0, bytes_read = 0;

        std::thread job; int job_rc = 0;
    };
    Inflight fly[STAGING_MAX_INFLIGHT];
    int next_ticket = -1;
    int ticket_slots = 0;

    bool caching = true;
    std::unordered_set<uint64_t> ever;
    uint64_t win_hits = 0, win_reqs = 0, switches = 0;
};

static bool init_window(staging *g) {
    g->host.resize(g->cfg.slots);
    g->dev.resize(g->cfg.slots);
    if (g->cfg.backend == STAGING_BACKEND_PHASOR && g->cfg.cache_policy == STAGING_CACHE_NONE) {

        const size_t H = 2u << 20, n = (size_t)g->cfg.slots * g->cfg.slot_bytes;
        g->win_bytes = n + H;
        g->win = (uint8_t *)mmap(nullptr, g->win_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (g->win == MAP_FAILED) { g->win = nullptr; return false; }
        uint8_t *b = (uint8_t *)(((uintptr_t)g->win + H - 1) & ~(uintptr_t)(H - 1)), *d = nullptr;
        madvise(b, n, MADV_HUGEPAGE); memset(b, 0, n);
        if (cudaHostRegister(b, n, cudaHostRegisterMapped) != cudaSuccess) return false;
        g->win_reg = b;
        if (cudaHostGetDevicePointer((void **)&d, b, 0) != cudaSuccess) return false;
        for (int i = 0; i < g->cfg.slots; ++i) {
            g->host[i] = b + (size_t)i * g->cfg.slot_bytes; g->dev[i] = d + (size_t)i * g->cfg.slot_bytes;
        }
        return true;
    }
    for (int i = 0; i < g->cfg.slots; ++i) {
        if (cudaHostAlloc((void **)&g->host[i], g->cfg.slot_bytes,
                          cudaHostAllocMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer((void **)&g->dev[i], g->host[i], 0) != cudaSuccess)
            return false;
        if ((uintptr_t)g->host[i] % kAlign) return false;
    }
    return true;
}

staging *staging_open(const char *path, const staging_config *user) {
    staging *g = new staging();
    g->cfg = user ? *user : staging_config{};
    if (!g->cfg.slot_bytes) g->cfg.slot_bytes = 1u << 20;
    if (!g->cfg.slots) g->cfg.slots = 8;
    if (!g->cfg.queue_depth) g->cfg.queue_depth = g->cfg.slots;

    const bool direct = g->cfg.backend == STAGING_BACKEND_PHASOR ||
                        g->cfg.backend == STAGING_BACKEND_CUFILE ||
                        g->cfg.backend == STAGING_BACKEND_PREAD_COPY;
    g->fd = open(path, O_RDONLY | (direct ? O_DIRECT : 0));
    if (g->fd < 0) { delete g; return nullptr; }
    g->file_bytes = lseek(g->fd, 0, SEEK_END);

    switch (g->cfg.backend) {
        case STAGING_BACKEND_PHASOR:
            if (!init_window(g)) { staging_close(g); return nullptr; }
            if (g->cfg.ablate_copy) {
                g->devbuf.resize(g->cfg.slots);
                for (int i = 0; i < g->cfg.slots; ++i)
                    if (cudaMalloc((void **)&g->devbuf[i], g->cfg.slot_bytes) != cudaSuccess) {
                        staging_close(g); return nullptr;
                    }
            }
            if (io_uring_queue_init(g->cfg.queue_depth, &g->ring, 0) < 0) {
                staging_close(g); return nullptr;
            }
            g->ring_ready = true;
            if (g->cfg.merge_gap == SIZE_MAX)
                g->cfg.merge_gap = staging_calibrate_merge_gap(g);
            break;

        case STAGING_BACKEND_PREAD_COPY:

            if (!init_window(g)) { staging_close(g); return nullptr; }
            g->devbuf.resize(g->cfg.slots);
            for (int i = 0; i < g->cfg.slots; ++i)
                if (cudaMalloc((void **)&g->devbuf[i], g->cfg.slot_bytes) != cudaSuccess) {
                    staging_close(g); return nullptr;
                }
            break;

        case STAGING_BACKEND_CUFILE: {
            cuFileDriverOpen();
            CUfileDescr_t d{}; d.handle.fd = g->fd; d.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
            if (cuFileHandleRegister(&g->cufh, &d).err != CU_FILE_SUCCESS) {
                staging_close(g); return nullptr;
            }
            g->cufile_ready = true;
            g->devbuf.resize(g->cfg.slots);
            for (int i = 0; i < g->cfg.slots; ++i) {
                if (cudaMalloc((void **)&g->devbuf[i], g->cfg.slot_bytes) != cudaSuccess) {
                    staging_close(g); return nullptr;
                }
                cuFileBufRegister(g->devbuf[i], g->cfg.slot_bytes, 0);
            }
            break;
        }

        case STAGING_BACKEND_MMAP_GPU:
        case STAGING_BACKEND_MMAP_CPU:
        case STAGING_BACKEND_MMAP_HINT:
            g->map = (uint8_t *)mmap(nullptr, g->file_bytes, PROT_READ, MAP_SHARED, g->fd, 0);
            if (g->map == MAP_FAILED) { g->map = nullptr; staging_close(g); return nullptr; }
            g->map_dev = g->map;
            break;

        case STAGING_BACKEND_UVM:

            if (cudaMallocManaged((void **)&g->uvm,
                                  (size_t)g->cfg.slots * g->cfg.slot_bytes) != cudaSuccess) {
                staging_close(g); return nullptr;
            }
            break;
        default: staging_close(g); return nullptr;
    }

    g->ticket_slots = g->cfg.slots / STAGING_MAX_INFLIGHT;
    for (int i = 0; i < STAGING_MAX_INFLIGHT; ++i)
        g->fly[i].slot_base = i * g->ticket_slots;

    if (!g->cfg.admit_after) g->cfg.admit_after = 2;
    if (g->cfg.cache_policy != STAGING_CACHE_NONE) {

        int want = g->cfg.cache_blocks ? g->cfg.cache_blocks : g->cfg.slots;

        if (g->cfg.cache_policy == STAGING_CACHE_HYBRID ||
            g->cfg.cache_policy == STAGING_CACHE_PIN) {

            int scratch_need = g->cfg.max_fetch_ranges ? g->cfg.max_fetch_ranges
                                                       : std::max(1, g->cfg.slots / 4);
            if (g->cfg.cache_policy == STAGING_CACHE_PIN)
                scratch_need = std::min(scratch_need, std::max(8, g->cfg.slots / 16));
            scratch_need = std::min(scratch_need, g->cfg.slots - 1);
            want = std::min(want, g->cfg.slots - scratch_need);
            if (want < 1) want = 1;
        }
        g->cache_slots = std::min(want, g->cfg.slots);
        g->slot_block.assign(g->cfg.slots, UINT64_MAX);
        g->slot_lru.resize(g->cfg.slots);
    }
    return g;
}

void staging_close(staging *g) {
    if (!g) return;
    if (g->ring_ready) io_uring_queue_exit(&g->ring);
    if (g->win) { if (g->win_reg) cudaHostUnregister(g->win_reg); munmap(g->win, g->win_bytes); }
    else for (auto *p : g->host) if (p) cudaFreeHost(p);
    for (auto *p : g->devbuf) if (p) cudaFree(p);
    if (g->cufile_ready) { cuFileHandleDeregister(g->cufh); cuFileDriverClose(); }
    if (g->map) munmap(g->map, g->file_bytes);
    if (g->uvm) cudaFree(g->uvm);
    if (g->fd >= 0) close(g->fd);
    for (int fd : g->extra_fds) close(fd);
    delete g;
}

void staging_get_stats(const staging *g, staging_stats *o) { if (g && o) *o = g->st; }

int staging_hint(staging *g, const staging_range *r, int n) {
    if (!g || g->cfg.backend != STAGING_BACKEND_MMAP_HINT || !g->map) return 0;
    for (int i = 0; i < n; ++i) {
        uint64_t a = adown(r[i].off), e = r[i].off + r[i].len;
        if (madvise(g->map + a, (size_t)(e - a), MADV_WILLNEED) != 0) return -errno;
    }
    return 0;
}
void staging_reset_stats(staging *g) { if (g) g->st = staging_stats{}; }

static inline int fd_for(staging *g, uint64_t off) {
    uint32_t f = (uint32_t)(off >> STAGING_FILE_SHIFT);
    return f == 0 ? g->fd : g->extra_fds[f - 1];
}
static inline uint64_t file_off(uint64_t off) { return off & ((1ull << STAGING_FILE_SHIFT) - 1); }

int staging_add_file(staging *g, const char *path) {
    if (!g || (g->cfg.backend != STAGING_BACKEND_PHASOR && g->cfg.backend != STAGING_BACKEND_PREAD_COPY)
        || g->cfg.cache_policy != STAGING_CACHE_NONE)
        return -ENOTSUP;
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -errno;
    g->extra_fds.push_back(fd);
    return (int)g->extra_fds.size();
}

namespace {

std::vector<Plan> plan_exact(const staging_range *r, int n, size_t merge_gap,
                             size_t slot_bytes, off_t file_bytes) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return r[a].off < r[b].off; });
    std::vector<Plan> ps;
    for (int k = 0; k < n; ++k) {
        int i = idx[k];
        uint64_t lo = adown(r[i].off);
        uint64_t hi = aup(r[i].off + r[i].len);
        if (!ps.empty()) {
            Plan &p = ps.back();
            uint64_t pend = p.off + p.len;
            if (hi > p.off && hi - p.off <= slot_bytes &&
                (lo < pend || lo - pend <= merge_gap)) {
                p.len = std::max<uint64_t>(p.len, hi - p.off);
                p.members.push_back(i);
                continue;
            }
        }

        if (hi - lo > slot_bytes) { ps.clear(); return ps; }
        ps.push_back(Plan{lo, (size_t)(hi - lo), {i}});
    }
    return ps;
}
}

static int fetch_phasor(staging *g, const staging_range *r, int n, void **out) {
    const size_t blk = g->cfg.slot_bytes;
    double t0 = now_s();
    uint64_t bytes_read = 0, useful = 0, issued = 0, hits = 0, misses = 0;
    uint64_t admitted = 0, exact = 0;

    if (g->cfg.cache_policy == STAGING_CACHE_NONE) {
        auto ps = plan_exact(r, n, g->cfg.merge_gap, blk, g->file_bytes);
        if (ps.empty()) return -E2BIG;
        if ((int)ps.size() > g->cfg.slots) return -ENOSPC;
        for (size_t p = 0; p < ps.size(); ++p) {
            io_uring_sqe *s = io_uring_get_sqe(&g->ring);
            if (!s) return -EBUSY;
            io_uring_prep_read(s, fd_for(g, ps[p].off), g->host[p], ps[p].len, (off_t)file_off(ps[p].off));
            io_uring_sqe_set_data64(s, p);
        }
        io_uring_submit(&g->ring);
        for (size_t d = 0; d < ps.size(); ++d) {
            io_uring_cqe *c;
            if (io_uring_wait_cqe(&g->ring, &c) < 0) return -EIO;
            int res = c->res; io_uring_cqe_seen(&g->ring, c);
            if (res < 0) return res;
            bytes_read += res;
        }
        issued = ps.size();
        if (g->cfg.ablate_copy) {
            for (size_t p = 0; p < ps.size(); ++p)
                cudaMemcpyAsync(g->devbuf[p], g->host[p], ps[p].len,
                                cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
        }
        for (size_t p = 0; p < ps.size(); ++p)
            for (int m : ps[p].members) {
                out[m] = (g->cfg.ablate_copy ? g->devbuf[p] : g->dev[p])
                         + (r[m].off - ps[p].off);
                useful += r[m].len;
            }
        g->st = staging_stats{(uint64_t)n, issued, useful, bytes_read, 0, 0, 0, 0, 0, now_s() - t0};
        return 0;
    }

    bool hybrid = g->cfg.cache_policy == STAGING_CACHE_HYBRID;
    if (g->cfg.cache_policy == STAGING_CACHE_ADAPTIVE) {
        if (g->win_reqs >= 512) {
            double hr = (double)g->win_hits / g->win_reqs;
            if (g->caching && hr < 0.40) { g->caching = false; ++g->switches; }
            else if (!g->caching && hr > 0.70) { g->caching = true; ++g->switches; }
            g->win_hits = g->win_reqs = 0;
        }
        if (!g->caching) {

            auto ps = plan_exact(r, n, g->cfg.merge_gap, blk, g->file_bytes);
            if ((int)ps.size() > g->cfg.slots) return -ENOSPC;
            for (size_t p = 0; p < ps.size(); ++p) {
                io_uring_sqe *s = io_uring_get_sqe(&g->ring);
                if (!s) return -EBUSY;
                io_uring_prep_read(s, g->fd, g->host[p], ps[p].len, (off_t)ps[p].off);
                io_uring_sqe_set_data64(s, p);
            }
            io_uring_submit(&g->ring);
            for (size_t d = 0; d < ps.size(); ++d) {
                io_uring_cqe *c;
                if (io_uring_wait_cqe(&g->ring, &c) < 0) return -EIO;
                int res = c->res; io_uring_cqe_seen(&g->ring, c);
                if (res < 0) return res;
                bytes_read += res;
            }
            for (size_t p = 0; p < ps.size(); ++p)
                for (int m : ps[p].members) {
                    out[m] = g->dev[p] + (r[m].off - ps[p].off);
                    useful += r[m].len;
                }
            for (int i = 0; i < n; ++i) {
                uint64_t b = r[i].off / blk;
                if (g->ever.count(b)) {
                    ++g->win_reqs;
                    if (g->cache.count(b)) ++g->win_hits;
                } else {
                    g->ever.insert(b);
                }
            }
            g->st = staging_stats{(uint64_t)n, ps.size(), useful, bytes_read,
                                0, (uint64_t)n, 0, ps.size(), g->switches, now_s() - t0};
            return 0;
        }
        hybrid = false;
    }

    auto touch = [&](uint64_t b, int slot) {
        g->lru.erase(g->slot_lru[slot]);
        g->lru.push_front(b);
        g->slot_lru[slot] = g->lru.begin();
    };
    const bool pinning = g->cfg.cache_policy == STAGING_CACHE_PIN;
    auto victim_slot = [&]() {
        if ((int)g->cache.size() < g->cache_slots) return (int)g->cache.size();
        if (pinning) return -1;
        uint64_t v = g->lru.back();
        int slot = g->cache[v];
        g->cache.erase(v);
        g->lru.pop_back();
        return slot;
    };

    struct Pending { uint64_t off; size_t len; int slot; bool block; };
    std::vector<Pending> pend;
    std::vector<int> range_slot(n, -1);
    std::vector<uint64_t> range_base(n, 0);
    std::unordered_map<uint64_t, int> planned;
    int scratch = g->cache_slots;

    for (int i = 0; i < n; ++i) {
        uint64_t b = r[i].off / blk;

        if ((r[i].off + r[i].len - 1) / blk != b) return -E2BIG;
        auto c = g->cache.find(b);
        if (c != g->cache.end()) {
            ++hits;
            touch(b, c->second);
            range_slot[i] = c->second;
            range_base[i] = b * blk;
            continue;
        }
        auto pl = planned.find(b);
        if (pl != planned.end()) {
            range_slot[i] = pl->second;
            range_base[i] = b * blk;
            continue;
        }
        ++misses;

        bool admit = !hybrid;
        if (hybrid && ++g->seen[b] >= g->cfg.admit_after) { admit = true; g->seen.erase(b); }

        int slot = admit ? victim_slot() : -1;
        if (slot < 0) admit = false;
        if (admit) {
            g->cache[b] = slot;
            g->slot_block[slot] = b;
            g->lru.push_front(b);
            g->slot_lru[slot] = g->lru.begin();
            planned[b] = slot;
            size_t len = aup(std::min<size_t>(blk, (size_t)(g->file_bytes - b * blk)));
            pend.push_back({b * blk, len, slot, true});
            range_slot[i] = slot;
            range_base[i] = b * blk;
            ++admitted;
        } else {
            if (scratch >= g->cfg.slots) return -ENOSPC;
            slot = scratch++;
            uint64_t lo = adown(r[i].off);
            uint64_t hi = aup(r[i].off + r[i].len);
            pend.push_back({lo, (size_t)(hi - lo), slot, false});
            range_slot[i] = slot;
            range_base[i] = lo;
            ++exact;
        }
    }

    for (auto &p : pend) {
        io_uring_sqe *s = io_uring_get_sqe(&g->ring);
        if (!s) return -EBUSY;
        io_uring_prep_read(s, g->fd, g->host[p.slot], p.len, (off_t)p.off);
        io_uring_sqe_set_data64(s, (uint64_t)p.slot);
    }
    if (!pend.empty()) io_uring_submit(&g->ring);
    for (size_t d = 0; d < pend.size(); ++d) {
        io_uring_cqe *c;
        if (io_uring_wait_cqe(&g->ring, &c) < 0) return -EIO;
        int res = c->res; io_uring_cqe_seen(&g->ring, c);
        if (res < 0) return res;
        bytes_read += res;
    }
    issued = pend.size();
    for (int i = 0; i < n; ++i) {
        out[i] = g->dev[range_slot[i]] + (r[i].off - range_base[i]);
        useful += r[i].len;
    }

    {
        uint64_t scored = 0, scored_hits = 0;
        for (int i = 0; i < n; ++i) {
            uint64_t b = r[i].off / blk;
            if (g->ever.count(b)) {
                ++scored;
                if (g->cache.count(b)) ++scored_hits;
            } else {
                g->ever.insert(b);
            }
        }
        g->win_hits += scored_hits; g->win_reqs += scored;
    }
    g->st = staging_stats{(uint64_t)n, issued, useful, bytes_read,
                        hits, misses, admitted, exact, g->switches, now_s() - t0};
    return 0;
}

static int fetch_mmap_gpu(staging *g, const staging_range *r, int n, void **out) {
    double t0 = now_s();
    uint64_t useful = 0;
    for (int i = 0; i < n; ++i) { out[i] = g->map_dev + r[i].off; useful += r[i].len; }
    g->st = staging_stats{(uint64_t)n, 0, useful, 0, 0, 0, 0, 0, 0, now_s() - t0};
    return 0;
}

static int fetch_mmap_cpu(staging *g, const staging_range *r, int n, void **out) {
    double t0 = now_s();
    uint64_t useful = 0;
    const int nt = std::min(8, std::max(1, n));
    std::vector<std::thread> ts;
    volatile uint64_t sink = 0;
    for (int t = 0; t < nt; ++t)
        ts.emplace_back([&, t] {
            uint64_t acc = 0;
            for (int i = t; i < n; i += nt)
                for (size_t k = 0; k < r[i].len; k += kAlign) acc += g->map[r[i].off + k];
            sink += acc;
        });
    for (auto &t : ts) t.join();
    for (int i = 0; i < n; ++i) { out[i] = g->map_dev + r[i].off; useful += r[i].len; }
    g->st = staging_stats{(uint64_t)n, (uint64_t)n, useful, useful, 0, 0, 0, 0, 0, now_s() - t0};
    return 0;
}

static int fetch_pread_copy(staging *g, const staging_range *r, int n, void **out) {
    auto ps = plan_exact(r, n, 0, g->cfg.slot_bytes, g->file_bytes);
    if (ps.empty()) return -E2BIG;
    if ((int)ps.size() > g->cfg.slots) return -ENOSPC;
    double t0 = now_s();
    std::vector<ssize_t> got(ps.size());
    const int nt = std::min<int>(8, ps.size());
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t)
        ts.emplace_back([&, t] {
            for (size_t p = t; p < ps.size(); p += nt)
                got[p] = pread(g->fd, g->host[p], ps[p].len, (off_t)ps[p].off);
        });
    for (auto &t : ts) t.join();
    uint64_t bytes = 0, useful = 0;
    for (size_t p = 0; p < ps.size(); ++p) {
        if (got[p] < 0) return -EIO;
        bytes += got[p];
        if (cudaMemcpyAsync(g->devbuf[p], g->host[p], got[p], cudaMemcpyHostToDevice) != cudaSuccess)
            return -EIO;
    }
    cudaDeviceSynchronize();
    for (size_t p = 0; p < ps.size(); ++p)
        for (int m : ps[p].members) {
            out[m] = g->devbuf[p] + (r[m].off - ps[p].off);
            useful += r[m].len;
        }
    g->st = staging_stats{(uint64_t)n, ps.size(), useful, bytes, 0, 0, 0, 0, 0, now_s() - t0};
    return 0;
}

static int fetch_cufile(staging *g, const staging_range *r, int n, void **out) {
    auto ps = plan_exact(r, n, 0, g->cfg.slot_bytes, g->file_bytes);
    if (ps.empty()) return -E2BIG;
    if ((int)ps.size() > g->cfg.slots) return -ENOSPC;
    double t0 = now_s();
    std::vector<ssize_t> got(ps.size());
    const int nt = std::min<int>(8, ps.size());
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t)
        ts.emplace_back([&, t] {
            for (size_t p = t; p < ps.size(); p += nt)
                got[p] = cuFileRead(g->cufh, g->devbuf[p], ps[p].len, (off_t)ps[p].off, 0);
        });
    for (auto &t : ts) t.join();
    uint64_t bytes = 0, useful = 0;
    for (size_t p = 0; p < ps.size(); ++p) {
        if (got[p] < 0) return -EIO;
        bytes += got[p];
    }
    for (size_t p = 0; p < ps.size(); ++p)
        for (int m : ps[p].members) {
            out[m] = g->devbuf[p] + (r[m].off - ps[p].off);
            useful += r[m].len;
        }
    g->st = staging_stats{(uint64_t)n, ps.size(), useful, bytes, 0, 0, 0, 0, 0, now_s() - t0};
    return 0;
}

static int fetch_uvm(staging *g, const staging_range *r, int n, void **out) {
    auto ps = plan_exact(r, n, 0, g->cfg.slot_bytes, g->file_bytes);
    if (ps.empty()) return -E2BIG;
    if ((int)ps.size() > g->cfg.slots) return -ENOSPC;
    double t0 = now_s();
    uint64_t bytes = 0, useful = 0;
    int dev = 0; cudaGetDevice(&dev);
    for (size_t p = 0; p < ps.size(); ++p) {
        uint8_t *dst = g->uvm + p * g->cfg.slot_bytes;
        ssize_t got = pread(g->fd, dst, ps[p].len, (off_t)ps[p].off);
        if (got < 0) return -errno;
        bytes += got;
#if CUDART_VERSION >= 13000
        cudaMemLocation loc{}; loc.type = cudaMemLocationTypeDevice; loc.id = dev;
        cudaMemPrefetchAsync(dst, got, loc, 0, 0);
#else
        cudaMemPrefetchAsync(dst, got, dev, 0);
#endif
    }
    cudaDeviceSynchronize();
    for (size_t p = 0; p < ps.size(); ++p)
        for (int m : ps[p].members) {
            out[m] = g->uvm + p * g->cfg.slot_bytes + (r[m].off - ps[p].off);
            useful += r[m].len;
        }
    g->st = staging_stats{(uint64_t)n, ps.size(), useful, bytes, 0, 0, 0, 0, 0, now_s() - t0};
    return 0;
}

int staging_fetch(staging *g, const staging_range *r, int n, void **out) {
    if (!g || n <= 0) return -EINVAL;
    switch (g->cfg.backend) {
        case STAGING_BACKEND_PHASOR:      return fetch_phasor(g, r, n, out);
        case STAGING_BACKEND_MMAP_GPU:   return fetch_mmap_gpu(g, r, n, out);
        case STAGING_BACKEND_MMAP_CPU:   return fetch_mmap_cpu(g, r, n, out);
        case STAGING_BACKEND_PREAD_COPY: return fetch_pread_copy(g, r, n, out);
        case STAGING_BACKEND_CUFILE:     return fetch_cufile(g, r, n, out);
        case STAGING_BACKEND_UVM:        return fetch_uvm(g, r, n, out);
        case STAGING_BACKEND_MMAP_HINT:

            staging_hint(g, r, n);
            return fetch_mmap_cpu(g, r, n, out);
        default:                       return -EINVAL;
    }
}

size_t staging_calibrate_merge_gap(staging *g) {

    const size_t item = 64u << 10;
    const int n = std::max(8, std::min(g->cfg.slots, 32));
    const size_t cands[] = {0, 16u << 10, 64u << 10, 256u << 10, 1u << 20};
    std::vector<staging_range> rs(n);
    std::vector<void *> outs(n);
    size_t best = 0; double best_bw = -1;
    uint64_t seed = 0x243F6A8885A308D3ull;
    const size_t saved = g->cfg.merge_gap;
    const int saved_pol = g->cfg.cache_policy;
    g->cfg.cache_policy = STAGING_CACHE_NONE;
    for (size_t c : cands) {
        if (c > g->cfg.slot_bytes) continue;
        g->cfg.merge_gap = c;
        double t0 = now_s(); uint64_t useful = 0;
        for (int it = 0; it < 24; ++it) {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            uint64_t base = adown(seed % (uint64_t)(g->file_bytes / 2));
            for (int i = 0; i < n; ++i) rs[i] = {base + (uint64_t)i * item * 2, item};
            if (staging_fetch(g, rs.data(), n, outs.data()) != 0) break;
            useful += (uint64_t)n * item;
        }
        double bw = (double)useful / (now_s() - t0);
        if (bw > best_bw) { best_bw = bw; best = c; }
    }
    g->cfg.merge_gap = saved;
    g->cfg.cache_policy = saved_pol;
    return best;
}

void staging_use_ticket(staging *g, int id) { g->next_ticket = id; }
static int take_ticket(staging *g) {
    int id = g->next_ticket; g->next_ticket = -1;
    if (id >= 0 && id < STAGING_MAX_INFLIGHT && !g->fly[id].open) return id;
    for (int i = 0; i < STAGING_MAX_INFLIGHT; ++i) if (!g->fly[i].open) return i;
    return -1;
}

static int submit_pread_copy(staging *g, const staging_range *r, int n, staging_ticket *t) {
    int id = take_ticket(g);
    if (id < 0) return -EBUSY;
    auto ps = plan_exact(r, n, 0, g->cfg.slot_bytes, g->file_bytes);
    if (ps.empty()) return -E2BIG;
    if ((int)ps.size() > g->ticket_slots) return -ENOSPC;
    staging::Inflight &f = g->fly[id];
    f.open = true; f.outstanding = 0; f.bytes_read = 0; f.useful = 0; f.job_rc = 0;
    f.placement.clear();
    for (size_t p = 0; p < ps.size(); ++p)
        for (int m : ps[p].members) {
            f.placement.push_back({(uint64_t)m, (uint64_t)(f.slot_base + (int)p), r[m].off - ps[p].off});
            f.useful += r[m].len;
        }
    f.plans = std::move(ps);
    f.job = std::thread([g, &f] {
        const size_t np = f.plans.size();
        std::vector<ssize_t> got(np);
        const int nt = std::min<int>(8, (int)np);
        std::vector<std::thread> ts;
        for (int k = 0; k < nt; ++k)
            ts.emplace_back([&, k] {
                for (size_t p = k; p < np; p += nt)
                    got[p] = pread(fd_for(g, f.plans[p].off), g->host[f.slot_base + (int)p],
                                   f.plans[p].len, (off_t)file_off(f.plans[p].off));
            });
        for (auto &x : ts) x.join();
        for (size_t p = 0; p < np; ++p) {
            if (got[p] < 0) { f.job_rc = -EIO; return; }
            f.bytes_read += got[p];
            int slot = f.slot_base + (int)p;
            if (cudaMemcpy(g->devbuf[slot], g->host[slot], got[p], cudaMemcpyHostToDevice) != cudaSuccess) {
                f.job_rc = -EIO; return;
            }
        }
    });
    t->id = id; t->n = n;
    return 0;
}

int staging_submit(staging *g, const staging_range *r, int n, staging_ticket *t) {
    if (!g || n <= 0 || !t) return -EINVAL;
    if (g->cfg.backend == STAGING_BACKEND_PREAD_COPY && g->cfg.cache_policy == STAGING_CACHE_NONE)
        return submit_pread_copy(g, r, n, t);
    if (g->cfg.backend != STAGING_BACKEND_PHASOR) return -ENOTSUP;
    if (g->cfg.cache_policy != STAGING_CACHE_NONE) return -ENOTSUP;

    int id = take_ticket(g);
    if (id < 0) return -EBUSY;

    auto ps = plan_exact(r, n, g->cfg.merge_gap, g->cfg.slot_bytes, g->file_bytes);
    if (ps.empty()) return -E2BIG;
    if ((int)ps.size() > g->ticket_slots) return -ENOSPC;

    staging::Inflight &f = g->fly[id];
    for (size_t p = 0; p < ps.size(); ++p) {
        io_uring_sqe *s = io_uring_get_sqe(&g->ring);
        if (!s) return -EBUSY;
        int slot = f.slot_base + (int)p;
        io_uring_prep_read(s, fd_for(g, ps[p].off), g->host[slot], ps[p].len, (off_t)file_off(ps[p].off));

        io_uring_sqe_set_data64(s, ((uint64_t)id << 32) | (uint32_t)p);
    }
    io_uring_submit(&g->ring);

    f.open = true;
    f.outstanding = (int)ps.size();
    f.bytes_read = 0;
    f.useful = 0;
    f.placement.clear();
    for (size_t p = 0; p < ps.size(); ++p)
        for (int m : ps[p].members) {
            f.placement.push_back({(uint64_t)m,
                                   (uint64_t)(f.slot_base + (int)p),
                                   r[m].off - ps[p].off});
            f.useful += r[m].len;
        }
    f.plans = std::move(ps);
    t->id = id;
    t->n = n;
    return 0;
}

int staging_wait(staging *g, staging_ticket *t, void **dev_out) {
    if (!g || !t || t->id < 0 || t->id >= STAGING_MAX_INFLIGHT) return -EINVAL;
    staging::Inflight &me = g->fly[t->id];
    if (!me.open) return -EINVAL;

    double t0 = now_s();
    if (g->cfg.backend == STAGING_BACKEND_PREAD_COPY) {
        me.job.join();
        int rc = me.job_rc;
        if (!rc)
            for (auto &pl : me.placement) dev_out[pl[0]] = g->devbuf[pl[1]] + pl[2];
        g->st = staging_stats{(uint64_t)t->n, me.plans.size(), me.useful, me.bytes_read,
                            0, 0, 0, 0, 0, now_s() - t0};
        me.open = false; me.plans.clear(); me.placement.clear();
        return rc;
    }
    while (me.outstanding > 0) {
        io_uring_cqe *c;
        if (io_uring_wait_cqe(&g->ring, &c) < 0) return -EIO;
        int id = (int)(io_uring_cqe_get_data64(c) >> 32);
        int res = c->res;
        io_uring_cqe_seen(&g->ring, c);
        if (res < 0) return res;

        staging::Inflight &f = g->fly[id];
        f.bytes_read += res;
        --f.outstanding;
    }

    if (g->cfg.ablate_copy) {
        for (size_t p = 0; p < me.plans.size(); ++p) {
            int slot = me.slot_base + (int)p;
            if (cudaMemcpy(g->devbuf[slot], g->dev[slot], me.plans[p].len, cudaMemcpyDefault) != cudaSuccess)
                return -EIO;
        }
    }
    for (auto &pl : me.placement)
        dev_out[pl[0]] = (g->cfg.ablate_copy ? g->devbuf[pl[1]] : g->dev[pl[1]]) + pl[2];

    g->st = staging_stats{(uint64_t)t->n, me.plans.size(), me.useful, me.bytes_read,
                        0, 0, 0, 0, 0, now_s() - t0};
    me.open = false;
    me.plans.clear();
    me.placement.clear();
    return 0;
}
