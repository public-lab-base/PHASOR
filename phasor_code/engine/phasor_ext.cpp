#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "staging.h"

void staging_use_ticket(staging *g, int id);
bool admit_copy(void *dst, const void *src, size_t len, cudaStream_t st);
bool dequant_gptq_run(void *w, const void *q, const void *s, int in, int out, cudaStream_t st);

namespace {

struct Proj { int file = -1; uint64_t off = 0; uint64_t len = 0; int64_t rows = 0, cols = 0; int dt = 0; };
struct Unit { std::vector<Proj> p; uint64_t bytes = 0; };
static at::ScalarType dtype_of(int dt) { return dt == 0 ? torch::kBFloat16 : dt == 1 ? torch::kInt32 : torch::kFloat16; }

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e)); } while (0)

class Engine {
public:
    Engine(std::vector<std::string> files, int L, int E, double window_gib, int64_t slot_mib,
           double arena_gib, std::string policy, double mix, double rec_half, double w_rec)
        : L_(L), E_(E), units_((size_t)L * E), policy_(policy), mix_(mix),
          rec_half_(rec_half), w_rec_(w_rec) {
        size_t slot = (size_t)slot_mib << 20;

        int slots = std::max(8, (int)((window_gib * (1ull << 30)) / slot));
        slots = std::max(slots, 2 * STAGING_MAX_INFLIGHT);
        staging_config cfg{};
        cfg.backend = STAGING_BACKEND_PHASOR;
        cfg.slot_bytes = slot; cfg.slots = slots; cfg.queue_depth = slots;
        cfg.cache_policy = STAGING_CACHE_NONE;
        cfg.max_fetch_ranges = std::max(4, slots / STAGING_MAX_INFLIGHT);

        if (policy_.find("+copy") != std::string::npos) {
            cfg.ablate_copy = 1; policy_.erase(policy_.find("+copy"), 5);
        }

        if (policy_.find("+all") != std::string::npos) {
            admit_all_ = true; policy_.erase(policy_.find("+all"), 4);
        }

        prefill_free_only_ = (policy_.rfind("phasor", 0) == 0);

        if (policy_.find("+pfree") != std::string::npos) {
            prefill_free_only_ = true; policy_.erase(policy_.find("+pfree"), 6);
        }
        if (policy_.find("+pfall") != std::string::npos) {
            prefill_free_only_ = false; policy_.erase(policy_.find("+pfall"), 6);
        }

        if (policy_.find("+pread") != std::string::npos) {
            cfg.backend = STAGING_BACKEND_PREAD_COPY; policy_.erase(policy_.find("+pread"), 6);
        }

        if (policy_.rfind("flashmoe:", 0) == 0) {
            load_net(policy_.substr(9)); policy_ = "flashmoe"; prefill_free_only_ = true;
            layer_n_.assign(L_, 0);
        }
        max_ranges_ = cfg.max_fetch_ranges;
        g_ = staging_open(files[0].c_str(), &cfg);
        if (!g_) throw std::runtime_error("staging_open failed: " + files[0]);
        for (size_t i = 1; i < files.size(); ++i)
            if (staging_add_file(g_, files[i].c_str()) != (int)i)
                throw std::runtime_error("staging_add_file failed: " + files[i]);
        arena_bytes_ = (uint64_t)(arena_gib * (1ull << 30));
        last_.assign(units_.size(), -1e18); hist_.assign(units_.size(), 0); pre_.assign(units_.size(), 0);
        pf_.assign(units_.size(), 0);
    }
    ~Engine() {
        if (g_) staging_close(g_);
        if (arena_dev_) cudaFree(arena_dev_);
    }

    void add_unit(int layer, int expert, std::vector<std::vector<int64_t>> projs) {
        Unit &u = units_[(size_t)layer * E_ + expert];
        for (auto &v : projs) {
            u.p.push_back(Proj{(int)v[0], (uint64_t)v[1], (uint64_t)v[2], v[3], v[4], v.size() > 5 ? (int)v[5] : 0});
            u.bytes += (uint64_t)v[2];
        }
    }

    void finalize() {
        for (auto &u : units_) unit_bytes_ = std::max(unit_bytes_, u.bytes);
        n_slots_ = unit_bytes_ ? (int)(arena_bytes_ / unit_bytes_) : 0;
        if (n_slots_ > 0) {

            CK(cudaMalloc((void **)&arena_dev_, (size_t)n_slots_ * unit_bytes_));
        }
        free_.clear();
        for (int s = n_slots_ - 1; s >= 0; --s) free_.push_back(s);
        per_layer_ = n_slots_ / L_;
        if (policy_ == "flashmoe" && per_layer_ < 1) throw std::runtime_error("flashmoe needs one slot per layer");
    }
    int arena_units() const { return n_slots_; }

    void step() {
        clk_ += 1.0;
        prefill_ = next_prefill_;
        next_prefill_ = false;
    }
    bool is_prefill() const { return prefill_; }

    void begin_request() {
        std::fill(pf_.begin(), pf_.end(), 0.0); pf_max_ = 0;
        prefill_ = next_prefill_ = true;
    }

    void note_prefill(int layer, std::vector<int64_t> ids, std::vector<int64_t> counts) {
        for (int e = 0; e < E_; ++e) pf_[(size_t)layer * E_ + e] = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            pf_[(size_t)layer * E_ + ids[i]] = (double)counts[i];
            pf_max_ = std::max(pf_max_, (double)counts[i]);
        }
    }

    std::vector<int> resident(int layer, std::vector<int64_t> ids) const {
        std::vector<int> r; r.reserve(ids.size());
        for (auto e : ids) r.push_back(res_.count(layer * E_ + (int)e) ? 1 : 0);
        return r;
    }

    int64_t submit(int layer, std::vector<int64_t> ids) {
        Pending pd; pd.layer = layer; pd.ids = ids;
        std::vector<staging_range> v;
        for (auto e : ids) {
            int id = layer * E_ + (int)e;

            if (res_.count(id)) { ++pin_[id]; pd.pinned.push_back(id); continue; }
            for (int q = 0; q < (int)units_[id].p.size(); ++q) {
                auto &p = units_[id].p[q];
                v.push_back({STAGING_FILE_OFF(p.file, p.off), (size_t)p.len});
                pd.tags[0].push_back({id, q});
            }
        }
        for (size_t o = 0; o < v.size(); o += max_ranges_) {
            int n = (int)std::min(v.size() - o, (size_t)max_ranges_);

            int id = free_ticket();
            if (id < 0) throw std::runtime_error("no free ticket");
            if (tk_[id].landed) throw std::runtime_error("a ticket's chunk was not marked computed");
            if (tk_[id].busy) { CK(cudaEventSynchronize(tk_[id].ev)); tk_[id].busy = false; }
            staging_use_ticket(g_, id);
            staging_ticket t;
            int rc = staging_submit(g_, v.data() + o, n, &t);
            if (rc) throw std::runtime_error("staging_submit " + std::to_string(rc));
            if (t.id != id) throw std::runtime_error("unexpected ticket");
            tk_[id].open = true;
            pd.tickets.push_back({0, t, (int)o, n});
        }
        int64_t h = next_handle_++;
        pending_[h] = std::move(pd);
        return h;
    }

    std::vector<std::vector<torch::Tensor>> collect(int64_t h, bool from_prefill) {
        auto it = pending_.find(h);
        if (it == pending_.end()) throw std::runtime_error("unknown handle");
        Pending pd = std::move(it->second); pending_.erase(it);
        std::unordered_map<int, std::vector<void *>> staged;
        for (auto &tk : pd.tickets) {
            std::vector<void *> out(tk.n);
            if (staging_wait(g_, &tk.t, out.data())) throw std::runtime_error("staging_wait");
            tk_[tk.t.id].open = false; tk_[tk.t.id].landed = true; landed_[h].push_back(tk.t.id);
            auto &tags = pd.tags[tk.file];
            for (int k = 0; k < tk.n; ++k) {
                auto &tg = tags[tk.off + k];
                auto &sv = staged[tg.first];
                if (sv.empty()) sv.resize(units_[tg.first].p.size());
                sv[tg.second] = out[k];
                bytes_read_ += units_[tg.first].p[tg.second].len;
            }
        }
        std::vector<std::vector<torch::Tensor>> r;
        for (auto e : pd.ids) {
            int id = pd.layer * E_ + (int)e;
            last_[id] = clk_;
            if (!from_prefill) { hist_[id] += 1; hist_max_ = std::max(hist_max_, hist_[id]); }
            else pre_[id] += 1;
            std::vector<torch::Tensor> w;
            auto rs = res_.find(id);
            uint8_t *base = nullptr;
            if (rs != res_.end()) { base = arena_dev_ + (size_t)rs->second * unit_bytes_; ++hits_; }
            for (int q = 0; q < (int)units_[id].p.size(); ++q) {
                auto &p = units_[id].p[q];
                auto opt = torch::TensorOptions().dtype(dtype_of(p.dt)).device(torch::kCUDA, 0);
                void *ptr;
                if (base) { ptr = base; base += p.len; }
                else ptr = staged[id][q];

                w.push_back(at::for_blob(ptr, {p.rows, p.cols}).options(opt)
                                .target_device(c10::Device(c10::kCUDA, 0)).make_tensor());
            }
            if (rs == res_.end()) {
                ++misses_;
                if (!(from_prefill && prefill_free_only_ && !room(pd.layer))) admit(id, staged[id]);
            }
            r.push_back(std::move(w));
        }
        for (int id : pd.pinned) if (--pin_[id] == 0) pin_.erase(id);
        return r;
    }

    void computed(int64_t h) {
        auto it = landed_.find(h);
        if (it == landed_.end()) return;
        for (int id : it->second) {
            if (!tk_[id].ev) CK(cudaEventCreate(&tk_[id].ev));
            CK(cudaEventRecord(tk_[id].ev, at::cuda::getCurrentCUDAStream()));
            tk_[id].busy = true; tk_[id].landed = false; tk_[id].seq = ++seq_;
        }
        landed_.erase(it);
    }

    std::vector<double> stats() const {
        return {(double)hits_, (double)misses_, (double)bytes_read_, (double)res_.size(),
                (double)n_slots_, (double)unit_bytes_};
    }

private:
    struct TicketState { bool open = false, landed = false, busy = false; cudaEvent_t ev = nullptr; uint64_t seq = 0; };
    uint64_t seq_ = 0;
    int free_ticket() {
        int old = -1;
        for (int i = 0; i < STAGING_MAX_INFLIGHT; ++i) {
            auto &k = tk_[i];
            if (k.open || k.landed) continue;
            if (k.busy && cudaEventQuery(k.ev) == cudaSuccess) k.busy = false;
            if (!k.busy) return i;
            if (old < 0 || k.seq < tk_[old].seq) old = i;
        }
        return old;
    }
    TicketState tk_[STAGING_MAX_INFLIGHT];
    std::unordered_map<int64_t, std::vector<int>> landed_;
    struct Tk { int file; staging_ticket t; int off; int n; };
    struct Pending {
        int layer = 0; std::vector<int64_t> ids; std::vector<Tk> tickets; std::vector<int> pinned;
        std::unordered_map<int, std::vector<std::pair<int, int>>> tags;
    };

    double value(int id, int cur) const {
        if (policy_ == "lru") return last_[id];
        if (policy_ == "count") return pre_[id] + 4.0 * hist_[id];
        double age = clk_ - last_[id] - (id / E_ > cur ? 1.0 : 0.0);
        double rc = std::exp2(-std::max(0.0, age) / rec_half_);
        double h = hist_max_ > 0 ? hist_[id] / hist_max_ : 0.0;
        double a = pf_max_ > 0 ? pf_[id] / pf_max_ : 0.0;
        return w_rec_ * rc + mix_ * a + (1.0 - mix_) * h;
    }

    bool room(int layer) const {
        return policy_ == "flashmoe" ? layer_n_[layer] < per_layer_ : !free_.empty();
    }

    void load_net(const std::string &path) {
        std::ifstream f(path); int n = 0;
        if (!(f >> n)) throw std::runtime_error("flashmoe weights: " + path);
        for (int i = 0; i < n; ++i) {
            Dense d; f >> d.r >> d.c; d.W.resize((size_t)d.r * d.c); d.b.resize(d.r);
            for (auto &x : d.W) f >> x;
            for (auto &x : d.b) f >> x;
            if (!f) throw std::runtime_error("flashmoe weights truncated: " + path);
            net_.push_back(std::move(d));
        }
    }
    double net_score(double x0, double x1) const {
        std::vector<double> x{x0, x1};
        for (size_t i = 0; i < net_.size(); ++i) {
            auto &d = net_[i]; std::vector<double> y(d.r);
            for (int r = 0; r < d.r; ++r) {
                double a = d.b[r];
                for (int c = 0; c < d.c; ++c) a += d.W[(size_t)r * d.c + c] * x[c];
                y[r] = i + 1 < net_.size() ? a / (1 + std::exp(-a)) : a;
            }
            x.swap(y);
        }
        return x[0];
    }

    int flash_victim(int layer) const {
        double fm = 1; int best = -1; double bs = -1e300;
        for (int e = 0; e < E_; ++e) fm = std::max(fm, pre_[(size_t)layer * E_ + e] + hist_[(size_t)layer * E_ + e]);
        for (int e = 0; e < E_; ++e) {
            int id = layer * E_ + e;
            if (!res_.count(id) || last_[id] == clk_ || pin_.count(id)) continue;
            double s = net_score(1.0 / (clk_ - last_[id] + 1), (pre_[id] + hist_[id]) / fm);
            if (s > bs) { bs = s; best = id; }
        }
        return best;
    }

    void admit(int id, std::vector<void *> &src) {
        if (n_slots_ == 0) return;
        int slot = -1;
        if (policy_ == "flashmoe") {
            int layer = id / E_;
            if (layer_n_[layer] < per_layer_) { slot = free_.back(); free_.pop_back(); ++layer_n_[layer]; }
            else {
                int v = flash_victim(layer);
                if (v < 0) return;
                slot = res_[v]; res_.erase(v);
            }
        }
        else if (!free_.empty()) { slot = free_.back(); free_.pop_back(); }
        else {

            int worst = -1, cur = id / E_; double wv = 1e300; bool ph = policy_ == "phasor";
            for (auto &kv : res_) {
                if (last_[kv.first] == clk_ && (!ph || kv.first / E_ == cur)) continue;
                if (pin_.count(kv.first)) continue;
                double v = value(kv.first, cur);

                if (ph) v += 1e-9 * (L_ - (kv.first / E_ - cur - 1 + L_) % L_);
                if (v < wv) { wv = v; worst = kv.first; }
            }
            if (worst < 0) return;
            if (ph && !admit_all_ && value(id, cur) <= wv) return;
            slot = res_[worst]; res_.erase(worst);
        }
        uint8_t *dst = arena_dev_ + (size_t)slot * unit_bytes_;
        for (int q = 0; q < (int)units_[id].p.size(); ++q) {

            if (!admit_copy(dst, src[q], units_[id].p[q].len, at::cuda::getCurrentCUDAStream()))
                CK(cudaMemcpyAsync(dst, src[q], units_[id].p[q].len, cudaMemcpyDefault));
            dst += units_[id].p[q].len;
        }
        res_[id] = slot;
    }

    struct Dense { int r = 0, c = 0; std::vector<double> W, b; };
    std::vector<Dense> net_;
    std::vector<int> layer_n_;
    int per_layer_ = 0;
    int L_, E_;
    std::vector<Unit> units_;
    staging *g_ = nullptr;
    int max_ranges_ = 0;
    uint64_t arena_bytes_ = 0, unit_bytes_ = 0;
    int n_slots_ = 0;
    uint8_t *arena_dev_ = nullptr;
    std::vector<int> free_;
    std::unordered_map<int, int> res_, pin_;
    std::string policy_;
    double mix_, rec_half_, w_rec_;
    bool admit_all_ = false, prefill_free_only_ = false;
    bool prefill_ = true, next_prefill_ = true;
    double clk_ = 0;
    std::vector<double> last_, hist_, pf_, pre_;
    double hist_max_ = 0, pf_max_ = 0;
    std::unordered_map<int64_t, Pending> pending_;
    int64_t next_handle_ = 1;
    uint64_t hits_ = 0, misses_ = 0, bytes_read_ = 0;
};

torch::Tensor dequant_gptq(torch::Tensor qw, torch::Tensor sc, int64_t in, int64_t out) {
    TORCH_CHECK(qw.numel() == in / 8 * out && sc.numel() == in / 128 * out && in % 128 == 0, "gptq shapes");
    auto w = torch::empty({out, in}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0));
    TORCH_CHECK(dequant_gptq_run(w.data_ptr(), qw.data_ptr(), sc.data_ptr(), (int)in, (int)out, at::cuda::getCurrentCUDAStream()), "dequant");
    return w;
}

torch::Tensor pinned(int64_t n) {
    void *p; CK(cudaHostAlloc(&p, (size_t)n, cudaHostAllocMapped));
    return torch::from_blob(p, {n}, [](void *q) { cudaFreeHost(q); }, torch::kUInt8);
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant_gptq", &dequant_gptq);
    m.def("pinned", &pinned);
    pybind11::class_<Engine>(m, "Engine")
        .def(pybind11::init<std::vector<std::string>, int, int, double, int64_t, double,
                            std::string, double, double, double>())
        .def("add_unit", &Engine::add_unit)
        .def("finalize", &Engine::finalize)
        .def("arena_units", &Engine::arena_units)
        .def("step", &Engine::step)
        .def("is_prefill", &Engine::is_prefill)
        .def("begin_request", &Engine::begin_request)
        .def("note_prefill", &Engine::note_prefill)
        .def("resident", &Engine::resident)
        .def("submit", &Engine::submit)
        .def("collect", &Engine::collect)
        .def("computed", &Engine::computed)
        .def("stats", &Engine::stats);
}
