#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
using namespace std; typedef vector<int> vi;
struct Req { vector<double> cnt, pf; vector<vi> t; };
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); vi d; int b[65536]; size_t n; while ((n = fread(b, 4, 65536, f))) d.insert(d.end(), b, b + n); fclose(f);
  int seed = atoi(v[2]), passes = atoi(v[3]); string kind = v[4];
  size_t p = 0; int L = d[p++], E = d[p++], Q = d[p++], N = L * E; vector<Req> R(Q);
  for (auto &r : R) { double m = 1; for (int i = 0; i < N; i++) { r.cnt.push_back(d[p]); m = max(m, (double)d[p++]); } r.pf = r.cnt; for (auto &x : r.pf) x /= m;
    int T = d[p++]; for (int t = 0; t < T; t++) { int k = d[p++]; r.t.emplace_back(d.begin() + p, d.begin() + p + k); p += k; } }
  vi ord(Q); for (int i = 0; i < Q; i++) ord[i] = i; if (seed) { mt19937 rg(seed); shuffle(ord.begin(), ord.end(), rg); }
  bool lay = kind == "lru_layer";
  double wr = 1, wp = .5, wh = .5, h = 8; bool norec = false, all = false;
  if (!lay && kind[0] != 'l') { char fl[16] = ""; sscanf(v[4], "%lf:%lf:%lf:%lf:%15s", &wr, &wp, &wh, &h, fl); norec = strchr(fl, 'n'); all = strchr(fl, 'a'); }
  vector<double> pw(200000); for (size_t i = 0; i < pw.size(); i++) pw[i] = h > 0 ? exp2(-(double)i / h) : 0;
  for (int q = 5; q < c; q++) {
    int C = max(1, (int)(atof(v[q]) * N)); long tot = 0, miss = 0; double pre = 0; int np = 0;
    if (lay) {
      int S = max(1, C / L); vector<vector<int>> lru(L);
      auto acc = [&](int u) { auto &x = lru[u / E]; auto it = find(x.begin(), x.end(), u); bool hit = it != x.end(); if (hit) x.erase(it); else if ((int)x.size() >= S) x.erase(x.begin()); x.push_back(u); return hit; };
      for (int ps = 0; ps < passes; ps++) for (int qi : ord) { Req &r = R[qi]; { long un = 0, nr = 0; for (int u = 0; u < N; u++) if (r.pf[u] > 0) { un++; auto &x = lru[u / E]; nr += find(x.begin(), x.end(), u) == x.end(); } pre += (double)nr / un; np++; } for (int u = 0; u < N; u++) if (r.pf[u] > 0) acc(u);
        for (auto &t : r.t) for (int u : t) { tot++; miss += !acc(u); } }
    } else if (kind == "lfu_all" || kind == "lfu_decode") {
      vector<double> cnt(N, 0); vector<long> lu(N, 0); vector<char> in(N, 0); int nr = 0; long now = 0;
      auto acc = [&](int u, double k) { now++; cnt[u] += k; lu[u] = now; if (in[u]) return true; if (nr < C) { in[u] = 1; nr++; return false; }
        int w = -1; for (int x = 0; x < N; x++) if (in[x] && (w < 0 || cnt[x] < cnt[w] || (cnt[x] == cnt[w] && lu[x] < lu[w]))) w = x;
        if (cnt[u] >= cnt[w]) { in[w] = 0; in[u] = 1; } return false; };
      bool A = kind == "lfu_all";
      for (int ps = 0; ps < passes; ps++) for (int qi : ord) { Req &r = R[qi];
        for (int u = 0; u < N; u++) if (r.pf[u] > 0) { if (A) acc(u, r.cnt[u]); else if (!in[u] && nr < C) { in[u] = 1; nr++; } }
        for (auto &t : r.t) for (int u : t) { tot++; miss += !acc(u, 1); } }
    } else {
      vi res, at(N, -1); vector<long> rec(N, -1); vector<double> hist(N, 0); double hm = 0; long now = 0;
      auto add = [&](int u) { at[u] = res.size(); res.push_back(u); };
      auto H = [&](int u, double k) { hist[u] += k; hm = max(hm, hist[u]); };
      for (int ps = 0; ps < passes; ps++) for (int qi : ord) { Req &r = R[qi]; now++; { long un = 0, nr = 0; for (int u = 0; u < N; u++) if (r.pf[u] > 0) { un++; nr += at[u] < 0; } pre += (double)nr / un; np++; }
        for (int u = 0; u < N; u++) if (r.pf[u] > 0) { if (all) H(u, r.cnt[u]); if (!norec) rec[u] = now; if (at[u] < 0 && (int)res.size() < C) { add(u); rec[u] = now; } }
        for (auto &t : r.t) { now++; size_t i = 0;
          while (i < t.size()) { int l = t[i] / E; size_t j = i; while (j < t.size() && t[j] / E == l) j++; tot += j - i; vi ms;
            for (size_t k = i; k < j; k++) { int u = t[k]; if (at[u] >= 0) { rec[u] = now; H(u, 1); } else ms.push_back(u); }
            for (int u : ms) { miss++; rec[u] = now; H(u, 1); if ((int)res.size() < C) { add(u); continue; }
              auto V = [&](int x) { return wr * (rec[x] < 0 ? 0 : pw[min<long>(now - rec[x], 199999)]) + wp * r.pf[x] + wh * (hm > 0 ? hist[x] / hm : 0) + (rec[x] < 0 ? 0 : 1e-12 * rec[x]); };
              int w = -1; double wv = 1e300; for (int x : res) if (rec[x] != now) { double s = V(x); if (s < wv) wv = s, w = x; }
              if (w < 0 || V(u) <= wv) continue; int s = at[w]; at[w] = -1; res[s] = u; at[u] = s; }
            i = j; } } }
    }
    printf("%.4f %.4f\n", 100.0 * miss / tot, 100 * pre / max(np, 1)); }
}
