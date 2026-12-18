#include <cstdio>
#include <cstdlib>
#include <vector>
#include <list>
#include <set>
#include <unordered_map>
using namespace std;
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); vector<int> d; int b[65536]; size_t n;
  while ((n = fread(b, 4, 65536, f))) d.insert(d.end(), b, b + n); fclose(f);
  size_t p = 0; int L = d[p++], E = d[p++], Q = d[p++], N = L * E; vector<int> seq;
  for (int q = 0; q < Q; q++) { p += N; int T = d[p++]; for (int t = 0; t < T; t++) { int k = d[p++]; for (int i = 0; i < k; i++) seq.push_back(d[p++]); } }
  int passes = atoi(v[2]); { vector<int> one = seq; for (int k = 1; k < passes; k++) seq.insert(seq.end(), one.begin(), one.end()); }
  size_t S = seq.size(); vector<size_t> nxt(S); vector<size_t> last(N, (size_t)-1);
  for (size_t i = S; i-- > 0;) { nxt[i] = last[seq[i]] == (size_t)-1 ? S + seq[i] + 1 : last[seq[i]]; last[seq[i]] = i; }
  for (int a = 3; a < c; a++) {
    double fr = atof(v[a]); int C = max(1, (int)(fr * N));
    long lm = 0; { list<int> l; vector<list<int>::iterator> it(N); vector<char> in(N, 0);
      for (int u : seq) { if (in[u]) { l.erase(it[u]); } else { lm++; if ((int)l.size() >= C) { in[l.front()] = 0; l.pop_front(); } in[u] = 1; }
        l.push_back(u); it[u] = prev(l.end()); } }
    long bm = 0; { set<pair<size_t, int>> s; vector<size_t> key(N, 0); vector<char> in(N, 0);
      for (size_t i = 0; i < S; i++) { int u = seq[i];
        if (in[u]) { s.erase({key[u], u}); key[u] = nxt[i]; s.insert({key[u], u}); continue; }
        bm++; if ((int)s.size() < C) { in[u] = 1; key[u] = nxt[i]; s.insert({key[u], u}); continue; }
        auto w = prev(s.end()); if (w->first <= nxt[i]) continue;
        in[w->second] = 0; s.erase(w); in[u] = 1; key[u] = nxt[i]; s.insert({key[u], u}); } }
    printf("%.4f %.3f %.3f  units %d of %d, accesses %zu\n", fr, 100.0 * lm / S, 100.0 * bm / S, C, N, S);
  }
}
