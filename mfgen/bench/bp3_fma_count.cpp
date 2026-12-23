// bp3_fma_count.cpp - exact per-element, per-lane multiply-add counts of the two BP3 schemes,
// taken from the calls the code makes (no timing).
//
// Runs mfg::bp3_elem_f (gradient by 8 rectangular contractions each way, operator_fused.hpp)
// and mfg::bp3c_elem_f (collocation gradient, colloc.hpp) with counting MidFn kernels that do
// no arithmetic and add up, per call (S, u, v, r, c, n_out, n_in):
//   direct   : r * c * n_out * n_in multiply-adds
//   even-odd : the FMAs contract_eo_fx issues (X/Y half-tables, mid node, middle row) and,
//              separately, its other multiplies (the final scaling of each output pair)
// and prints CSV: p,nq,nd,scheme,calls,direct_fma,eo_fma,eo_mul
// Build: g++ -O1 -std=c++17 -Imfgen/kernels -Iinclude/mfk -Ibenchmarks/mfem-comparison/include \
//        mfgen/bench/bp3_fma_count.cpp -o bp3_fma_count
#include "colloc.hpp"
#include <cstdio>
#include <vector>

namespace {
long g_calls = 0;
double g_direct = 0, g_eo_fma = 0, g_eo_mul = 0;

// FMAs of contract_eo_fx<..., DERIV> for one spectator, shape (NQ rows out, ND contracted)
void eo_counts(int NQ, int ND, bool deriv, double& fma, double& mul) {
  const int HQ = NQ / 2, HD = ND / 2;
  const bool oddd = ND & 1, oddq = NQ & 1;
  fma = (double)HQ * (HD + (oddd && !deriv ? 1 : 0))     // X channel
      + (double)HQ * (HD + (oddd && deriv ? 1 : 0))      // Y channel
      + (oddq ? (double)(HD + (oddd && !deriv ? 1 : 0)) : 0.0);   // middle row
  mul = 2.0 * HQ;                                         // (X +- Y) * 1/2 per output pair
}

template <bool DERIV>
void count_kernel(const double*, const double*, double*, int r, int c, int no, int ni) {
  ++g_calls;
  const double spec = (double)no * ni;
  g_direct += (double)r * c * spec;
  double f, m;
  eo_counts(r, c, DERIV, f, m);
  g_eo_fma += f * spec;
  g_eo_mul += m * spec;
}
}  // namespace

int main() {
  printf("p,nq,nd,scheme,calls,direct_fma,eo_fma,eo_mul\n");
  for (int p = 1; p <= 8; ++p) {
    const int nd = p + 1, nq = p + 2, nq3 = nq * nq * nq, nd3 = nd * nd * nd;
    const int W = 4;
    std::vector<double> S((size_t)nq * nq, 0.0), u((size_t)nq3 * W, 0.0), v((size_t)nq3 * W, 0.0),
        qd6((size_t)nq3 * 6 * W, 0.0);
    std::vector<double> a((size_t)nq3 * W), b((size_t)nq3 * W), c((size_t)nq3 * W), d((size_t)nq3 * W),
        e((size_t)nq3 * W), f((size_t)nq3 * W), g((size_t)nq3 * W), h((size_t)nq3 * W), k((size_t)nd3 * W);
    for (int scheme = 0; scheme < 2; ++scheme) {
      g_calls = 0; g_direct = g_eo_fma = g_eo_mul = 0;
      if (scheme == 0)
        mfg::bp3_elem_f<W>(&count_kernel<false>, &count_kernel<true>, S.data(), S.data(), S.data(), S.data(),
                           u.data(), v.data(), qd6.data(), a.data(), b.data(), c.data(), d.data(), e.data(),
                           f.data(), g.data(), k.data(), nq, nd);
      else
        mfg::bp3c_elem_f<W>(&count_kernel<false>, &count_kernel<true>, S.data(), S.data(), S.data(), S.data(),
                            u.data(), v.data(), qd6.data(), a.data(), b.data(), c.data(), d.data(), e.data(),
                            f.data(), nq, nd);
      printf("%d,%d,%d,%s,%ld,%.0f,%.0f,%.0f\n", p, nq, nd, scheme == 0 ? "rect_grad" : "colloc_grad", g_calls,
             g_direct, g_eo_fma, g_eo_mul);
    }
  }
  return 0;
}
