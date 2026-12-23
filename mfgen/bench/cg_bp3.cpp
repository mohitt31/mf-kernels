// cg_bp3.cpp - track M: end-to-end BP3 solve. Conjugate gradients on the CEED BP3 operator
// (Poisson, Q_p elements, n_q = p + 2 Gauss points) with the same mesh, gather/scatter and element
// apply as bench_op.cpp, for a manufactured solution with zero Dirichlet boundary values:
//
//   -lap u = f on [0,1]^3,   u = sin(pi x) sin(pi y) sin(pi z),   f = 3 pi^2 u
//   b = M f_h (BP1 mass operator on the nodal interpolant of f), boundary rows/columns masked.
//
// For each p and each variant it prints the CG iteration count, the final relative residual,
// the nodal error against u (max and RMS), and the wall time per CG iteration (operator apply plus
// vector updates). Correctness here: the error must fall with p at fixed mesh size, and every
// variant must give the naive variant's solution to round-off. Timing belongs on Shakti.
//
// Build (from the repository root):
//   g++ -O3 -march=native -std=c++17 -Iinclude/mfk -Ibenchmarks/mfem-comparison/include \
//       -Imfgen/kernels -Imfgen/kernels/gen mfgen/bench/cg_bp3.cpp -o cg_bp3
// Run:  ./cg_bp3 [--target 200000] [--pmin 1] [--pmax 8] [--tol 1e-10] [--maxit 2000]
//                [--variant naive,fx_eo4q2k2,mfgen_gen,col_t4q2k4,col_eo4q2k2,col_mfgen_gen] [--csv out.csv] [--n 4 (fixed mesh, error must fall with p)]
#include "eo_basis.hpp"
#include "provenance.hpp"
#include "numerics.hpp"
#include "apply_1d.hpp"
#include "bp_operator.hpp"
#include "aligned_buffer.hpp"
#include "tiled.hpp"
#include "operator_fused.hpp"
#include "fixed.hpp"
#include "gather.hpp"
#include "colloc.hpp"
#include "gen/mfgen_auto2_W4.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace mfk;

static void K_naive(const double* S, const double* u, double* v, int q, int d, int s) { apply_1d_naive(S, u, v, q, d, s); }

struct Variant { const char* name; Apply1DFn Kv, Kd; mfg::MidFn Mv = nullptr, Md = nullptr; bool colloc = false; };  // colloc: BP3 via the collocation gradient

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  long target = 200000;
  int pmin = 1, pmax = 8, maxit = 2000, nfix = 0;
  double tol = 1e-10;
  const char* var_sel = "naive,fx_eo4q2k2,fx_t4q2k4,mfgen_gen,col_t4q2k4,col_eo4q2k2,col_mfgen_gen";   // col_*: collocation gradient
  const char* csv = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--target") && a + 1 < argc) target = atol(argv[++a]);
    else if (!strcmp(argv[a], "--pmin") && a + 1 < argc) pmin = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--pmax") && a + 1 < argc) pmax = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--tol") && a + 1 < argc) tol = atof(argv[++a]);
    else if (!strcmp(argv[a], "--maxit") && a + 1 < argc) maxit = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--variant") && a + 1 < argc) var_sel = argv[++a];
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!strcmp(argv[a], "--n") && a + 1 < argc) nfix = atoi(argv[++a]);   // fixed elements per dim (convergence check)
  }
  const std::vector<Variant> all = {
    {"naive", K_naive, K_naive},
    {"fx_t4q2k4", nullptr, nullptr, mfg::fx_any<4, 2, 4>, mfg::fx_any<4, 2, 4>},
    {"fx_eo4q2k2", nullptr, nullptr, mfg::eo_any<4, 2, 2, false>, mfg::eo_any<4, 2, 2, true>},
    {"mfgen_gen", nullptr, nullptr, mfg::autogen2::auto4_v, mfg::autogen2::auto4_d},
    {"col_t4q2k4", nullptr, nullptr, mfg::fx_any<4, 2, 4>, mfg::fx_any<4, 2, 4>, true},
    {"col_eo4q2k2", nullptr, nullptr, mfg::eo_any<4, 2, 2, false>, mfg::eo_any<4, 2, 2, true>, true},
    {"col_mfgen_gen", nullptr, nullptr, mfg::autogen2::auto4_v, mfg::autogen2::auto4_d, true},
  };
  std::vector<Variant> variants;
  for (const auto& v : all) if (strstr(var_sel, v.name)) variants.push_back(v);
  if (variants.empty() || strcmp(variants[0].name, "naive")) variants.insert(variants.begin(), all[0]);   // reference first
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "p,n,elems,ndofs,variant,iters,rel_residual,err_max,err_rms,s_per_iter,max_diff_vs_naive,%s\n", mfg::prov::header());
  printf("%-3s %-4s %-9s %-11s %6s %10s %10s %10s %11s %10s\n", "p", "n", "ndofs", "variant", "iters", "relres",
         "err_max", "err_rms", "s/iter", "diff");
  const int lanes = mfk::lanes;
  const double pi = std::acos(-1.0);
  int fails = 0;
  double prev_err = 1e300;
  for (int p = pmin; p <= pmax; ++p) {
    const int nd = p + 1, nq = p + 2, nd3 = nd * nd * nd, nq3 = nq * nq * nq;
    const int n = nfix ? nfix : std::max(2, (int)std::lround((std::cbrt((double)target) - 1.0) / p));
    const int np1 = n * p + 1;
    const long nelem = (long)n * n * n, ndofs = (long)np1 * np1 * np1;
    std::vector<int> emap((size_t)nelem * nd3);
    {
      long e = 0;
      for (int ez = 0; ez < n; ++ez) for (int ey = 0; ey < n; ++ey) for (int ex = 0; ex < n; ++ex, ++e) {
        int* m = &emap[(size_t)e * nd3];
        for (int i3 = 0; i3 < nd; ++i3) for (int i2 = 0; i2 < nd; ++i2) for (int i1 = 0; i1 < nd; ++i1)
          m[(i3 * nd + i2) * nd + i1] = ((ez * p + i3) * np1 + ey * p + i2) * np1 + ex * p + i1;
      }
    }
    std::vector<double> B, dB, qx, qw, nodes;
    num::build_B(p, B, dB, qx, qw, nodes);
    std::vector<double> Dc, Dct;
    mfg::build_colloc_D(qx, Dc, Dct);
    std::vector<double> Bt(nd * nq), dBt(nd * nq);
    for (int i = 0; i < nd; ++i) for (int q = 0; q < nq; ++q) { Bt[i * nq + q] = B[q * nd + i]; dBt[i * nq + q] = dB[q * nd + i]; }
    mfg::eo_extend(B, nq, nd); mfg::eo_extend(dB, nq, nd); mfg::eo_extend(Bt, nd, nq); mfg::eo_extend(dBt, nd, nq);   // setup, once
    const double h = 1.0 / n, detJ = std::pow(h * 0.5, 3), mscale = h * 0.5;
    std::vector<double> qd1((size_t)nq3 * lanes), qd6((size_t)nq3 * 6 * lanes);
    for (int q1 = 0; q1 < nq; ++q1) for (int q2 = 0; q2 < nq; ++q2) for (int q3 = 0; q3 < nq; ++q3) {
      const int Q = (q1 * nq + q2) * nq + q3;
      const double w = qw[q1] * qw[q2] * qw[q3];
      for (int l = 0; l < lanes; ++l) {
        qd1[(size_t)Q * lanes + l] = w * detJ;
        double* d = &qd6[((size_t)Q * 6) * lanes];
        d[0 * lanes + l] = w * mscale; d[1 * lanes + l] = 0; d[2 * lanes + l] = 0;
        d[3 * lanes + l] = w * mscale; d[4 * lanes + l] = 0; d[5 * lanes + l] = w * mscale;
      }
    }
    // node coordinates: global grid index g -> element g / p, local GLL node g % p (last node closes the interval)
    std::vector<double> x1(np1);
    for (int g = 0; g < np1; ++g) {
      const int e = std::min(g / p, n - 1), i = g - e * p;
      x1[g] = (e + 0.5 * (nodes[i] + 1.0)) * h;
    }
    std::vector<char> bnd(ndofs + mfg::GS_PAD, 0);
    std::vector<double> uex(ndofs + mfg::GS_PAD, 0.0), fh(ndofs + mfg::GS_PAD, 0.0);
    for (int k = 0; k < np1; ++k) for (int j = 0; j < np1; ++j) for (int i = 0; i < np1; ++i) {
      const long g = ((long)k * np1 + j) * np1 + i;
      bnd[g] = (i == 0 || j == 0 || k == 0 || i == np1 - 1 || j == np1 - 1 || k == np1 - 1);
      uex[g] = std::sin(pi * x1[i]) * std::sin(pi * x1[j]) * std::sin(pi * x1[k]);
      fh[g] = 3.0 * pi * pi * uex[g];
    }
    auto ue = make_aligned<double>((size_t)nd3 * lanes), ve = make_aligned<double>((size_t)nd3 * lanes);
    auto t1 = make_aligned<double>((size_t)nq3 * lanes), t2 = make_aligned<double>((size_t)nq3 * lanes);
    auto Q = make_aligned<double>((size_t)nq3 * lanes);
    auto Gx = make_aligned<double>((size_t)nq3 * lanes), Gy = make_aligned<double>((size_t)nq3 * lanes),
         Gz = make_aligned<double>((size_t)nq3 * lanes), acc = make_aligned<double>((size_t)nd3 * lanes);
    auto tx = make_aligned<double>((size_t)nq3 * lanes), ta = make_aligned<double>((size_t)nq3 * lanes);
    auto tb = make_aligned<double>((size_t)nq3 * lanes), tc = make_aligned<double>((size_t)nq3 * lanes);
    const int nbatch = (int)((nelem + lanes - 1) / lanes);
    // y = A x over all dofs (bp1 = mass, else Poisson), plain G / G^T
    auto apply = [&](const Variant& V, bool bp1, const std::vector<double>& x, std::vector<double>& y) {
      std::fill(y.begin(), y.end(), 0.0);
      for (int b = 0; b < nbatch; ++b) {
        const long e0 = (long)b * lanes;
        const int act = (int)std::min((long)lanes, nelem - e0);
        for (int j = 0; j < nd3; ++j) for (int l = 0; l < lanes; ++l)
          ue[(size_t)j * lanes + l] = l < act ? x[emap[(size_t)(e0 + l) * nd3 + j]] : 0.0;
        if (V.colloc && !bp1) {
          mfg::bp3c_elem_f<4>(V.Mv, V.Md, B.data(), Bt.data(), Dc.data(), Dct.data(), ue.get(), ve.get(), qd6.data(),
                              Q.get(), Gx.get(), Gy.get(), Gz.get(), t1.get(), t2.get(), nq, nd);
        } else if (V.Mv) {
          if (bp1) mfg::bp1_elem_f<4>(V.Mv, B.data(), Bt.data(), ue.get(), ve.get(), qd1.data(), t1.get(), t2.get(), Q.get(), nq, nd);
          else mfg::bp3_elem_f<4>(V.Mv, V.Md, B.data(), dB.data(), Bt.data(), dBt.data(), ue.get(), ve.get(), qd6.data(),
                                  Gx.get(), Gy.get(), Gz.get(), tx.get(), ta.get(), tb.get(), tc.get(), acc.get(), nq, nd);
        } else {
          if (bp1) bp1_elem(V.Kv, B.data(), Bt.data(), ue.get(), ve.get(), qd1.data(), t1.get(), t2.get(), Q.get(), nq, nd);
          else bp3_elem(V.Kv, V.Kd, B.data(), dB.data(), Bt.data(), dBt.data(), ue.get(), ve.get(), qd6.data(),
                        t1.get(), t2.get(), Gx.get(), Gy.get(), Gz.get(), acc.get(), nq, nd);
        }
        for (int l = 0; l < act; ++l)
          for (int j = 0; j < nd3; ++j) y[emap[(size_t)(e0 + l) * nd3 + j]] += ve[(size_t)j * lanes + l];
      }
    };
    std::vector<double> sol_ref;
    for (const auto& V : variants) {
      std::vector<double> b(ndofs + mfg::GS_PAD, 0.0), x(ndofs + mfg::GS_PAD, 0.0), r, pv, Ap(ndofs + mfg::GS_PAD, 0.0);
      apply(V, true, fh, b);                                   // b = M f_h
      for (long g = 0; g < ndofs; ++g) if (bnd[g]) b[g] = 0.0;  // zero Dirichlet rows
      auto opA = [&](const std::vector<double>& in, std::vector<double>& out) {
        apply(V, false, in, out);
        for (long g = 0; g < ndofs; ++g) if (bnd[g]) out[g] = in[g];   // identity on boundary dofs
      };
      auto dot = [&](const std::vector<double>& a, const std::vector<double>& c) {
        double s = 0; for (long g = 0; g < ndofs; ++g) s += a[g] * c[g]; return s;
      };
      r = b; pv = r;
      double rr = dot(r, r);
      const double bnorm = std::sqrt(dot(b, b));
      int it = 0;
      const double t0 = now_s();
      while (it < maxit && std::sqrt(rr) > tol * bnorm) {
        opA(pv, Ap);
        const double alpha = rr / dot(pv, Ap);
        for (long g = 0; g < ndofs; ++g) { x[g] += alpha * pv[g]; r[g] -= alpha * Ap[g]; }
        const double rr2 = dot(r, r);
        const double beta = rr2 / rr;
        rr = rr2;
        for (long g = 0; g < ndofs; ++g) pv[g] = r[g] + beta * pv[g];
        ++it;
      }
      const double spi = it ? (now_s() - t0) / it : 0.0;
      // true residual
      std::vector<double> Ax(ndofs + mfg::GS_PAD, 0.0);
      opA(x, Ax);
      double res = 0; for (long g = 0; g < ndofs; ++g) res += (b[g] - Ax[g]) * (b[g] - Ax[g]);
      const double relres = std::sqrt(res) / bnorm;
      double emax = 0, esum = 0;
      for (long g = 0; g < ndofs; ++g) { const double e = std::fabs(x[g] - uex[g]); emax = std::max(emax, e); esum += e * e; }
      const double erms = std::sqrt(esum / ndofs);
      double diff = 0;
      if (sol_ref.empty()) sol_ref = x;
      else for (long g = 0; g < ndofs; ++g) diff = std::max(diff, std::fabs(x[g] - sol_ref[g]));
      const bool conv = relres <= 10 * tol;
      const bool same = diff <= 1e-8 * std::max(1.0, emax);
      if (!conv || !same) { ++fails; printf("FAIL p=%d %s: converged=%d same_as_naive=%d\n", p, V.name, conv, same); }
      printf("%-3d %-4d %-9ld %-11s %6d %10.2e %10.3e %10.3e %11.4e %10.2e\n", p, n, ndofs, V.name, it, relres, emax, erms, spi, diff);
      if (f) fprintf(f, "%d,%d,%ld,%ld,%s,%d,%.6e,%.6e,%.6e,%.6e,%.3e,%s\n", p, n, nelem, ndofs, V.name, it, relres, emax, erms, spi, diff, mfg::prov::row().c_str());
      if (V.Mv == nullptr) {   // naive: the convergence check across p uses it
        if (p > pmin && emax > prev_err && n >= 4) printf("note: error did not fall from p=%d to p=%d (%.3e -> %.3e)\n", p - 1, p, prev_err, emax);
        prev_err = emax;
      }
    }
  }
  if (f) fclose(f);
  printf(fails ? "%d FAIL\n" : "all converged, all variants equal the naive solution\n", fails);
  return fails ? 1 : 0;
}
