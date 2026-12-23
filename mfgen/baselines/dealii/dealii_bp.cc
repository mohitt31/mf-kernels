// dealii_bp.cc - deal.II matrix-free baseline for the CEED BP1 (mass) and BP3
// (Poisson) operators, written in the same CSV schema as mfgen/bench/bench_op.cpp
// (one row per timed repetition, so stats.py / stats_mmm.py read it unchanged).
//
// What it times: one operator apply  dst = A src  through MatrixFree::cell_loop
// with FEEvaluation::gather_evaluate / integrate_scatter, i.e. deal.II's own
// recommended fast path (sum factorization with even-odd decomposition for FE_Q,
// cross-element vectorization over VectorizedArray<double>).
//
// Setup matches bench_op: [0,1]^3, n^3 hexahedra, continuous Q_p (FE_Q, Gauss-Lobatto
// support points = GLL nodal basis), Gauss-Legendre quadrature with n_q points per
// direction, about --target unique DOFs, single core, no constraints (no boundary
// conditions), affine Cartesian geometry. deal.II detects the Cartesian cell and
// stores one Jacobian, which is the same simplification bench_op makes
// (constant detJ / diagonal metric). Say so in the paper.
//
// Quadrature: --nq-offset k sets n_q = p + k. k = 2 is the CEED BP1/BP3 rule that
// bench_op uses; k = 1 and k = 3 are the two extra rules of Track J.
//
// Correctness (convention independent, no reference data needed):
//   BP1: 1^T M 1 = volume of the unit cube = 1      -> reported |1^T M 1 - 1|
//   BP3: A 1 = 0 (constants are in the kernel)       -> reported ||A 1||_inf / ||A x||_inf
// Both go into the max_rel_err_vs_naive column (there is no naive variant here).
//
// gflops column: standard dense-tensor sum-factorization count of the DIRECT
// algorithm (2 flops per multiply-add):
//   F_interp = 2 (nq nd^3 + nq^2 nd^2 + nq^3 nd)
//   BP1 = 2 F_interp + nq^3 ;  BP3 = 6 F_interp + 15 nq^3      (per element)
// deal.II's even-odd kernels do fewer flops, so compare on dofs_per_s first, and check
// this count against the one bench_op uses before putting GFLOP/s next to each other.
//
// Build: see CMakeLists.txt next to this file (needs a deal.II from build_dealii.sh).
// Run:   taskset -c 0 ./dealii_bp --csv dealii.csv [--op bp1|bp3|both] [--pmin 1 --pmax 8]
//                                  [--nq-offset 1,2,3] [--target 2000000] [--reps 21]
// Environment recorded per row (set by the SLURM scripts):
//   MFG_JOB_ID, MFG_ALLOC_ID, MFG_NODE, MFG_GIT_SHA, MFG_COMPILER, MFG_FLAGS, MFG_BINDING, MFG_ARCH

#include <deal.II/base/exceptions.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef DEALII_BP_MAX_DEGREE
#define DEALII_BP_MAX_DEGREE 8
#endif

using namespace dealii;
using VectorType = LinearAlgebra::distributed::Vector<double>;
constexpr int dim = 3;

namespace {

const char* envs(const char* k, const char* dflt = "") {
  const char* v = std::getenv(k);
  return v ? v : dflt;
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int pick_n(int p, long target) {
  int n = (int)std::lround((std::cbrt((double)target) - 1.0) / p);
  return std::max(2, n);
}

struct Options {
  long target = 2000000;
  int reps = 21;
  int warmup = 2;
  std::string op = "both";
  std::string csv;
  int pmin = 1, pmax = DEALII_BP_MAX_DEGREE;
  std::vector<int> nq_offsets = {2};
};

struct Writer {
  FILE* f = nullptr;
  long tstamp = (long)std::time(nullptr);
  void header() {
    if (!f) return;
    std::fprintf(f,
                 "timestamp,git_sha,job_id,alloc_id,node,arch,isa,compiler,flags,variant,layout,"
                 "eo_mode,tile,p,q,bp,geometry,nelem,ndofs,nranks,nthreads,binding,rep,time_s,"
                 "dofs_per_s,gflops,max_rel_err_vs_naive\n");
  }
};

const char* isa_name() {
  constexpr unsigned w = VectorizedArray<double>::size();
  return w == 8 ? "avx512" : (w == 4 ? "avx2" : (w == 2 ? "sse2_or_neon" : "scalar"));
}

double flops_per_elem(bool bp1, int nq, int nd) {
  const double fi = 2.0 * (double(nq) * nd * nd * nd + double(nq) * nq * nd * nd + double(nq) * nq * nq * nd);
  const double nq3 = double(nq) * nq * nq;
  return bp1 ? 2.0 * fi + nq3 : 6.0 * fi + 15.0 * nq3;
}

template <int degree, int n_q>
void run_case(const Options& o, Writer& w, bool bp1) {
  const int p = degree, nd = p + 1;
  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, pick_n(p, o.target), 0.0, 1.0);
  FE_Q<dim> fe(degree);
  DoFHandler<dim> dofh(tria);
  dofh.distribute_dofs(fe);
  AffineConstraints<double> constraints;
  constraints.close();

  typename MatrixFree<dim, double>::AdditionalData data;
  data.tasks_parallel_scheme = MatrixFree<dim, double>::AdditionalData::none;
  data.mapping_update_flags = update_values | update_gradients | update_JxW_values;
  MatrixFree<dim, double> mf;
  mf.reinit(MappingQ1<dim>(), dofh, constraints, QGauss<1>(n_q), data);

  VectorType src, dst;
  mf.initialize_dof_vector(src);
  mf.initialize_dof_vector(dst);

  const EvaluationFlags::EvaluationFlags flags =
      bp1 ? EvaluationFlags::values : EvaluationFlags::gradients;
  std::function<void(const MatrixFree<dim, double>&, VectorType&, const VectorType&,
                     const std::pair<unsigned int, unsigned int>&)>
      cell_op = [flags, bp1](const MatrixFree<dim, double>& mfd, VectorType& d, const VectorType& s,
                             const std::pair<unsigned int, unsigned int>& range) {
        FEEvaluation<dim, degree, n_q, 1, double> phi(mfd);
        for (unsigned int cell = range.first; cell < range.second; ++cell) {
          phi.reinit(cell);
          phi.gather_evaluate(s, flags);
          if (bp1)
            for (unsigned int q = 0; q < phi.n_q_points; ++q) phi.submit_value(phi.get_value(q), q);
          else
            for (unsigned int q = 0; q < phi.n_q_points; ++q) phi.submit_gradient(phi.get_gradient(q), q);
          phi.integrate_scatter(flags, d);
        }
      };
  auto apply = [&]() { mf.cell_loop(cell_op, dst, src, true); };

  // correctness invariant
  src = 1.0;
  apply();
  double err;
  if (bp1) {
    double s = 0;
    for (unsigned int i = 0; i < dst.locally_owned_size(); ++i) s += dst.local_element(i);
    err = std::abs(s - 1.0);
  } else {
    const double a1 = dst.linfty_norm();
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (unsigned int i = 0; i < src.locally_owned_size(); ++i) src.local_element(i) = dist(rng);
    apply();
    const double ax = dst.linfty_norm();
    err = ax > 0 ? a1 / ax : a1;
  }

  // timing
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> dist(-1, 1);
  for (unsigned int i = 0; i < src.locally_owned_size(); ++i) src.local_element(i) = dist(rng);
  for (int r = 0; r < o.warmup; ++r) apply();
  std::vector<double> ts(o.reps);
  for (int r = 0; r < o.reps; ++r) {
    const double t0 = now_s();
    apply();
    ts[r] = now_s() - t0;
  }
  std::vector<double> sorted = ts;
  std::sort(sorted.begin(), sorted.end());
  const double med = sorted[sorted.size() / 2];
  const long nelem = (long)tria.n_active_cells();
  const long ndofs = (long)dofh.n_dofs();
  const double fl = flops_per_elem(bp1, n_q, nd) * nelem;
  std::printf("%-4s %-3d %-3d %-9ld %-10ld %-11.4e %-10.3f %-9.3f %.2e%s\n", bp1 ? "BP1" : "BP3", p, n_q,
              nelem, ndofs, med, ndofs / med * 1e-9, fl / med * 1e-9, err, err > 1e-10 ? "  WRONG" : "");
  if (w.f) {
    std::ostringstream tile;
    tile << "nq" << n_q;
    for (int r = 0; r < o.reps; ++r)
      std::fprintf(w.f,
                   "%ld,%s,%s,%s,%s,%s,%s,%s,\"%s\",dealii_mf,cross_element_vectorized,eo_dealii,%s,%d,%d,%s,"
                   "affine,%ld,%ld,1,1,%s,%d,%.6e,%.6e,%.4f,%.3e\n",
                   w.tstamp, envs("MFG_GIT_SHA", "unknown"), envs("MFG_JOB_ID", "local"),
                   envs("MFG_ALLOC_ID", "0"), envs("MFG_NODE", "local"), envs("MFG_ARCH", "unknown"),
                   isa_name(), envs("MFG_COMPILER", "unknown"), envs("MFG_FLAGS", ""), tile.str().c_str(), p,
                   n_q, bp1 ? "BP1" : "BP3", nelem, ndofs, envs("MFG_BINDING", "unknown"), r, ts[r],
                   ndofs / ts[r], fl / ts[r] * 1e-9, err);
    std::fflush(w.f);
  }
}

// compile-time dispatch over degree 1..DEALII_BP_MAX_DEGREE and offset 1..3
template <int degree>
void run_degree(const Options& o, Writer& w, bool bp1, int p, int k) {
  if constexpr (degree <= DEALII_BP_MAX_DEGREE) {
    if (p == degree) {
      if (k == 1) run_case<degree, degree + 1>(o, w, bp1);
      else if (k == 2) run_case<degree, degree + 2>(o, w, bp1);
      else if (k == 3) run_case<degree, degree + 3>(o, w, bp1);
      else std::fprintf(stderr, "nq offset %d not compiled (1, 2, 3 are)\n", k);
      return;
    }
    run_degree<degree + 1>(o, w, bp1, p, k);
  } else {
    std::fprintf(stderr, "degree %d not compiled (max %d)\n", p, DEALII_BP_MAX_DEGREE);
  }
}

std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::atoi(item.c_str()));
  return v;
}

} // namespace

int main(int argc, char** argv) {
  Options o;
  for (int a = 1; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--target") && a + 1 < argc) o.target = std::atol(argv[++a]);
    else if (!std::strcmp(argv[a], "--reps") && a + 1 < argc) o.reps = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--warmup") && a + 1 < argc) o.warmup = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--op") && a + 1 < argc) o.op = argv[++a];
    else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) o.csv = argv[++a];
    else if (!std::strcmp(argv[a], "--pmin") && a + 1 < argc) o.pmin = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--pmax") && a + 1 < argc) o.pmax = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--nq-offset") && a + 1 < argc) o.nq_offsets = parse_list(argv[++a]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[a]);
      return 2;
    }
  }
  if (o.reps < 1) o.reps = 1;
  MultithreadInfo::set_thread_limit(1);  // single core, like bench_op
  Writer w;
  if (!o.csv.empty()) {
    w.f = std::fopen(o.csv.c_str(), "w");
    if (!w.f) {
      std::perror(o.csv.c_str());
      return 1;
    }
  }
  w.header();
  std::printf("deal.II %s, VectorizedArray<double> width %u (%s)\n", DEAL_II_PACKAGE_VERSION,
              (unsigned)VectorizedArray<double>::size(), isa_name());
  std::printf("%-4s %-3s %-3s %-9s %-10s %-11s %-10s %-9s %s\n", "op", "p", "nq", "elems", "uniqueDOF",
              "median_s", "GDOF/s", "GFLOP/s", "invariant_err");
  for (int which = 0; which < 2; ++which) {
    const bool bp1 = which == 0;
    if (bp1 && o.op == "bp3") continue;
    if (!bp1 && o.op == "bp1") continue;
    for (int k : o.nq_offsets)
      for (int p = o.pmin; p <= o.pmax; ++p) run_degree<1>(o, w, bp1, p, k);
  }
  if (w.f) std::fclose(w.f);
  return 0;
}
