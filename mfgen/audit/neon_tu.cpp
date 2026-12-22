// neon_tu.cpp - NEON instantiations of the seed kernels for static audit
// (cross-compiled to aarch64 assembly, analysed with llvm-mca -mcpu=apple-m1 as a
// pre-M4 estimate; real numbers come from running on the M4).
#include "tiled.hpp"
using namespace mfg;
#define MFK_AUDIT extern "C" __attribute__((noinline))
MFK_AUDIT void audit_n2_q1k1(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<2, 1, 1>(S, u, v, q, d, s); }
MFK_AUDIT void audit_n2_q2k1(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<2, 2, 1>(S, u, v, q, d, s); }
MFK_AUDIT void audit_n2_q4k4(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<2, 4, 4>(S, u, v, q, d, s); }
MFK_AUDIT void audit_n2_q4k6(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<2, 4, 6>(S, u, v, q, d, s); }
MFK_AUDIT void audit_n2_q8k3(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<2, 8, 3>(S, u, v, q, d, s); }
