// gen_tu.cpp - audit of mf-gen EMITTED kernels next to the hand-written template
// kernels of the same shape and tile, compiled in one translation unit so both see
// the same compiler and flags.  Run:
//   python3 mfgen/audit/audit.py --tu mfgen/audit/gen_tu.cpp --targets skylake-avx512 --no-neon --out mfgen/results/audit_gen.csv
#include "fixed.hpp"
#include "gen/gen_kernels.hpp"
#define A extern "C" __attribute__((noinline))
using namespace mfg;
#if defined(__AVX2__)
A void audit_tmpl_d4_10x9_q2k4(const double* S, const double* u, double* v, int no, int ni) { contract_fx<4, 10, 9, 2, 4>(S, u, v, no, ni); }
A void audit_gen_d4_10x9_q2k4 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_d4_10x9_q2k4(S, u, v, no, ni); }
A void audit_tmpl_d4_6x5_q2k4 (const double* S, const double* u, double* v, int no, int ni) { contract_fx<4, 6, 5, 2, 4>(S, u, v, no, ni); }
A void audit_gen_d4_6x5_q2k4  (const double* S, const double* u, double* v, int no, int ni) { gen::gen_d4_6x5_q2k4(S, u, v, no, ni); }
A void audit_tmpl_e4_10x9_q2k2(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<4, 10, 9, 2, 2, false>(S, u, v, no, ni); }
A void audit_gen_e4_10x9_q2k2 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_e4_10x9_q2k2_v(S, u, v, no, ni); }
A void audit_tmpl_e4_6x5_q2k2 (const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<4, 6, 5, 2, 2, false>(S, u, v, no, ni); }
A void audit_gen_e4_6x5_q2k2  (const double* S, const double* u, double* v, int no, int ni) { gen::gen_e4_6x5_q2k2_v(S, u, v, no, ni); }
A void audit_tmpl_e4_10x9_q1k4(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<4, 10, 9, 1, 4, false>(S, u, v, no, ni); }
A void audit_gen_e4_10x9_q1k4 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_e4_10x9_q1k4_v(S, u, v, no, ni); }
#endif
#if defined(__AVX512F__)
A void audit_tmpl_d8_10x9_q4k4(const double* S, const double* u, double* v, int no, int ni) { contract_fx<8, 10, 9, 4, 4>(S, u, v, no, ni); }
A void audit_gen_d8_10x9_q4k4 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_d8_10x9_q4k4(S, u, v, no, ni); }
A void audit_gen_d8_10x9_q4k4m(const double* S, const double* u, double* v, int no, int ni) { gen::gen_d8_10x9_q4k4_m(S, u, v, no, ni); }
A void audit_tmpl_e8_10x9_q4k2(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<8, 10, 9, 4, 2, false>(S, u, v, no, ni); }
A void audit_gen_e8_10x9_q4k2 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_e8_10x9_q4k2_v(S, u, v, no, ni); }
A void audit_tmpl_e8_10x9_q2k4(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<8, 10, 9, 2, 4, false>(S, u, v, no, ni); }
A void audit_gen_e8_10x9_q2k4 (const double* S, const double* u, double* v, int no, int ni) { gen::gen_e8_10x9_q2k4_v(S, u, v, no, ni); }
#endif
