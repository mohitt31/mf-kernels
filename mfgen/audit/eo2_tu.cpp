// eo2_tu.cpp - track D: template vs emitted (old) vs emitted spill-aware ("r", "x") even-odd kernels,
// same TU and flags. Run:
//   python3 mfgen/audit/audit.py --tu mfgen/audit/eo2_tu.cpp --targets skylake-avx512,haswell --no-neon --out mfgen/results/audit_gen_eo2.csv
#include "fixed.hpp"
#include "gen/gen_kernels.hpp"
#define A extern "C" __attribute__((noinline))
using namespace mfg;
#define SIG (const double* S, const double* u, double* v, int no, int ni)
#if defined(__AVX2__)
A void audit_tmpl_e4_6x5_q2k2 SIG { contract_eo_fx<4, 6, 5, 2, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e4_6x5_q2k2 SIG { gen::gen_e4_6x5_q2k2_v(S, u, v, no, ni); }
A void audit_genr_e4_6x5_q2k2 SIG { gen::gen_e4_6x5_q2k2_v_r(S, u, v, no, ni); }
A void audit_genx_e4_6x5_q2k2 SIG { gen::gen_e4_6x5_q2k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e4_8x7_q2k2 SIG { contract_eo_fx<4, 8, 7, 2, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e4_8x7_q2k2 SIG { gen::gen_e4_8x7_q2k2_v(S, u, v, no, ni); }
A void audit_genr_e4_8x7_q2k2 SIG { gen::gen_e4_8x7_q2k2_v_r(S, u, v, no, ni); }
A void audit_genx_e4_8x7_q2k2 SIG { gen::gen_e4_8x7_q2k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e4_10x9_q2k2 SIG { contract_eo_fx<4, 10, 9, 2, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e4_10x9_q2k2 SIG { gen::gen_e4_10x9_q2k2_v(S, u, v, no, ni); }
A void audit_genr_e4_10x9_q2k2 SIG { gen::gen_e4_10x9_q2k2_v_r(S, u, v, no, ni); }
A void audit_genx_e4_10x9_q2k2 SIG { gen::gen_e4_10x9_q2k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e4_6x5_q1k4 SIG { contract_eo_fx<4, 6, 5, 1, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e4_6x5_q1k4 SIG { gen::gen_e4_6x5_q1k4_v(S, u, v, no, ni); }
A void audit_genr_e4_6x5_q1k4 SIG { gen::gen_e4_6x5_q1k4_v_r(S, u, v, no, ni); }
A void audit_genx_e4_6x5_q1k4 SIG { gen::gen_e4_6x5_q1k4_v_x(S, u, v, no, ni); }
A void audit_tmpl_e4_8x7_q1k4 SIG { contract_eo_fx<4, 8, 7, 1, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e4_8x7_q1k4 SIG { gen::gen_e4_8x7_q1k4_v(S, u, v, no, ni); }
A void audit_genr_e4_8x7_q1k4 SIG { gen::gen_e4_8x7_q1k4_v_r(S, u, v, no, ni); }
A void audit_genx_e4_8x7_q1k4 SIG { gen::gen_e4_8x7_q1k4_v_x(S, u, v, no, ni); }
A void audit_tmpl_e4_10x9_q1k4 SIG { contract_eo_fx<4, 10, 9, 1, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e4_10x9_q1k4 SIG { gen::gen_e4_10x9_q1k4_v(S, u, v, no, ni); }
A void audit_genr_e4_10x9_q1k4 SIG { gen::gen_e4_10x9_q1k4_v_r(S, u, v, no, ni); }
A void audit_genx_e4_10x9_q1k4 SIG { gen::gen_e4_10x9_q1k4_v_x(S, u, v, no, ni); }
#endif
#if defined(__AVX512F__)
A void audit_tmpl_e8_6x5_q4k2 SIG { contract_eo_fx<8, 6, 5, 4, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e8_6x5_q4k2 SIG { gen::gen_e8_6x5_q4k2_v(S, u, v, no, ni); }
A void audit_genr_e8_6x5_q4k2 SIG { gen::gen_e8_6x5_q4k2_v_r(S, u, v, no, ni); }
A void audit_genx_e8_6x5_q4k2 SIG { gen::gen_e8_6x5_q4k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e8_8x7_q4k2 SIG { contract_eo_fx<8, 8, 7, 4, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e8_8x7_q4k2 SIG { gen::gen_e8_8x7_q4k2_v(S, u, v, no, ni); }
A void audit_genr_e8_8x7_q4k2 SIG { gen::gen_e8_8x7_q4k2_v_r(S, u, v, no, ni); }
A void audit_genx_e8_8x7_q4k2 SIG { gen::gen_e8_8x7_q4k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e8_10x9_q4k2 SIG { contract_eo_fx<8, 10, 9, 4, 2, false>(S, u, v, no, ni); }
A void audit_gen0_e8_10x9_q4k2 SIG { gen::gen_e8_10x9_q4k2_v(S, u, v, no, ni); }
A void audit_genr_e8_10x9_q4k2 SIG { gen::gen_e8_10x9_q4k2_v_r(S, u, v, no, ni); }
A void audit_genx_e8_10x9_q4k2 SIG { gen::gen_e8_10x9_q4k2_v_x(S, u, v, no, ni); }
A void audit_tmpl_e8_6x5_q2k4 SIG { contract_eo_fx<8, 6, 5, 2, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e8_6x5_q2k4 SIG { gen::gen_e8_6x5_q2k4_v(S, u, v, no, ni); }
A void audit_genr_e8_6x5_q2k4 SIG { gen::gen_e8_6x5_q2k4_v_r(S, u, v, no, ni); }
A void audit_genx_e8_6x5_q2k4 SIG { gen::gen_e8_6x5_q2k4_v_x(S, u, v, no, ni); }
A void audit_tmpl_e8_8x7_q2k4 SIG { contract_eo_fx<8, 8, 7, 2, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e8_8x7_q2k4 SIG { gen::gen_e8_8x7_q2k4_v(S, u, v, no, ni); }
A void audit_genr_e8_8x7_q2k4 SIG { gen::gen_e8_8x7_q2k4_v_r(S, u, v, no, ni); }
A void audit_genx_e8_8x7_q2k4 SIG { gen::gen_e8_8x7_q2k4_v_x(S, u, v, no, ni); }
A void audit_tmpl_e8_10x9_q2k4 SIG { contract_eo_fx<8, 10, 9, 2, 4, false>(S, u, v, no, ni); }
A void audit_gen0_e8_10x9_q2k4 SIG { gen::gen_e8_10x9_q2k4_v(S, u, v, no, ni); }
A void audit_genr_e8_10x9_q2k4 SIG { gen::gen_e8_10x9_q2k4_v_r(S, u, v, no, ni); }
A void audit_genx_e8_10x9_q2k4 SIG { gen::gen_e8_10x9_q2k4_v_x(S, u, v, no, ni); }
#endif
