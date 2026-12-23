// tile_tu.cpp - track M: the FAIR template kernels (contract_fx, contract_eo_fx) as extern "C"
// symbols, for a dynamic per-tile instruction trace (tile_trace.py via tile_driver.cpp).
// Shapes (p+2, p+1), p = 1..8, values. Nothing here runs on its own.
#include "fixed.hpp"
#define A extern "C" __attribute__((noinline))
using namespace mfg;
#define DX(W, NQ, ND, QB, KB) A void tile_fx##W##_q##QB##k##KB##_##NQ##x##ND(const double* S, const double* u, double* v, int no, int ni) { contract_fx<W, NQ, ND, QB, KB>(S, u, v, no, ni); }
#define EX(W, NQ, ND, QB, KB) A void tile_eofx##W##_q##QB##k##KB##_##NQ##x##ND(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<W, NQ, ND, QB, KB, false>(S, u, v, no, ni); }
#define SH(M, W, QB, KB) M(W, 3, 2, QB, KB) M(W, 4, 3, QB, KB) M(W, 5, 4, QB, KB) M(W, 6, 5, QB, KB) M(W, 7, 6, QB, KB) M(W, 8, 7, QB, KB) M(W, 9, 8, QB, KB) M(W, 10, 9, QB, KB)
#if MFG_TILE_W == 8
SH(DX, 8, 4, 4)
SH(EX, 8, 2, 4)
SH(EX, 8, 4, 2)
#else
SH(DX, 4, 2, 4)
SH(DX, 4, 4, 2)
SH(EX, 4, 1, 4)
SH(EX, 4, 2, 2)
#endif
