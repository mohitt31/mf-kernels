// fullspace.hpp - one entry per (W, shape, matrix kind, candidate tile) of mf-gen's search space.
#pragma once
#include <vector>
namespace fullspace {
using MidFn = void (*)(const double*, const double*, double*, int, int, int, int);
struct Entry {
  int W, nq, nd, deriv;   // nq = rows out, nd = contracted (as in gen/mfgen.py SHAPES)
  const char* alg;        // "direct" or "eo"
  int QB, KB;
  MidFn f;
};
const std::vector<Entry>& table_w4();
const std::vector<Entry>& table_w8();
} // namespace fullspace
