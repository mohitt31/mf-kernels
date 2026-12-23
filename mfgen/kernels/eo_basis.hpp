// SPDX-License-Identifier: MIT
// mfgen/kernels/eo_basis.hpp - setup-time preparation of a basis matrix for the
// even-odd kernels: appends the halved P / M tables (tiled.hpp: eo_tables) behind
// the row-major matrix, once, so no kernel rebuilds them per call. Direct kernels
// read only the leading rows x cols values, so one extended buffer serves both.
#pragma once
#include <vector>
#include "tiled.hpp"

namespace mfg {

// S: rows x cols row-major on entry; on return S.size() == eo_ext_size(rows, cols).
inline void eo_extend(std::vector<double>& S, int rows, int cols) {
  S.resize((size_t)eo_ext_size(rows, cols), 0.0);
  eo_tables(S.data(), rows, cols, S.data() + eo_off(rows, cols));
}

// A copy of a raw rows x cols matrix with the tables appended.
inline std::vector<double> eo_extended(const double* S, int rows, int cols) {
  std::vector<double> e(S, S + (size_t)rows * cols);
  eo_extend(e, rows, cols);
  return e;
}

} // namespace mfg
