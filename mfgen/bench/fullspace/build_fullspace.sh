#!/usr/bin/env bash
# build_fullspace.sh - build the full-candidate-space benchmark (bench/fullspace/fullspace.cpp).
#   bash mfgen/bench/fullspace/build_fullspace.sh <cxx> <out-binary> [flags...]
# Default flags -march=native. The W = 8 table compiles to an empty table unless the flags
# enable AVX-512. The two tables compile in parallel (they are the slow part: every tile
# x shape x kind is a separate fully specialised kernel). The compiler and flags are baked in
# (-DMFG_BUILD_FLAGS, -DMFG_GIT_SHA_BUILD) so the CSV provenance columns never read "unknown".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MF=$(cd "$HERE/../.." && pwd)
CXX=${1:?usage: build_fullspace.sh <cxx> <out-binary> [flags]}
BIN=${2:?usage: build_fullspace.sh <cxx> <out-binary> [flags]}
shift 2
FLAGS=("$@")
[ ${#FLAGS[@]} -eq 0 ] && FLAGS=(-march=native)
python3 "$MF/gen/gen_fullspace.py" >/dev/null
SHA=$(git -C "$MF" rev-parse --short=12 HEAD 2>/dev/null || echo no-git)
git -C "$MF" diff --quiet HEAD -- . 2>/dev/null || SHA="$SHA-dirty"
BF="-O3 -std=c++17 ${FLAGS[*]}"
DEF=(-DMFG_BUILD_FLAGS="\"$BF\"" -DMFG_GIT_SHA_BUILD="\"$SHA\"")
OBJ=$(mktemp -d)
trap 'rm -rf "$OBJ"' EXIT
pids=()
for t in w4 w8; do
  "$CXX" -O3 -std=c++17 "${FLAGS[@]}" -I"$MF/kernels" -c "$HERE/fullspace_$t.cpp" -o "$OBJ/$t.o" &
  pids+=($!)
done
"$CXX" -O3 -std=c++17 "${FLAGS[@]}" "${DEF[@]}" -I"$MF/kernels" -c "$HERE/fullspace.cpp" -o "$OBJ/main.o"
for p in "${pids[@]}"; do wait "$p"; done
"$CXX" "$OBJ/main.o" "$OBJ/w4.o" "$OBJ/w8.o" -o "$BIN"
echo "built $BIN ($CXX ${FLAGS[*]}, git $SHA)"
