#!/bin/bash
# shakti_build_baselines.sh - build the baselines once on PARAM Shakti (login node or an interactive job):
#   LIBXSMM -> libCEED (+ LIBXSMM, + mf-gen backend patch) -> MFEM (serial, MFEM_USE_CEED=YES) -> bp_baseline.
# Pinned commits so every run is reproducible; the libCEED/MFEM commits are the ones this was tested with
# on the development VM (see mfgen/notes/trackC.md). Re-running skips finished steps.
#
#   bash mfgen/baselines/shakti_build_baselines.sh            # default: gcc
#   MFG_CC=icx bash mfgen/baselines/shakti_build_baselines.sh  # Intel oneAPI build in a separate tree
set -euo pipefail

# ---- edit after running mfgen/slurm/shakti_env.sh
# all site values live in mfgen/slurm/shakti.conf (partition goes on the sbatch command line from run_all_shakti.sh)
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/mfgen/slurm/shakti.conf"
SHAKTI_MODULES_GCC="$SHAKTI_GCC_MODULE"; SHAKTI_MODULES_ICX="$SHAKTI_ICX_MODULE"
MFG_CC="${MFG_CC:-gcc}"
JOBS="${JOBS:-8}"   # be polite on a login node

LIBCEED_COMMIT="6be5a1737d4557ce05a0e8338d5d5895bf42a8a6"   # CEED/libCEED main, 2026-12-22
MFEM_COMMIT="a0b02000930f3567c87d584d8fd1ea3a3b20f21a"      # mfem/mfem master, 2026-12-21
LIBXSMM_COMMIT="${LIBXSMM_COMMIT:-4b2b2de0a88bdafeeafeda55ad08e7fb76ff9064}"  # libxsmm main, 2026-12-22

module purge 2>/dev/null || true
if [ "$MFG_CC" = "icx" ]; then module load $SHAKTI_MODULES_ICX; CC=icx; CXX=icpx; else module load $SHAKTI_MODULES_GCC; CC=gcc; CXX=g++; fi

REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
EXT="${EXT:-$HOME/mfgen-ext/$MFG_CC}"
OPT="-O3 -march=skylake-avx512 -mprefer-vector-width=512"
mkdir -p "$EXT"; cd "$EXT"

fetch() {  # fetch <url> <dir> <commit>
  if [ ! -d "$2/.git" ]; then git clone -q "$1" "$2"; fi
  git -C "$2" fetch -q origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}

# ---- LIBXSMM (for /cpu/self/xsmm/blocked)
if [ ! -f libxsmm/lib/libxsmm.a ]; then
  fetch https://github.com/libxsmm/libxsmm.git libxsmm "$LIBXSMM_COMMIT"
  make -C libxsmm -j"$JOBS" STATIC=1 CC="$CC" CXX="$CXX" FC= BLAS=0
fi
echo "LIBXSMM at $(git -C libxsmm rev-parse HEAD)"

# ---- libCEED + mf-gen backend
if [ ! -f libCEED/lib/libceed.so ]; then
  fetch https://github.com/CEED/libCEED.git libCEED "$LIBCEED_COMMIT"
  if ! git -C libCEED log --oneline -1 | grep -q "mfgen"; then
    git -C libCEED -c user.name=mfgen -c user.email=mfgen@localhost am -q "$REPO/mfgen/integration/libceed-mfgen.patch"
  fi
  make -C libCEED -j"$JOBS" CC="$CC" CXX="$CXX" FC= OPT="$OPT" XSMM_DIR="$EXT/libxsmm"
fi
make -C libCEED info FC= XSMM_DIR="$EXT/libxsmm" | grep -E "AVX_STATUS|XSMM|backends" || true

# ---- MFEM (serial; MPI build not needed for single-process runs, see README)
if [ ! -f mfem/libmfem.a ]; then
  fetch https://github.com/mfem/mfem.git mfem "$MFEM_COMMIT"
  make -C mfem config MFEM_USE_MPI=NO MFEM_DEBUG=NO MFEM_USE_CEED=YES CEED_DIR="$EXT/libCEED" CXX="$CXX" OPTIM_FLAGS="$OPT"
  make -C mfem -j"$JOBS" lib
fi

# ---- bp_baseline driver
$CXX -std=c++17 $OPT "$REPO/mfgen/baselines/bp_baseline.cpp" -o "$EXT/bp_baseline" \
  -I"$EXT/mfem" -I"$EXT/libCEED/include" -L"$EXT/mfem" -lmfem -L"$EXT/libCEED/lib" -lceed -Wl,-rpath,"$EXT/libCEED/lib" \
  -L"$EXT/libxsmm/lib" -Wl,-rpath,"$EXT/libxsmm/lib"
echo "built $EXT/bp_baseline"
"$EXT/bp_baseline" --device cpu --op bp1 --pmin 2 --pmax 2 --target 20000 --reps 2 | tail -1
