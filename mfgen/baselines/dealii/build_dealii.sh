#!/usr/bin/env bash
# build_dealii.sh - build a pinned, minimal deal.II for the matrix-free baseline.
#
# Minimal on purpose: no MPI, no PETSc/Trilinos, no TBB threading, no examples.
# The baseline driver (dealii_bp.cc) only needs MatrixFree / FEEvaluation.
#
#   bash mfgen/baselines/dealii/build_dealii.sh [PREFIX]
#
# Environment:
#   DEALII_TAG    git tag to build            (default v9.7.1)
#   DEALII_SRC    where to clone              (default $PREFIX/src)
#   DEALII_MARCH  -march value                (default native; on Shakti compute nodes
#                                              native = skylake-avx512)
#   CXX           compiler                    (default g++)
#   JOBS          parallel build jobs         (default nproc)
#
# Writes $PREFIX/dealii_build_info.txt with the tag, commit SHA, compiler and flags,
# so the run can record exactly what was built.
set -euo pipefail
PREFIX=${1:-$PWD/build_dealii}
DEALII_TAG=${DEALII_TAG:-v9.7.1}
DEALII_SRC=${DEALII_SRC:-$PREFIX/src}
DEALII_MARCH=${DEALII_MARCH:-native}
CXX=${CXX:-g++}
JOBS=${JOBS:-$(nproc)}

mkdir -p "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd)
if [ ! -d "$DEALII_SRC/.git" ]; then
  git clone --depth 1 --branch "$DEALII_TAG" https://github.com/dealii/dealii "$DEALII_SRC"
fi
SHA=$(git -C "$DEALII_SRC" rev-parse HEAD)

BUILD="$PREFIX/build"
mkdir -p "$BUILD"
cmake -S "$DEALII_SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX/install" \
  -DCMAKE_CXX_FLAGS="-march=$DEALII_MARCH" \
  -DDEAL_II_CXX_FLAGS_RELEASE="-O3" \
  -DDEAL_II_ALLOW_AUTODETECTION=OFF \
  -DDEAL_II_ALLOW_BUNDLED=ON \
  -DDEAL_II_WITH_MPI=OFF \
  -DDEAL_II_WITH_TBB=OFF \
  -DDEAL_II_WITH_TASKFLOW=OFF \
  -DDEAL_II_WITH_LAPACK=OFF \
  -DDEAL_II_WITH_ZLIB=OFF \
  -DDEAL_II_WITH_BOOST=ON \
  -DDEAL_II_WITH_KOKKOS=ON \
  -DDEAL_II_COMPONENT_EXAMPLES=OFF \
  -DDEAL_II_COMPONENT_DOCUMENTATION=OFF \
  -DDEAL_II_BUILD_TYPE=Release
cmake --build "$BUILD" -j "$JOBS"
cmake --install "$BUILD"

{
  echo "tag=$DEALII_TAG"
  echo "sha=$SHA"
  echo "cxx=$($CXX --version | head -1)"
  echo "march=$DEALII_MARCH"
  echo "date=$(date -u +%FT%TZ)"
  echo "host=$(hostname)"
} > "$PREFIX/dealii_build_info.txt"
echo "deal.II $DEALII_TAG ($SHA) installed in $PREFIX/install"
