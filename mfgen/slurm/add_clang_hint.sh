#!/usr/bin/env bash
# add_clang_hint.sh - show where the existing Shakti scripts list their compilers, so clang
# can be added to the main pipeline too (the Track J jobs already run clang on their own).
# Read-only: prints the lines and a suggested edit, changes nothing.
#   bash mfgen/slurm/add_clang_hint.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
found=0
for f in "$ROOT"/mfgen/slurm/shakti_bench.sbatch "$ROOT"/mfgen/slurm/run_all_shakti.sh "$ROOT"/mfgen/slurm/shakti.conf; do
  [ -f "$f" ] || continue
  hits=$(grep -n -E '(^|[^A-Za-z])(gcc|g\+\+|icx|icpx)([^A-Za-z]|$)' "$f" | grep -v -E '^\s*[0-9]+:\s*#' || true)
  [ -n "$hits" ] || continue
  found=1
  echo "== ${f#"$ROOT"/}"
  echo "$hits"
  echo
done
if [ $found = 0 ]; then
  echo "no compiler lists found in shakti_bench.sbatch / run_all_shakti.sh / shakti.conf"
  exit 0
fi
cat <<'TXT'
Suggested edit: wherever a list such as  "gcc icx"  or  COMPILERS=(gcc icx)  appears, add clang
with the same spelling the loop uses (clang / clang++), and give it a module line next to the gcc
and icx ones in shakti.conf, e.g.  MODULE_CLANG="llvm/17"  (use the name `module avail` shows).
If a case statement maps names to drivers, add:  clang) CXX=clang++ ;;
Keep -march identical across compilers. Nothing else in the pipeline needs to change: audit.py
picks up clang++ automatically when it is on PATH.
TXT
