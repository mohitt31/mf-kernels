#!/usr/bin/env bash
# trackj_lib.sh - shared helpers for the Track J Shakti scripts. Source it, do not run it.
# Everything here is plain bash + coreutils so it also runs on a laptop (dry runs).

# repo root = two levels above this file
TJ_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

tj_die() { echo "trackj: $*" >&2; exit 1; }
tj_log() { echo "[trackj $(date +%H:%M:%S)] $*"; }

# Load trackj.conf (falls back to the example so dry runs work without it).
# Site values come from shakti.conf (MFG_CONF overrides its path, for tests), mapped to the names the
# Track J scripts use; trackj.conf (optional) or else trackj.conf.example supplies the Track J defaults
# and may override any of them.
tj_load_conf() {
  local sc="${MFG_CONF:-$TJ_ROOT/mfgen/slurm/shakti.conf}"
  local env_compilers="${COMPILERS-}"   # a COMPILERS given on the command line wins over shakti.conf's
  if [ -f "$sc" ]; then
    # shellcheck source=/dev/null
    . "$sc"
    PARTITION=${SHAKTI_PARTITION:-CHANGE_ME}
    ACCOUNT=${SHAKTI_ACCOUNT:-}
    QOS=${SHAKTI_QOS:-}
    MODULE_GCC=${SHAKTI_GCC_MODULE:-}
    MODULE_ICX=${SHAKTI_ICX_MODULE:-}
    MODULE_CLANG=${SHAKTI_CLANG_MODULE:-}
    MODULE_CMAKE=${SHAKTI_CMAKE_MODULE:-}
    MODULE_PERF=${SHAKTI_PERF_MODULE:-}
    MODULE_PYTHON=${SHAKTI_PYTHON_MODULE:-}
    NALLOC=${N_ALLOC:-10}
    NOMINAL_GHZ=${NOMINAL_GHZ:-${SHAKTI_NOMINAL_GHZ:-}}
    # shakti.conf's COMPILERS is the main kernel benchmark's list; Track J uses TRACKJ_COMPILERS
    COMPILERS=${env_compilers:-${TRACKJ_COMPILERS:-clang}}
  fi
  # CHANGE_ME_* placeholders from shakti.conf mean "not configured"
  local v; for v in MODULE_GCC MODULE_ICX MODULE_CLANG; do
    case "${!v:-}" in CHANGE_ME*) printf -v "$v" '%s' CHANGE_ME ;; esac
  done
  local c="$TJ_ROOT/mfgen/slurm/trackj.conf"
  [ -f "$c" ] || c="$TJ_ROOT/mfgen/slurm/trackj.conf.example"
  # shellcheck source=/dev/null
  . "$c"
  export TJ_CONF_FILE="$sc + $c"
  NALLOC=${NALLOC:-10}
  PERF=${PERF:-perf}
  tj_module "${MODULE_PERF:-}" >&2
}

# Per-job build directory: allocations of one experiment can run at the same time on a
# shared home file system, so each job builds in its own folder.
tj_build_dir() { echo "$TJ_ROOT/build_trackj/job_${SLURM_JOB_ID:-local}_a$(tj_alloc_id)/$1"; }

# Called as the last line of every Track J job: run_all_shakti.sh's step marker.
tj_done() { if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi; tj_log "done"; }

# module load that tolerates "no module system" (laptop) and empty / CHANGE_ME names
tj_module() {
  local m="$1"
  [ -z "$m" ] && return 0
  [ "$m" = "CHANGE_ME" ] && { tj_log "module not configured yet (CHANGE_ME), skipping"; return 0; }
  if type module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load $m || tj_die "module load $m failed"
  else
    tj_log "no module command here; would load: $m"
  fi
}

# compiler name (gcc|icx|clang) -> loads its module, echoes the C++ driver
tj_cxx_for() {
  local name="$1" mod var
  case "$name" in
    gcc) mod=${MODULE_GCC:-} ;;
    icx) mod=${MODULE_ICX:-} ;;
    clang) mod=${MODULE_CLANG:-} ;;
    *) tj_die "unknown compiler name $name (use gcc, icx or clang)" ;;
  esac
  tj_module "$mod" >&2
  var="CXX_$name"
  echo "${!var:-}"
}

tj_git_sha() { git -C "$TJ_ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown; }

# Build mfgen/bench/bench_op.cpp. Same include set as mfgen/README.md "Reproduce".
#   tj_build_bench_op <cxx> <out> <flags...>
tj_build_bench_op() {
  local cxx="$1" out="$2"; shift 2
  local src="$TJ_ROOT/mfgen/bench/bench_op.cpp"
  mkdir -p "$(dirname "$out")"
  if [ -n "${TJ_DRYRUN_BENCH_OP:-}" ]; then   # dry runs only: a stand-in binary, never on Shakti
    cp "$TJ_DRYRUN_BENCH_OP" "$out"; return 0
  fi
  [ -f "$src" ] || tj_die "missing $src"
  # shellcheck disable=SC2068
  "$cxx" -O3 -std=c++17 $@ -I"$TJ_ROOT/include/mfk" -I"$TJ_ROOT/benchmarks/mfem-comparison/include" \
    -I"$TJ_ROOT/mfgen/kernels" "$src" -o "$out"
}

# Physical cores, one logical CPU per core, socket-major: "0 1 2 ... 39" on Shakti.
# Prints "cpu socket" pairs.
tj_core_table() {
  if command -v lscpu >/dev/null 2>&1; then
    lscpu -p=CPU,CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -t, -k2,2n -k1,1n |
      awk -F, '!seen[$2]++ {print $1, $3}' | sort -k2,2n -k1,1n
  else
    local i n; n=$(getconf _NPROCESSORS_ONLN); for ((i = 0; i < n; i++)); do echo "$i 0"; done
  fi
}

# First N physical cores in "compact" order (fill socket 0, then socket 1) or
# "spread" order (alternate sockets). Echoes a space separated CPU list.
tj_cores() {
  local n="$1" mode="${2:-compact}"
  if [ "$mode" = spread ]; then
    tj_core_table | awk '{n[$2]++; L[$2, n[$2]] = $1; if ($2 + 0 > m) m = $2 + 0}
      END {for (i = 1; ; i++) {any = 0; for (s = 0; s <= m; s++) if (i <= n[s]) {print L[s, i]; any = 1}; if (!any) break}}' |
      head -n "$n" | tr '\n' ' ' | sed 's/ *$//'
  else
    tj_core_table | awk '{print $1}' | head -n "$n" | tr '\n' ' ' | sed 's/ *$//'
  fi
}

# Environment for bench_op / dealii_bp rows (section 6.6 schema fields)
tj_export_row_env() {
  local compiler="$1" flags="$2" binding="$3" alloc="${4:-0}"
  export MFG_JOB_ID=${SLURM_JOB_ID:-local}
  export MFG_ALLOC_ID=$alloc
  export MFG_NODE=${SLURMD_NODENAME:-$(hostname -s)}
  MFG_GIT_SHA=$(tj_git_sha); export MFG_GIT_SHA
  export MFG_COMPILER=$compiler
  export MFG_FLAGS=$flags
  export MFG_BINDING=$binding
  export MFG_ARCH=${MFG_ARCH:-$(lscpu 2>/dev/null | awk -F: '/Model name/ {gsub(/^ +/,"",$2); print $2; exit}' | tr ', ' '__')}
}

# Allocation id: SLURM array index if any, else ALLOC env, else 0
tj_alloc_id() { echo "${SLURM_ARRAY_TASK_ID:-${ALLOC:-0}}"; }

# Nominal TSC GHz
tj_nominal_ghz() {
  if [ -n "${NOMINAL_GHZ:-}" ]; then echo "$NOMINAL_GHZ"; return; fi
  grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed -n 's/.*@ *\([0-9.]*\)GHz.*/\1/p' | grep . || echo ""
}

# Which of the given perf events can this machine count? Echoes the usable subset (comma list).
tj_perf_usable_events() {
  local ev ok=""
  command -v "${PERF:-perf}" >/dev/null 2>&1 || { echo ""; return; }
  for ev in "$@"; do
    if "${PERF:-perf}" stat -x, -e "$ev" -- true 2>&1 >/dev/null | grep -q -E "<not supported>|<not counted>|event syntax error|Invalid|unknown"; then
      continue
    fi
    ok="${ok:+$ok,}$ev"
  done
  echo "$ok"
}

# Results directory for one experiment; also records the node environment once per job.
#   tj_results <experiment>  -> echoes the directory
tj_results() {
  local d="${TJ_OUTROOT:-$TJ_ROOT/results_trackj}/$1"   # run_all_shakti.sh sets TJ_OUTROOT=<run>/trackj
  mkdir -p "$d"
  local envf="$d/env_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.txt"
  if [ ! -f "$envf" ]; then
    {
      echo "date=$(date -u +%FT%TZ) host=$(hostname) job=${SLURM_JOB_ID:-local} alloc=$(tj_alloc_id) git=$(tj_git_sha)"
      lscpu 2>/dev/null
      echo "--- governor / turbo"
      cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
      cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || true
      echo "--- perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"
      echo "--- modules"; (module list 2>&1 || true)
    } > "$envf" 2>&1
  fi
  echo "$d"
}

# flags for a named build (avx512 | avx2) from CLOCK_BUILDS ("name:flags name:flags ...")
tj_build_flags() {
  local want="$1" item
  # CLOCK_BUILDS entries are separated by " avx" boundaries; parse name:flags pairs
  echo "$CLOCK_BUILDS" | sed 's/ \([a-z0-9_]*\):/\n\1:/g' | while IFS= read -r item; do
    if [ "${item%%:*}" = "$want" ]; then echo "${item#*:}"; fi
  done
  return 0
}
