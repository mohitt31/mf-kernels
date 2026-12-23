#!/usr/bin/env bash
# perf_clock.sh - per-variant effective core clock of the FULL operator (bench_op), on Shakti.
#
# Why a difference method: bench_op always also times the naive reference variant in
# the same process, and `perf stat` can only count whole processes. So for every
# (op, p, variant) it runs four short processes and subtracts:
#     counts(V) = [run(V, R_hi) - run(V, R_lo)] - [run(naive, R_hi) - run(naive, R_lo)]
# Setup, correctness pre-pass, warm-up and the naive timings cancel; what is left is
# exactly (R_hi - R_lo) timed applies of variant V.
#   eff_ghz   = cycles / ref_cycles * nominal GHz        (ref-cycles tick at the TSC rate)
#   licN_frac = CORE_POWER.LVLN_TURBO_LICENSE / cycles   (Skylake-SP AVX license levels)
# Choose --reps-hi so that (R_hi - R_lo) applies of V take a few seconds; rows whose
# difference is below 2% of naive's are left empty rather than reported.
# Kernel-level clocks (one kernel, no subtraction) come from bench_quad's own counters.
#
#   bash mfgen/slurm/perf_clock.sh --bin build/bench_op_clang_avx512 --out clock.csv \
#        [--ops "bp1 bp3"] [--pmin 1] [--pmax 8] [--variants "fx_t4q2k4 fx_eo4q2k2 mfgen_auto mfgen_gen"] \
#        [--reps-lo 3] [--reps-hi 23] [--repeat 3] [--target 2000000] [--cpu 0] [--build avx512] [--compiler clang]
set -euo pipefail
. "$(dirname "$0")/trackj_lib.sh"
tj_load_conf

BIN="" OUT="" OPS="bp1 bp3" PMIN=1 PMAX=8 VARIANTS="fx_t4q2k4 fx_eo4q2k2 mfgen_auto mfgen_gen"
RLO=3 RHI=23 REPEAT=3 TARGET=2000000 CPU=0 BUILD="default" COMPILER="${MFG_COMPILER:-unknown}"
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2 ;; --out) OUT=$2; shift 2 ;; --ops) OPS=$2; shift 2 ;;
    --pmin) PMIN=$2; shift 2 ;; --pmax) PMAX=$2; shift 2 ;; --variants) VARIANTS=$2; shift 2 ;;
    --reps-lo) RLO=$2; shift 2 ;; --reps-hi) RHI=$2; shift 2 ;; --repeat) REPEAT=$2; shift 2 ;; --target) TARGET=$2; shift 2 ;;
    --cpu) CPU=$2; shift 2 ;; --build) BUILD=$2; shift 2 ;; --compiler) COMPILER=$2; shift 2 ;;
    *) tj_die "unknown option $1" ;;
  esac
done
[ -x "$BIN" ] || tj_die "--bin $BIN is not an executable"
[ -n "$OUT" ] || tj_die "--out is required"
[ "$RHI" -gt "$RLO" ] || tj_die "--reps-hi must be larger than --reps-lo"
command -v "$PERF" >/dev/null 2>&1 || tj_die "perf not found ($PERF); set PERF or MODULE_PERF in trackj.conf"

NOM=$(tj_nominal_ghz)
[ -n "$NOM" ] || tj_die "nominal GHz unknown: set NOMINAL_GHZ in trackj.conf"
BASE="cycles,ref-cycles,instructions"
LIC=$(tj_perf_usable_events core_power.lvl0_turbo_license core_power.lvl1_turbo_license core_power.lvl2_turbo_license)
EVENTS="$BASE${LIC:+,$LIC}"
tj_log "events: $EVENTS   nominal ${NOM} GHz   cpu $CPU"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# run_counts <variant_sel> <reps> <op> <p> -> prints "cycles ref instr lic0 lic1 lic2" (missing = 0)
run_counts() {
  local sel=$1 reps=$2 op=$3 p=$4 pf="$TMP/perf.txt"
  "$PERF" stat -x, -o "$pf" -e "$EVENTS" -- taskset -c "$CPU" "$BIN" --op "$op" --pmin "$p" --pmax "$p" \
    --variant "$sel" --reps "$reps" --no-check --target "$TARGET" --csv "$TMP/run_${sel}_${reps}.csv" > /dev/null
  awk -F, 'BEGIN{c=r=i=l0=l1=l2=0}
    $1 ~ /^[0-9.]+$/ {
      ev=$3; sub(/:.*/, "", ev)
      if (ev=="cycles") c=$1; else if (ev=="ref-cycles") r=$1; else if (ev=="instructions") i=$1;
      else if (ev ~ /lvl0/) l0=$1; else if (ev ~ /lvl1/) l1=$1; else if (ev ~ /lvl2/) l2=$1 }
    END{printf "%s %s %s %s %s %s\n", c, r, i, l0, l1, l2}' "$pf"
}

# median over REPEAT processes of each counter (setup time jitters; the median keeps one
# slow mesh build from turning into a negative difference)
run_counts_med() {
  local k i all out=""
  all=$(for ((k = 0; k < REPEAT; k++)); do run_counts "$@"; done)
  for i in 1 2 3 4 5 6; do
    out="$out $(echo "$all" | awk -v c=$i '{print $c}' | sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')"
  done
  echo $out
}

# median time_s of variant V in the R_hi run's CSV
median_time() {
  local csv=$1 v=$2
  awk -F, -v v="$v" 'NR==1{for(i=1;i<=NF;i++) if($i=="time_s") t=i; else if($i=="variant") c=i; next}
    $c==v {print $t}' "$csv" | sort -g | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]; else print ""}'
}

[ -f "$OUT" ] || echo "timestamp,job_id,alloc_id,node,compiler,build,op,p,variant,reps_diff,cycles,ref_cycles,instructions,lic0,lic1,lic2,nominal_ghz,eff_ghz,lic0_frac,lic1_frac,lic2_frac,median_time_s,ns_per_apply_from_cycles" > "$OUT"
ALLOC=$(tj_alloc_id)
for op in $OPS; do
  for ((p = PMIN; p <= PMAX; p++)); do
    read -r nc_hi nr_hi ni_hi n0_hi n1_hi n2_hi < <(run_counts_med naive "$RHI" "$op" "$p")
    read -r nc_lo nr_lo ni_lo n0_lo n1_lo n2_lo < <(run_counts_med naive "$RLO" "$op" "$p")
    for v in $VARIANTS; do
      read -r c_hi r_hi i_hi l0_hi l1_hi l2_hi < <(run_counts_med "$v" "$RHI" "$op" "$p")
      read -r c_lo r_lo i_lo l0_lo l1_lo l2_lo < <(run_counts_med "$v" "$RLO" "$op" "$p")
      if ! grep -q ",$v," "$TMP/run_${v}_${RHI}.csv" 2>/dev/null; then
        tj_log "variant $v not in this bench_op build, skipping"; continue
      fi
      mt=$(median_time "$TMP/run_${v}_${RHI}.csv" "$v")
      awk -v ts="$(date +%s)" -v job="${SLURM_JOB_ID:-local}" -v alloc="$ALLOC" -v node="$(hostname -s)" \
          -v comp="$COMPILER" -v build="$BUILD" -v op="$op" -v p="$p" -v v="$v" -v rd=$((RHI - RLO)) -v nom="$NOM" -v mt="$mt" \
          -v a="$c_hi $r_hi $i_hi $l0_hi $l1_hi $l2_hi" -v b="$c_lo $r_lo $i_lo $l0_lo $l1_lo $l2_lo" \
          -v n="$nc_hi $nr_hi $ni_hi $n0_hi $n1_hi $n2_hi" -v m="$nc_lo $nr_lo $ni_lo $n0_lo $n1_lo $n2_lo" '
        BEGIN{split(a,A," "); split(b,B," "); split(n,N," "); split(m,M," ");
          for(k=1;k<=6;k++) D[k]=(A[k]-B[k])-(N[k]-M[k]);
          eff = (D[1]>0 && D[2]>0) ? D[1]/D[2]*nom : "";
          f0 = (D[1]>0 && D[4]>0) ? D[4]/D[1] : ""; f1 = (D[1]>0 && D[5]>0) ? D[5]/D[1] : ""; f2 = (D[1]>0 && D[6]>0) ? D[6]/D[1] : "";
          nsa = (eff != "" && D[1]>0) ? D[1]/eff/rd : "";
          # a difference smaller than 2% of the naive difference is noise: report it as missing
          if (D[1] < 0.02*(N[1]-M[1])) { eff=""; f0=""; f1=""; f2=""; nsa="" }
          printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%s,%s,%s,%s,%s,%s,%s\n",
            ts,job,alloc,node,comp,build,op,p,v,rd,D[1],D[2],D[3],D[4],D[5],D[6],nom,eff,f0,f1,f2,mt,nsa}' >> "$OUT"
      tj_log "$op p=$p $v done"
    done
  done
done
tj_log "wrote $OUT"
