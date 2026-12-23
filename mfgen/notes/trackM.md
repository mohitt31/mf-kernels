# Track M (23 Dec 2026): r/x emitter port, whole-tile v2 costing, BP3 CG harness

Static and correctness work only on the 2-core dev VM; nothing here was timed for a result.

## 1. Track K ideas in the Track D schedules
`gen/emit.py::_eo2_body` takes `unroll_q` (default: HQ // QB <= `EO2_UNROLL_MAX_BLOCKS`, env
`MFG_EO2_UNROLL_MAX`, defaults to Track K's 4) and `first_mul` (Track K's `FIRST_MUL`). Audit:
`python3 mfgen/audit/audit_eo.py --width 8 --kinds tmpl,r,x [--kernels-dir <copy with the old gen_kernels.hpp>]`.
`eo512_tu.cpp` defines the r/x audit symbols only under `-DMFG_AUDIT_RX`, so the default Track K audit
TU is unchanged. Results: `results/trackM_rx_static.csv` (summary), `results/trackM_audit_rx_w{4,8}{,_before}.csv`.

## 2. Model v2: whole-tile dynamic counts
- `audit/tile_trace.py` + `audit/tile_tu.cpp` + `audit/tile_driver.cpp` (copy of Track K's driver,
  geometry n_out = n_spec, n_in = 1 = test_tiled.cpp's fx_any/eo_any) -> `results/tile_trace_native.csv`.
- `model/model_v2.py`: `TILE_COUNTS` (env `MFG_V2_TILE`, default 1), `load_tile_counts(compiler)`,
  `tile_cost()`. Only FAIR template kernels have traces; mfgen2 never loads them.
- `gen/validate_v2_pairs.py --per-compiler`: each compiler's model against its own fair runs (the
  default still pools both compilers' runs, as Track I did). Numbers: README finding 52.
- Open: traces exist for the dev CPU only. On Shakti, run `python3 mfgen/audit/tile_trace.py` on a
  compute node (ptrace + llvm-mca, no timing) before compare_selection so v2 uses Skylake-SP code.
  The trace geometry is the fair benchmark's; operator passes with n_in > 1 walk spectators more cheaply.

## 3. BP3 CG harness
`bench/cg_bp3.cpp`, `slurm/shakti_cg.sbatch` (new file only). Add to `run_all_shakti.sh`, after the
bench loop (one job per compiler, depends on microbench and STREAM like the bench jobs):

```
for c in $COMPILERS; do
  submit "cg_${c}" "$(dep_ok "$MB" "$ST")" mfgen/slurm/shakti_cg.sbatch "MFG_CC=$c"
  ALL+=("$ID")
done
```

and in `shakti_analysis.sbatch` copy `$RUN/cg_*/cg_bp3.csv` into the send-back archive.
