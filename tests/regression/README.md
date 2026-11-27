# Regression goldens (Phase 0 of CODE_RELEASE_SPEC.md)

Reference outputs of the pre-consolidation code, captured 2026-11-27 on CPU by
`capture_goldens.py` (git `3a04985` plus the uncommitted tracked edits listed in
`goldens/manifest.json`). Every module promoted in Phase 2 must reproduce them;
a mismatch blocks the move. The capture script calls the legacy implementations,
including the ones in ignored `tests/` campaigns. The equality tests written in
Phase 2 only read the stored files.

| file | what | legacy code path | needs |
|---|---|---|---|
| `lf_k10_m1.npz` | paper LF (k10_m1 DAG1, CVAE_LF_RBF): 1 000 teacher-forced contexts → RBF features, scaled input, prior μ/logσ², seeded draws; seeded rollout (500 equil + 2 000 steps) with all 2 500 sampler calls (input, output) | `tests/rbf_dx/{cvae_lf_rbf,gen_rollout_rbf}` | checkpoint |
| `eq_k10_s302.npz` | paper EQ (k10 e3_s302): 1 000 contexts, seeded draws; rollouts at Fix-A g = 0.75 and g = 0 with sampler calls | `e3cvae/reproduce/{calibrate_gains,generate_rollout,fd_sampler}` | checkpoint |
| `timecg_dimer.npz` | stored 10 002-row fine slice → coarse rows at k = 10 and k = 1 | `tests/dimer_dt0005/make_cg_k10.coarse` → `tests/dimer_timecg/timecg_data` | — |
| `fpt.npz` | core-set entry-to-arrival FPT, CO/OC, whole and 500 ns windows, synthetic + real dx | `rollout_diags`, `tests/benchmarkFPTs/compute_true_fpt`, `scripts/thesis/figure_utils` | — |
| `acf.npz` | `acf_tensor` and `blocked_connected_acf` on the real dx | `rollout_diags`, `figure_utils` | — |
| `conditioning/` | conditioning-builder goldens (copy of `tests/thesis_sweeps/golden`) | `cvae/datasets` | — |
| `metrics_score_frozen_subset.json` | `raw_metrics` + `composite_J` on 3 LF rollouts × 2 000 ns vs 100 score files | `tests/thesis_sweeps/score` | scratch |
| `paper_k10/` | end-to-end paper outputs (Table I/II inputs, metrics, `.tex` tables) + a listing of every `rollouts_k10` file (name, size, mtime). **Local only** (git-ignored until `dynCGpaper/` is released) | `compare_paper_k10`, `score_paper_k10`, `tf_onestep_k10`, `fd_table` | scratch |

Checks recorded in the manifest at capture time:

- re-running `lf` and `eq` reproduces both files **bitwise**;
- the three FPT implementations agree **exactly** on all four inputs (so they merge
  into one with no number change);
- `make_cg_k10.coarse` on fine file 0 reproduces the stored `bench_k10_train` file 0
  **exactly** (max |diff| = 0);
- `repro`: the current code regenerates the **archived paper rollouts** (LF
  `k10_DAG1_m1`, EQ `k10_e3_s302_fd_g075`, sim 0, production settings) bitwise over
  the first 2 000 output steps.

Rollouts are chaotic: a refactor that reorders floating-point operations will
diverge after some steps without being wrong. Compare the sampler-call records
first (one-step, no feedback), then the rollout prefix, then statistics.

Verify (re-runs the `lf`, `eq`, `timecg`, `fpt`, `acf` captures into a temporary
directory and compares bitwise; needs the scratch checkpoints and data):

```
CUDA_VISIBLE_DEVICES= python tests/regression/verify_goldens.py [--only lf eq ...]
```

Recapture (only after a deliberate, reviewed numerical change):

```
CUDA_VISIBLE_DEVICES= python tests/regression/capture_goldens.py [--only lf eq ...]
```
