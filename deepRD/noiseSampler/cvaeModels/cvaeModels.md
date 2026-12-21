# cvaeModels: the CVAE noise samplers

The reduced integrators in `deepRD/diffusionIntegrators/langevinNoiseSampler.py` call
`noiseSampler.sample(c)` once per step, where `c` is the conditioning vector the integrator
assembles for its `conditionedOn` key, and use the returned r^{n+1}. This folder holds the
models behind those samplers and the code that trains, corrects and evaluates them. It is
library code only; the scripts that run it (training, rollouts, tables, figures) are in
`scripts/stochasticClosureCVAE/paper_k10/`.

Entry points for the integrators:

- `deepRD/noiseSampler/cvaeSampler.py`: `CVAESampler` (MLP CVAE with a learned prior; bistable
  and global-frame dimer keys), `CVAE_SP` (standard-normal prior) and `CVAE_LF` (dimer in the
  bond-aligned local frame: rotates the conditioning into the frame, samples, rotates r back).
- `e3cvae/sampler.py`: `E3DimerRolloutSampler` and its Fix-A version `E3DimerRolloutSamplerFD`
  for the E(3)-equivariant model (key `E3_base`).

The two paper models are **LF** = `cvae.rbf.CVAE_LF_RBF` (a `CVAE_LF` with a radial-basis
embedding of the bond length) and **EQ** = `e3cvae.model.E3DimerCVAE` with Fix A.

## Files

| file | model | role |
|---|---|---|
| `cvae/models.py` | general | `CVAE`: encoder, learned prior, Gaussian decoder; conditioning sizes per key |
| `cvae/datasets.py` | general | loads benchmark trajectories, builds (r^{n+1}, c) pairs for every key, scalers |
| `cvae/training.py`, `cvae/losses.py` | general | training loop and ELBO |
| `cvae/config.py` | general | run configuration (`config.yaml`) and model construction, also for EQ |
| `cvae/checkpoints.py` | general | `load_run`: a run directory as a ready sampler |
| `cvae/rbf.py` | LF | `CVAE_LF_RBF`, the bond-length embedding, `load_lf_rbf` |
| `cvae/transforms.py` | LF | bond length and axial velocity; frame helpers from `deepRD/tools/dimerTools.py` |
| `e3cvae/model.py`, `encoder.py`, `decoder.py`, `messagepassing.py` | EQ | the equivariant CVAE (e3nn) |
| `e3cvae/tools.py`, `normalization.py` | EQ | graph batches of the dimer, feature scaling |
| `e3cvae/losses.py`, `axial_covariance.py`, `training.py` | EQ | likelihoods, training loop, seed and train/val split |
| `e3cvae/sampler.py` | EQ | loading a run, rollout sampler, Fix-A sampler |
| `corrections/friction.py` | LF and EQ | Fix A: teacher-forced friction deficit (`calibrate_lf`, `calibrate_eq`) and the corrected LF sampler |
| `data/benchmark.py`, `data/timecg.py` | dimer | benchmark train/score split, FPT reference, coarse-graining by k |
| `diagnostics/rollout_diags.py` | dimer | trajectory loading, marginals, ACFs, core-set FPTs, diagnostic figures |
| `diagnostics/acf.py`, `compare.py`, `fd_balance.py` | dimer | blocked ACF, the paper comparison tables, fluctuation-dissipation balance |
| `diagnostics/plots_dimer.py` | dimer | publication panels (marginals, ACFs, FPT densities) |

General building blocks used by both models are in `deepRD/tools/modelsTools.py` (MLP,
Gaussian head) and `deepRD/tools/dimerTools.py` (minimal image, local frame).

## Workflow (paper)

| step | script in `paper_k10/` | library code it uses |
|---|---|---|
| data | `prepare_data.py` | `data.benchmark`, `data.timecg` |
| train | `train.py` | LF: `pipeline/lf_train.py` (STD, then DAgger) on `cvae.*`; EQ: `pipeline/eq_train.py` on `e3cvae.*` |
| Fix A | `calibrate.py`, `select_gain.py` | `corrections.friction`; gain rule in `pipeline/gain_selection.py` |
| rollouts | `rollout.py` | `pipeline/lf_rollout.py` (`CVAE_LF_RBF`), `pipeline/eq_rollout.py` (`E3DimerRolloutSamplerFD`) |
| tables | `compare.py`, `fd_balance.py` | `diagnostics.compare`, `diagnostics.fd_balance` |
| figures | `plotting/fig_*.py` | `diagnostics.plots_dimer`, `diagnostics.rollout_diags` |

## Conditioning keys

Key names list the conditioning variables: `pi` = v^n, `pim` = v^{n-1}, `ri` = r^n,
`rim` = r^{n-1}, `rimm` = r^{n-2}, `riM` = r^{n-3}, `dqi` = bond length, `dpi` = axial relative
velocity; `local_` = expressed in the bond-aligned local frame. Keys added to
`langevinNoiseSampler.py` for this work:

| key | conditioning | used in |
|---|---|---|
| `local_dqipipimririm` | dx, v^n, v^{n-1}, r^n, r^{n-1} | paper and thesis LF model (model key `..._rbf16`) |
| `E3_base` | q, v^n, v^{n-1}, r^n, r^{n-1} | paper EQ model |
| `local_dqipi`, `local_dqipiri`, `local_pipimririm` | the conditioning ladder | paper and thesis |
| `local_dqipiririm` | dx, v^n, r^n, r^{n-1} (no v^{n-1}) | thesis |
| `local_dqiririm` | dx, r^n, r^{n-1} (no velocity) | thesis |
| `local_dqidpipipimririm` | baseline plus the axial relative velocity | thesis |
| `piririmrimmriM` | bistable, four r lags (adds the `aux5` buffer) | thesis |

In `langevinNoiseSamplerDimerGlobal` the global-frame keys with `dqi` now pass the bond
length and those with `dpi` the axial relative velocity; before, `pidqi`, `pidqiri`,
`pidqiririm`, `pipimdqi` and `pipimdqiri` passed the axial velocity, and
`pipimdqiririm`/`pipimdpiririm` were swapped (and `pipimdqidpiririm` now passes dqi before dpi,
as its name says).
