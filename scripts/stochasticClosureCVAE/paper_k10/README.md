# Paper pipeline: reduced dimer, k = 10

*Beyond Markovian Coarse-Graining: Learning Memory Closures with Generative Models*,
Jakub Tarka, Yuhe Bai and Mauricio J. del Razo.

Code that produces the models, rollouts, tables and figures of the paper (dimer, full MD at
dt = 0.005 ns coarse-grained by 10 to the 0.05 ns reduced step). Every stage is one script
here; `pipeline/` holds the training, rollout and gain-selection functions they call and
`plotting/` the figure scripts. The settings are in `configs/`: `data.yaml`, `lf.yaml` (all LF
models, picked with `--model`), `eq.yaml` (with the `deep4.yaml` training recipe) and
`paper.yaml` (tables). The models, Fix A, data preparation and diagnostics are library code in
`deepRD/noiseSampler/cvaeModels/` (see its `cvaeModels.md`).

## Setup

```bash
conda env create -f environment.yml && conda activate deeprd
pip install -e ".[nn]"
export DEEPRD_DATA=/path/to/archive      # data sets and models (Zenodo layout); outputs go here too
export DEEPRD_MD=/path/to/raw/md         # only for prepare_data.py
```

`$DEEPRD_DATA` layout (the archive holds the data sets and the models; rollouts and outputs
are written next to them):

| path | content |
|---|---|
| `bench_k10_train/` | 800 x 500 ns training trajectories, coarse-grained to 0.05 ns (coarse r) |
| `bench_k10_score/` | 2500 x 400 ns scoring windows on the 0.05 ns grid (disjoint from training) |
| `benchmarkFPTreference_0005_uncut/` | uncut benchmark FPTs, 417 x 2400 ns (CO, OC) and `dx_uncut.npy` |
| `models_k10/k10_m{1..6}/{STD,DAG1}/` | LF models, six training seeds (m1 = the paper model) |
| `models_k10/e3_s302/` | EQ model, `fd_gains.json`, selected gains |
| `models_k10/{scalar,ablation}/` | comparison models of the conditioning figure |
| `rollouts_k10/<name>/60x10000/` | 60 x 10 000 ns rollouts per model (not archived; `rollout.py`) |

## Stages

| stage | command | where | time (measured) |
|---|---|---|---|
| data | `python prepare_data.py --config data.yaml` | CPU | not timed |
| train LF | `python train.py --config lf.yaml --model m1` (also `m2`..`m6`, `scalar`, `ladder_*`) | GPU | ~25 min STD + 25 min DAgger |
| train EQ | `python train.py --config eq.yaml` | GPU | not timed |
| Fix A | `python calibrate.py --config eq.yaml` then `python select_gain.py --config eq.yaml` | CPU | not timed |
| rollouts | `python rollout.py --config lf.yaml --model m1` (the ladder's full arm: `--stage STD`), `python rollout.py --config eq.yaml --extra-gains` | CPU, 11 workers | not timed |
| Table I | `python compare.py --config paper.yaml` | CPU | ~15 min |
| Table II | `python fd_balance.py --config paper.yaml` | CPU | minutes |
| figures | `python plotting/fig_results.py`, `fig_cond_ladder.py`, `fig_condmean_potential.py`, `fig_eq_gain.py` (appendix) | CPU | minutes each |

From the archived models: rollouts (all models in `paper.yaml`), then the last three rows.
Scripts that write models or gains refuse to replace existing ones (the archived paper models
live in the same folders) unless given `--overwrite`; `rollout.py` skips finished rollouts, so
`--extra-gains` adds only the missing ones. EQ rolls out at the gain `select_gain.py` wrote to
`selected_gain_fine.txt` (0.75 for the archived model); `--gain` overrides it.

## What is reproducible how

- **Tables and figures from the paper rollouts:** checked 2026-12-09 against the stored
  outputs. All five paper figures are pixel-identical (with the old legend label); Table II
  inputs and every Table I number are identical; 26 of 411 numbers in
  `compare_paper_k10.json` (Wasserstein distances, not in the paper) differ in the last
  digits (relative 1e-14).
- **Rollouts from the archived checkpoints:** bitwise on the same platform (seeds = simulation
  number; checked on simulation 0 of the LF and EQ paper rollouts).
- **Training:** the code path is the one that trained the paper models (bitwise-equal to the
  original scripts on CPU; that check needs the original research code and is kept outside
  the repository). GPU training is not bitwise deterministic, so a retrained model is not the
  archived one; how much models of one recipe differ is the training-seed scatter in the
  Table I footnote (LF seeds m1-m6).
- **Data:** the archived data sets were cut on 2026-11-17 from the raw MD. Afterwards raw files
  0-99 were replaced and files 500-616 removed, so `prepare_data.py` on today's raw directory
  reproduces only the parts cut from files 100-499. Use the archived sets.

## Data

**Raw MD** (maojrs' msmrd2, not in this repository): the dimer (two particles, pair potential
`pairBistable(0.5, 0.5, 2)`) in 500 solvent particles, periodic box 5, kBT 1, Gamma 0.3,
mass 54.0, dt = 0.005 ns, 2500 ns per file after 25 ns equilibration. Only the dimer is stored:
`simMoriZwanzig_{i:04d}.h5`, dataset `msmrd_data`, rows alternate particle 1 / particle 2,
columns `[t, q(3), v(3), state, r(3)]`, where r is the velocity increment the reduced ABOBA
step leaves unexplained (the quantity the samplers learn). The physical parameters are only in
`parameters.pickle`; Gamma and mass are not 1, and defaulting them gives a frozen dimer.

**Derived sets** (`prepare_data.py`, archived): same file layout. Training: raw files 0-199,
first 100 ns dropped, cut into 500 ns pieces (800), coarse-grained by 10 with r recomputed as the
increment over the coarse step (`bench_k10_train`). Scoring: raw files 200-616, six 400 ns
windows each after the same trim, every 10th step (2500 windows, `bench_k10_score`). FPT
reference: the same scoring files uncut (2400 ns), core-set entry-to-arrival, margin 0.3.

## Selection rules (fixed before looking at kinetics)

- LF seed: m1 is the paper model; m1-m6 give the seed scatter.
- Fix-A gain: smallest gain with |sigma(dvx)/benchmark - 1| <= 1 %, two stages (coarse grid 0-0.8,
  20 x 300 ns; fine grid [g1, g1 + 0.2], 33 x 1000 ns). EQ: 0.60 -> 0.75. The paper keeps LF
  at g = 0, so `select_gain.py` runs for EQ only.
- FPTs: core-set entry-to-arrival, margin 0.3, rollouts cut into 2400 ns segments vs the uncut
  benchmark reference.
