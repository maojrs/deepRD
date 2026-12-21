"""
Training recipe of the paper's LF model: CVAE_LF_RBF, standard training (STD), then
one DAgger iteration (DAG1).

STD   200 benchmark trajectories drawn by the seed; conditioning
      ``local_dqipipimririm`` (Δx, v^n, v^{n-1}, r^n, r^{n-1} in the bond frame) with Δx
      expanded in 16 RBFs; windows of 4; 50 epochs, batch 4096, lr 1e-3, beta -> 1.1
      over 10 epochs, early stopping (patience 10).
DAG1  roll out STD from 100 benchmark frames for 2000 steps each, recording the
      on-policy conditioning; label every state with the r_next of its nearest
      neighbour (1-NN, normalized raw 25-dim conditioning) among 50 000 reference
      frames; fine-tune STD on reference + labelled states (at most 200 000 added)
      for 20 epochs at lr 1e-4.

Promoted from the legacy chain ``tests/rbf_dx/{train_rbf,dagger_iter1_rbf}.py`` +
``tests/DAG/{dag_utils,train_model,dagger_iter}.py`` as re-pointed by
``tests/dimer_dt0005/train_k10.py`` (2026-12-08), with every constant and seed made an
explicit field of ``LFRecipe``. Two quirks of the legacy code that the paper models
carry are kept as defaults: the DAgger fine-tune seed is 900000 for every training
seed (a default argument bound before the per-seed override), and the oracle
subsample seed is 42.

The same recipe with a raw (scalar) Δx or another conditioning set gives the paper's
comparison models: ``cond_type='local_dqipipimririm'`` (scalar Δx, STD + DAG1; legacy
``tests/DAG/{train_model,dagger_iter}`` via ``tests/cond_ablation/train_ablation``) and
the conditioning ladder ``local_dqipi``, ``local_dqipiri``, ``local_pipimririm`` (STD
only). For raw conditioning the scalers are the dataset builder's and the DAgger oracle
uses the model's own conditioning scaler, as in the legacy code.
"""
import dataclasses
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

import deepRD
import deepRD.tools.analysisTools as analysisTools
import deepRD.tools.trajectoryTools as trajectoryTools
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
from deepRD.noiseSampler.cvaeModels.cvae.config import (
    CVAEConfig, DataSection, ExperimentSection, ModelSection, PathsSection,
    SystemSection, TrainingSection, save_config,
)
from deepRD.noiseSampler.cvaeModels.cvae.datasets import build_conditioning_and_scalers, get_nlags, make_train_val_ds
from deepRD.noiseSampler.cvaeModels.cvae.rbf import (CVAE_LF_RBF, INTEGRATOR_COND, RAW_MINUS_DX, RBF_COND_TYPE, dx_rbf,
                                          load_lf_rbf)
from deepRD.noiseSampler.cvaeModels.cvae.training import train_cvae
from deepRD.noiseSampler.cvaeModels.cvae.transforms import build_local_frame, to_local
from deepRD.noiseSampler.cvaeSampler import CVAE_LF
from deepRD.potentials import pairBistable

SYSTEM_TYPE = "dimer"


@dataclasses.dataclass
class LFRecipe:
    bench_dir: str                      # benchmark the model trains on (k10: bench_k10_train)
    seed: int                           # trajectory draw + STD training
    dagger_seed_base: int = 900000      # DAgger rollout i uses seed dagger_seed_base + i
    cond_type: str = RBF_COND_TYPE      # *_rbf16: Δx in 16 RBFs (paper LF); otherwise raw conditioning
    n_datasets: int = 200
    zdim: int = 3
    hidden: tuple = (256, 256)
    epochs: int = 50
    batch_size: int = 4096
    learning_rate: float = 1e-3
    beta_max: float = 1.1
    beta_warmup_epochs: int = 10
    window_length: int = 4
    patience: int = 10
    min_delta: float = 1e-3
    num_workers: int = 4
    dagger_rollouts: int = 100
    dagger_steps: int = 2000
    dagger_epochs: int = 20
    dagger_lr: float = 1e-4
    dagger_finetune_seed: int = 900000
    oracle_subsample: int = 50_000
    oracle_seed: int = 42
    aug_cap: int = 200_000

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown LF recipe keys: {sorted(unknown)}")
        d = dict(d)
        if "hidden" in d:
            d["hidden"] = tuple(d["hidden"])
        return cls(**d)

    @property
    def rbf(self):
        return self.cond_type in RAW_MINUS_DX

    @property
    def raw_cond(self):
        """The dataset-builder / integrator conditioning key."""
        return self.cond_type.replace("_rbf16", "")

    def model_class(self):
        return CVAE_LF_RBF if self.rbf else CVAE_LF

    def load(self, checkpoint):
        return load_lf_rbf(checkpoint, zdim=self.zdim, hidden=self.hidden, cond_type=self.cond_type,
                           cls=self.model_class())


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bench_parameters(bench_dir):
    return analysisTools.readParameters(str(Path(bench_dir) / "parameters"))


# ------------------------------------------------------------------------ data

def load_reference_trajectories(bench_dir, n_datasets, total_trajs, seed):
    """``n_datasets`` files drawn without replacement by ``RandomState(seed)``, sorted."""
    rng = np.random.RandomState(seed)
    fnums = np.sort(rng.choice(total_trajs, n_datasets, replace=False))
    dataset = None
    loaded_fnums = []
    base = str(Path(bench_dir)) + "/simMoriZwanzig_"
    for f_num in fnums:
        try:
            ds = torch.Tensor(trajectoryTools.loadTrajectory(base, f_num)).unsqueeze(0)
        except FileNotFoundError:
            continue
        dataset = ds if dataset is None else torch.cat((dataset, ds), dim=0)
        loaded_fnums.append(int(f_num))
    return dataset, loaded_fnums


def flat_reference(recipe):
    """Raw 25-dim conditioning and 6-dim r_next of the seed's training draw (physical units)."""
    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    params = bench_parameters(recipe.bench_dir)
    dataset, _ = load_reference_trajectories(recipe.bench_dir, recipe.n_datasets, int(params["numFiles"]),
                                             recipe.seed)
    q_raw, v_raw, r_raw = dataset[..., 1:4], dataset[..., 4:7], dataset[..., 8:11]
    r_next, c_raw, _, _ = build_conditioning_and_scalers(
        q_raw, v_raw, r_raw, system_type=SYSTEM_TYPE, cond_type=INTEGRATOR_COND, step=1, parameters=params)
    return c_raw.numpy().astype(np.float32), r_next.numpy().astype(np.float32)


class FlatRCWDataset(Dataset):
    def __init__(self, r, c, w=None):
        self.r = r
        self.c = c
        self.w = w if w is not None else torch.ones(r.shape[0], 1)

    def __len__(self):
        return self.r.shape[0]

    def __getitem__(self, idx):
        return self.r[idx], self.c[idx], self.w[idx]


# ------------------------------------------------------------------------- STD

def std_config(recipe, output_dir, total_trajectories, cond_dim):
    return CVAEConfig(
        experiment=ExperimentSection(name=recipe.cond_type, seed=recipe.seed, frame="local"),
        system=SystemSection(system_type="dimer", boxsize=5.0, dt=0.05, step=1),
        data=DataSection(
            conditioning=recipe.cond_type, n_lags=2 if recipe.rbf else get_nlags(recipe.cond_type),
            train_trajectories=recipe.n_datasets, val_fraction=0.2,
            dataset_dir=str(Path(recipe.bench_dir)) + "/", total_trajectories=total_trajectories,
            scaler_type="standard", weights="uniform",
        ),
        model=ModelSection(
            model_type="CVAE_LF", input_dim=6, latent_dim=recipe.zdim, cond_dim=cond_dim,
            hidden_dims=list(recipe.hidden), activation="silu", layer_norm=True, standard_prior=True,
        ),
        training=TrainingSection(
            batch_size=recipe.batch_size, epochs=recipe.epochs, learning_rate=recipe.learning_rate,
            beta_max=recipe.beta_max, beta_warmup_epochs=recipe.beta_warmup_epochs,
            window_length=recipe.window_length, free_bits=0.0, weight_decay=0.0001, grad_clip=1.0,
            early_stopping=True, patience=recipe.patience, min_delta=recipe.min_delta, validate_every=1,
            weights_for_training=True, num_workers=recipe.num_workers,
        ),
        paths=PathsSection(output_root=str(output_dir), checkpoint_name="checkpoint.pt", scaler_name="scalers.pkl"),
    )


def train_std(recipe, output_dir, dev=None):
    """Standard (teacher-forced) training. Writes checkpoint.pt, scalers.pkl, config.yaml."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = bench_parameters(recipe.bench_dir)
    total = int(params["numFiles"])

    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    dev = dev or device()
    print(f"Device: {dev}")

    dataset, fnums = load_reference_trajectories(recipe.bench_dir, recipe.n_datasets, total, recipe.seed)
    loaded = len(fnums)
    print(f"Loaded {loaded} trajectories, shape {tuple(dataset.shape)}")
    np.save(output_dir / "fnums.npy", np.array(fnums))

    q_raw, v_raw, r_raw = dataset[..., 1:4], dataset[..., 4:7], dataset[..., 8:11]
    r_next, c_raw, scaler_r, scaler_c = build_conditioning_and_scalers(
        q_raw, v_raw, r_raw, system_type=SYSTEM_TYPE, cond_type=recipe.raw_cond, step=1, parameters=params)
    if recipe.rbf:   # column 0 (Δx) -> 16 RBFs, scalers refitted on the features
        c_feat = torch.cat([dx_rbf(c_raw[:, 0:1]), c_raw[:, 1:]], dim=-1)
        scaler_c = StandardScaler().fit(c_feat.numpy())
        scaler_r = StandardScaler().fit(r_next.numpy())
    else:
        c_feat = c_raw
    cfg = std_config(recipe, output_dir, total, int(c_feat.shape[-1]))
    r_next_norm = torch.tensor(scaler_r.transform(r_next.numpy()), dtype=torch.float32)
    c_norm = torch.tensor(scaler_c.transform(c_feat.numpy()), dtype=torch.float32)
    joblib.dump({"scaler_r": scaler_r, "scaler_c": scaler_c}, output_dir / "scalers.pkl")

    n_timesteps = dataset.shape[1] // 2
    weights = torch.ones(r_next_norm.shape[0], 1)
    train_ds, val_ds = make_train_val_ds(
        r_next_norm, c_norm, weights, None, n_timesteps=n_timesteps, n_datasets=loaded,
        L=cfg.training.window_length, systemType=SYSTEM_TYPE, conditionedOn=recipe.raw_cond,
    )
    print(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,
                              num_workers=cfg.training.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False,
                            num_workers=cfg.training.num_workers)

    model = recipe.model_class()(zdim=cfg.model.latent_dim, system_type=SYSTEM_TYPE, cond_type=recipe.cond_type,
                                 hidden=tuple(cfg.model.hidden_dims)).to(dev)
    save_config(cfg, output_dir / "config.yaml")

    losses = train_cvae(
        model, train_loader, val_loader=val_loader,
        epochs=cfg.training.epochs, lr=cfg.training.learning_rate, beta_max=cfg.training.beta_max,
        free_bits=cfg.training.free_bits, warmup_epochs=cfg.training.beta_warmup_epochs,
        grad_clip=cfg.training.grad_clip, save_path=str(output_dir / "checkpoint.pt"),
        early_stopping=cfg.training.early_stopping, patience=cfg.training.patience,
        min_delta=cfg.training.min_delta, validate_every=cfg.training.validate_every,
        weights_for_training=cfg.training.weights_for_training, device=str(dev),
    )
    (output_dir / "train_log.yaml").write_text(yaml.safe_dump(
        {k: v for k, v in losses.items() if k not in ("train_total", "train_nll", "train_kl", "val_total", "val_nll", "val_kl")}
        | {"final_train_total": losses["train_total"][-1], "n_epochs_run": len(losses["train_total"])}
    ))
    print(f"Best val loss: {losses.get('best_val_loss')} at epoch {losses.get('best_epoch')}")
    return output_dir


# ---------------------------------------------------------------------- DAgger

FRAME_RANGES = {"closed": (0.4, 0.6), "open": (1.4, 1.6), "co_start": (0.3, 0.6), "oc_start": (1.6, 1.9),
                "inner": (0.4, 0.7), "outer": (1.2, 1.8), "broad": (0.8, 2.0), "any": (0.2, 2.4)}


def _minimal_image_rel(q1, q2, boxsize):
    rel = q2 - q1
    return rel - boxsize * np.round(rel / boxsize)


def _dx_of(q1, q2, boxsize):
    return float(np.linalg.norm(_minimal_image_rel(q1, q2, boxsize)))


def collect_frames(bench_dir, n_needed, boxsize, mode="any", start_file=0, n_total=2500):
    """Benchmark start frames with Δx in the ``mode`` range, about 10 per file."""
    lo, hi = FRAME_RANGES[mode]
    base = str(Path(bench_dir)) + "/simMoriZwanzig_"
    frames = []
    fnum = start_file
    while len(frames) < n_needed and fnum < n_total:
        try:
            traj = trajectoryTools.loadTrajectory(base, fnum)
        except Exception:
            fnum += 1
            continue
        T = traj.shape[0] // 2
        rel = _minimal_image_rel(traj[0::2, 1:4], traj[1::2, 1:4], boxsize)
        dx = np.linalg.norm(rel, axis=-1)
        candidates = np.where((dx >= lo) & (dx <= hi))[0]
        for n in candidates[:: max(1, len(candidates) // 10 or 1)]:
            if n < 1 or n + 20 >= T:
                continue
            frames.append({
                "q1": traj[2 * n, 1:4], "q2": traj[2 * n + 1, 1:4],
                "v1": traj[2 * n, 4:7], "v2": traj[2 * n + 1, 4:7],
                "r1": traj[2 * n, 8:11], "r2": traj[2 * n + 1, 8:11],
                "v1p": traj[2 * (n - 1), 4:7], "v2p": traj[2 * (n - 1) + 1, 4:7],
                "r1p": traj[2 * (n - 1), 8:11], "r2p": traj[2 * (n - 1) + 1, 8:11],
                "fnum": fnum, "n": int(n), "dx": float(dx[n]),
            })
            if len(frames) >= n_needed:
                break
        fnum += 1
    return frames


def initialise_integrator(model, frame, n_steps, params, pair):
    dt, mass = float(params["dt"]), float(params["mass"])
    p1 = deepRD.particle(frame["q1"].copy(), velocity=frame["v1"].copy(), mass=mass)
    p2 = deepRD.particle(frame["q2"].copy(), velocity=frame["v2"].copy(), mass=mass)
    plist = deepRD.particleList([p1, p2])
    integ = langevinNoiseSamplerDimerGlobal(dt, 1, n_steps * dt, float(params["Gamma"]), model,
                                            float(params["KbT"]), float(params["boxsize"]),
                                            params["boundaryType"], 0, INTEGRATOR_COND)
    integ.setPairPotential(pair)
    integ.prepareSimulation(plist)
    plist[0].aux1 = frame["r1"].copy()
    plist[1].aux1 = frame["r2"].copy()
    plist[0].aux2 = frame["r1p"].copy()
    plist[1].aux2 = frame["r2p"].copy()
    plist[0].aux3 = frame["v1p"].copy()
    plist[1].aux3 = frame["v2p"].copy()
    integ.calculateForceField(plist)
    return integ, plist


SNAPSHOT_KEYS = ("dx", "q1", "q2", "v1", "v2", "v1p", "v2p", "r1", "r2", "r1p", "r2p")


def on_policy_states(model, frame, n_steps, seed, params, pair):
    """Roll the model out from a benchmark frame; return the conditioning state before each step."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    integ, plist = initialise_integrator(model, frame, n_steps, params, pair)
    boxsize = float(params["boxsize"])
    log = []
    for _ in range(n_steps):
        log.append(dict(
            dx=_dx_of(plist.positions[0], plist.positions[1], boxsize),
            q1=plist.positions[0].copy(), q2=plist.positions[1].copy(),
            v1=plist.velocities[0].copy(), v2=plist.velocities[1].copy(),
            v1p=plist[0].aux3.copy(), v2p=plist[1].aux3.copy(),
            r1=plist[0].aux1.copy(), r2=plist[1].aux1.copy(),
            r1p=plist[0].aux2.copy(), r2p=plist[1].aux2.copy(),
        ))
        integ.integrateOne(plist)
    return log


def collect_on_policy(model, recipe, work_dir):
    """DAgger phase 2: ``dagger_rollouts`` x ``dagger_steps`` on-policy states."""
    params = bench_parameters(recipe.bench_dir)
    pair = pairBistable(0.5, 0.5, 2)
    frames = collect_frames(recipe.bench_dir, recipe.dagger_rollouts, float(params["boxsize"]), mode="any")
    assert len(frames) == recipe.dagger_rollouts, (len(frames), recipe.dagger_rollouts)
    store = {k: [] for k in SNAPSHOT_KEYS}
    for i, frame in enumerate(frames):
        for entry in on_policy_states(model, frame, recipe.dagger_steps, recipe.dagger_seed_base + i, params, pair):
            for k in SNAPSHOT_KEYS:
                store[k].append(entry[k])
        if (i + 1) % 10 == 0:
            print(f"  rollout {i + 1}/{recipe.dagger_rollouts} done", flush=True)
    arrays = {k: np.array(v) for k, v in store.items()}
    np.savez(Path(work_dir) / "phase2_rollout_snapshots.npz", **arrays)
    dx = arrays["dx"]
    report = {"n_snapshots": len(dx), "dx_mean": float(dx.mean()), "dx_std": float(dx.std()),
              "dx_min": float(dx.min()), "dx_max": float(dx.max())}
    return arrays, report


def conditioning_from_states(arrays):
    """Raw 25-dim local-frame conditioning [Δx, v1, v2, v1p, v2p, r1, r2, r1p, r2p] of the states."""
    t = {k: torch.tensor(arrays[k], dtype=torch.float32) for k in SNAPSHOT_KEYS if k != "dx"}
    dx = torch.tensor(arrays["dx"], dtype=torch.float32).unsqueeze(-1)
    R_n, _ = build_local_frame(t["q1"], t["q2"])
    lab = torch.cat([t["v1"], t["v2"], t["v1p"], t["v2p"], t["r1"], t["r2"], t["r1p"], t["r2p"]], dim=-1)
    return torch.cat([dx, to_local(R_n, lab)], dim=-1)


def oracle_labels(c_query, ref_c, ref_r, scaler_c, n_sub, seed):
    """DAgger phase 3: r_next of the 1-NN reference frame (BallTree on a random subsample)."""
    rng = np.random.default_rng(seed)
    if len(ref_c) > n_sub:
        idx = rng.choice(len(ref_c), n_sub, replace=False)
        ref_c, ref_r = ref_c[idx], ref_r[idx]
    tree = BallTree(scaler_c.transform(ref_c))
    dist, nn_idx = tree.query(scaler_c.transform(c_query), k=1)
    dist = dist[:, 0]
    stats = {"nn_dist_mean": float(dist.mean()), "nn_dist_p95": float(np.percentile(dist, 95)),
             "nn_dist_max": float(dist.max())}
    return ref_r[nn_idx[:, 0]], stats


def finetune(recipe, base_dir, aug_r, aug_c, c_orig, r_orig, output_dir, work_dir, dev=None):
    """DAgger phase 4: fine-tune ``base_dir`` on reference + labelled on-policy states."""
    base_dir, output_dir = Path(base_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = recipe.dagger_finetune_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = dev or device()
    scalers = joblib.load(base_dir / "scalers.pkl")
    scaler_r, scaler_c = scalers["scaler_r"], scalers["scaler_c"]

    n_aug_cap = min(recipe.aug_cap, int(0.5 * len(r_orig)))
    if len(aug_r) > n_aug_cap:
        idx = np.random.default_rng(seed).choice(len(aug_r), n_aug_cap, replace=False)
        aug_r, aug_c = aug_r[idx], aug_c[idx]
    print(f"Original flat: {len(r_orig)}, augmented used: {len(aug_r)} (cap {n_aug_cap})")

    r_all = np.concatenate([r_orig, aug_r], axis=0).astype(np.float32)
    c_all = np.concatenate([c_orig, aug_c], axis=0).astype(np.float32)
    if recipe.rbf:
        c_all_t = torch.tensor(c_all, dtype=torch.float32)
        c_feat = torch.cat([dx_rbf(c_all_t[:, 0:1]), c_all_t[:, 1:]], dim=-1).numpy()
    else:
        c_feat = c_all
    r_norm = torch.tensor(scaler_r.transform(r_all), dtype=torch.float32)
    c_norm = torch.tensor(scaler_c.transform(c_feat), dtype=torch.float32)

    n = r_norm.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    split = int(0.8 * n)
    tr, va = perm[:split], perm[split:]
    train_loader = DataLoader(FlatRCWDataset(r_norm[tr], c_norm[tr]), batch_size=recipe.batch_size,
                              shuffle=True, num_workers=recipe.num_workers, pin_memory=True)
    val_loader = DataLoader(FlatRCWDataset(r_norm[va], c_norm[va]), batch_size=recipe.batch_size,
                            shuffle=False, num_workers=recipe.num_workers)

    model = recipe.load(base_dir / "checkpoint.pt").to(dev)
    model.train()
    ckpt_path = output_dir / "checkpoint.pt"
    losses = train_cvae(
        model, train_loader, val_loader=val_loader,
        epochs=recipe.dagger_epochs, lr=recipe.dagger_lr, beta_max=recipe.beta_max, free_bits=0.0,
        warmup_epochs=1, grad_clip=1.0, save_path=str(ckpt_path),
        early_stopping=False, patience=recipe.dagger_epochs, min_delta=0.0, validate_every=1,
        weights_for_training=True, device=str(dev),
    )
    # train_cvae with a val loader and no early stopping does not save: save the last epoch
    torch.save({"epoch": recipe.dagger_epochs, "model_state": model.state_dict(), "beta": recipe.beta_max},
               ckpt_path)
    joblib.dump(scalers, output_dir / "scalers.pkl")
    np.save(Path(work_dir) / "r_next_flat.npy", r_all)
    np.save(Path(work_dir) / "c_flat.npy", c_all)
    (output_dir / "dagger_finetune_log.yaml").write_text(yaml.safe_dump({
        "base_dir": str(base_dir), "n_epochs": recipe.dagger_epochs, "lr": recipe.dagger_lr,
        "n_original": int(len(r_orig)), "n_augmented_used": int(len(aug_r)),
        "final_train_total": float(losses["train_total"][-1]),
        "final_val_total": float(losses["val_total"][-1]) if losses.get("val_total") else None,
    }))
    return output_dir


def dagger_iteration(recipe, base_dir, output_dir, work_dir, dev=None):
    """One DAgger iteration from ``base_dir`` (STD) into ``output_dir`` (DAG1)."""
    base_dir, output_dir, work_dir = Path(base_dir), Path(output_dir), Path(work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    dev = dev or device()
    if recipe.raw_cond != INTEGRATOR_COND:
        raise ValueError(f"DAgger is implemented for {INTEGRATOR_COND}(_rbf16), not {recipe.cond_type}")
    c_orig, r_orig = flat_reference(recipe)
    model = recipe.load(base_dir / "checkpoint.pt").to(dev)
    arrays, dx_report = collect_on_policy(model, recipe, work_dir)
    c_query = conditioning_from_states(arrays).numpy()
    # oracle metric: RBF model -> scaler refitted on the raw reference; raw model -> its own scaler
    oracle_scaler = (StandardScaler().fit(c_orig) if recipe.rbf
                     else joblib.load(base_dir / "scalers.pkl")["scaler_c"])
    matched_r, nn_stats = oracle_labels(c_query, c_orig, r_orig, oracle_scaler,
                                        recipe.oracle_subsample, recipe.oracle_seed)
    np.save(work_dir / "aug_c_phys.npy", c_query)
    np.save(work_dir / "aug_r_phys.npy", matched_r)
    (output_dir / "phase23_report.txt").write_text(
        f"=== RBF DAgger iter1 ===\n"
        f"Phase 2: n_snapshots={dx_report['n_snapshots']}, dx_mean={dx_report['dx_mean']:.4f}, "
        f"dx_std={dx_report['dx_std']:.4f}, dx_range=[{dx_report['dx_min']:.3f},{dx_report['dx_max']:.3f}]\n"
        f"Phase 3: mean_dist={nn_stats['nn_dist_mean']:.4f}, p95_dist={nn_stats['nn_dist_p95']:.4f}, "
        f"max_dist={nn_stats['nn_dist_max']:.4f}\n")
    return finetune(recipe, base_dir, matched_r, c_query, c_orig, r_orig, output_dir, work_dir, dev)


def train_lf(recipe, out_dir, work_dir, skip_std=False, dagger=True, provenance=None):
    """STD -> DAG1 into ``out_dir/{STD,DAG1}``; large DAgger arrays go to ``work_dir``."""
    out_dir = Path(out_dir)
    std_dir, dag_dir = out_dir / "STD", out_dir / "DAG1"
    std_dir.mkdir(parents=True, exist_ok=True)
    prov = {"recipe": dataclasses.asdict(recipe), "module": __name__, **(provenance or {})}
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    t0 = time.time()
    if not skip_std:
        train_std(recipe, std_dir)
    t1 = time.time()
    if dagger:
        dagger_iteration(recipe, std_dir, dag_dir, work_dir)
    t2 = time.time()
    (out_dir / "timing.json").write_text(json.dumps({"train_s": t1 - t0, "dagger_s": t2 - t1}))
    return std_dir, dag_dir
