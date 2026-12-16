"""
EQ model training: the ``deep4`` E3-equivariant dimer CVAE (E3DimerCVAE) from one seed.

``train_eq`` loads the frozen recipe ``configs/deep4.yaml`` (irreps 32x0e + 16x1o + 8x2e,
dqpipimririm conditioning, 4 decoder layers, 200 training trajectories, 50 epochs),
varies only the seed and the data paths, and writes a run directory with
``config.yaml``, ``checkpoint.pt`` and ``e3_normalizer.json`` (plus ``final.pt`` and
``history.json``). The paper model is seed 302 on ``bench_k10_train`` with a pool of 800
trajectories (``configs/eq.yaml``; ``train.py --config eq.yaml`` calls this).

``set_seed(seed)`` seeds Python/NumPy/torch; the training draw (``np.random.choice`` on
the seeded global RNG) and the train/val split are then fixed by the seed. GPU kernel
reductions are not bitwise deterministic, so retraining reproduces the model
statistically; the archived ``checkpoint.pt`` is the paper model.
"""
import json
from functools import partial
from pathlib import Path

import torch
from e3nn import o3
from torch.utils.data import DataLoader

from deepRD.noiseSampler.cvaeModels.cvae.config import build_model_from_config_e3, load_config, save_config
from deepRD.noiseSampler.cvaeModels.cvae.datasets import extract_vars, load_datasets
from deepRD.noiseSampler.cvaeModels.e3cvae.diagnostics import set_seed, split_by_trajectory
from deepRD.noiseSampler.cvaeModels.e3cvae.normalization import E3VectorNormalizer
from deepRD.noiseSampler.cvaeModels.e3cvae.tools import (
    DimerE3Dataset, append_z_to_decoder_features, collate_dimer_e3_graphs, construct_dqpipimririm_tensors,
    rotate_batch_vectors)
from deepRD.noiseSampler.cvaeModels.e3cvae.training import move_graph_batch_to_device, train_e3_cvae

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "deep4.yaml"


@torch.no_grad()
def equivariance_diagnostics(model, batch):
    """
    Return max/relative errors for one decoder and encoder rotation check.
    """
    model.eval()
    R = o3.rand_matrix(device=batch["edge_vec"].device)
    n_dec_vecs = 6 if model.lag2 else 4
    n_enc_vecs = 7 if model.lag2 else 5
    batch_rot = rotate_batch_vectors(
        batch, R,
        irreps_dec_base=f"{n_dec_vecs}x1o + {n_dec_vecs}x0e",
        irreps_enc=f"{n_enc_vecs}x1o + {n_enc_vecs}x0e",
    )

    z = torch.randn(
        batch["num_graphs"],
        model.zdim,
        device=batch["edge_vec"].device,
        dtype=batch["edge_vec"].dtype,
    )
    z_node = z.repeat_interleave(2, dim=0)

    h_dec = append_z_to_decoder_features(batch["h_dec_base"], z_node)
    h_dec_rot = append_z_to_decoder_features(batch_rot["h_dec_base"], z_node)
    mu, log_sigma = model.decoder(h_dec, batch["edge_index"], batch["edge_vec"], batch["edge_radial"])
    mu_rot, log_sigma_rot = model.decoder(
        h_dec_rot,
        batch_rot["edge_index"],
        batch_rot["edge_vec"],
        batch_rot["edge_radial"],
    )
    expected_mu_rot = mu @ R.T

    z_mu, z_logvar = model.encoder(
        batch["h_enc"],
        batch["edge_index"],
        batch["edge_vec"],
        batch["edge_radial"],
        batch["batch_index"],
    )
    z_mu_rot, z_logvar_rot = model.encoder(
        batch_rot["h_enc"],
        batch_rot["edge_index"],
        batch_rot["edge_vec"],
        batch_rot["edge_radial"],
        batch_rot["batch_index"],
    )

    return {
        "decoder_mu_rel_error": (
            (mu_rot - expected_mu_rot).norm() / (expected_mu_rot.norm() + 1e-12)
        ).item(),
        "decoder_mu_max_error": (mu_rot - expected_mu_rot).abs().max().item(),
        "decoder_log_sigma_max_error": (log_sigma_rot - log_sigma).abs().max().item(),
        "encoder_z_mu_max_error": (z_mu_rot - z_mu).abs().max().item(),
        "encoder_z_logvar_max_error": (z_logvar_rot - z_logvar).abs().max().item(),
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def train_eq(seed, out, dataset_dir=None, total_trajectories=None, device="cuda", config=DEFAULT_CONFIG,
             epochs=None, n_trajectories=None):
    """Train the deep4 recipe with ``seed`` into the run directory ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    cfg = load_config(config)
    cfg.experiment.seed = seed
    if epochs is not None:
        cfg.training.epochs = epochs
    if n_trajectories is not None:
        cfg.data.train_trajectories = n_trajectories
    if dataset_dir is not None:
        cfg.data.dataset_dir = str(Path(dataset_dir)) + "/"
    if total_trajectories is not None:
        cfg.data.total_trajectories = total_trajectories
    cfg.paths.output_root = str(out)
    save_config(cfg, out / "config.yaml")

    epochs = cfg.training.epochs
    n_traj = cfg.data.train_trajectories
    print(f"[train] seed={seed} model={cfg.model.model_type} "
          f"irreps='{cfg.model.hidden_irreps}' n_dec_layers={cfg.model.n_dec_layers} "
          f"epochs={epochs} train_trajectories={n_traj}", flush=True)

    # Deterministic (seeded) data subset + trajectory split -- same as flagship.
    raw, _ = load_datasets(cfg.data.dataset_dir, n_datasets=n_traj,
                           n_total=cfg.data.total_trajectories, trajtype="bench")
    q, v, r = extract_vars(raw)
    lag2 = getattr(cfg.model, "lag2", False)
    structured = construct_dqpipimririm_tensors(q, v, r, lag2=lag2)
    tr_s, va_s = split_by_trajectory(structured, cfg.data.val_fraction)

    norm = E3VectorNormalizer.fit(tr_s)
    norm.save_json(out / cfg.paths.scaler_name)
    tr_s = norm.transform(tr_s)
    va_s = norm.transform(va_s)

    collate = partial(collate_dimer_e3_graphs, boxsize=cfg.system.boxsize)
    pin = device.startswith("cuda")
    tl = DataLoader(DimerE3Dataset(tr_s, flatten=True, lag2=lag2),
                    batch_size=cfg.training.batch_size, shuffle=True, num_workers=4,
                    collate_fn=collate, pin_memory=pin)
    vl = DataLoader(DimerE3Dataset(va_s, flatten=True, lag2=lag2),
                    batch_size=cfg.training.batch_size, shuffle=False, num_workers=4,
                    collate_fn=collate)

    model = build_model_from_config_e3(cfg).to(device)
    hist = train_e3_cvae(
        model, tl, val_loader=vl, epochs=epochs, lr=cfg.training.learning_rate,
        beta_max=cfg.training.beta_max, warmup_epochs=cfg.training.beta_warmup_epochs,
        grad_clip=cfg.training.grad_clip, weight_decay=cfg.training.weight_decay,
        save_path=out / "checkpoint.pt", early_stopping=cfg.training.early_stopping,
        patience=cfg.training.patience, min_delta=cfg.training.min_delta,
        validate_every=cfg.training.validate_every, device=device,
        free_bits=getattr(cfg.training, "free_bits", 0.0))

    ckpt = out / cfg.paths.checkpoint_name          # loader needs a weights-only checkpoint
    if not ckpt.exists():
        torch.save({"model_state": model.state_dict()}, ckpt)
    eq = equivariance_diagnostics(
        model, move_graph_batch_to_device(next(iter(vl)), device))
    write_json(out / "history.json", hist)
    torch.save({"model_state": model.state_dict(), "config": cfg, "history": hist,
                "normalizer": norm.state_dict(), "equivariance": eq}, out / "final.pt")
    print(f"[train] DONE -> {out}  best_val={hist.get('best_val_loss')} "
          f"best_epoch={hist.get('best_epoch')} equiv_err={eq}", flush=True)

