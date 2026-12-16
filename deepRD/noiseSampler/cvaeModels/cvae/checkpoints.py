"""Load a trained CVAE run directory (config.yaml, checkpoint, scalers) as a ready sampler."""
import pickle
from pathlib import Path

import torch

from .config import build_model_from_config, load_config


def load_run(run_dir, map_location="cpu"):
    run_dir = Path(run_dir)

    config = load_config(run_dir / "config.yaml")

    scaler_path = run_dir / config.paths.scaler_name
    try:
        with open(scaler_path, "rb") as f:
            scalers = pickle.load(f)
    except Exception:
        import joblib
        scalers = joblib.load(scaler_path)

    model = build_model_from_config(config)
    checkpoint = torch.load(run_dir / config.paths.checkpoint_name, map_location=map_location, weights_only=True)
    state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.attach_normalizers(**scalers)
    model.eval()

    return config, model, scalers
