import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Building blocks for MLPs and output heads for noise samplers.
"""

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(128,128)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.LayerNorm(h)]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

def reparam(mu, logvar, Tz=1.0):
    """
    Reparameterization for a diagonal Gaussian with parameters (mu, logvar).
    logvar = log(variance), so std = exp(0.5 * logvar).
    """
    eps = torch.randn_like(mu)
    return mu + eps * torch.exp(0.5 * logvar) * Tz

def softplus_floor(x, floor):
    # smooth lower bound: >= floor, with gradient
    return floor + F.softplus(x - floor)  # log(1 + exp(x - floor)) + floor

def sigmoid_box(x, lo, hi, temp=1.0):
    return lo + (hi - lo) * torch.sigmoid(temp * x)

class DiagGaussianHead(nn.Module):
    """Outputs (mu, log_sigma) for R^3."""
    def __init__(self, in_dim, out_dim, hidden=(128,128)):
        super().__init__()
        assert out_dim % 2 == 0, "out_dim must be even: 2 * D"
        self.D = out_dim//2
        self.mlp = MLP(in_dim, out_dim, hidden=hidden)
    def forward(self, x):
        out = self.mlp(x)
        mu, log_sigma = out[..., :self.D], out[..., self.D:]
        return mu, log_sigma

class DeterministicHead(nn.Module):
    """
    Deterministic output head:
        c -> r_next_pred
    """
    def __init__(self, in_dim, out_dim, hidden=(128, 128)):
        super().__init__()
        self.mlp = MLP(in_dim, out_dim, hidden=hidden)

    def forward(self, x):
        return self.mlp(x)
