"""
Benchmark-vs-model comparison of reduced dimer rollouts, with uncertainties (the
paper's Table I and the statements around it).

Per data set: first-passage times CO/OC (core-set entry-to-arrival, margin 0.3; model
rollouts cut into 2400 ns segments, benchmark from the uncut 2400 ns reference), their
means +- SEM, medians, KS and W1 distances to the benchmark with the 95 % KS noise floor,
k = mu_OC / mu_CO, the bond-length and axial-velocity marginals, P(closed), integrated
ACF times on 400 ns blocks, and the lag-one autocorrelation a of the bond-parallel
relative r.

Uncertainties:
  SEM      naive standard error of the mean FPT (as in Table I)
  boot     trajectory bootstrap (whole trajectories resampled, 400 draws); the honest
           within-rollout error, since passages within a trajectory are correlated
  KS floor 95th percentile of KS(benchmark resampled at the model's N, full benchmark)
  seed     sd over the LF training seeds (labels starting with "LF ")

Promoted from ``tests/dimer_dt0005/compare_paper_k10.py`` (2026-12-08); the random
stream (one ``default_rng(0)`` consumed benchmark first, then the models in order) is
kept, so the stored ``compare_paper_k10.json`` is reproduced exactly.
"""
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

import deepRD.tools.analysisTools as analysisTools
from deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags import compute_dx_dvx, entry_to_arrival_fpt, load_trajectories

DIMER_X0, DIMER_RAD, MARGIN = 0.5, 0.5, 0.3
DIMER_LO, DIMER_HI = DIMER_X0 + MARGIN, DIMER_X0 + 2 * DIMER_RAD - MARGIN
BOXSIZE = 5.0


def segment(a, steps):
    """(n, T) -> (n * floor(T/steps), steps); trailing remainder dropped."""
    a = np.asarray(a)
    n_win = a.shape[1] // steps
    if n_win < 1:
        return a[:, : a.shape[1]]
    return a[:, : n_win * steps].reshape(-1, steps)


def dimer_series(directory, prefix="simMoriZwanzigReduced_", n_trajs=None):
    """Bond length and axial relative velocity, (n_traj, T) float32 each, and the time step."""
    directory = Path(directory)
    p = analysisTools.readParameters(str(directory / "parameters"))
    dt = float(p["dt"]) * int(p.get("stride", 1))
    n = int(n_trajs or p["numFiles"])
    q, v, _ = load_trajectories(str(directory / prefix), n, max_scan=max(2500, n), verbose=False)
    dx, dvx = compute_dx_dvx(q, v, boxsize=BOXSIZE)
    return np.asarray(dx.detach().cpu()), np.asarray(dvx.detach().cpu()), dt


class Comparison:
    """Estimators on one output grid ``dt`` (ACF lag 70 ns, blocks 400 ns, FPT segments 2400 ns)."""

    def __init__(self, dt=0.05, acf_lag_ns=70.0, block_ns=400.0, segment_ns=2400.0, nboot=400, seed=0):
        self.dt = dt
        self.lag, self.block = int(acf_lag_ns / dt), int(block_ns / dt)
        self.seg = int(round(segment_ns / dt))
        self.nboot = nboot
        self.rng = np.random.default_rng(seed)

    def block_autocov(self, x):
        """x (traj, T) -> per-trajectory summed autocovariance (traj, lag) about the global mean."""
        mu = float(x.mean())
        L = min(self.block, x.shape[1])     # benchmark windows are one block each
        n_b = x.shape[1] // L
        out = np.zeros((x.shape[0], self.lag))
        for i, row in enumerate(x):
            for b in range(n_b):
                y = row[b * L:(b + 1) * L] - mu
                f = np.fft.rfft(y, n=2 * L)
                out[i] += np.fft.irfft(f * np.conj(f), n=2 * L)[:self.lag] / np.arange(L, L - self.lag, -1)
        return out

    def tau0(self, acc):
        a = acc / acc[0]
        z = np.argmax(a <= 0) if np.any(a <= 0) else len(a)
        return float(np.trapezoid(a[:z], dx=self.dt)), a

    def fpt_by_traj(self, dx, seg_len):
        """dx (traj, T) -> per trajectory {CO, OC} FPT arrays over segments of seg_len."""
        out = []
        for row in dx:
            seg = segment(row[None], seg_len) if row.shape[0] > seg_len else row[None]
            out.append({d: np.asarray(entry_to_arrival_fpt(seg, DIMER_LO, DIMER_HI, d, self.dt))
                        for d in ("CO", "OC")})
        return out

    @staticmethod
    def r_lag1(prefix, n=20):
        """Lag-one autocorrelation of the bond-parallel relative r, (r2 - r1).e in the frame at t."""
        num = den = 0.0
        xs = []
        for i in range(n):
            with h5py.File(f"{prefix}{i:04d}.h5", "r") as h:
                key = "trajectory" if "trajectory" in h else "msmrd_data"
                x = np.asarray(h[key][:])
            q = x[:, 1:4].reshape(-1, 2, 3)
            r = x[:, -3:].reshape(-1, 2, 3)
            e = q[:, 1] - q[:, 0]
            e -= BOXSIZE * np.round(e / BOXSIZE)
            e /= np.linalg.norm(e, axis=-1, keepdims=True)
            xs.append(((r[:, 1] - r[:, 0]) * e).sum(-1))
        m = np.concatenate(xs).mean()
        for s in xs:
            s = s - m
            num += float((s[:-1] * s[1:]).sum())
            den += float((s * s).sum())
        return num / den

    def analyse(self, pos, vel, fpt_traj, ref=None, bench=None, prefix=None):
        rng = self.rng
        n = pos.shape[0]
        acc_x, acc_v = self.block_autocov(pos), self.block_autocov(vel)
        tx, ax = self.tau0(acc_x.sum(0))
        tv, av = self.tau0(acc_v.sum(0))
        co = np.concatenate([f["CO"] for f in fpt_traj])
        oc = np.concatenate([f["OC"] for f in fpt_traj])
        pcl_t = (pos < 1.0).mean(1)
        o = {"n_traj": n, "dx_mean": float(pos.mean()), "dx_std": float(pos.std()), "dvx_std": float(vel.std()),
             "P_closed": float(pcl_t.mean()), "tau_dx": tx, "tau_dvx": tv,
             "mu_CO": float(co.mean()), "sem_CO": float(co.std(ddof=1) / np.sqrt(len(co))), "N_CO": len(co),
             "mu_OC": float(oc.mean()), "sem_OC": float(oc.std(ddof=1) / np.sqrt(len(oc))), "N_OC": len(oc),
             "med_CO": float(np.median(co)), "med_OC": float(np.median(oc))}
        o["k"] = o["mu_OC"] / o["mu_CO"]
        o["sem_k"] = o["k"] * np.hypot(o["sem_CO"] / o["mu_CO"], o["sem_OC"] / o["mu_OC"])
        bs = {key: [] for key in ("mu_CO", "mu_OC", "k", "tau_dx", "tau_dvx", "P_closed")}
        for _ in range(self.nboot):
            idx = rng.integers(0, n, n)
            nf = len(fpt_traj)              # benchmark: 417 uncut trajectories != 2500 ACF windows
            jdx = idx if nf == n else rng.integers(0, nf, nf)
            c = np.concatenate([fpt_traj[i]["CO"] for i in jdx])
            d = np.concatenate([fpt_traj[i]["OC"] for i in jdx])
            bs["mu_CO"].append(c.mean())
            bs["mu_OC"].append(d.mean())
            bs["k"].append(d.mean() / c.mean())
            bs["tau_dx"].append(self.tau0(acc_x[idx].sum(0))[0])
            bs["tau_dvx"].append(self.tau0(acc_v[idx].sum(0))[0])
            bs["P_closed"].append(pcl_t[idx].mean())
        for key, v in bs.items():
            o[f"boot_{key}"] = float(np.std(v, ddof=1))
        o["_acf"] = (ax, av)
        if ref is not None:
            o["KS_CO"] = float(ks_2samp(ref["CO"], co).statistic)
            o["KS_OC"] = float(ks_2samp(ref["OC"], oc).statistic)
            o["W1_CO"] = float(wasserstein_distance(ref["CO"], co))
            o["W1_OC"] = float(wasserstein_distance(ref["OC"], oc))
            for d, N in (("CO", len(co)), ("OC", len(oc))):
                null = [ks_2samp(ref[d], rng.choice(ref[d], N)).statistic for _ in range(200)]
                o[f"KSfloor_{d}"] = float(np.percentile(null, 95))
            bp, bv = bench
            o["W1_dx"], o["KS_dx"] = float(wasserstein_distance(bp, pos.ravel())), float(ks_2samp(bp, pos.ravel()).statistic)
            o["W1_dvx"], o["KS_dvx"] = float(wasserstein_distance(bv, vel.ravel())), float(ks_2samp(bv, vel.ravel()).statistic)
        if prefix is not None:
            o["a_r"] = self.r_lag1(prefix)
        return o


def compare(bench_dir, uncut_dir, models, dt=0.05, verbose=True):
    """Benchmark (scoring windows ``bench_dir`` + uncut FPT reference ``uncut_dir``) vs
    ``models`` = [(label, rollout_dir), ...]. Returns {"models": {...}, "lf_seed_sd": {...}}."""
    C = Comparison(dt=dt)
    bpos, bvel, bdt = dimer_series(bench_dir, prefix="simMoriZwanzig_")
    assert abs(bdt - dt) < 1e-12, (bench_dir, bdt)
    dxu = np.load(Path(uncut_dir) / "dx_uncut.npy")
    bfpt = C.fpt_by_traj(dxu, dxu.shape[1] + 1)          # uncut: one segment per trajectory
    ref = {d: np.concatenate([f[d] for f in bfpt]) for d in ("CO", "OC")}
    res = {"benchmark": C.analyse(bpos, bvel, bfpt, prefix=str(Path(bench_dir) / "simMoriZwanzig_"))}
    for name, d in models:
        d = Path(d)
        pos, vel, mdt = dimer_series(d)
        assert abs(mdt - dt) < 1e-12, (d, mdt)
        res[name] = C.analyse(pos, vel, C.fpt_by_traj(pos, C.seg), ref, (bpos.ravel(), bvel.ravel()),
                              prefix=str(d / "simMoriZwanzigReduced_"))
        if verbose:
            print(f"  {name}: done", flush=True)
    B = res["benchmark"]
    for name, o in res.items():
        if name == "benchmark":
            continue
        o["rmse_acf_dx"] = float(np.sqrt(np.mean((o["_acf"][0] - B["_acf"][0]) ** 2)))
        o["rmse_acf_dvx"] = float(np.sqrt(np.mean((o["_acf"][1] - B["_acf"][1]) ** 2)))
        for key in ("mu_CO", "mu_OC", "k", "tau_dx", "tau_dvx", "dvx_std", "dx_std"):
            o[f"rel_{key}"] = o[key] / B[key] - 1
    lf = [o for n, o in res.items() if n.startswith("LF ")]
    seed = ({key: float(np.std([o[key] for o in lf], ddof=1)) for key in ("mu_CO", "mu_OC", "k", "tau_dx", "P_closed")}
            if len(lf) > 1 else {})
    for o in res.values():
        o.pop("_acf")
    return {"models": res, "lf_seed_sd": seed}


def format_table(result, columns=None):
    """Plain-text table of a ``compare`` result."""
    res, seed = result["models"], result["lf_seed_sd"]
    cols = [c for c in (columns or res) if c in res]
    L = ["Benchmark vs reduced models. Rel. errors vs benchmark in brackets. +-SEM = naive; "
         "[boot] = trajectory-bootstrap sd.", ""]

    def row(label, f):
        L.append(f"{label:24s}" + "".join(f"{f(res[c]):>24s}" for c in cols))
    L.append(f"{'':24s}" + "".join(f"{c:>24s}" for c in cols))
    rel = lambda o, k: "" if f"rel_{k}" not in o else f" ({o[f'rel_{k}']:+.1%})"  # noqa: E731
    row("mu_CO [ns] +-SEM", lambda o: f"{o['mu_CO']:.2f}+-{o['sem_CO']:.2f}{rel(o, 'mu_CO')}")
    row("  [boot sd]", lambda o: f"{o['boot_mu_CO']:.2f}")
    row("mu_OC [ns] +-SEM", lambda o: f"{o['mu_OC']:.1f}+-{o['sem_OC']:.1f}{rel(o, 'mu_OC')}")
    row("  [boot sd]", lambda o: f"{o['boot_mu_OC']:.1f}")
    row("median CO / OC [ns]", lambda o: f"{o['med_CO']:.2f} / {o['med_OC']:.1f}")
    row("N CO / OC", lambda o: f"{o['N_CO']} / {o['N_OC']}")
    row("KS CO (95% floor)", lambda o: "--" if "KS_CO" not in o else f"{o['KS_CO']:.3f} ({o['KSfloor_CO']:.3f})")
    row("KS OC (95% floor)", lambda o: "--" if "KS_OC" not in o else f"{o['KS_OC']:.3f} ({o['KSfloor_OC']:.3f})")
    row("W1 CO / OC [ns]", lambda o: "--" if "W1_CO" not in o else f"{o['W1_CO']:.2f} / {o['W1_OC']:.2f}")
    row("k = mu_OC/mu_CO +-SEM", lambda o: f"{o['k']:.2f}+-{o['sem_k']:.2f}{rel(o, 'k')}")
    row("  [boot sd]", lambda o: f"{o['boot_k']:.2f}")
    row("<dx> [nm]", lambda o: f"{o['dx_mean']:.4f}")
    row("sigma(dx) [nm]", lambda o: f"{o['dx_std']:.4f}{rel(o, 'dx_std')}")
    row("sigma(dvx)", lambda o: f"{o['dvx_std']:.5f}{rel(o, 'dvx_std')}")
    row("P(closed) [boot]", lambda o: f"{o['P_closed']:.3f} [{o['boot_P_closed']:.3f}]")
    row("W1 / KS (dx)", lambda o: "--" if "W1_dx" not in o else f"{o['W1_dx']:.4f} / {o['KS_dx']:.4f}")
    row("W1 / KS (dvx)", lambda o: "--" if "W1_dvx" not in o else f"{o['W1_dvx']:.4f} / {o['KS_dvx']:.4f}")
    row("tau_int dx [ns] [boot]", lambda o: f"{o['tau_dx']:.2f} [{o['boot_tau_dx']:.2f}]{rel(o, 'tau_dx')}")
    row("tau_int dvx [ns] [boot]", lambda o: f"{o['tau_dvx']:.3f} [{o['boot_tau_dvx']:.3f}]{rel(o, 'tau_dvx')}")
    row("ACF RMSE dx / dvx", lambda o: "--" if "rmse_acf_dx" not in o else f"{o['rmse_acf_dx']:.4f} / {o['rmse_acf_dvx']:.4f}")
    row("a (r lag-1) / 1/(1-a)", lambda o: f"{o['a_r']:.3f} / {1 / (1 - o['a_r']):.2f}")
    if seed:
        n_lf = sum(1 for n in res if n.startswith("LF "))
        L += ["", f"LF training-seed sd ({n_lf} seeds): mu_CO {seed['mu_CO']:.2f} ns, mu_OC {seed['mu_OC']:.1f} ns, "
              f"k {seed['k']:.2f}, tau_dx {seed['tau_dx']:.2f} ns, P_closed {seed['P_closed']:.3f}"]
    return "\n".join(L) + "\n"
