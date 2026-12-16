"""
Fluctuation-dissipation balance measured directly on rollout or benchmark files (the
paper's Table II). Model-free: only (t, q, v, r) are read.

Per channel, in the bond frame e^n at step n:
  rel_par  (v1 - v2).e    vs (r1 - r2).e      (the axial relative velocity Delta v_x)
  rel_perp (v1 - v2)_perp vs (r1 - r2)_perp
  com       v1 + v2       vs  r1 + r2         (pair forces cancel)

  fluctuation  Var(r^{n+1})
  dissipation  b = Cov(v^n, r^{n+1}) / Var(v^n)   (b < 0: friction carried by r)
  temperature  Var(v^n)

Stationarity of v^{n+1} = a v^n + F + r^{n+1}, with r^{n+1} = b v^n + xi and
Cov(v^n, xi) = 0, gives Var(v) (1 - a^2 - 2ab) = Var(r) + [force terms]. The force terms
vanish identically in the com channel, so there Var(v) = Var(r) / (1 - a^2 - 2ab)
exactly: the stationary temperature depends only on the ratio of fluctuation to
dissipation of the sampled increment.

r^{n+1} is recomputed as the ABOBA residual of (q, v), i.e. the increment the integrator
actually applied, including any Fix-A term. Standard errors are jackknife over files.
Promoted from ``tests/fd_balance/{fd_balance,fd_table}.py`` (2026-12-08).
"""
import numpy as np
import h5py

GAMMA, MASS, DT, BOX = 0.3, 54.0, 0.05, 5.0
X0, RAD, SCALE = 0.5, 0.5, 2.0
CH = ("rel_par", "rel_perp", "com")


def friction_factor(gamma=GAMMA, mass=MASS, dt=DT):
    """a = exp(-gamma dt / m), the ABOBA velocity damping per step."""
    return np.exp(-gamma / mass * dt)


A = friction_factor()


def load(path, dt=DT):
    with h5py.File(path, "r") as h:
        key = "trajectory" if "trajectory" in h else "msmrd_data"
        d = h[key][:]
    rc = slice(7, 10) if key == "trajectory" else slice(8, 11)
    T = len(d) // 2
    t = d[::2, 0]
    q = d[:, 1:4].reshape(T, 2, 3)
    v = d[:, 4:7].reshape(T, 2, 3)
    r = d[:, rc].reshape(T, 2, 3)
    # keep only the contiguous dt-spaced part (rollouts: frame 0 -> frame 1 spans the equilibration)
    ok = np.where(np.abs(np.diff(t) - dt) > 1e-6)[0]
    s0 = ok[-1] + 1 if len(ok) else 0
    return q[s0:], v[s0:], r[s0:]


def mi(x):
    return x - BOX * np.round(x / BOX)


def grad1(q1, q2):
    rel = mi(q1 - q2)
    d = np.linalg.norm(rel, axis=-1, keepdims=True)
    arg = (d - (X0 + RAD)) / RAD
    dUdd = -4.0 * SCALE * (1 - arg ** 2) * arg / RAD
    return dUdd * rel / d


def residual(q, v, a=A, dt=DT, mass=MASS):
    """r^{n+1} = v^{n+1} - a v^n + dt/(2M)(1+a) grad U(x^n + v^n dt/2)."""
    qh = q[:-1] + v[:-1] * dt / 2
    g1 = grad1(qh[:, 0], qh[:, 1])
    g = np.stack([g1, -g1], 1)
    return v[1:] - a * v[:-1] + dt / (2 * mass) * (1 + a) * g


def chans(q, v, rnext):
    """q, v at step n; rnext = r^{n+1}. Frame from q^n."""
    e = mi(q[:, 1] - q[:, 0])
    e /= np.linalg.norm(e, axis=-1, keepdims=True)
    dv, dr = v[:, 0] - v[:, 1], rnext[:, 0] - rnext[:, 1]
    dvp, drp = np.sum(dv * e, -1), np.sum(dr * e, -1)
    dvq, drq = dv - dvp[:, None] * e, dr - drp[:, None] * e
    sv, sr = v[:, 0] + v[:, 1], rnext[:, 0] + rnext[:, 1]
    return {"rel_par": (dvp, drp), "rel_perp": (dvq.ravel(), drq.ravel()), "com": (sv.ravel(), sr.ravel())}


def sums(x, y):
    return np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum(), (y * y).sum()])


def finish(S, a=A):
    n, sx, sy, sxx, sxy, syy = S
    mx, my = sx / n, sy / n
    vx, cxy, vy = sxx / n - mx ** 2, sxy / n - mx * my, syy / n - my ** 2
    b = cxy / vx
    pred = vy / (1 - a ** 2 - 2 * a * b)
    return {"var_v": vx, "var_r": vy, "b": b, "var_v_pred": pred, "n": n}


def analyse(files, check=True):
    """Per-channel fluctuation, dissipation, temperature (+ jackknife SE) over ``files``."""
    per = []
    chk = None
    for i, f in enumerate(files):
        q, v, r = load(f)
        rr = residual(q, v)
        if check and i == 0:
            d_same = np.abs(rr - r[1:]).max()       # stored r at frame n+1 = increment n -> n+1 ?
            d_shift = np.abs(rr[1:] - r[1:-1]).max()
            chk = {"max|res-r_stored(n+1)|": float(d_same), "max|res-r_stored(n)|": float(d_shift),
                   "r_scale": float(np.abs(r).std())}
        c = chans(q[:-1], v[:-1], rr)
        per.append({k: sums(*c[k]) for k in CH})
    tot = {k: sum(p[k] for p in per) for k in CH}
    out = {k: finish(tot[k]) for k in CH}
    nf = len(per)
    for k in CH:   # jackknife over files
        jk = {m: [] for m in ("var_v", "var_r", "b", "var_v_pred")}
        for j in range(nf):
            fj = finish(tot[k] - per[j][k])
            for m in jk:
                jk[m].append(fj[m])
        for m in jk:
            arr = np.array(jk[m])
            out[k][m + "_se"] = float(np.sqrt((nf - 1) / nf * np.sum((arr - arr.mean()) ** 2)))
    out["check"] = chk
    out["n_files"] = nf
    return out


def ratios(model, bench, channel="com", a=A):
    """Model-to-benchmark ratios of one channel: sigma_r, b, T_pred (FD-predicted Var(v)), T_meas."""
    c, cb = model[channel], bench[channel]
    fr = c["var_r"] / cb["var_r"]                      # fluctuation factor
    dr = c["b"] / cb["b"]                              # dissipation ratio
    lam, lamb = 1 - a ** 2 - 2 * a * c["b"], 1 - a ** 2 - 2 * a * cb["b"]
    Tm = c["var_v"] / cb["var_v"]
    return {"sigma_r": float(np.sqrt(fr)), "b": float(dr), "T_pred": float(fr * lamb / lam), "T_meas": float(Tm),
            "sigma_r_se": float(0.5 * np.hypot(c["var_r_se"] / c["var_r"], cb["var_r_se"] / cb["var_r"]) * np.sqrt(fr)),
            "b_se": float(np.hypot(c["b_se"] / c["b"], cb["b_se"] / cb["b"]) * dr),
            "T_meas_se": float(np.hypot(c["var_v_se"] / c["var_v"], cb["var_v_se"] / cb["var_v"]) * Tm)}
