"""
Stochastic LLG macrospin engine with NEGF spin torques (normalized units).
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import numpy as np

ZHAT = np.array([0.0, 0.0, 1.0])

def _rhs(m, h, i_par, i_perp, alpha):
    mz = m[..., 2:3]
    i_s = i_par[..., None] * (ZHAT - mz * m)
    i_s = i_s + i_perp[..., None] * np.stack([m[..., 1], -m[..., 0], np.zeros_like(m[..., 0])], -1)
    mxh = np.cross(m, h)
    mxi = np.cross(m, i_s)
    return (-mxh - alpha[..., None] * np.cross(m, mxh) - np.cross(m, mxi) + alpha[..., None] * mxi) \
        / (1 + alpha[..., None] ** 2)

def simulate(m0, n_steps, dt, alpha, Delta, i_par, i_perp, hz=0.0, rng=None, record_every=0):
    """Run n_steps of stochastic LLG for a batch of magnets, with fixed conditions.
    Returns the final m, plus the trajectory if record_every is set."""
    rng = rng or np.random.default_rng()
    m = np.array(m0, float, copy=True)
    B = m.shape[0]
    bc = lambda x: np.broadcast_to(np.asarray(x, float), (B,)).copy()
    alpha, Delta, i_par, i_perp, hz = map(bc, (alpha, Delta, i_par, i_perp, hz))
    sig = np.sqrt(alpha / (Delta * dt))[:, None]
    traj = []
    for k in range(n_steps):
        hth = sig * rng.standard_normal((B, 3))
        h1 = hth.copy(); h1[:, 2] += m[:, 2] + hz
        k1 = _rhs(m, h1, i_par, i_perp, alpha)
        mp = m + dt * k1
        mp /= np.linalg.norm(mp, axis=1, keepdims=True)
        h2 = hth.copy(); h2[:, 2] += mp[:, 2] + hz
        k2 = _rhs(mp, h2, i_par, i_perp, alpha)
        m = m + 0.5 * dt * (k1 + k2)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        if record_every and (k + 1) % record_every == 0:
            traj.append(m.copy())
    return (m, np.array(traj)) if record_every else m

def thermal_init(n, Delta, pole=-1, rng=None, ngrid=4000):
    """Random starting magnetizations in thermal equilibrium within one well (up or down).
    Samples cos(theta) from the Boltzmann distribution ∝ exp(Delta cos²theta)."""
    rng = rng or np.random.default_rng()
    Delta = np.broadcast_to(np.asarray(Delta, float), (n,))
    w_grid = np.linspace(0, 1, ngrid) ** 2
    dw = np.diff(w_grid)
    out = np.empty(n)
    for s0 in range(0, n, 2000):
        D = Delta[s0:s0 + 2000, None]
        logp = -2 * D * w_grid + D * w_grid**2
        p = np.exp(logp - logp.max(1, keepdims=True))
        cdf = np.concatenate([np.zeros((D.shape[0], 1)), np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]) * dw, 1)], 1)
        cdf /= cdf[:, -1:]
        r = rng.random(D.shape[0])
        for j in range(D.shape[0]):
            out[s0 + j] = np.interp(r[j], cdf[j], w_grid)
    u = pole * (1 - out)
    phi = rng.uniform(0, 2 * np.pi, n)
    sn = np.sqrt(np.clip(1 - u**2, 0, 1))
    return np.stack([sn * np.cos(phi), sn * np.sin(phi), u], -1)
