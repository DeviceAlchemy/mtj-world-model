"""
Validate the 1D Fokker-Planck reduction against 3D stochastic LLG Monte Carlo.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run: python scripts/validate_fpe.py
"""

import sys, time
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from mtjwm.llg import simulate, thermal_init
from mtjwm.fpe import FPEGrid, propagate, mass_P

rng = np.random.default_rng(1)
grid = FPEGrid(300)
cases = [  # alpha, Delta, i_par/alpha, hz, i_perp
    dict(alpha=0.01, Delta=30, r=2.5, hz=0.0, ip=0.0),
    dict(alpha=0.02, Delta=60, r=4.0, hz=0.0, ip=0.3),
    dict(alpha=0.01, Delta=40, r=1.6, hz=0.1, ip=-0.2),
    dict(alpha=0.03, Delta=20, r=0.0, hz=0.6, ip=0.0),
]
NT, dt = 2000, 0.01
fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 3.4))
worst = 0
for ax, c in zip(axes, cases):
    a = c["alpha"]
    t_end = 4.0 * (1 + a**2) / a
    n_rec = 40
    steps = int(t_end / dt)
    rec = steps // n_rec
    m0 = thermal_init(NT, c["Delta"], -1, rng)
    t0 = time.time()
    _, traj = simulate(m0, rec * n_rec, dt, a, c["Delta"], c["r"] * a, c["ip"], c["hz"], rng=rng, record_every=rec)
    tt = np.arange(1, n_rec + 1) * rec * dt
    psw_mc = (traj[:, :, 2] > 0).mean(1)
    s = torch.tensor(a * tt / (1 + a**2))
    p0 = grid.boltzmann(torch.tensor(float(c["Delta"])), hemisphere="AP")
    pt = propagate(grid, p0.expand(len(s), -1), c["r"], c["hz"] - c["ip"], float(c["Delta"]), s)
    psw_fpe = mass_P(grid, pt).numpy()
    err = np.max(np.abs(psw_mc - psw_fpe)); worst = max(worst, err)
    se = np.sqrt(psw_fpe * (1 - psw_fpe) / NT).max()
    print(f"{c}: max|MC-FPE| = {err:.3f}  (MC 1-sigma ≤ {se:.3f})  sLLG {time.time()-t0:.1f}s")
    ax.plot(tt, psw_mc, "o", ms=3, label="3D sLLG (MC)")
    ax.plot(tt, psw_fpe, "-", label="1D FPE (world model)")
    ax.set_title(f"α={a}, Δ={c['Delta']}, i∥/α={c['r']}, hz={c['hz']}, i⊥={c['ip']}", fontsize=8)
    ax.set_xlabel("t  [1/(γHk)]"); ax.set_ylabel("P(switched)")
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/fpe_vs_sllg.png", dpi=130)
print("worst abs error", worst)
