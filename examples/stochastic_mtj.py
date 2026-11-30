"""
Stochastic (low-barrier) MTJ.

Same tunnel stack as the designed bit, but a weak-anisotropy free layer, so heat alone
makes the magnet flip back and forth (telegraph noise). Produces:

  (A) <m_z> vs field          - sweep up and down: the hysteresis loop collapses to a sigmoid
  (B) <m_z> vs current        - the p-bit transfer curve (world model) + 3D sLLG time averages
  (C) <R>   vs current
  (D-F) m_z(t) of ONE device  - 3D stochastic LLG at three currents (telegraph noise),
                                 with the world-model ensemble mean for comparison
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run:  python examples/stochastic_mtj.py
"""

import sys, math, time
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from mtjwm.transport_surrogate import load_ensemble
from mtjwm.worldmodel import MTJWorldModel, Magnet
from mtjwm.llg import simulate, thermal_init

torch.set_grad_enabled(False)

# ============================ DEVICE ============================
my_bit = torch.tensor([
    0.3225,               # effective mass in oxide
    0.73,                 # effective mass in magnet
    0.93,                 # barrier height (eV)
    12.5,                 # oxide thickness (Å)
    2.3,                  # Fermi level (eV)
    0.934782608695652,    # exchange splitting
], dtype=torch.float64)

area = math.pi * (20e-9) ** 2     # 40 nm pillar
t_free = 1.1346789589301836       # nm
alpha, Ms, T = 0.01, 1100.0, 300.0
Delta_target = 1.5                # thermal stability factor (for memory bit: 40-150)
# Ku chosen so that Ku * Volume / kT = Delta_target
vol_cc = area * 1e4 * t_free * 1e-7
Ku = Delta_target * 1.38e-16 * T / vol_cc

# ============================ SETTINGS ============================
dwell_ns = 2000.0       # time per sweep step for (A)-(C): long enough to reach steady state
n_pts = 61
t_trace_ns = 4000.0     # length of each single-device time trace
n_avg = 8               # sLLG devices per current for the time-averaged points in (B)
# ===============================================================

ens = load_ensemble("models/transport_ensemble.pt")
wm = MTJWorldModel(ens)
mag0 = Magnet(Ku=Ku, t_free_nm=t_free, alpha=alpha, Ms=Ms, T=T)
Hk = float(mag0.Hk()); Delta = float(mag0.Delta(area)); tunit_ns = 1e9 / (1.76e7 * Hk)
print(f"Ku = {Ku:.3g} erg/cc, Hk = {Hk:.1f} Oe, Delta = {Delta:.2f}, LLG time unit = {tunit_ns:.3f} ns")

def run_sweep(values, p, mag_of, V_of):
    out = []
    for v in values:
        V = V_of(v)
        p, _ = wm.step(p, my_bit, mag_of(v), area, torch.tensor(V), dwell_ns)
        p = p / p.sum()
        tr = ens.transport(my_bit, torch.tensor(V), area)
        I0 = 0.5 * (tr["I_P"] + tr["I_AP"]); I1 = 0.5 * (tr["I_P"] - tr["I_AP"])
        mz = float((p * wm.grid.u).sum())
        R, _ = wm.resistance_moments(p, my_bit, area, torch.tensor(V))
        out.append((mz, float(R), float(I0 + I1 * mz)))
    return np.array(out)

# ---------------- (A) field sweep, up and down, small read bias ----------------
H = np.linspace(-4 * Hk, 4 * Hk, n_pts)
mkH = lambda h: Magnet(Ku=Ku, t_free_nm=t_free, alpha=alpha, Ms=Ms, T=T, Hz_Oe=h)
p = wm.equilibrium(mag0, area, "AP").reshape(-1)
fH_up = run_sweep(H, p, mkH, lambda h: 1e-4)
p = wm.equilibrium(mag0, area, "P").reshape(-1)
fH_dn = run_sweep(H[::-1], p, mkH, lambda h: 1e-4)

# ---------------- (B, C) bias sweep, up and down ----------------
# the torque needed is tiny at Delta ~ 1.5, so a few mV suffices
Vmax = 0.02
Vs = np.linspace(-Vmax, Vmax, n_pts); Vs = np.where(np.abs(Vs) < 1e-4, 1e-4, Vs)
mkV = lambda v: mag0
p = wm.equilibrium(mag0, area, "P").reshape(-1)
fV_up = run_sweep(Vs, p, mkV, lambda v: float(v))
p = wm.equilibrium(mag0, area, "AP").reshape(-1)
fV_dn = run_sweep(Vs[::-1], p, mkV, lambda v: float(v))

# ---------------- (D-F) single-device time traces with 3D sLLG ----------------
mz_curve = fV_up[:, 0]
targets = [0.7, 0.0, -0.7]                         # <m_z> levels to show
order = np.argsort(mz_curve)
V_traces = [float(np.interp(t, mz_curve[order], Vs[order])) for t in targets]
V_avg = np.linspace(Vs[2], Vs[-3], 9)
V_all = np.r_[V_traces, np.repeat(V_avg, n_avg)]
i_par, i_perp = [], []
for V in V_all:
    r, h, _, _ = wm.conditions(my_bit, mag0, area, torch.tensor(V))
    i_par.append(float(r) * alpha); i_perp.append(-float(h))   # Hz = 0, so h = -i_perp
dt = 0.02
steps = int(t_trace_ns / tunit_ns / dt); rec = max(1, steps // 4000)
rng = np.random.default_rng(1)
m0 = thermal_init(len(V_all), Delta, +1, rng)
t0 = time.time()
_, traj = simulate(m0, (steps // rec) * rec, dt, alpha, Delta, np.array(i_par), np.array(i_perp), 0.0,
                   rng=rng, record_every=rec)
print(f"3D sLLG: {len(V_all)} devices x {steps} steps in {time.time() - t0:.0f} s")
t_ns = np.arange(1, traj.shape[0] + 1) * rec * dt * tunit_ns
mz_t = traj[:, :, 2]                                 # (time, device)
burn = traj.shape[0] // 10
avg_mz = mz_t[burn:, len(V_traces):].mean(0).reshape(len(V_avg), n_avg)

# mean dwell time between flips (zero crossings of m_z) at <m_z> ~ 0
s = np.sign(mz_t[:, 1]); flips = np.count_nonzero(np.diff(s[s != 0]))
print(f"At V = {V_traces[1]*1e3:.2f} mV: {flips} flips in {t_ns[-1]:.0f} ns  ->  mean dwell ~ {t_ns[-1]/max(flips,1):.0f} ns")

# ---------------- plot ----------------
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
a = fig.add_subplot(gs[0, 0])
a.plot(H, fH_up[:, 0], "C3-", label="sweep −H → +H"); a.plot(H[::-1], fH_dn[:, 0], "C0--", label="sweep +H → −H")
a.set_xlabel("H_z (Oe)"); a.set_ylabel("⟨m_z⟩"); a.set_title(f"A  ⟨m_z⟩ vs field (Δ = {Delta:.1f}): no hysteresis"); a.legend(fontsize=8)
b = fig.add_subplot(gs[0, 1])
I_up = fV_up[:, 2] * 1e6
b.plot(I_up, fV_up[:, 0], "C2-", label="world model, sweep up"); b.plot(fV_dn[:, 2] * 1e6, fV_dn[:, 0], "k--", lw=1, label="world model, sweep down")
I_avg_pts = np.interp(V_avg, Vs, I_up)
b.errorbar(I_avg_pts, avg_mz.mean(1), yerr=avg_mz.std(1) / np.sqrt(n_avg), fmt="o", c="C1", capsize=3, label=f"3D sLLG time average ({n_avg} devices)")
b.set_xlabel("Current I (µA)   [I > 0 favors AP, m_z → −1]"); b.set_ylabel("⟨m_z⟩"); b.set_title("B  p-bit transfer curve"); b.legend(fontsize=8)
c = fig.add_subplot(gs[0, 2])
c.plot(I_up, fV_up[:, 1] / 1e3, "C2-"); c.set_xlabel("Current I (µA)"); c.set_ylabel("⟨R⟩ (kΩ)"); c.set_title("C  ⟨R⟩ vs current")
for k, (tgt, V) in enumerate(zip(targets, V_traces)):
    d = fig.add_subplot(gs[1, k])
    d.plot(t_ns, mz_t[:, k], lw=0.6, c="C0", label="one device (3D sLLG)")
    d.axhline(float(np.interp(V, Vs, mz_curve)), c="C3", ls="--", label="world-model ⟨m_z⟩")
    I = float(np.interp(V, Vs, I_up))
    d.set_ylim(-1.1, 1.1); d.set_xlabel("time (ns)"); d.set_ylabel("m_z")
    d.set_title(f"{'DEF'[k]}  m_z(t) at I = {I:.2f} µA (V = {V*1e3:.2f} mV)")
    if k == 0:
        d.legend(fontsize=8, loc="lower right")
fig.suptitle(f"Stochastic MTJ (p-bit): 40 nm, Δ = {Delta:.1f}, Hk = {Hk:.0f} Oe, α = {alpha}, T = {T:g} K")
plt.tight_layout(); plt.savefig("figures/stochastic_mtj.png", dpi=150)
print("saved figures/stochastic_mtj.png")