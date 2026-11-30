"""Free-layer magnetization and resistance hysteresis loops from the world model.

  (1) Field loop:   <m_z> and R versus applied field H_z   (small read bias)
  (2) Current loop: <m_z> and R versus spin-torque current I (bias swept, H_z fixed)

At each sweep step the full probability distribution of m_z is propagated for
`dwell_ns` (thermal fluctuations included), so the loops are finite-temperature,
sweep-rate-dependent loops, like a measured R-H / R-I loop.

Run from the repo root:  python examples/hysteresis_loops.py
"""
import sys, math
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from mtjwm.surrogate import load_ensemble
from mtjwm.worldmodel import MTJWorldModel, Magnet

torch.set_grad_enabled(False)

# ============================ DEVICE ============================
my_bit = torch.tensor([
    0.16044808588861315,   # mI: oxide effective mass (m0)
    0.8686319412064007,    # mFM: magnet effective mass (m0)
    0.9142385980526269,    # barrier height (eV)
    10.75,                 # oxide thickness (Å)
    1.84696804188532,      # Fermi level (eV)
    0.9549223318533163,    # exchange splitting / Fermi level (ratio)
], dtype=torch.float64)
Ku, t_free, alpha, Ms = 4203255.276751016, 1.1346789589301836, 0.006656100271579244, 1100.0
area = math.pi * (20e-9) ** 2          # 40 nm pillar

# ============================ SWEEPS ============================
V_read = 0.002         # V, small read bias for the field loop (larger biases add spin torque and shift the loop)
H_max = 9000.0         # Oe, field sweep amplitude
n_H = 121              # points per field branch
V_max = 0.55           # V, bias sweep amplitude (current loop)
n_V = 111              # points per bias branch
H_bias = 0.0           # Oe, fixed field during the current loop
dwell_ns = 100.0       # time spent at each sweep step (sets the sweep rate)
# ===============================================================

ens = load_ensemble("models/transport_ensemble.pt")
wm = MTJWorldModel(ens)
mag0 = Magnet(Ku=Ku, t_free_nm=t_free, alpha=alpha, Ms=Ms)
print(f"Hk = {float(mag0.Hk()):.0f} Oe,  Delta = {float(mag0.Delta(area)):.0f},  dwell = {dwell_ns} ns per step")


def observe(p, V):
    """<m_z>, mean resistance and mean current for distribution p at bias V."""
    tr = ens.transport(my_bit, torch.tensor(V), area)
    I0 = 0.5 * (tr["I_P"] + tr["I_AP"]); I1 = 0.5 * (tr["I_P"] - tr["I_AP"])
    mz = float((p * wm.grid.u).sum())
    Rmean, _ = wm.resistance_moments(p, my_bit, area, torch.tensor(V))
    return mz, float(Rmean), float(I0 + I1 * mz)      # I(u) = I0 + I1 u is exact, so <I> = I0 + I1 <m_z>


def sweep(values, p, make_mag, bias_of):
    out = []
    for v in values:
        mag = make_mag(v)
        V = bias_of(v)
        p, _ = wm.step(p, my_bit, mag, area, torch.tensor(V), dwell_ns)
        p = p / p.sum()
        out.append(observe(p, V))
    return np.array(out), p


# ---------------- field loop: start saturated P (m_z = +1), sweep +H -> -H -> +H ----------------
H_down = np.linspace(H_max, -H_max, n_H); H_up = H_down[::-1]
p = wm.equilibrium(mag0, area, "P").reshape(-1)
mkH = lambda H: Magnet(Ku=Ku, t_free_nm=t_free, alpha=alpha, Ms=Ms, Hz_Oe=H)
fH_down, p = sweep(H_down, p, mkH, lambda H: V_read)
fH_up, p = sweep(H_up, p, mkH, lambda H: V_read)

# ---------------- current loop: start P, sweep 0 -> +Vmax -> -Vmax -> 0 ----------------
V_path = np.r_[np.linspace(0.01, V_max, n_V // 2), np.linspace(V_max, -V_max, n_V), np.linspace(-V_max, -0.01, n_V // 2)]
p = wm.equilibrium(mag0, area, "P").reshape(-1)
mkV = lambda V: Magnet(Ku=Ku, t_free_nm=t_free, alpha=alpha, Ms=Ms, Hz_Oe=H_bias)
fV, p = sweep(V_path, p, mkV, lambda V: float(np.sign(V) * max(abs(V), 0.005)))

# ---------------- report switching points ----------------
def crossing(x, mz):
    s = np.where(np.diff(np.sign(mz)) != 0)[0]
    return [float(x[i] - mz[i] * (x[i + 1] - x[i]) / (mz[i + 1] - mz[i])) for i in s]

print("Coercive fields (Oe):", [round(h) for h in crossing(H_down, fH_down[:, 0]) + crossing(H_up, fH_up[:, 0])])
Vc = crossing(V_path, fV[:, 0])
iv = np.where(np.diff(np.sign(fV[:, 0])) != 0)[0]
Ic = fV[iv, 2] * 1e6                  # current in the starting state, just before the switch
print("Switching biases (V):", [round(v, 3) for v in Vc], "  switching currents (uA):", [round(float(i), 1) for i in Ic])

# ---------------- plot ----------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
ax[0, 0].plot(H_down, fH_down[:, 0], "C0-", label="+H → −H"); ax[0, 0].plot(H_up, fH_up[:, 0], "C3-", label="−H → +H")
ax[0, 0].set_xlabel("H_z (Oe)"); ax[0, 0].set_ylabel("⟨m_z⟩"); ax[0, 0].set_title("Free-layer magnetization vs field"); ax[0, 0].legend()
ax[1, 0].plot(H_down, fH_down[:, 1] / 1e3, "C0-"); ax[1, 0].plot(H_up, fH_up[:, 1] / 1e3, "C3-")
ax[1, 0].set_xlabel("H_z (Oe)"); ax[1, 0].set_ylabel(f"⟨R⟩ at {V_read} V (kΩ)"); ax[1, 0].set_title("R–H loop")
ax[0, 1].plot(fV[:, 2] * 1e6, fV[:, 0], "C2-")
ax[0, 1].set_xlabel("Current I (µA)   [I < 0: electrons fixed → free]"); ax[0, 1].set_ylabel("⟨m_z⟩")
ax[0, 1].set_title(f"Free-layer magnetization vs spin-torque current (H_z = {H_bias:g} Oe)")
ax[1, 1].plot(V_path, fV[:, 1] / 1e3, "C2-")
ax[1, 1].set_xlabel("Bias V (V)"); ax[1, 1].set_ylabel("⟨R⟩ (kΩ)"); ax[1, 1].set_title("R–V loop")
for a in ax.flat:
    a.grid(alpha=0.3)
fig.suptitle(f"World-model hysteresis loops, 40 nm bit, T = 300 K, {dwell_ns:g} ns per step")
plt.tight_layout(); plt.savefig("figures/hysteresis_loops.png", dpi=150)
print("saved figures/hysteresis_loops.png")
