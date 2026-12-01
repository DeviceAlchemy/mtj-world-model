"""
Transistor world model evaluation: I-V curves from physics vs compact model.

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
-------------------------------------------
Run:  python mram_examples/transistor_iv.py
"""

import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from mramwm.transistor import make_fet, figures_of_merit, TARGETS

engines = {"top-of-barrier (physics)": make_fet("tob"), "virtual source (compact)": make_fet("mvs")}
for name, f in engines.items():
    fom = figures_of_merit(f)
    print(f"{name:26s} Ion {fom['Ion']*1e6:5.1f} uA  Ilin {fom['Ilin']*1e6:5.1f} uA  Ioff {fom['Ioff']*1e9:5.2f} nA"
          f"  SS {fom['SS']*1e3:4.1f} mV/dec  DIBL {fom['DIBL']*1e3:4.1f} mV/V   (per fin)")
print("targets: " + ", ".join(f"{k}={v}" for k, v in TARGETS.items()))

vg = torch.linspace(0, 1.2, 121, dtype=torch.float64)
vd = torch.linspace(0, 1.2, 121, dtype=torch.float64)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for (name, f), ls in zip(engines.items(), ["-", "--"]):
    for Vd in (0.05, 0.8):
        ax[0].semilogy(vg, f.current(vg, Vd) * 1e6, ls, label=f"{name}, Vds={Vd} V")
    ax[1].plot(vg, f.current(vg, 0.8) * 1e6, ls, label=name)
    for Vg in (0.6, 0.8, 1.0, 1.2):
        ax[2].plot(vd, f.current(Vg, vd) * 1e6, ls, color=f"C{int(Vg * 10) % 10}",
                   label=f"Vgs={Vg} V" if ls == "-" else None)
ax[0].set(xlabel="V_GS (V)", ylabel="I_D per fin (uA)", title="Transfer (log)")
ax[1].set(xlabel="V_GS (V)", ylabel="I_D per fin (uA)", title="Transfer at V_DS = 0.8 V")
ax[2].set(xlabel="V_DS (V)", ylabel="I_D per fin (uA)", title="Output (solid: physics, dashed: compact)")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
plt.tight_layout()
plt.savefig("figures/transistor_iv.png", dpi=150)
print("saved figures/transistor_iv.png")