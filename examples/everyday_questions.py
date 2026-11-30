"""
Everyday example use of the world model.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
-------------------------------------------
Run:  python examples/everyday_questions.py
"""

import sys, math
import torch
sys.path.insert(0, ".")
from mtjwm import DESIGN_KEYS
from mtjwm.transport_surrogate import load_ensemble
from mtjwm.worldmodel import MTJWorldModel, Magnet, PhysicsOracle

torch.set_grad_enabled(False)
ens = load_ensemble("models/transport_ensemble.pt") #Load the transport model
wm = MTJWorldModel(ens)


def stack(mI, mFM, barrier_eV, oxide_A, Ef_eV, splitting_eV):
    """Six inputs to the neural network."""
    return torch.tensor([mI, mFM, barrier_eV, oxide_A, Ef_eV, splitting_eV / Ef_eV], dtype=torch.float64)


# Example 40 nm MTJ bit: materials parameters
my_bit = torch.tensor([
    0.3225,               # effective mass in oxide
    0.73,                 # effective mass in magnet
    0.93,                 # barrier height (eV)
    12.5,                 # oxide thickness (Å)
    2.3,                  # Fermi level (eV)
    0.934782608695652,    # exchange splitting
], dtype=torch.float64)

# Example 40 nm MTJ bit: free-layer magnetic parameters
my_magnet = Magnet(Ku=4203255.276751016,          # anisotropy (erg/cc)
                   t_free_nm=1.1346789589301836,  # free-layer thickness (nm)
                   alpha=0.006656100271579244)    # Gilbert damping

# Example 40 nm MTJ bit: dimensions
area_40nm = math.pi * (20e-9) ** 2

#This is how the model can calculate READ peformance at a given bias voltage
print("\nExample #1. Evaluate read performance at 0.1 V.")
t = ens.transport(my_bit, torch.tensor(0.1), area_40nm)
print(f"    R_P = {0.1/float(t['I_P'])/1e3:6.2f} kΩ   R_AP = {0.1/float(t['I_AP'])/1e3:6.2f} kΩ   "
      f"TMR = {float(t['TMR'])*100:5.0f}%   RA = {float(t['RA_P_ohm_um2']):5.1f} Ω·µm²")

#This is how the model can calculate WRITE peformance at a given pulse shape
print("\nExample #2. Evaluate failure rate for an AP->P write operation with a 10 ns pulse at different voltages.")
for V in (-0.15, -0.18, -0.20, -0.22, -0.25, -0.30):
    wer = float(wm.write_error(my_bit, my_magnet, area_40nm, torch.tensor(V), 10.0, start="AP")) #Change AP to P for P->AP case
    print(f"    {V:+.2f} V  ->  1 failure in {1/wer:,.0f} writes" if wer > 1e-12 else f"    {V:+.2f} V  ->  < 1 failure in a trillion")

#This is how the model can design pulse shape for a target failure rate
print("\nExample #3. Design pulse width at a given voltage for a target failure rate.")
V_design = -0.25
for t_ns in (2, 3, 4, 5, 6, 8, 10): # Sweep the pulse width
    wer = float(wm.write_error(my_bit, my_magnet, area_40nm, torch.tensor(V_design), t_ns, start="AP"))
    ok = "OK" if wer < 1e-6 else "  "
    print(f"    {t_ns:2d} ns  WER = {wer:.1e}  {ok}")

#This is how the model can help assess the safety of a read operation
print("\nExample #4. Check if reading at +0.1 V for 10 ns safe (chance of a read operation accidentally fliping the bit).")
for Vr in (0.1, 0.2, 0.3):
    rd = float(wm.read_disturb(my_bit, my_magnet, area_40nm, torch.tensor(Vr), 10.0, state="P"))
    print(f"    read at {Vr:.1f} V: flip chance {rd:.1e}")

#This is how the model provides the thermal stability
print("\nExample #5. Check the thermal stability Δ of the free layer.")
D = float(wm.thermal_stability(my_bit, my_magnet, area_40nm))
print(f"    Δ = {D:.0f}   (Δ ≥ 60 is the usual '10-year' rule of thumb)")

#This is how the model can optimize the design for write-error-rate
print("\nExample #6. Which input knob has most impact on the write-error rate for a given pulse shape?")
with torch.enable_grad():
    x = my_bit.clone().requires_grad_(True)
    torch.log10(wm.write_error(x, my_magnet, area_40nm, torch.tensor(-0.20), 10.0)).backward()
step = {"mI": 0.01, "mFM": 0.05, "barrier_height": 0.05, "tox_A": 0.25, "Ef": 0.05, "delta_ratio": 0.01}
label = {"mI": "Effective mass in oxide", "mFM": "Effective mass in magnet",
         "barrier_height": "Barrier height (eV)", "tox_A": "Oxide thickness (Å)",
         "Ef": "Fermi level (eV)", "delta_ratio": "Exchange splitting / Fermi level"}
for k, g in zip(DESIGN_KEYS, x.grad):
    print(f"    +{step[k]:<5} in {label[k]:26s} -> WER changes by x{10**(float(g)*step[k]):.2f}")

#This is how the model can be compared with NEGF solution
print("\nExample #7. Compare the World Model with NEGF calculations.")
wm_exact = MTJWorldModel(PhysicsOracle(my_bit.numpy()))
for name, model in (("world model", wm), ("exact NEGF", wm_exact)):
    print(f"    {name:11s}: WER = {float(model.write_error(my_bit, my_magnet, area_40nm, torch.tensor(-0.22), 10.0)):.2e}")
