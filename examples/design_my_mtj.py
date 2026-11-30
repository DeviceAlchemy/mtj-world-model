"""
Example of inverse designing using the world model.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---------------------------------------
Run:  python examples/design_my_mtj.py
"""

import sys, math, time
import torch
sys.path.insert(0, ".")
from mtjwm import DESIGN_KEYS
from mtjwm.transport_surrogate import load_ensemble
from mtjwm.worldmodel import MTJWorldModel, Magnet, PhysicsOracle
from mtjwm.inverse_design import Spec, inverse_design, violations

# =============================== DESIGN SPEC. ======================================
wish = Spec(
    area_m2=math.pi * (15e-9) ** 2,   # MTJ pillar size: 30 nm diameter
    t_pulse_ns=7.0,                   # Write pulse length
    wer_max=1e-6,                     # At most 1 failed write per million
    tmr_min=2.0,                      # Read signal: TMR >= 200 %
    ra_range=(2.0, 10.0),             # Resistance-area product window (Ω·µm²)
    delta_min=60.0,                   # Data retention (~10 years)
    V_read=0.1, t_read_ns=10.0,       # Read pulse shape
    read_disturb_max=1e-9,            # Reading shouldn't flip the bit
    V_max=0.55,                       # Never exceed this voltage (oxide breakdown)
)
# ===================================================================================

if "--relaxed" in sys.argv:          # a gentler spec list: 10 ns pulses, TMR >= 150 %
    wish = Spec(area_m2=math.pi * (15e-9) ** 2, t_pulse_ns=10.0, wer_max=1e-6, tmr_min=1.5,
                ra_range=(2.0, 10.0), delta_min=60.0, V_read=0.1, t_read_ns=10.0,
                read_disturb_max=1e-9, V_max=0.55)

ens = load_ensemble("models/transport_ensemble.pt")
wm = MTJWorldModel(ens)
t0 = time.time()

# pass 1: free search from 12 starting guesses
m, _, _, raw = inverse_design(wm, ens, wish, n_starts=12, steps=200, log_every=100)

# pass 2: oxide thickness must sit on the 0.25 Å lattice, then fine-tune the rest
snap = torch.round(m["x"][:, DESIGN_KEYS.index("tox_A")] * 4) / 4
m, (pen, obj), _, _ = inverse_design(wm, ens, wish, n_starts=12, steps=100, init=raw, fixed={"tox_A": snap},
                                     lr=0.03, log_every=100)
ok = torch.stack(list(violations(m, wish).values())).all(0)
print(f"\n{int(ok.sum())} of 12 searches met every target  ({time.time()-t0:.0f} s)")

if not ok.any():
    b = int(torch.argmin(pen))
    checks = violations(m, wish)
    vals = {"WER_AP2P": m["WER_AP2P"], "WER_P2AP": m["WER_P2AP"], "read_disturb": m["read_disturb"],
            "TMR": m["TMR"], "RA": m["RA"], "Delta": m["Delta"], "trust": m["unc"]}
    print("No recipe meets the whole wish list. Closest attempt:")
    for k, c in checks.items():
        print(f"  {'met   ' if bool(c[b]) else 'MISSED'}  {k:13s} {float(vals[k][b]):.3g}")
    print("Relax the missed target(s) (longer pulse, bigger pillar, lower TMR...) and retry.")
    sys.exit()
score = obj.clone(); score[~ok] = float("inf"); b = int(torch.argmin(score))

x = m["x"][b]
print("\nRECIPE")
names = {"mI": "oxide effective mass (m0)", "mFM": "magnet effective mass (m0)", "barrier_height": "barrier height (eV)",
         "tox_A": "oxide thickness (Å)", "Ef": "Fermi level (eV)", "delta_ratio": "exchange splitting / Ef"}
for k, v in zip(DESIGN_KEYS, x):
    print(f"  {names[k]:28s} {float(v):.3f}")
print(f"  {'free layer anisotropy Ku':28s} {float(m['Ku'][b]):.3g} erg/cc")
print(f"  {'free layer thickness':28s} {float(m['t_free'][b]):.2f} nm")
print(f"  {'damping alpha':28s} {float(m['alpha'][b]):.4f}")
print(f"  {'write voltage AP->P / P->AP':28s} {float(m['V_AP2P'][b]):+.3f} V / {float(m['V_P2AP'][b]):+.3f} V")
print(f"  {'write energy (both)':28s} {float(m['E_write_pJ'][b]):.2f} pJ")

# verify with exact NEGF transport physics
mag = Magnet(Ku=float(m["Ku"][b]), t_free_nm=float(m["t_free"][b]), alpha=float(m["alpha"][b]))
exact = MTJWorldModel(PhysicsOracle(x.numpy()))
A, Vr = wish.area_m2, torch.tensor(wish.V_read)
with torch.no_grad():
    rows = [
        ("TMR", ens.transport(x, Vr, A)["TMR"], exact.transport(x, Vr, A)["TMR"], f">= {wish.tmr_min}"),
        ("RA (Ω·µm²)", ens.transport(x, Vr, A)["RA_P_ohm_um2"], exact.transport(x, Vr, A)["RA_P_ohm_um2"], f"{wish.ra_range}"),
        ("WER AP->P", wm.write_error(x, mag, A, m["V_AP2P"][b], wish.t_pulse_ns, "AP"),
         exact.write_error(x, mag, A, m["V_AP2P"][b], wish.t_pulse_ns, "AP"), f"<= {wish.wer_max}"),
        ("WER P->AP", wm.write_error(x, mag, A, m["V_P2AP"][b], wish.t_pulse_ns, "P"),
         exact.write_error(x, mag, A, m["V_P2AP"][b], wish.t_pulse_ns, "P"), f"<= {wish.wer_max}"),
        ("read disturb", wm.read_disturb(x, mag, A, Vr, wish.t_read_ns), exact.read_disturb(x, mag, A, Vr, wish.t_read_ns),
         f"<= {wish.read_disturb_max}"),
        ("retention Δ", wm.thermal_stability(x, mag, A), exact.thermal_stability(x, mag, A), f">= {wish.delta_min}"),
    ]
print(f"\nCHECK            AI model      exact physics   target")
for nm, a, e, tgt in rows:
    print(f"  {nm:14s} {float(a):10.3g}   {float(e):12.3g}   {tgt}")
