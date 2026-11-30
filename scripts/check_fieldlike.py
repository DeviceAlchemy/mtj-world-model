"""
Field-like torque: compare non-equilibrium-split conventions with full Keldysh integration.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run: python scripts/check_fieldlike.py
"""

import sys
import numpy as np
sys.path.insert(0, ".")
from mtjwm.negf import MTJDevice, unit_m, fermi, _gl
from mtjwm.params import PRESETS, HBAR, Q, M0, H_PLANCK

p = PRESETS["IEEE_1"]
dev = MTJDevice(p)
DOS = p.mFM * M0 * Q / (2 * np.pi * HBAR**2)
pref = DOS * (Q**2 / H_PLANCK) * p.area
m = unit_m(np.pi / 2)

def full(V, NE=600, NEt=48):
    kT = p.kT
    muL, muR = p.Ef + V/2, p.Ef - V/2
    Emax = max(muL, muR) + 12 * kT
    Etg, wEt = _gl(0, p.Ef + 12*kT, NEt)
    tot = np.zeros(4)
    for Et, wt in zip(Etg, wEt):
        # split E range at band edges to keep Gauss-Legendre accurate
        edges = sorted(set([Et - abs(V)/2, Et + abs(V)/2, Et + p.delta - abs(V)/2, Et + p.delta + abs(V)/2,
                            min(muL, muR) - 12*kT, max(muL, muR) - 12*kT if False else Emax]))
        edges = [e for e in edges if e <= Emax and e >= Et - abs(V)/2]
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 1e-9:
                continue
            n = max(8, int(NE * (b - a) / (Emax - Et + abs(V))))
            Eg, wE = _gl(a, b, n)
            bc = dev.bond_currents(Eg, np.full_like(Eg, Et), V, m, bonds=[dev.bond_spin])[dev.bond_spin]
            j = bc[0] * fermi(Eg, muL, kT)[:, None] + bc[1] * fermi(Eg, muR, kT)[:, None]
            tot += wt * np.sum(wE[:, None] * j, 0)
    Is_in = -pref * tot
    return Is_in[3], -Is_in[2]

def split(V, which, NE=64, NEt=48):
    kT = p.kT
    muL, muR = p.Ef + V/2, p.Ef - V/2
    Eg, wE = _gl(min(muL, muR) - 10*kT, max(muL, muR) + 10*kT, NE)
    Etg, wEt = _gl(0, p.Ef + 10*kT, NEt)
    EE, TT = [x.ravel() for x in np.meshgrid(Eg, Etg, indexing="ij")]
    W = np.outer(wE, wEt).ravel()
    jL, jR = dev.bond_currents(EE, TT, V, m, bonds=[dev.bond_spin])[dev.bond_spin]
    df = fermi(EE, muL, kT) - fermi(EE, muR, kT)
    if which == "L":
        j = jL * df[:, None]
    elif which == "R":
        j = -jR * df[:, None]
    else:
        j = 0.5 * (jL - jR) * df[:, None]
    Is_in = -pref * np.sum(W[:, None] * j, 0)
    return Is_in[3], -Is_in[2]

for NE in (300,):
    print("full NE", NE, "V=0:", full(0.0, NE=NE), " V=0.3:", full(0.3, NE=NE))
f0 = full(0.0)
print(f"{'V':>6} {'par full':>11} {'par L':>11} {'perp full-eq':>13} {'perp L':>11} {'perp R':>11} {'perp sym':>11}")
for V in [-0.4, -0.2, -0.1, 0.1, 0.2, 0.4]:
    fu = full(V); sL = split(V, "L"); sR = split(V, "R"); sS = split(V, "S")
    print(f"{V:6.2f} {fu[0]:11.3e} {sL[0]:11.3e} {fu[1]-f0[1]:13.3e} {sL[1]:11.3e} {sR[1]:11.3e} {sS[1]:11.3e}")
