"""
Check the RGF engine against a dense-inverse NEGF.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run: python scripts/test_negf.py
"""

import sys, time
import numpy as np
sys.path.insert(0, ".")
from mtjwm.negf import MTJDevice, unit_m, SIG, I2

from mtjwm.params import PRESETS

def dense_bond_current(dev, E, Et, V, m, eta, bond):
    N = dev.N
    H = dev.onsite(np.array([Et]), V, m)[0]
    Hf = np.zeros((2 * N, 2 * N), complex)
    for i in range(N):
        Hf[2*i:2*i+2, 2*i:2*i+2] = H[i]
    for i in range(N - 1):
        Hf[2*i:2*i+2, 2*i+2:2*i+4] = -dev.tb[i] * I2
        Hf[2*i+2:2*i+4, 2*i:2*i+2] = -dev.tb[i] * I2
    SL, SR = dev.self_energies(np.array([E]), np.array([Et]), V, m, eta)
    S = np.zeros_like(Hf)
    S[:2, :2] = SL[0]
    S[-2:, -2:] = SR[0]
    G = np.linalg.inv((E + 1j*eta) * np.eye(2*N) - Hf - S)
    GL = np.zeros_like(Hf); GL[:2, :2] = 1j*(SL[0]-SL[0].conj().T)
    GR = np.zeros_like(Hf); GR[-2:, -2:] = 1j*(SR[0]-SR[0].conj().T)
    out = []
    for Gam in (GL, GR):
        A = G @ Gam @ G.conj().T
        c, r = bond, bond + 1
        Iop = 1j*(Hf[2*c:2*c+2, 2*r:2*r+2] @ A[2*r:2*r+2, 2*c:2*c+2] - A[2*c:2*c+2, 2*r:2*r+2] @ Hf[2*r:2*r+2, 2*c:2*c+2])
        out.append([np.trace(Iop).real] + [np.trace(Iop @ SIG[k]).real for k in range(3)])
    return np.array(out)

p = PRESETS["IEEE_1"]
dev = MTJDevice(p)
rng = np.random.default_rng(0)
maxerr = 0
for _ in range(6):
    E = p.Ef + rng.uniform(-0.3, 0.3); Et = rng.uniform(0, 1.0); V = rng.uniform(-0.5, 0.5)
    m = unit_m(rng.uniform(0, np.pi), rng.uniform(0, 2*np.pi))
    for bond in (dev.bond_charge, dev.bond_spin):
        ref = dense_bond_current(dev, E, Et, V, m, 1e-12, bond)
        got = dev.bond_currents(np.array([E]), np.array([Et]), V, m, bonds=[bond])[bond]
        got = np.array([got[0][0], got[1][0]])
        err = np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-300)
        maxerr = max(maxerr, err)
print("max relative error RGF vs dense:", maxerr)

# speed
B = 4000
E = p.Ef + rng.uniform(-0.3, 0.3, B); Et = rng.uniform(0, 2, B)
t = time.time(); dev.bond_currents(E, Et, 0.3, unit_m(1.0)); print(f"{B} (E,Et) points: {time.time()-t:.3f} s")
