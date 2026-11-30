"""
Generate NEGF transport data over the design space (Sobol sampling).
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import numpy as np
from scipy.stats import qmc
from .params import DeviceParams, DESIGN_BOUNDS, DESIGN_KEYS
from .negf import transport_features, MTJDevice

V_GRID = np.array([-0.6, -0.5, -0.4, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, -0.02,
                   0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
REF_AREA = 1e-14          # every sample computed at this area; currents scale exactly with area
NUM = dict(NE=40, NEt=32, NE_full=100, NEt_full=28)

def sample_designs(n, seed=0):
    s = qmc.Sobol(len(DESIGN_KEYS), scramble=True, seed=seed).random(n)
    lo = np.array([DESIGN_BOUNDS[k][0] for k in DESIGN_KEYS])
    hi = np.array([DESIGN_BOUNDS[k][1] for k in DESIGN_KEYS])
    X = lo + s * (hi - lo)
    X[:, DESIGN_KEYS.index("tox_A")] = np.round(X[:, DESIGN_KEYS.index("tox_A")] * 4) / 4  # lattice-exact
    return X


def params_from_vector(x, area=REF_AREA, T=300.0):
    kw = {k: float(v) for k, v in zip(DESIGN_KEYS, x)}
    kw["delta"] = kw.pop("delta_ratio") * kw["Ef"]
    return DeviceParams(**kw, area=area, T=T)


def run_one(x):
    p = params_from_vector(x)
    f = transport_features(p, V_GRID, dev=MTJDevice(p), **NUM)
    return np.stack([f["I_P"], f["I_AP"], f["a_par"], f["a_perp"]], -1), f["a_perp_eq"]