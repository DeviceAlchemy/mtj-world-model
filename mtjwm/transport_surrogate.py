"""
Physics-structured neural surrogate of the NEGF transport (deep ensemble).
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import numpy as np
import torch
import torch.nn as nn
from .params import DESIGN_BOUNDS, DESIGN_KEYS

LO = torch.tensor([DESIGN_BOUNDS[k][0] for k in DESIGN_KEYS], dtype=torch.float64)
HI = torch.tensor([DESIGN_BOUNDS[k][1] for k in DESIGN_KEYS], dtype=torch.float64)
V_MAX = 0.6

def normalize_x(x):
    return 2 * (x - LO) / (HI - LO) - 1

def targets_from_raw(X, Y, EQ, V, area):
    """Raw NEGF arrays -> (inputs, V-dependent targets, eq targets)."""
    n, nv = Y.shape[:2]
    I_P, I_AP, a_par, a_perp = [Y[..., k] for k in range(4)]
    Iavg = 0.5 * (I_P + I_AP)
    T = np.stack([np.log(I_P / V / area), np.log(I_AP / V / area), a_par / Iavg, a_perp / Iavg], -1)
    Xi = np.concatenate([np.repeat(X[:, None, :], nv, 1), np.broadcast_to(V[None, :, None], (n, nv, 1))], -1)
    return Xi.reshape(-1, X.shape[1] + 1), T.reshape(-1, 4), EQ / area

class MLP(nn.Module):
    def __init__(self, nin, nout, width=192, depth=4):
        super().__init__()
        layers, d = [], nin
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, nout))
        self.net = nn.Sequential(*layers).double()

    def forward(self, x):
        return self.net(x)

class TransportSurrogate(nn.Module):
    """One ensemble member."""

    def __init__(self):
        super().__init__()
        self.f = MLP(len(DESIGN_KEYS) + 1, 4)
        self.g = MLP(len(DESIGN_KEYS), 1, width=96, depth=3)
        self.register_buffer("t_mu", torch.zeros(4, dtype=torch.float64))
        self.register_buffer("t_sd", torch.ones(4, dtype=torch.float64))
        self.register_buffer("e_sd", torch.ones(1, dtype=torch.float64))

    def forward(self, x, V):
        xn = normalize_x(x)
        V = torch.as_tensor(V, dtype=torch.float64)
        shape = torch.broadcast_shapes(xn.shape[:-1], V.shape)
        xb = xn.expand(shape + (xn.shape[-1],))
        h = torch.cat([xb, (V.expand(shape) / V_MAX)[..., None]], -1)
        y = self.f(h) * self.t_sd + self.t_mu
        eq = self.g(xn)[..., 0] * self.e_sd[0]
        return y, eq

class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def raw(self, x, V):
        ys, eqs = zip(*[m(x, V) for m in self.members])
        return torch.stack(ys), torch.stack(eqs)

    def transport(self, x, V, area):
        """Predicted currents, conductances, TMR, RA and torques (averaged over the 5 networks),
        plus their disagreement as an uncertainty estimate.
        x: (..., 6) design, V: (...) volts, area: m²."""
        Y, EQ = self.raw(x, V)
        y, eq = Y.mean(0), EQ.mean(0)
        G_P = torch.exp(y[..., 0]) * area
        G_AP = torch.exp(y[..., 1]) * area
        I_P, I_AP = G_P * V, G_AP * V
        Iavg = 0.5 * (I_P + I_AP)
        return {
            "I_P": I_P, "I_AP": I_AP, "G_P": G_P, "G_AP": G_AP,
            "TMR": G_P / G_AP - 1,
            "RA_P_ohm_um2": 1e12 / torch.exp(y[..., 0]),
            "a_par": y[..., 2] * Iavg, "a_perp": y[..., 3] * Iavg, "a_eq": eq * area,
            "eta_par": y[..., 2], "eta_perp": y[..., 3],
            "unc_logG": Y[..., :2].std(0).max(-1).values,
        }

def save_ensemble(ens, path):
    torch.save({"state": ens.state_dict(), "n": len(ens.members)}, path)

def load_ensemble(path):
    d = torch.load(path, weights_only=False)
    ens = Ensemble([TransportSurrogate() for _ in range(d["n"])])
    ens.load_state_dict(d["state"])
    ens.eval()
    return ens