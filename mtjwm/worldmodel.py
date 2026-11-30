"""
MTJ world model: physics-based prediction engine for magnetic tunnel junctions.

It contains 1. A physics-aware neural-network surrogate, trained on 
                Non-Equilibrium Green's Function (NEGF) based quantum transport calculations.
            2. A Fokker-Planck model of thermally driven free-layer magnetization dynamics.
            
   design x, V(t) --[transport surrogate]--> G_P, G_AP, a_par, a_perp, a_eq
                  --[reduction]------------> r(t), h(t), Delta, s-clock
                  --[Fokker-Planck]--------> P(m_z, t) -> R(t) distribution, WER, read disturb

Every step is a torch op, so gradients flow from any objective back to the stack
parameters and the pulse shape. `PhysicsOracle` evaluates the same quantities with
the exact NEGF instead of the surrogate (ground truth for validation).

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import numpy as np
import torch
from .params import HBAR, Q
from .fpe import FPEGrid, generator, mass_P
from .transport_surrogate import Ensemble

GAMMA = 1.76e7          # rad / (s Oe)
KB_ERG = 1.38e-16       # erg / K

DT = torch.float64

def T_(x):
    return torch.as_tensor(x, dtype=DT)

class Magnet:
    """Free-layer macrospin properties (CGS; thickness in nm).
    Inputs may be torch tensors, so they can be optimized."""

    def __init__(self, Ku=2.42e4, t_free_nm=2.0, Ms=1100.0, alpha=0.01, T=300.0, Hz_Oe=0.0):
        self.Ku, self.t, self.Ms, self.alpha, self.T, self.Hz = map(T_, (Ku, t_free_nm, Ms, alpha, T, Hz_Oe))

    def vol_cc(self, area):
        return T_(area) * 1e4 * self.t * 1e-7

    def Hk(self):
        return 2 * self.Ku / self.Ms

    def Delta(self, area):
        return self.Ku * self.vol_cc(area) / (KB_ERG * self.T)

    def I_H_conv(self, area):
        return HBAR / 2 / Q / (self.Ms * self.vol_cc(area) * self.Hk() * 1e-7)

    def s_per_ns(self):
        return self.alpha * GAMMA * self.Hk() * 1e-9 / (1 + self.alpha**2)

class MTJWorldModel:
    def __init__(self, transport, n_grid=120):
        """transport: function (x, V, area) -> dict of I_P, I_AP, a_par, a_perp, a_eq.
        Use the neural-network Ensemble (fast) or PhysicsOracle (exact NEGF, for validation)."""
        self.transport = transport.transport if isinstance(transport, Ensemble) else transport
        self.grid = FPEGrid(n_grid)

    # ---------------- Reduction to (r, h, Delta) ----------------
    def conditions(self, x, mag: Magnet, area, V):
        tr = self.transport(x, T_(V), area)
        conv = mag.I_H_conv(area)
        i_par = tr["a_par"] * conv
        i_perp = (tr["a_perp"] + tr["a_eq"]) * conv
        r = i_par / mag.alpha
        h = mag.Hz / mag.Hk() - i_perp
        return r, h, mag.Delta(area), tr

    # ---------------- State Distributions ----------------
    def equilibrium(self, mag, area, state, x=None):
        h = mag.Hz / mag.Hk()
        if x is not None:   # interlayer exchange acts as an effective field even at V = 0
            r0, h, _, _ = self.conditions(x, mag, area, torch.zeros_like(T_(mag.Ku)) + 1e-4)
        return self.grid.boltzmann(mag.Delta(area), h, hemisphere=state)

    def step(self, p, x, mag, area, V, t_ns):
        r, h, D, tr = self.conditions(x, mag, area, V)
        L = generator(self.grid, r, h, D)
        s = T_(t_ns) * mag.s_per_ns()
        P = torch.linalg.matrix_exp(L * s[..., None, None])
        return torch.clamp((P @ p[..., None])[..., 0], min=0.0), tr

    def run_waveform(self, x, mag, area, Vs, ts_ns, p0):
        """Piecewise-constant bias waveform. Returns list of distributions after each segment."""
        out, p = [], p0
        for V, t in zip(Vs, ts_ns):
            p, _ = self.step(p, x, mag, area, V, t)
            out.append(p)
        return out

    # ---------------- Figures of Merit ----------------
    def switch_prob(self, x, mag, area, V, t_ns, start="AP"):
        p0 = self.equilibrium(mag, area, start)
        p, _ = self.step(p0, x, mag, area, V, t_ns)
        return mass_P(self.grid, p) if start == "AP" else 1 - mass_P(self.grid, p)

    def write_error(self, x, mag, area, V, t_ns, start="AP"):
        return torch.clamp(1 - self.switch_prob(x, mag, area, V, t_ns, start), min=1e-300)

    def read_disturb(self, x, mag, area, V_read, t_ns, state="P"):
        return torch.clamp(self.switch_prob(x, mag, area, V_read, t_ns, start=state), min=1e-300)

    def resistance_moments(self, p, x, area, V):
        """Mean and std of R given a state distribution p (R(u) from I = I0 + I1 u)."""
        tr = self.transport(x, T_(V), area)
        I0 = 0.5 * (tr["I_P"] + tr["I_AP"])
        I1 = 0.5 * (tr["I_P"] - tr["I_AP"])
        R = T_(V)[..., None] / (I0[..., None] + I1[..., None] * self.grid.u)
        m = (p * R).sum(-1)
        return m, torch.sqrt(torch.clamp((p * R**2).sum(-1) - m**2, min=0))

    def thermal_stability(self, x, mag, area):
        """Effective barrier Delta (1 - |h|)^2 including interlayer exchange and Hz."""
        _, h, D, _ = self.conditions(x, mag, area, torch.zeros_like(T_(mag.Ku)) + 1e-4)
        return D * (1 - h.abs()) ** 2


class PhysicsOracle:
    """Ground-truth transport physics for the world model: exact NEGF on a bias grid
    for verification of the surrogate predictions."""

    def __init__(self, x, Vs=None, numerics=None):
        from .transport_dataset import params_from_vector, NUM
        from .negf import transport_features, MTJDevice
        self.x = np.asarray(x, float)
        self.Vs = np.linspace(-0.6, 0.6, 25) if Vs is None else np.asarray(Vs)
        self.Vs = self.Vs[np.abs(self.Vs) > 1e-3]
        p = params_from_vector(self.x, area=1.0)
        f = transport_features(p, self.Vs, dev=MTJDevice(p), **(numerics or NUM))
        self.f = f
        from scipy.interpolate import CubicSpline
        self.spl = {k: CubicSpline(self.Vs, f[k] / self.Vs) for k in ("I_P", "I_AP")}
        Iavg = 0.5 * (f["I_P"] + f["I_AP"])
        self.spl["eta_par"] = CubicSpline(self.Vs, f["a_par"] / Iavg)
        self.spl["eta_perp"] = CubicSpline(self.Vs, f["a_perp"] / Iavg)
        self.a_eq = f["a_eq"] if "a_eq" in f else f["a_perp_eq"]

    def transport(self, x, V, area):
        Vn = np.asarray(T_(V).detach())
        area = float(area)
        I_P = T_(self.spl["I_P"](Vn) * Vn * area)
        I_AP = T_(self.spl["I_AP"](Vn) * Vn * area)
        Iavg = 0.5 * (I_P + I_AP)
        return {"I_P": I_P, "I_AP": I_AP, "TMR": I_P / I_AP - 1,
                "RA_P_ohm_um2": T_(1e12 / self.spl["I_P"](Vn)),
                "a_par": T_(self.spl["eta_par"](Vn)) * Iavg, "a_perp": T_(self.spl["eta_perp"](Vn)) * Iavg,
                "a_eq": T_(self.a_eq * area) + 0 * I_P}

    __call__ = transport
