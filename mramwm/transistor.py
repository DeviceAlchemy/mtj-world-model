"""
Transistor world model: two interchangeable n-FET engines.

  1. TopOfBarrierFET  - physics: ballistic top-of-barrier model (NEGF ballistic limit)
                        with backscattering and series resistance.
  2. VirtualSourceFET - compact: MIT Virtual-Source model.

Both are calibrated to the same typical 16 nm-class FinFET targets. FETTable pre-computes
either one on a voltage grid for fast, differentiable lookup.

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import math
import numpy as np
import torch

DT = torch.float64
Q, HBAR, M0, KB, EPS0 = 1.602176634e-19, 1.054571817e-34, 9.1093837e-31, 1.380649e-23, 8.8541878128e-12

# Typical 16 nm-class FinFET (per fin): fin height 37 nm, width 8 nm, Lg 20 nm, EOT 0.9 nm.
# Targets per fin at T = 300 K: Ion = 55 uA (Vgs = Vds = 0.8 V), Ilin = 13 uA (Vgs = 0.8, Vds = 0.05 V),
# Ioff = 1 nA (Vgs = 0, Vds = 0.8 V),
# SS = 70 mV/dec, DIBL = 50 mV/V.  
# NOTE: These are representative values, not a foundry PDK.
TARGETS = dict(Vdd=0.8, Ion=55e-6, Ilin=13e-6, Ioff=1e-9, SS=0.070, DIBL=0.050)
FIN = dict(W_eff=2 * 37e-9 + 8e-9, L=20e-9, EOT=0.9e-9, T=300.0)

def _F_half(eta):
    """Normalized Fermi-Dirac integral F_1/2 (Bednarczyk & Bednarczyk 1978, rel. error < 0.4%)."""
    nu = eta**4 + 50 + 33.6 * eta * (1 - 0.68 * torch.exp(-0.17 * (eta + 1) ** 2))
    return 1.0 / (torch.exp(-eta) + 0.75 * math.sqrt(math.pi) * nu ** (-0.375))

def _solve_series_R(f_int, Vgs, Vds, Rs, Rd, iters=40):
    hi = f_int(Vgs, Vds).clamp(min=0)
    lo = torch.zeros_like(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        g = mid - f_int(Vgs - mid * Rs, Vds - mid * (Rs + Rd))
        lo, hi = torch.where(g < 0, mid, lo), torch.where(g < 0, hi, mid)
    return 0.5 * (lo + hi)

class TopOfBarrierFET:

    def __init__(self, E0=0.28, alpha_G=0.85, alpha_D=0.02, m_eff=0.19, gv=2, lam=10e-9,
                 t_dark=0.5e-9, p_kT=0.5, R_sd=1500.0, **fin):
        f = {**FIN, **fin}
        self.W, self.L, self.EOT, self.T = f["W_eff"], f["L"], f["EOT"], f["T"]
        self.E0, self.aG, self.aD, self.m, self.gv, self.lam, self.R = E0, alpha_G, alpha_D, m_eff, gv, lam, R_sd
        self.t_dark, self.p_kT = t_dark, p_kT
        self.kT = KB * self.T / Q                             
        m = m_eff * M0
        self.N2D = gv * m * KB * self.T / (math.pi * HBAR**2) 
        self.Jc = Q * gv * math.sqrt(2 * m) * (KB * self.T) ** 1.5 / (math.pi**2 * HBAR**2)  # A/m
        self.CG = EPS0 * 3.9 / (self.EOT + 3.9 / 11.7 * t_dark) 
        self.CS = self.CG / alpha_G 
        self.N0 = self._N(torch.tensor(0.0, dtype=DT), torch.tensor(0.0, dtype=DT))

    def _N(self, U, Vds):
        eS = (-self.E0 - U) / self.kT
        eD = eS - Vds / self.kT
        return 0.5 * self.N2D * (torch.nn.functional.softplus(eS) + torch.nn.functional.softplus(eD))

    def intrinsic(self, Vgs, Vds):
        Vgs, Vds = torch.broadcast_tensors(torch.as_tensor(Vgs, dtype=DT), torch.as_tensor(Vds, dtype=DT))
        UL = -(self.aG * Vgs + self.aD * Vds)
        U = UL.clone()
        for _ in range(25):
            N = self._N(U, Vds)
            eS = (-self.E0 - U) / self.kT
            eD = eS - Vds / self.kT
            dN = -0.5 * self.N2D / self.kT * (torch.sigmoid(eS) + torch.sigmoid(eD))
            f = U - UL - Q * (N - self.N0) / self.CS
            df = 1 - Q * dN / self.CS
            U = U - f / df
        eS = (-self.E0 - U) / self.kT
        eD = eS - Vds / self.kT
        Ib = self.W * self.Jc * (math.sqrt(math.pi) / 2) * (_F_half(eS) - _F_half(eD))
        ell = self.L * (self.kT / (self.kT + Vds.clamp(min=0))) ** self.p_kT 
        Tr = self.lam / (self.lam + ell)
        return Ib * Tr / (2 - Tr)

    def current(self, Vgs, Vds):
        """Drain current per fin [A] (Vds >= 0), with series resistance."""
        Vgs, Vds = torch.broadcast_tensors(torch.as_tensor(Vgs, dtype=DT), torch.as_tensor(Vds, dtype=DT))
        return _solve_series_R(self.intrinsic, Vgs, Vds, self.R / 2, self.R / 2)

    def params(self):
        return dict(E0=self.E0, alpha_G=self.aG, alpha_D=self.aD, m_eff=self.m, lam=self.lam, t_dark=self.t_dark, p_kT=self.p_kT, R_sd=self.R)

class VirtualSourceFET:

    def __init__(self, VT0=0.36, n0=1.18, delta=0.05, vx0=1.0e5, mu=0.025, alpha=3.5, beta=1.8,
                 R_sd=1500.0, **fin):
        f = {**FIN, **fin}
        self.W, self.L, self.EOT, self.T = f["W_eff"], f["L"], f["EOT"], f["T"]
        self.VT0, self.n0, self.d, self.vx0, self.mu, self.a, self.b, self.R = VT0, n0, delta, vx0, mu, alpha, beta, R_sd
        self.phit = KB * self.T / Q
        self.Cinv = EPS0 * 3.9 / (self.EOT + 0.4e-9) 

    def intrinsic(self, Vgs, Vds):
        Vgs, Vds = torch.broadcast_tensors(torch.as_tensor(Vgs, dtype=DT), torch.as_tensor(Vds, dtype=DT))
        pt, n = self.phit, self.n0
        VT = self.VT0 - self.d * Vds
        Ff = torch.sigmoid(-(Vgs - (VT - self.a * pt / 2)) / (self.a * pt))
        Qx = self.Cinv * n * pt * torch.nn.functional.softplus((Vgs - (VT - self.a * pt * Ff)) / (n * pt))
        Vdsats = self.vx0 * self.L / self.mu
        Vdsat = Vdsats * (1 - Ff) + pt * Ff
        x = Vds.clamp(min=0) / Vdsat
        Fsat = x / (1 + x**self.b) ** (1 / self.b)
        return self.W * Qx * self.vx0 * Fsat

    def current(self, Vgs, Vds):
        Vgs, Vds = torch.broadcast_tensors(torch.as_tensor(Vgs, dtype=DT), torch.as_tensor(Vds, dtype=DT))
        return _solve_series_R(self.intrinsic, Vgs, Vds, self.R / 2, self.R / 2)

    def params(self):
        return dict(VT0=self.VT0, n0=self.n0, delta=self.d, vx0=self.vx0, mu=self.mu, R_sd=self.R)

def figures_of_merit(fet, Vdd=None):
    """Ion, Ioff, subthreshold slope SS [V/dec] and DIBL [V/V] per fin."""
    Vdd = TARGETS["Vdd"] if Vdd is None else Vdd
    Ion = float(fet.current(Vdd, Vdd))
    Ioff = float(fet.current(0.0, Vdd))
    vg = torch.linspace(-0.1, 0.25, 71, dtype=DT)
    lg_hi = torch.log10(fet.current(vg, Vdd))
    lg_lo = torch.log10(fet.current(vg, 0.05))
    SS = float(0.005 / (lg_hi[21] - lg_hi[20])) 
    lvl = math.log10(1e-7)
    vt_hi = float(np.interp(lvl, lg_hi.numpy(), vg.numpy()))
    vt_lo = float(np.interp(lvl, lg_lo.numpy(), vg.numpy()))
    Ilin = float(fet.current(Vdd, 0.05))
    return dict(Ion=Ion, Ilin=Ilin, Ioff=Ioff, SS=SS, DIBL=(vt_lo - vt_hi) / (Vdd - 0.05))

def calibrate(kind="tob", targets=None, verbose=False):
    """Fit an engine's free parameters to the technology targets (least squares in log space)."""
    from scipy.optimize import least_squares
    t = {**TARGETS, **(targets or {})}
    if kind == "tob":
        names, x0, lo, hi = ["E0", "alpha_G", "alpha_D", "lam", "t_dark", "p_kT"], \
            [0.28, 0.85, 0.03, 10e-9, 0.5e-9, 0.5], [0.0, 0.6, 0.0, 2e-9, 0.0, 0.05], [0.6, 0.98, 0.2, 40e-9, 2.0e-9, 1.0]
        make = lambda p: TopOfBarrierFET(**dict(zip(names, p)))
    else:
        names, x0, lo, hi = ["VT0", "n0", "delta", "vx0", "mu"], [0.36, 1.18, 0.05, 6e4, 0.025], \
            [0.1, 1.0, 0.0, 2e4, 0.003], [0.6, 1.6, 0.2, 3e5, 0.1]
        make = lambda p: VirtualSourceFET(**dict(zip(names, p)))
    scale = np.array(x0)

    def res(z):
        f = figures_of_merit(make(z * scale), t["Vdd"])
        return [math.log(f["Ion"] / t["Ion"]), math.log(f["Ilin"] / t["Ilin"]), 0.3 * math.log(f["Ioff"] / t["Ioff"]),
                (f["SS"] - t["SS"]) / 0.005, (f["DIBL"] - t["DIBL"]) / 0.01]

    sol = least_squares(res, np.ones(len(x0)), bounds=(np.array(lo) / scale, np.array(hi) / scale),
                        diff_step=1e-3)
    fet = make(sol.x * scale)
    if verbose:
        print(kind, {k: round(v, 5) for k, v in fet.params().items()}, figures_of_merit(fet))
    return fet

class FETTable:
    """Per-fin I_D(V_GS, V_DS) of an engine on a fine grid; bilinear, differentiable lookup.
    Negative V_DS is handled by source/drain symmetry."""

    def __init__(self, fet, vgs=(-0.5, 1.8), vds=(0.0, 1.8), step=0.004):
        self.g0, self.d0, self.h = vgs[0], vds[0], step
        G = torch.arange(vgs[0], vgs[1] + 1e-9, step, dtype=DT)
        D = torch.arange(vds[0], vds[1] + 1e-9, step, dtype=DT)
        with torch.no_grad():
            self.I = fet.current(G[:, None], D[None, :])
        self.nG, self.nD = self.I.shape
        self.name = type(fet).__name__

    def _lookup(self, Vgs, Vds):
        gi = ((Vgs - self.g0) / self.h).clamp(0, self.nG - 1 - 1e-9)
        di = ((Vds - self.d0) / self.h).clamp(0, self.nD - 1 - 1e-9)
        i0, j0 = gi.floor().long(), di.floor().long()
        a, b = gi - i0, di - j0
        I = self.I
        return ((1 - a) * (1 - b) * I[i0, j0] + a * (1 - b) * I[i0 + 1, j0]
                + (1 - a) * b * I[i0, j0 + 1] + a * b * I[i0 + 1, j0 + 1])

    def current(self, Vgs, Vds):
        Vgs, Vds = torch.broadcast_tensors(torch.as_tensor(Vgs, dtype=DT), torch.as_tensor(Vds, dtype=DT))
        pos = self._lookup(Vgs, Vds.clamp(min=0))
        neg = -self._lookup(Vgs - Vds, (-Vds).clamp(min=0))           # swap source and drain
        return torch.where(Vds >= 0, pos, neg)

# Engines calibrated to TARGETS with calibrate() (exact match to all five targets).
CALIBRATED = {
    "tob": dict(E0=0.264406, alpha_G=0.850711, alpha_D=0.0267164, lam=12.7226e-9, t_dark=1.11989e-9,
                p_kT=0.169186, R_sd=1500.0),
    "mvs": dict(VT0=0.353358, n0=1.126363, delta=0.0332549, vx0=60246.67, mu=0.00925351, R_sd=1500.0),
}

def make_fet(kind="tob", **override):
    cls = TopOfBarrierFET if kind == "tob" else VirtualSourceFET
    return cls(**{**CALIBRATED[kind], **override})

def pelgrom_sigma_vt(n_fin, A_VT=1.2e-3 * 1e-6, fin=FIN):
    return A_VT / math.sqrt(n_fin * fin["W_eff"] * fin["L"])