"""
1T-1MTJ cell world model: MTJ world model + transistor world model.

The transistor and MTJ share one current, and the voltage across MTJ voltage depends on 
its state. KCL/KVL was solved at every m_z point of the Fokker-Planck grid, so switching
includes the transistor's resistance, word-line voltage, threshold mismatch and source
degeneration.

    supply --- line R --- MTJ --- node X --- FET --- ground      (MTJ on the drain side)
    supply --- FET --- node X --- MTJ --- line R --- ground      (MTJ on the source side:
                                                                 V_GS = V_WL - V_X)

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import torch
from mtjwm.fpe import FPEGrid, _bern
from mtjwm.worldmodel import Magnet, T_

DT = torch.float64

def generator_drift(grid: FPEGrid, v, Delta):
    """Fokker-Planck rate matrix when the drift depends on the MTJ state."""
    v = torch.as_tensor(v, dtype=DT)
    Delta = torch.as_tensor(Delta, dtype=DT)
    Delta = Delta.expand(v.shape[:-1]) if Delta.dim() <= v.dim() - 1 else Delta
    uf = grid.uf
    a = 1 - uf**2
    D = 1.0 / (2 * Delta[..., None])
    z = v * grid.delta / D
    coef = a * D / grid.delta
    # flux J_f (left -> right) = c_plus * rho_i - c_minus * rho_{i+1},   rho = p / du
    c_plus = coef * _bern(-z) / grid.du[:-1]
    c_minus = coef * _bern(z) / grid.du[1:]
    n = grid.n
    L = torch.zeros(v.shape[:-1] + (n, n), dtype=DT)
    idx = torch.arange(n - 1)
    # dp_i/ds = J_{i-1/2} - J_{i+1/2}
    L[..., idx, idx] -= c_plus
    L[..., idx + 1, idx] += c_plus
    L[..., idx + 1, idx + 1] -= c_minus
    L[..., idx, idx + 1] += c_minus
    return L

class MTJTable:
    """MTJ currents and torques per unit area vs voltage, for one stack."""

    def __init__(self, transport, x, V_max=0.6, step=0.002):
        self.V = torch.arange(-V_max, V_max + 1e-9, step, dtype=DT)
        self.h, self.V0 = step, -V_max
        tr = transport(x, self.V, 1.0)
        self.I0 = 0.5 * (tr["I_P"] + tr["I_AP"])
        self.I1 = 0.5 * (tr["I_P"] - tr["I_AP"])
        self.a_par, self.a_perp = tr["a_par"], tr["a_perp"]
        self.a_eq = (tr["a_eq"] + 0 * self.V)[len(self.V) // 2]

    def __call__(self, V):
        """Per-unit-area I0, I1, a_par, a_perp at bias V (any shape)."""
        f = ((V - self.V0) / self.h).clamp(0, len(self.V) - 1 - 1e-9)
        i = f.floor().long()
        w = f - i
        lerp = lambda y: (1 - w) * y[i] + w * y[i + 1]
        return lerp(self.I0), lerp(self.I1), lerp(self.a_par), lerp(self.a_perp)

class Cell:
    """One 1T-1MTJ bit cell.
    
    mtj: MTJTable, fet: FETTable (per fin), mag: Magnet, area: MTJ area [m²]
    mtj_on_source: which write direction has the MTJ on the transistor's source side
                   (source degeneration). Default: only the easy write (AP->P).
    """

    def __init__(self, mtj, fet, mag, area, n_fin=2, V_WL=1.0, mtj_on_source=None, n_grid=120):
        self.mtj, self.fet, self.mag, self.area = mtj, fet, mag, area
        self.n_fin, self.V_WL = T_(n_fin), T_(V_WL)
        self.on_source = mtj_on_source or {"P2AP": False, "AP2P": True}
        self.grid = FPEGrid(n_grid)

    # --------------------------------KCL---------------------------------- 
    def solve(self, V_supply, polarity, u, R_line=0.0, a_fac=1.0, ra_fac=1.0, dVth=0.0, V_WL=None,
              iters=48):
        """MTJ voltage (magnitude) and cell current at magnetization u.
        polarity: "P2AP" (V_MTJ > 0) or "AP2P" (V_MTJ < 0)."""
        sgn = 1.0 if polarity == "P2AP" else -1.0
        src = self.on_source[polarity]
        V_WL = self.V_WL if V_WL is None else T_(V_WL)
        Aeff = self.area * T_(a_fac) / T_(ra_fac)                     # currents scale with area / RA
        Vs, R, dV = T_(V_supply), T_(R_line), T_(dVth)

        def resid(Vm):
            I0, I1, _, _ = self.mtj(sgn * Vm)
            Im = (Aeff * (I0 + I1 * u)).abs()
            if src:
                Vx = Vm + Im * R
                If = self.n_fin * self.fet.current(V_WL - Vx - dV, Vs - Vx)
            else:
                If = self.n_fin * self.fet.current(V_WL - dV, Vs - Vm - Im * R)
            return If - Im, Im

        shape = torch.broadcast_shapes(T_(u).shape, Aeff.shape, Vs.shape, R.shape, dV.shape, V_WL.shape)
        lo = torch.zeros(shape, dtype=DT)
        hi = torch.minimum(Vs.expand(shape), torch.full(shape, float(-self.mtj.V0), dtype=DT)).detach()
        hi0 = hi.clone()
        with torch.no_grad():
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                F, _ = resid(mid)
                lo, hi = torch.where(F > 0, mid, lo), torch.where(F > 0, hi, mid)
        Vm = 0.5 * (lo + hi)
        e = 1e-4                                                      # one Newton step: implicit gradients
        dF = ((resid(Vm + e)[0] - resid(Vm - e)[0]) / (2 * e)).detach()
        F, _ = resid(Vm)
        capped = hi0 - Vm < 1e-6                                       # MTJ would exceed the table range
        step = F / torch.where(dF.abs() > 0, dF, torch.ones_like(dF))
        Vm = torch.where(capped, Vm, Vm - step)
        return Vm, resid(Vm)[1]

    def drift(self, V_supply, polarity, R_line=0.0, a_fac=1.0, ra_fac=1.0, ku_fac=1.0, dVth=0.0, V_WL=None):
        """Drift v(u) on the Fokker-Planck grid, barrier Delta, and cell current (for energy)."""
        sgn = 1.0 if polarity == "P2AP" else -1.0
        cols = lambda t: T_(t)[..., None]
        uf, uc = self.grid.uf, self.grid.u
        args = dict(R_line=cols(R_line), a_fac=cols(a_fac), ra_fac=cols(ra_fac), dVth=cols(dVth),
                    V_WL=None if V_WL is None else cols(V_WL))
        Vm, _ = self.solve(cols(V_supply), polarity, uf, **args)
        _, Ic = self.solve(cols(V_supply), polarity, uc, **args)
        _, _, ap, aq = self.mtj(sgn * Vm)
        mag = self.cell_magnet(ku_fac)
        A = self.area * T_(a_fac)
        conv = mag.I_H_conv(A)[..., None]
        scale = (T_(a_fac) / T_(ra_fac))[..., None] * self.area
        i_par = ap * scale * conv
        i_perp = (aq + self.mtj.a_eq) * scale * conv
        v = i_par / mag.alpha + mag.g(sgn * Vm) * uf + (mag.Hz / mag.Hk())[..., None] - i_perp
        return v, mag.Delta(A), Ic, Vm

    def cell_magnet(self, ku_fac=1.0):
        m = self.mag
        return Magnet(Ku=m.Ku * T_(ku_fac), t_free_nm=m.t, Ms=m.Ms, alpha=m.alpha, T=m.T, Hz_Oe=m.Hz, xi1=m.xi1, xi2=m.xi2)

    # --------------------------------- operations ---------------------------------
    def _equilibrium(self, Delta, h, state):
        return self.grid.boltzmann(Delta, h, hemisphere=state)

    def h_rest(self, a_fac=1.0, ra_fac=1.0, ku_fac=1.0):
        """Normalized z field at zero bias (interlayer exchange + applied field)."""
        mag = self.cell_magnet(ku_fac)
        A = self.area * T_(a_fac)
        return mag.Hz / mag.Hk() - self.mtj.a_eq * self.area * T_(a_fac) / T_(ra_fac) * mag.I_H_conv(A)

    def write(self, V_supply, polarity, t_ns, n_sub=6, **var):
        """Write error rate, supply energy [J] and final state distribution.
        var: optional line resistance, variation factors and word-line voltage."""
        start = "P" if polarity == "P2AP" else "AP"
        v, Delta, Ic, Vm = self.drift(V_supply, polarity, **var)
        mag = self.cell_magnet(var.get("ku_fac", 1.0))
        h0 = self.h_rest(var.get("a_fac", 1.0), var.get("ra_fac", 1.0), var.get("ku_fac", 1.0))
        p = self._equilibrium(Delta, h0, start)
        L = generator_drift(self.grid, v, Delta)
        s = T_(t_ns) * mag.s_per_ns()
        Pd = torch.linalg.matrix_exp(L * (s / n_sub)[..., None, None])
        dt = T_(t_ns) * 1e-9 / n_sub
        E = 0.0
        Iavg_prev = (p * Ic).sum(-1)
        for _ in range(n_sub):
            p = torch.clamp((Pd @ p[..., None])[..., 0], min=0.0)
            Iavg = (p * Ic).sum(-1)
            E = E + T_(V_supply) * 0.5 * (Iavg_prev + Iavg) * dt
            Iavg_prev = Iavg
        in_P = (self.grid.u > 0)
        stay = (p * (in_P if start == "P" else ~in_P)).sum(-1)
        flip = (p * (~in_P if start == "P" else in_P)).sum(-1)
        return dict(WER=stay.clamp(min=1e-300), flip=flip.clamp(min=1e-300), E=E, p=p, V_mtj_max=Vm.amax(-1))

    def read(self, V_read, t_ns, polarity="P2AP", **var):
        """Read currents (P and AP) and read-disturb probability."""
        u1 = torch.tensor([1.0, -1.0], dtype=DT)
        a = {k: T_(var[k])[..., None] for k in ("R_line", "a_fac", "ra_fac", "dVth") if k in var}
        if "V_WL" in var:
            a["V_WL"] = T_(var["V_WL"])[..., None]
        _, I = self.solve(T_(V_read)[..., None], polarity, u1, **a)
        w = self.write(V_read, polarity, t_ns, n_sub=1, **var)
        return dict(I_P=I[..., 0], I_AP=I[..., 1], disturb=w["flip"])

    def retention_delta(self, a_fac=1.0, ra_fac=1.0, ku_fac=1.0):
        """Effective thermal stability Delta (1 - |h|)^2 at zero bias."""
        mag = self.cell_magnet(ku_fac)
        return mag.Delta(self.area * T_(a_fac)) * (1 - self.h_rest(a_fac, ra_fac, ku_fac).abs()) ** 2