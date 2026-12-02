"""
Inverse design via the MTJ world model.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import math
import torch
from .params import DESIGN_KEYS
from .transport_surrogate import LO, HI
from .worldmodel import MTJWorldModel, Magnet, T_

DT = torch.float64

def _box(z, lo, hi):
    return lo + (hi - lo) * torch.sigmoid(z)

def _softplus_pen(v, k=25.0):
    """Smooth hinge: ~0 when v<0, ~v when v>0."""
    return torch.nn.functional.softplus(k * v) / k

def violations(m, s):
    """Pass/fail check of each spec requirement (True = pass)."""
    return {
        "WER_AP2P": m["WER_AP2P"] <= s.wer_max, "WER_P2AP": m["WER_P2AP"] <= s.wer_max,
        "read_disturb": m["read_disturb"] <= s.read_disturb_max, "TMR": m["TMR"] >= s.tmr_min,
        "RA": (m["RA"] >= s.ra_range[0]) & (m["RA"] <= s.ra_range[1]), "Delta": m["Delta"] >= s.delta_min,
        "trust": m["unc"] <= s.unc_max,
    }

class Spec:
    """Product specification for an STT-MRAM bit."""
    def __init__(self, area_m2=math.pi * (20e-9) ** 2, t_pulse_ns=10.0, wer_max=1e-6,
                 tmr_min=1.5, ra_range=(2.0, 12.0), delta_min=60.0, V_read=0.1, t_read_ns=10.0,
                 read_disturb_max=1e-9, V_max=0.55, alpha_range=(0.004, 0.015), Ms=1100.0, unc_max=0.05,
                 Ku_range=(1e6, 1.2e7), t_free_range=(0.9, 2.0), xi1=0.0, xi2=0.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

def inverse_design(wm: MTJWorldModel, ens, spec: Spec, n_starts=16, steps=300, lr=0.05, seed=0, log_every=50,
                   x_init=None, fixed=None, init=None):
    """Find a stack + magnet + write voltages that meet the spec with the least write energy.
    Optimizes 11 variables: 6 stack parameters, Ku, t_free, alpha, and V_write (both directions).
    fixed: {design_key: value} to hold a parameter constant, e.g. {"tox_A": 10.75}.
    init:  raw tensors (z, zk, zv) from a previous run, to continue it."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_starts, len(DESIGN_KEYS), generator=g, dtype=DT) * 0.8
    if x_init is not None:      # warm starts (e.g. best designs already simulated)
        k = min(len(x_init), n_starts)
        u = ((torch.as_tensor(x_init[:k], dtype=DT) - LO) / (HI - LO)).clamp(0.02, 0.98)
        z[:k] = torch.log(u / (1 - u))
    zk = torch.randn(n_starts, 3, generator=g, dtype=DT) * 0.5        # Ku, t_free, alpha
    zv = torch.randn(n_starts, 2, generator=g, dtype=DT) * 0.3        # |V| for AP->P and P->AP
    if init is not None:
        z, zk, zv = [init[k].clone() for k in ("z", "zk", "zv")]
    for t in (z, zk, zv):
        t.requires_grad_(True)
    fmask = torch.zeros(len(DESIGN_KEYS), dtype=torch.bool)
    fval = torch.zeros(len(DESIGN_KEYS), dtype=DT)
    for k, v in (fixed or {}).items():
        fmask[DESIGN_KEYS.index(k)] = True
        fval[DESIGN_KEYS.index(k)] = float(v) if not torch.is_tensor(v) else 0.0
    fval_full = None
    if fixed:
        fval_full = torch.stack([torch.as_tensor(fixed[k], dtype=DT).expand(n_starts) if k in fixed
                                 else torch.zeros(n_starts, dtype=DT) for k in DESIGN_KEYS], -1)
    opt = torch.optim.Adam([z, zk, zv], lr=lr)
    s = spec
    lKu = (math.log(s.Ku_range[0]), math.log(s.Ku_range[1]))
    history = []

    def evaluate(z, zk, zv):
        x = _box(z, LO, HI)
        if fval_full is not None:
            x = torch.where(fmask, fval_full, x)
        Ku = torch.exp(_box(zk[:, 0], *lKu))
        tf = _box(zk[:, 1], *s.t_free_range)
        al = torch.exp(_box(zk[:, 2], math.log(s.alpha_range[0]), math.log(s.alpha_range[1])))
        mag = Magnet(Ku=Ku, t_free_nm=tf, Ms=s.Ms, alpha=al, xi1=s.xi1, xi2=s.xi2)
        Vap = -_box(zv[:, 0], 0.05, s.V_max)                   # AP->P needs V<0 (electrons fixed->free)
        Vpa = _box(zv[:, 1], 0.05, s.V_max)
        A = s.area_m2
        wer1 = wm.write_error(x, mag, A, Vap, s.t_pulse_ns, start="AP")
        wer2 = wm.write_error(x, mag, A, Vpa, s.t_pulse_ns, start="P")
        rd = wm.read_disturb(x, mag, A, T_(s.V_read) + 0 * Vap, s.t_read_ns, state="P")
        trr = ens.transport(x, T_(s.V_read) + 0 * Vap, A)
        tr1 = ens.transport(x, Vap, A)
        tr2 = ens.transport(x, Vpa, A)
        # energy: AP->P starts in AP, P->AP starts in P; use the starting conductance (upper bound)
        E1 = (Vap**2 * tr1["G_AP"]) * s.t_pulse_ns * 1e-9
        E2 = (Vpa**2 * tr2["G_P"]) * s.t_pulse_ns * 1e-9
        D_eff = wm.thermal_stability(x, mag, A)
        r1, h1, _, c1 = wm.conditions(x, mag, A, Vap)
        r2, h2, _, c2 = wm.conditions(x, mag, A, Vpa)
        margin = torch.stack([r1 + h1 - c1["g"], -(r2 + c2["g"] + h2)])
        unc = torch.stack([trr["unc_logG"], tr1["unc_logG"], tr2["unc_logG"]]).max(0).values
        return dict(x=x, Ku=Ku, t_free=tf, alpha=al, margin_AP2P=margin[0], margin_P2AP=margin[1], V_AP2P=Vap, V_P2AP=Vpa, WER_AP2P=wer1, WER_P2AP=wer2,
                    read_disturb=rd, TMR=trr["TMR"], RA=trr["RA_P_ohm_um2"], Delta=D_eff,
                    E_write_pJ=(E1 + E2) * 1e12, unc=unc)

    for it in range(steps + 1):
        m = evaluate(z, zk, zv)
        lw = math.log10(s.wer_max)
        pen = (_softplus_pen(torch.log10(m["WER_AP2P"]) - lw) + _softplus_pen(torch.log10(m["WER_P2AP"]) - lw)
               + _softplus_pen(torch.log10(m["read_disturb"]) - math.log10(s.read_disturb_max))
               + 5 * _softplus_pen(s.tmr_min - m["TMR"])
               + 3 * _softplus_pen(torch.log(m["RA"] / s.ra_range[1])) + 3 * _softplus_pen(torch.log(s.ra_range[0] / m["RA"]))
               + 0.2 * _softplus_pen(s.delta_min - m["Delta"])
               + 20 * _softplus_pen(m["unc"] - s.unc_max)
               + 0.5 * _softplus_pen(0.5 - m["margin_AP2P"]) + 0.5 * _softplus_pen(0.5 - m["margin_P2AP"]))
        obj = torch.log(m["E_write_pJ"])
        w = min(1.0, 0.1 + it / (0.5 * steps)) * 10          # continuation on penalty weight
        loss = (obj + w * pen).sum()
        if it < steps:
            opt.zero_grad(); loss.backward(); opt.step()
        if log_every and it % log_every == 0:
            feas = torch.stack(list(violations({k: v.detach() for k, v in m.items()}, s).values())).all(0)
            best = obj.detach().clone(); best[~feas] = float("inf")
            history.append((it, int(feas.sum()), float(best.min())))
            print(f"  it {it:4d}  feasible {int(feas.sum()):2d}/{n_starts}  best log E {float(best.min()):.3f}", flush=True)
    with torch.no_grad():
        m = evaluate(z, zk, zv)
    raw = {"z": z.detach(), "zk": zk.detach(), "zv": zv.detach()}
    return {k: v.detach() for k, v in m.items()}, (pen.detach(), obj.detach()), history, raw


def plan_pulse(wm: MTJWorldModel, x, mag, area, start="AP", n_seg=6, t_total_ns=6.0, wer_max=1e-6,
               V_max=0.55, steps=250, lr=0.08, n_sub=4):
    """Find the write pulse with the lowest energy that still meets WER <= wer_max.
    The pulse is split into n_seg steps of fixed total length; each step's voltage is optimized.
    Energy = ∫ V(t)² <G>(t) dt, where <G> is the average conductance as the bit switches.
    n_sub: sub-steps per segment for the energy integral (keeps short and long pulses comparable)."""
    sign = -1.0 if start == "AP" else 1.0
    zv = torch.zeros(n_seg, dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([zv], lr=lr)
    dt = t_total_ns / n_seg / n_sub
    p0 = wm.equilibrium(mag, area, start).reshape(-1)
    target = (wm.grid.u > 0) if start == "AP" else (wm.grid.u < 0)

    def run(zv):
        Vs = sign * (_box(zv, 0.0, V_max) + 1e-4)
        p, E = p0, 0.0
        for V in Vs:
            trv = wm.transport(x, V, area)
            G = (0.5 * (trv["I_P"] + trv["I_AP"]) + 0.5 * (trv["I_P"] - trv["I_AP"]) * wm.grid.u) / V
            r, h, D, c = wm.conditions(x, mag, area, V)
            from .fpe import generator
            P = torch.linalg.matrix_exp(generator(wm.grid, r, h, D, c["g"]) * (dt * mag.s_per_ns()))
            for _ in range(n_sub):
                pn = torch.clamp(P @ p, min=0.0)
                E = E + V**2 * 0.5 * ((p * G).sum() + (pn * G).sum()) * dt * 1e-9
                p = pn
        return Vs, torch.clamp(1 - (p * target).sum(), min=1e-300), E

    for it in range(steps):
        Vs, wer, E = run(zv)
        loss = torch.log(E * 1e12) + 10 * _softplus_pen(torch.log10(wer) - math.log10(wer_max))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Vs, wer, E = run(zv)
    return Vs.detach(), float(wer), float(E) * 1e12
