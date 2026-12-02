"""
MTJ + transistor + operating-point co-design against chip-level targets.

Everything from the MTJ stack to the chip failure rate is differentiable, so the stack,
the free-layer magnet, the word-line voltage, the write and read voltages are optimized
together by gradient descent. Chip statistics are taken at the worst array position (far
end of the bit line and word line) and averaged over per-bit variation by Gauss-Hermite
quadrature, so the targets are met by the whole distribution, not just the nominal bit.

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import math
import numpy as np
import torch
from .cell import MTJTable, Cell
from mtjwm.worldmodel import Magnet, TorqueCalibration
from mtjwm.transport_surrogate import LO, HI
from mtjwm.params import DESIGN_KEYS

DT = torch.float64

class ChipSpec:
    """Chip-level targets for codesign (per bit, at the worst array position, averaged over variation)."""

    def __init__(self, t_write_ns=10.0, wer_max=1e-6, read_err_max=1e-6, disturb_max=1e-10,
                 retention_max=1e-10, retention_years=10.0, V_mtj_max=0.55, V_WL_max=1.2,
                 V_supply_max=1.2, t_read_ns=5.0, unc_max=0.05, diameter_nm=40.0, Ms=1100.0,
                 Ku_range=(1e6, 1.2e7), t_free_range=(0.9, 2.0), alpha_range=(0.004, 0.015), xi1=0.0, xi2=0.0,
                 torque_cal=None):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

def _gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    Z = np.stack(np.meshgrid(*[x] * 4, indexing="ij"), -1).reshape(-1, 4)
    W = np.prod(np.stack(np.meshgrid(*[w / w.sum()] * 4, indexing="ij"), -1).reshape(-1, 4), -1)
    return torch.as_tensor(Z, dtype=DT), torch.as_tensor(W, dtype=DT)

def _box(z, lo, hi):
    return lo + (hi - lo) * torch.sigmoid(z)

def _pen(v, k=25.0):
    return torch.nn.functional.softplus(k * v) / k

def unpack(raw, spec):
    x = _box(raw["x"], LO, HI)
    k = raw["mag"]
    Ku = torch.exp(_box(k[0], math.log(spec.Ku_range[0]), math.log(spec.Ku_range[1])))
    t_free = _box(k[1], *spec.t_free_range)
    alpha = _box(k[2], *spec.alpha_range)
    v = raw["volt"]
    return dict(x=x, Ku=Ku, t_free=t_free, alpha=alpha,
                V_WL=_box(v[0], 0.6, spec.V_WL_max), V_p2ap=_box(v[1], 0.1, spec.V_supply_max),
                V_ap2p=_box(v[2], 0.1, spec.V_supply_max), V_read=_box(v[3], 0.03, 0.3))

def evaluate(D, ens, fet_table, n_fin, arr, var, spec, n_gh=4, n_grid=80):
    """Chip-level figures for design D, each at its worst array position:
        writes and read errors at the far end of the lines, read disturb next to the driver."""
    mtj = MTJTable(TorqueCalibration(ens, **spec.torque_cal) if spec.torque_cal else ens.transport, D["x"])
    mag = Magnet(Ku=D["Ku"], t_free_nm=D["t_free"], Ms=spec.Ms, alpha=D["alpha"], xi1=spec.xi1, xi2=spec.xi2)
    area = math.pi * (spec.diameter_nm * 1e-9 / 2) ** 2
    cell = Cell(mtj, fet_table, mag, area, n_fin=n_fin, V_WL=D["V_WL"], n_grid=n_grid)
    Z, W = _gh(n_gh)
    a, ra, ku, dv = var.factors(Z, n_fin)
    R = arr.R_line(torch.ones(len(Z), dtype=DT))
    R0 = arr.R_line(torch.zeros(len(Z), dtype=DT))
    t_w = spec.t_write_ns - arr.wl_delay_ns(1.0)
    t_r = spec.t_read_ns - arr.wl_delay_ns(0.0)
    common = dict(a_fac=a, ra_fac=ra, ku_fac=ku, dVth=dv, V_WL=D["V_WL"].expand(len(Z)))
    w1 = cell.write(D["V_p2ap"].expand(len(Z)), "P2AP", t_w, R_line=R, **common)
    w2 = cell.write(D["V_ap2p"].expand(len(Z)), "AP2P", t_w, R_line=R, **common)
    rd = cell.read(D["V_read"].expand(len(Z)), t_r, R_line=R0, **common)
    # sense errors are worst at the far end (least read current): finer quadrature, KCL only
    Zr, Wr = _gh(6)
    ar, rar, _, dvr = var.factors(Zr, n_fin)
    u1 = torch.tensor([1.0, -1.0], dtype=DT)
    col = lambda t: t[..., None]
    _, Ir = cell.solve(D["V_read"], "P2AP", u1, R_line=arr.R_line(1.0), a_fac=col(ar), ra_fac=col(rar),
                       dVth=col(dvr), V_WL=D["V_WL"])
    _, In = cell.solve(D["V_read"], "P2AP", u1, R_line=arr.R_line(1.0), V_WL=D["V_WL"])
    Iref = 0.5 * (In[0] + In[1])                       # reference: midpoint of the nominal P and AP
    s = arr.sigma_sa
    phi = lambda q: 0.5 * torch.erfc(-q / math.sqrt(2))
    p_read = 0.5 * (phi((Iref - Ir[:, 0]) / s) + phi((Ir[:, 1] - Iref) / s))
    rn = dict(I_P=In[0], I_AP=In[1])
    Dl = cell.retention_delta(a, ra, ku)
    p_ret = -torch.expm1(-spec.retention_years * 3.156e16 * torch.exp(-Dl))
    E = lambda p: (W * p).sum()
    unc = ens.transport(D["x"], D["V_read"], area)["unc_logG"]
    return dict(WER_P2AP=E(w1["WER"]), WER_AP2P=E(w2["WER"]), sw_P2AP=E(w1["flip"]), sw_AP2P=E(w2["flip"]),
                read_err=(Wr * p_read).sum(), disturb=E(rd["disturb"]),
                retention=E(p_ret), V_mtj=torch.maximum(w1["V_mtj_max"].max(), w2["V_mtj_max"].max()),
                E_pJ=0.5 * (E(w1["E"]) + E(w2["E"])) * 1e12, I_P=rn["I_P"], I_AP=rn["I_AP"], unc=unc,
                Delta=cell.retention_delta())

def penalty(m, spec):
    lg = lambda v: torch.log10(v.clamp(min=1e-300))
    terms = {
        "WER_P2AP": _pen(lg(m["WER_P2AP"]) - math.log10(spec.wer_max)),
        "WER_AP2P": _pen(lg(m["WER_AP2P"]) - math.log10(spec.wer_max)),
        "read_err": _pen(lg(m["read_err"]) - math.log10(spec.read_err_max)),
        "disturb": _pen(lg(m["disturb"]) - math.log10(spec.disturb_max)),
        "retention": _pen(lg(m["retention"]) - math.log10(spec.retention_max)),
        # switching margin: keeps a useful gradient when the bit does not switch at all (WER ~ 1)
        "switch_P2AP": -lg(m["sw_P2AP"]), "switch_AP2P": -lg(m["sw_AP2P"]),
        "V_mtj": 20 * _pen(m["V_mtj"] - spec.V_mtj_max, 100),
        "trust": 10 * _pen(m["unc"] - spec.unc_max, 100),
    }
    return sum(terms.values()), terms

def passes(m, spec):
    return {"WER_P2AP": float(m["WER_P2AP"]) <= spec.wer_max, "WER_AP2P": float(m["WER_AP2P"]) <= spec.wer_max,
            "read_err": float(m["read_err"]) <= spec.read_err_max, "disturb": float(m["disturb"]) <= spec.disturb_max,
            "retention": float(m["retention"]) <= spec.retention_max,
            "V_mtj": float(m["V_mtj"]) <= spec.V_mtj_max, "trust": float(m["unc"]) <= spec.unc_max}

def init_raw(spec, x, Ku, t_free, alpha, V_WL, V_p2ap, V_ap2p, V_read):
    """Raw variables that reproduce a given starting design."""
    inv = lambda v, lo, hi: torch.logit(((torch.as_tensor(v, dtype=DT) - lo) / (hi - lo)).clamp(0.02, 0.98))
    return dict(
        x=inv(torch.as_tensor(x, dtype=DT), LO, HI).clone().requires_grad_(),
        mag=torch.stack([inv(math.log(Ku), math.log(spec.Ku_range[0]), math.log(spec.Ku_range[1])),
                         inv(t_free, *spec.t_free_range), inv(alpha, *spec.alpha_range)]).clone().requires_grad_(),
        volt=torch.stack([inv(V_WL, 0.6, spec.V_WL_max), inv(V_p2ap, 0.1, spec.V_supply_max),
                          inv(V_ap2p, 0.1, spec.V_supply_max), inv(V_read, 0.03, 0.3)]).clone().requires_grad_(),
    )

def codesign(raw, ens, fet_table, n_fin, arr, var, spec, steps=120, lr=0.05, n_gh=4, w_energy=1.0,
             fixed_x=None, log_every=10, verbose=True):
    """Minimize write energy subject to the chip spec. Returns the best feasible design."""
    opt = torch.optim.Adam(list(raw.values()), lr=lr)
    best, hist = None, []
    for it in range(steps):
        D = unpack(raw, spec)
        if fixed_x is not None:
            for k, v in fixed_x.items():
                xi = DESIGN_KEYS.index(k)
                D["x"] = torch.cat([D["x"][:xi], torch.as_tensor([v], dtype=DT), D["x"][xi + 1:]])
        m = evaluate(D, ens, fet_table, n_fin, arr, var, spec, n_gh=n_gh)
        pen, terms = penalty(m, spec)
        w = w_energy if float(pen) < 0.05 else 0.05 * w_energy     # reach the spec first, then save energy
        loss = 30 * pen + w * torch.log(m["E_pJ"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        ok = all(passes(m, spec).values())
        rec = {k: float(v) for k, v in m.items() if v.numel() == 1}
        hist.append(dict(it=it, pen=float(pen), ok=ok, **rec))
        if ok and (best is None or rec["E_pJ"] < best[1]["E_pJ"]):
            best = ({k: v.detach().clone() for k, v in D.items()}, rec)
        if verbose and it % log_every == 0:
            print(f"    it {it:3d}  pen {float(pen):7.3f}  E {rec['E_pJ']:.3f} pJ  WER {rec['WER_P2AP']:.1e}/"
                  f"{rec['WER_AP2P']:.1e}  read {rec['read_err']:.1e}  Vmtj {rec['V_mtj']:.3f}  "
                  f"{'OK' if ok else ''}", flush=True)
    return best, hist