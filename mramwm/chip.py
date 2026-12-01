"""
MRAM chip world model: 1T-1MTJ cells in subarrays, with line parasitics, per-bit variation,
sensing, retention and ECC, scaled to a full chip (default 1 Gb = 2048 x 512 x 1024).

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import math
import time
import numpy as np
import torch
from scipy.stats import qmc
from .transistor import pelgrom_sigma_vt

DT = torch.float64
OUT = ["lwer_p2ap", "lwer_ap2p", "ldisturb", "I_P", "I_AP", "E_p2ap", "E_ap2p", "Vmtj_max"]
LOG_FLOOR = -30.0

class ArrayConfig:

    def __init__(self, rows=512, cols=1024, n_sub=2048, r_bl=1.0, r_sl=1.0, R_drv=400.0,
                 r_wl=4.0, c_wl=0.15e-15, R_wldrv=500.0, c_bl=0.2e-15, sigma_sa=1.5e-6,
                 sense_swing=0.05, t_sa_ns=1.0):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    @property
    def bits(self):
        return self.rows * self.cols * self.n_sub

    def R_line(self, row_frac):
        return self.R_drv + (self.r_bl + self.r_sl) * (1 + row_frac * (self.rows - 1))

    def wl_delay_ns(self, col_frac):
        """Elmore delay of the word line to column j (driver at column 0)."""
        j = 1 + col_frac * (self.cols - 1)
        C = self.c_wl * self.cols
        return 1e9 * (self.R_wldrv * C + self.r_wl * self.c_wl * (j * self.cols - j**2 / 2))

class Variation:
    """Per-bit variation (1 sigma): MTJ diameter, RA, anisotropy, transistor V_T."""

    def __init__(self, sigma_diam=0.02, sigma_ra=0.03, sigma_ku=0.03, sigma_vt=None):
        self.sd, self.sra, self.sku, self.svt = sigma_diam, sigma_ra, sigma_ku, sigma_vt

    def factors(self, z, n_fin):
        svt = pelgrom_sigma_vt(float(n_fin)) if self.svt is None else self.svt
        a_fac = (1 + self.sd * z[..., 0]) ** 2
        ra_fac = torch.exp(self.sra * z[..., 1])
        ku_fac = torch.exp(self.sku * z[..., 2])
        return a_fac, ra_fac, ku_fac, svt * z[..., 3]

class Operation:

    def __init__(self, V_p2ap=0.68, V_ap2p=0.35, t_write_ns=10.0, V_read=0.1, t_read_ns=5.0,
                 V_WL=1.1, retention_years=10.0):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

def exact_cells(cell, arr, var, op, U):
    U = torch.as_tensor(U, dtype=DT)
    a, ra, ku, dv = var.factors(U[:, 2:], cell.n_fin)
    R = arr.R_line(U[:, 0])
    t_eff = (op.t_write_ns - arr.wl_delay_ns(U[:, 1])).clamp(min=0.1)
    t_rd = (op.t_read_ns - arr.wl_delay_ns(U[:, 1])).clamp(min=0.1)
    common = dict(R_line=R, a_fac=a, ra_fac=ra, ku_fac=ku, dVth=dv, V_WL=torch.full_like(R, op.V_WL))
    w1 = cell.write(torch.full_like(R, op.V_p2ap), "P2AP", t_eff, **common)
    w2 = cell.write(torch.full_like(R, op.V_ap2p), "AP2P", t_eff, **common)
    rd = cell.read(torch.full_like(R, op.V_read), t_rd, **common)
    lg = lambda p: torch.log10(p).clamp(min=LOG_FLOOR)
    return torch.stack([lg(w1["WER"]), lg(w2["WER"]), lg(rd["disturb"]), rd["I_P"] * 1e6,
                        rd["I_AP"] * 1e6, w1["E"] * 1e12, w2["E"] * 1e12, w1["V_mtj_max"]], -1)

def sample_inputs(n, seed, zmax=6.0):
    s = torch.as_tensor(qmc.Sobol(6, scramble=True, seed=seed).random(n), dtype=DT)
    s[:, 2:] = (2 * s[:, 2:] - 1) * zmax
    return s

def run_exact(cell, arr, var, op, U, chunk=400, verbose=True):
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(U), chunk):
            out.append(exact_cells(cell, arr, var, op, U[i:i + chunk]))
            if verbose and (i // chunk) % 5 == 0:
                print(f"    exact cells {i + len(out[-1])}/{len(U)}  {time.time() - t0:.0f}s", flush=True)
    return torch.cat(out)

class Emulator(torch.nn.Module):
    """Small MLP: (row, col, z1..z4) -> OUT, trained on exact coupled-cell runs."""

    def __init__(self, width=32, depth=3):
        super().__init__()
        layers, d = [], 6
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]
            d = width
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(d, len(OUT)))
        self.register_buffer("mu", torch.zeros(len(OUT)))
        self.register_buffer("sd", torch.ones(len(OUT)))

    def forward(self, U):
        x = torch.cat([2 * U[..., :2] - 1, U[..., 2:] / 6.0], -1)
        return self.net(x) * self.sd + self.mu

def train_emulator(U, Y, epochs=3000, lr=3e-3, seed=0, verbose=True):
    torch.manual_seed(seed)
    em = Emulator().double()
    em.mu.copy_(Y.mean(0))
    em.sd.copy_(Y.std(0).clamp(min=1e-9))
    opt = torch.optim.AdamW(em.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Yn = (Y - em.mu) / em.sd
    for ep in range(epochs):
        idx = torch.randperm(len(U))
        for b in range(0, len(U), 2048):
            j = idx[b:b + 2048]
            loss = ((em.net(torch.cat([2 * U[j, :2] - 1, U[j, 2:] / 6.0], -1)) - Yn[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if verbose and ep % 1000 == 0:
            print(f"    emulator epoch {ep}  loss {loss.item():.2e}", flush=True)
    return em

def _phi(x):
    return 0.5 * torch.erfc(-x / math.sqrt(2))

def _retention_coeffs(cell):
    with torch.no_grad():
        D0 = float(cell.cell_magnet(1.0).Delta(cell.area))
        hz0 = float(cell.mag.Hz / cell.mag.Hk())
        heq0 = hz0 - float(cell.h_rest(1.0, 1.0, 1.0))
    return D0, hz0, heq0

def _cell_metrics(cell, arr, var, op, U, Y, I_ref_row, ret=None):
    """Per-bit failure probabilities from emulator outputs."""
    p_w1, p_w2 = 10 ** Y[..., 0], 10 ** Y[..., 1]
    p_dist = 10 ** Y[..., 2]
    Iref = I_ref_row(U[..., 0])
    s = arr.sigma_sa * 1e6
    p_read = 0.5 * (_phi((Iref - Y[..., 3]) / s) + _phi((Y[..., 4] - Iref) / s))
    a, ra, ku, _ = var.factors(U[..., 2:], cell.n_fin)
    D0, hz0, heq0 = ret or _retention_coeffs(cell)
    D = D0 * ku * a * (1 - (hz0 / ku - heq0 / (ra * ku)).abs()) ** 2
    t_ret = op.retention_years * 3.156e7
    p_ret = -torch.expm1(-t_ret / 1e-9 * torch.exp(-D))
    return dict(write_P2AP=p_w1, write_AP2P=p_w2, read_disturb=p_dist, read_error=p_read, retention=p_ret,
                E=0.5 * (Y[..., 5] + Y[..., 6]), Vmax=Y[..., 7])

def reference_currents(em, n=257):
    """Reference current (midpoint of nominal P and AP read currents) along the bit line."""
    rows = torch.linspace(0, 1, n, dtype=DT)
    U = torch.zeros(n, 6, dtype=DT)
    U[:, 0], U[:, 1] = rows, 0.5
    with torch.no_grad():
        Y = em(U)
    Iref = 0.5 * (Y[:, 3] + Y[:, 4])

    def f(r):
        k = (r * (n - 1)).clamp(0, n - 1)
        i = k.floor().long().clamp(max=n - 2)
        w = k - i
        I = Iref.to(r.dtype)
        return (1 - w) * I[i] + w * I[i + 1]
    return f

def simulate_chip(cell, em, arr, var, op, chunk_bits=2**20, seed=1, weak=1e-3, max_bits=None, verbose=True):
    g = torch.Generator().manual_seed(seed)
    Iref = reference_currents(em)
    em32 = Emulator().float()
    em32.load_state_dict({k: v.float() for k, v in em.state_dict().items()})
    bits = arr.bits if max_bits is None else min(max_bits, arr.bits)
    per_sub = arr.rows * arr.cols
    keys = ["write_P2AP", "write_AP2P", "read_disturb", "read_error", "retention"]
    tot = {k: 0.0 for k in keys}
    weak_n = {k: 0 for k in ("write_P2AP", "write_AP2P")}
    E_sum, Vmax, t0, done = 0.0, 0.0, time.time(), 0
    pos = torch.arange(per_sub)
    row_all = (pos // arr.cols).float() / (arr.rows - 1)
    col_all = (pos % arr.cols).float() / (arr.cols - 1)
    ret = _retention_coeffs(cell)
    with torch.inference_mode():
        while done < bits:
            n = min(chunk_bits, bits - done)
            k = (done + torch.arange(n)) % per_sub
            U = torch.empty(n, 6)
            U[:, 0], U[:, 1] = row_all[k], col_all[k]
            U[:, 2:] = torch.randn(n, 4, generator=g).clamp(-6.5, 6.5)
            Y = em32(U)
            m = _cell_metrics(cell, arr, var, op, U, Y, Iref, ret)
            for key in keys:
                tot[key] += float(m[key].double().sum())
            for key in weak_n:
                weak_n[key] += int((m[key] > weak).sum())
            E_sum += float(m["E"].double().sum())
            Vmax = max(Vmax, float(m["Vmax"].max()))
            done += n
            if verbose and (done // n) % 128 == 0:
                print(f"    {done / 2**20:7.0f} Mb of {bits / 2**20:.0f} Mb   {time.time() - t0:.0f}s", flush=True)
    return dict(bits=bits, expected_fails=tot, weak_bits=weak_n, E_mean_pJ=E_sum / bits, V_mtj_max=Vmax,
                seconds=time.time() - t0)

def chip_quadrature(cell, em, arr, var, op, n_gh=12, n_rows=33, n_cols=9):
    """Same chip statistics by Gauss-Hermite quadrature over the 4 variations."""
    xg, wg = np.polynomial.hermite_e.hermegauss(n_gh)
    wg = wg / wg.sum()
    Z = torch.as_tensor(np.stack(np.meshgrid(xg, xg, xg, xg, indexing="ij"), -1).reshape(-1, 4), dtype=DT)
    W = torch.as_tensor(np.prod(np.stack(np.meshgrid(wg, wg, wg, wg, indexing="ij"), -1).reshape(-1, 4), -1),
                        dtype=DT)
    Iref = reference_currents(em)
    rows, cols = torch.linspace(0, 1, n_rows, dtype=DT), torch.linspace(0, 1, n_cols, dtype=DT)
    keys = ["write_P2AP", "write_AP2P", "read_disturb", "read_error", "retention"]
    acc = {k: 0.0 for k in keys}
    ret = _retention_coeffs(cell)
    with torch.no_grad():
        for i, r in enumerate(rows):
            wr = (0.5 if i in (0, n_rows - 1) else 1.0) / (n_rows - 1)
            for j, c in enumerate(cols):
                wc = (0.5 if j in (0, n_cols - 1) else 1.0) / (n_cols - 1)
                U = torch.cat([torch.full((len(Z), 1), float(r), dtype=DT),
                               torch.full((len(Z), 1), float(c), dtype=DT), Z], -1)
                m = _cell_metrics(cell, arr, var, op, U, em(U), Iref, ret)
                for k in keys:
                    acc[k] += wr * wc * float((W * m[k]).sum())
    return {k: v * arr.bits for k, v in acc.items()}

def ecc_word_fail(p_bit, n=72, t=1):
    """Probability that an n-bit codeword has more than t errors (binomial, independent bits)."""
    p_bit = min(max(p_bit, 0.0), 1.0)
    ok = sum(math.comb(n, k) * p_bit**k * (1 - p_bit) ** (n - k) for k in range(t + 1))
    lam = n * p_bit
    tail = sum(math.exp(-lam) * lam**k / math.factorial(k) for k in range(t + 1, t + 6))
    return tail if p_bit < 1e-6 else max(1 - ok, tail)


def latency(arr, op, I_P_uA, I_AP_uA):
    """Write and read latency estimates [ns]."""
    wl = arr.wl_delay_ns(1.0)
    dI = max(abs(I_P_uA - I_AP_uA) * 1e-6 / 2, 1e-9)
    t_bl = 1e9 * arr.c_bl * arr.rows * arr.sense_swing / dI
    return dict(write_ns=op.t_write_ns + wl, read_ns=wl + t_bl + arr.t_sa_ns, wl_delay_ns=wl, bl_develop_ns=t_bl)