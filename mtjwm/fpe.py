"""
Fokker-Planck propagator for the free-layer magnetization.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import math
import torch

DT = torch.float64

class FPEGrid:
    def __init__(self, n=300):
        self.n = n
        th_faces = torch.linspace(math.pi, 0.0, n + 1, dtype=DT)          # u from -1 to +1
        self.u_faces = torch.cos(th_faces)
        th_c = 0.5 * (th_faces[1:] + th_faces[:-1])
        self.u = torch.cos(th_c)
        self.du = self.u_faces[1:] - self.u_faces[:-1]                     # cell widths
        self.uf = self.u_faces[1:-1]                                       # interior faces
        self.delta = self.u[1:] - self.u[:-1]                              # center spacing

    def boltzmann(self, Delta, h=0.0, hemisphere=None):
        """Cell probabilities of exp(Delta (u^2 + 2 h u)); optionally restricted to u<0 / u>0."""
        Delta = torch.as_tensor(Delta, dtype=DT)
        h = torch.as_tensor(h, dtype=DT)
        lw = Delta[..., None] * (self.u**2 + 2 * h[..., None] * self.u) + torch.log(self.du)
        if hemisphere == "AP":
            lw = torch.where(self.u < 0, lw, torch.full_like(lw, -1e300))
        elif hemisphere == "P":
            lw = torch.where(self.u > 0, lw, torch.full_like(lw, -1e300))
        return torch.softmax(lw, -1)

def _bern(z):
    """B(z) = z / (exp(z) - 1), stable."""
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, 1 - z / 2, zs / torch.expm1(zs))

def generator(grid: FPEGrid, r, h, Delta, g=1.0):
    """Rate matrix L (..., n, n) with dp/ds = L p, p = cell probabilities."""
    r, h, Delta, g = [torch.as_tensor(x, dtype=DT) for x in (r, h, Delta, g)]
    r, h, Delta, g = torch.broadcast_tensors(r, h, Delta, g)
    uf = grid.uf
    a = 1 - uf**2
    D = 1.0 / (2 * Delta[..., None])
    v = r[..., None] + g[..., None] * uf + h[..., None]
    z = v * grid.delta / D
    coef = a * D / grid.delta
    # flux J_f (left -> right) = c_plus * rho_i - c_minus * rho_{i+1},   rho = p / du
    c_plus = coef * _bern(-z) / grid.du[:-1]
    c_minus = coef * _bern(z) / grid.du[1:]
    n = grid.n
    L = torch.zeros(r.shape + (n, n), dtype=DT)
    idx = torch.arange(n - 1)
    # dp_i/ds = J_{i-1/2} - J_{i+1/2}
    L[..., idx, idx] -= c_plus
    L[..., idx + 1, idx] += c_plus
    L[..., idx + 1, idx + 1] -= c_minus
    L[..., idx, idx + 1] += c_minus
    return L

def propagate(grid, p0, r, h, Delta, s):
    """p(s) = expm(L s) p0.  Broadcasts over leading dims."""
    L = generator(grid, r, h, Delta)
    s = torch.as_tensor(s, dtype=DT)
    P = torch.linalg.matrix_exp(L * s[..., None, None])
    return torch.clamp((P @ p0[..., None])[..., 0], min=0.0)

def escape_time(grid, Delta, h=0.0, r=0.0):
    """Average time before the bit flips on its own, in s-units (convert with Magnet.s_per_ns).
    Néel-Brown rate, including spin torque."""
    L = generator(grid, r, h, Delta)
    ev = torch.linalg.eigvals(L).real
    ev = torch.sort(ev, descending=True).values
    return -1.0 / ev[..., 1]

def mass_P(grid, p):
    return (p * (grid.u > 0)).sum(-1)