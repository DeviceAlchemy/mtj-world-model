"""
NEGF quantum transport for MTJs: spin-resolved effective-mass model
(1D tight-binding chain + transverse-mode integration).
Computes currents and spin torques.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

import numpy as np
from .params import DeviceParams, HBAR, Q, M0, H_PLANCK

SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
I2 = np.eye(2, dtype=complex)
M_FIXED = np.array([0.0, 0.0, 1.0])

def projectors(mvec):
    """Spin projectors along unit vector mvec: P_up = (1 + m.sigma)/2."""
    ms = np.einsum("k,kij->ij", np.asarray(mvec, float), SIG)
    return 0.5 * (I2 + ms), 0.5 * (I2 - ms)

def unit_m(theta, phi=0.0):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])

def _inv2(A):
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(A)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out

def _mm(A, B):
    return np.einsum("...ij,...jk->...ik", A, B)

def _dag(A):
    return np.conj(np.swapaxes(A, -1, -2))

def surface_sigma(eps, t):
    """Retarded self-energy of a semi-infinite 1D chain: -t exp(i k a),
    with 2t(1 - cos ka) = eps and the branch Im(ka) >= 0 enforced."""
    ka = np.arccos(1 - eps / (2 * t))
    ka = np.where(ka.imag < 0, -ka, ka)
    return -t * np.exp(1j * ka)

class MTJDevice:
    """Discretized device built from DeviceParams."""
    def __init__(self, p: DeviceParams, s: int = 4, n_contact: int = 1):
        self.p = p
        self.s = s
        a = 1e-10 / s
        self.t0 = HBAR**2 / (2 * p.mI * M0 * a**2) / Q
        self.tFM = HBAR**2 / (2 * p.mFM * M0 * a**2) / Q
        self.NS = n_contact * s
        self.NC = int(round(p.tox_A * s))
        self.ND = n_contact * s
        if self.NC < 4:
            raise ValueError("oxide too thin for this discretization")
        self.N = self.NS + self.NC + self.ND
        NS, NC, ND, N = self.NS, self.NC, self.ND, self.N
        # orbital onsite (kinetic) and bond hoppings
        diag = np.full(N, 2 * self.t0)
        diag[:NS] = 2 * self.tFM
        diag[NS + NC:] = 2 * self.tFM
        diag[NS] = self.tFM + self.t0
        diag[NS + NC - 1] = self.tFM + self.t0
        tb = np.full(N - 1, self.t0)
        tb[:NS] = self.tFM
        tb[NS + NC - 1:] = self.tFM
        self.kin = diag
        self.tb = tb
        # applied-bias profile (multiplied by V)
        self.vprof = np.concatenate([0.5 * np.ones(NS), np.linspace(0.5, -0.5, NC), -0.5 * np.ones(ND)])
        # region masks
        self.reg = np.zeros(N, int)          # 0 left FM, 1 left IF, 2 oxide, 3 right IF, 4 right FM
        self.reg[NS] = 1
        self.reg[NS + 1:NS + NC - 1] = 2
        self.reg[NS + NC - 1] = 3
        self.reg[NS + NC:] = 4
        # bond used for spin current: an oxide-oxide bond next to the free layer
        self.bond_spin = NS + 1
        self.bond_charge = NS + NC - 2
        
    def onsite(self, Et, V, m):
        """Onsite 2x2 blocks for every (Et) in batch: shape (B, N, 2, 2)."""
        p = self.p
        B = Et.shape[0]
        N = self.N
        PuL, PdL = projectors(m)
        PuR, PdR = projectors(M_FIXED)
        Uox = p.Ef + p.barrier_height + Et * (p.mFM / p.mI)                  # (B,)
        UFL = Et[:, None, None] * I2 + p.delta * PdL[None]       # Et P_up + (Et+delta) P_dn
        UFR = Et[:, None, None] * I2 + p.delta * PdR[None]
        H = np.zeros((B, N, 2, 2), complex)
        H += (self.kin + V * self.vprof)[None, :, None, None] * I2
        r = self.reg
        H[:, r == 0] += UFL[:, None]
        H[:, r == 1] += 0.5 * (Uox[:, None, None] * I2 + UFL)[:, None]
        H[:, r == 2] += (Uox[:, None, None] * I2)[:, None]
        H[:, r == 3] += 0.5 * (Uox[:, None, None] * I2 + UFR)[:, None]
        H[:, r == 4] += UFR[:, None]
        return H

    def self_energies(self, E, Et, V, m, eta):
        p = self.p
        PuL, PdL = projectors(m)
        PuR, PdR = projectors(M_FIXED)
        Ec = E + 1j * eta
        sLu = surface_sigma(Ec - V / 2 - Et, self.tFM)
        sLd = surface_sigma(Ec - V / 2 - Et - p.delta, self.tFM)
        sRu = surface_sigma(Ec + V / 2 - Et, self.tFM)
        sRd = surface_sigma(Ec + V / 2 - Et - p.delta, self.tFM)
        SL = sLu[:, None, None] * PuL + sLd[:, None, None] * PdL
        SR = sRu[:, None, None] * PuR + sRd[:, None, None] * PdR
        return SL, SR
        
    def bond_currents(self, E, Et, V, m, eta=1e-12, bonds=None):
        """Charge and spin current across each bond, at each energy.
        Returns {bond: (jL, jR)}: contributions from electrons injected from the left (jL)
        and from the right (jR). Each is (B, 4) = [charge, spin-x, spin-y, spin-z].
        Positive charge = electrons flowing left to right.
        """
        if bonds is None:
            bonds = [self.bond_charge, self.bond_spin]
        N, tb = self.N, self.tb
        H = self.onsite(Et, V, m)
        SL, SR = self.self_energies(E, Et, V, m, eta)
        D = ((E + 1j * eta)[:, None, None, None] * I2) - H
        D[:, 0] -= SL
        D[:, N - 1] -= SR
        GamL = 1j * (SL - _dag(SL))
        GamR = 1j * (SR - _dag(SR))
        need = sorted(set([b for b in bonds] + [b + 1 for b in bonds]))
        # right-connected g (for column 0) and left-connected g (for column N-1)
        gR = [None] * N
        gR[N - 1] = _inv2(D[:, N - 1])
        for i in range(N - 2, -1, -1):
            gR[i] = _inv2(D[:, i] - tb[i] ** 2 * gR[i + 1])
        gL = [None] * N
        gL[0] = _inv2(D[:, 0])
        for i in range(1, N):
            gL[i] = _inv2(D[:, i] - tb[i - 1] ** 2 * gL[i - 1])
        # column 0: G_{i+1,0} = -gR_{i+1} t_i G_{i,0}   (A_{i+1,i} = +t_i)
        col0 = {}
        G = gR[0]
        for i in range(0, max(need) + 1):
            if i > 0:
                G = -tb[i - 1] * _mm(gR[i], G)
            if i in need:
                col0[i] = G
        # column N-1: G_{i,N-1} = -gL_i t_i G_{i+1,N-1}
        colN = {}
        G = gL[N - 1]
        for i in range(N - 1, min(need) - 1, -1):
            if i < N - 1:
                G = -tb[i] * _mm(gL[i], G)
            if i in need:
                colN[i] = G
        out = {}
        for b in bonds:
            c, r = b, b + 1
            t = tb[b]
            res = []
            for col, Gam in ((col0, GamL), (colN, GamR)):
                Mrc = _mm(_mm(col[r], Gam), _dag(col[c]))       # (A)_{r,c}
                Iop = -1j * t * (Mrc - _dag(Mrc))                # i(H_cr A_rc - A_cr H_rc), H_cr = -t
                tr = np.stack([np.einsum("bii->b", Iop).real] +
                              [np.einsum("bij,ji->b", Iop, SIG[k]).real for k in range(3)], -1)
                res.append(tr)
            out[b] = tuple(res)
        return out

def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w

def fermi(E, mu, kT):
    return 0.5 * (1 - np.tanh((E - mu) / (2 * kT)))

def negf_point(p: DeviceParams, V, theta, phi=0.0, NE=48, NEt=40, Et_max=None,
               n_window_kT=10.0, dev=None, eta=1e-12):
    """Charge and spin current at one bias and angle.
    Returns:
      I  : charge current [A]; positive = electrons flowing left to right.
      Is : spin-current vector in the oxide [A], bias-driven part only;
           positive = left to right. Spin entering the free layer = -Is.
    """
    dev = dev or MTJDevice(p)
    kT = p.kT
    muL, muR = p.Ef + V / 2, p.Ef - V / 2
    Emin, Emax = min(muL, muR) - n_window_kT * kT, max(muL, muR) + n_window_kT * kT
    if Et_max is None:
        Et_max = p.Ef + n_window_kT * kT      # beyond this no state propagates in both contacts
    Eg, wE = _gl(Emin, Emax, NE)
    Etg, wEt = _gl(0.0, Et_max, NEt)
    EE, TT = np.meshgrid(Eg, Etg, indexing="ij")
    W = np.outer(wE, wEt).ravel()
    EE, TT = EE.ravel(), TT.ravel()
    m = unit_m(theta, phi)
    bc = dev.bond_currents(EE, TT, V, m, eta=eta)
    df = fermi(EE, muL, kT) - fermi(EE, muR, kT)
    DOS = p.mFM * M0 * Q / (2 * np.pi * HBAR**2)
    pref = DOS * (Q**2 / H_PLANCK) * p.area
    jL_c, _ = bc[dev.bond_charge]
    jL_s, _ = bc[dev.bond_spin]
    I = pref * np.sum(W * df * jL_c[:, 0])
    Is = pref * np.sum((W * df)[:, None] * jL_s[:, 1:], 0)
    return {"I": I, "Is": Is, "m": m}

def torque_coefficients(p: DeviceParams, V, dev=None, **kw):
    """Get the full angle dependence from a few calculations, using exact tunneling relations:
         I(theta)   = I0 + I1 cos(theta)
         Is_perp    = a_par (M - (m.M) m) + a_perp (m x M)
    Returns I_P, I_AP, a_par, a_perp [A] (spin current into the free layer)."""
    dev = dev or MTJDevice(p)
    P = negf_point(p, V, 0.0, dev=dev, **kw)
    AP = negf_point(p, V, np.pi, dev=dev, **kw)
    X = negf_point(p, V, np.pi / 2, dev=dev, **kw)      # m = +x:  M - (m.M)m = z,  m x M = -y
    Is_in = -X["Is"]
    return {"I_P": P["I"], "I_AP": AP["I"], "I_90": X["I"],
            "a_par": Is_in[2], "a_perp": -Is_in[1], "Is_in_x": Is_in[0]}

def _full_grid(p, V, NE, NEt, n_kT=12.0):
    """Energy grid (E, Et, weight) for the full field-like torque integral.
    Split at each band edge to keep the integration accurate."""
    kT = p.kT
    muL, muR = p.Ef + V / 2, p.Ef - V / 2
    Emax = max(muL, muR) + n_kT * kT
    Ew = min(muL, muR) - n_kT * kT
    Etg, wEt = _gl(0.0, p.Ef + n_kT * kT, NEt)
    av = abs(V) / 2
    Es, Ts, Ws = [], [], []
    for Et, wt in zip(Etg, wEt):
        lo = Et - av
        edges = np.unique(np.clip([lo, Et + av, Et + p.delta - av, Et + p.delta + av, Ew, Emax], lo, Emax))
        span = Emax - lo
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 1e-9:
                continue
            n = max(6, int(np.ceil(NE * (b - a) / span)))
            Eg, wE = _gl(a, b, n)
            Es.append(Eg); Ts.append(np.full(n, Et)); Ws.append(wE * wt)
    return np.concatenate(Es), np.concatenate(Ts), np.concatenate(Ws)

def spin_current_full(p, V, theta, phi=0.0, NE=200, NEt=40, dev=None, eta=1e-12):
    """Total spin current into the free layer [in Amperes], as a 3-vector (x, y, z)."""
    dev = dev or MTJDevice(p)
    EE, TT, W = _full_grid(p, V, NE, NEt)
    m = unit_m(theta, phi)
    jL, jR = dev.bond_currents(EE, TT, V, m, eta=eta, bonds=[dev.bond_spin])[dev.bond_spin]
    kT = p.kT
    j = jL * fermi(EE, p.Ef + V / 2, kT)[:, None] + jR * fermi(EE, p.Ef - V / 2, kT)[:, None]
    DOS = p.mFM * M0 * Q / (2 * np.pi * HBAR**2)
    pref = DOS * (Q**2 / H_PLANCK) * p.area
    return -pref * np.sum(W[:, None] * j[:, 1:], 0)


def transport_features(p: DeviceParams, Vs, NE=48, NEt=40, NE_full=200, NEt_full=40, dev=None):
    """Currents and torques at every bias in Vs (all in A; spin current into the free layer).
    Returns:
      I_P, I_AP  : charge current in the parallel and antiparallel states
      a_par      : damping-like (Slonczewski) torque coefficient
      a_perp     : field-like torque coefficient, bias-driven part
      a_perp_eq  : zero-bias field-like term (interlayer exchange coupling), one number
    """
    dev = dev or MTJDevice(p)
    out = {k: [] for k in ("I_P", "I_AP", "a_par", "a_perp")}
    eq = spin_current_full(p, 0.0, np.pi / 2, NE=NE_full, NEt=NEt_full, dev=dev)
    a_perp_eq = -eq[1]
    for V in Vs:
        out["I_P"].append(negf_point(p, V, 0.0, NE=NE, NEt=NEt, dev=dev)["I"])
        out["I_AP"].append(negf_point(p, V, np.pi, NE=NE, NEt=NEt, dev=dev)["I"])
        s = spin_current_full(p, V, np.pi / 2, NE=NE_full, NEt=NEt_full, dev=dev)
        out["a_par"].append(s[2])
        out["a_perp"].append(-s[1] - a_perp_eq)
    out = {k: np.array(v) for k, v in out.items()}
    out["a_perp_eq"] = a_perp_eq
    return out

def spin_current_into_free(m, coeffs):
    """Spin current [A] entering the free layer, perpendicular to m. m: (..., 3) unit vectors."""
    m = np.asarray(m)
    M = M_FIXED
    mdotM = m[..., 2:3]
    inplane = M - mdotM * m
    fieldlike = np.cross(m, M)
    return coeffs["a_par"][..., None] * inplane + coeffs["a_perp"][..., None] * fieldlike \
        if np.ndim(coeffs["a_par"]) else coeffs["a_par"] * inplane + coeffs["a_perp"] * fieldlike

def current_at_angle(costheta, I_P, I_AP):
    return 0.5 * (I_P + I_AP) + 0.5 * (I_P - I_AP) * costheta