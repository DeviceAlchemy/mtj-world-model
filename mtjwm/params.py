"""
Device and magnet parameters for the MTJ world model.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

from dataclasses import dataclass, replace, asdict
import numpy as np

HBAR = 1.06e-34      # J s   (value used in the MATLAB code)
H_PLANCK = 2 * np.pi * HBAR
Q = 1.6e-19          # C
M0 = 9.11e-31        # kg
KB = 1.38e-23        # J/K
MU_B = 9.274e-21     # erg/G (emu)

@dataclass(frozen=True)
class DeviceParams:
    """Quantum Transport (NEGF) parameters of an FM / oxide / FM stack.
    LEFT ferromagnet: free layer (magnetization m),
    RIGHT ferromagnet: fixed layer (M = +z).
    """
    mI: float = 0.3225            # oxide effective mass
    mFM: float = 0.73             # FM effective mass
    barrier_height: float = 0.93  # eV above Ef
    tox_A: float = 12.5           # oxide thickness (Angstrom)
    area: float = 5e-15           # junction area (m^2)
    Ef: float = 2.3               # Fermi level (eV)
    delta: float = 2.15           # exchange splitting (eV)
    T: float = 300.0              # temperature (K)

    @property
    def kT(self):
        return KB * self.T / Q

    def with_(self, **kw):
        return replace(self, **kw)

    def as_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class MagnetParams:
    """Free-layer macrospin parameters (CGS)."""
    Ms: float = 1100.0        # emu/cc
    Ku: float = 2.42e4        # erg/cc  (uniaxial, easy axis along z)
    t_free_nm: float = 2.0    # free-layer thickness (nm)
    alpha: float = 0.01       # Gilbert damping
    T: float = 300.0          # temperature (K)

    @property
    def Hk(self):             # Oe
        return 2 * self.Ku / self.Ms

    def volume_cc(self, area_m2):
        return area_m2 * 1e4 * self.t_free_nm * 1e-7

    def delta_thermal(self, area_m2):
        """Thermal stability factor Ku V / kT."""
        return self.Ku * self.volume_cc(area_m2) / (1.38e-16 * self.T)

    def I_H_conv(self, area_m2):
        """Spin current [A] -> dimensionless LLG torque (same as MATLAB I_H_conv)."""
        return HBAR / 2 / Q / (self.Ms * self.volume_cc(area_m2) * self.Hk * 1e-7)

    def time_unit_s(self):
        """Physical time of one normalized LLG time unit: 1/(gamma Hk)."""
        gamma = 1.76e7        # rad/(s Oe)
        return 1.0 / (gamma * self.Hk)

    def with_(self, **kw):
        return replace(self, **kw)

PRESETS = {
    "IEEE_1": DeviceParams(mI=0.3225, mFM=0.73, barrier_height=0.93, tox_A=12.5, area=5e-15),
    "IEEE_2": DeviceParams(mI=0.16, mFM=0.38, barrier_height=0.76, tox_A=11.0, area=70 * 160 * 1e-18),
}

DESIGN_BOUNDS = {
    "mI": (0.12, 0.45),
    "mFM": (0.30, 1.00),
    "barrier_height": (0.40, 1.20),
    "tox_A": (8.0, 16.0),
    "Ef": (1.8, 2.8),
    "delta_ratio": (0.55, 0.96),   # exchange splitting / Ef  (keeps the minority band occupied)
}

DESIGN_KEYS = list(DESIGN_BOUNDS.keys())