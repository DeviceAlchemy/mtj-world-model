"""
MRAM world model: transistor, 1T-1MTJ cell, chip and co-design, built on the MTJ world model (mtjwm).
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""

from .transistor import (TopOfBarrierFET, VirtualSourceFET, FETTable, make_fet, calibrate,
                         figures_of_merit, pelgrom_sigma_vt, TARGETS)
from .cell import MTJTable, Cell, generator_drift
from .chip import (ArrayConfig, Variation, Operation, Emulator, run_exact, train_emulator,
                   simulate_chip, chip_quadrature, ecc_word_fail, latency)
from .codesign import ChipSpec, codesign, evaluate, passes