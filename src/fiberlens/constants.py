"""Physical constants and typical single-mode-fibre (ITU-T G.652) defaults.

Every "typical" number in this module is a *default* that an operator is
expected to override with the fibre / cable datasheet values.  None of them is
a normative limit.
"""
from __future__ import annotations

import math
from typing import Mapping

C_VACUUM_M_S: float = 299_792_458.0

#: Typical group index of G.652 fibre per wavelength (nm).  Cable datasheets
#: override this; an error of 0.001 in the index is a 0.068 % distance error.
TYPICAL_GROUP_INDEX: Mapping[float, float] = {1310.0: 1.4677, 1550.0: 1.4682, 1625.0: 1.4685}

#: Typical Rayleigh backscatter coefficient of G.652 fibre, expressed for a
#: 1 ns pulse as the ratio (dB) of back-scattered power to launched peak
#: power.  It scales as 10*log10(pulse width / 1 ns).
TYPICAL_BSC_1NS_DB: Mapping[float, float] = {1310.0: -79.0, 1550.0: -82.0, 1625.0: -82.8}


def nearest_typical(table: Mapping[float, float], wavelength_nm: float) -> float:
    """Return the table value whose wavelength is closest to ``wavelength_nm``."""
    key = min(table, key=lambda w: abs(w - wavelength_nm))
    return float(table[key])


def pulse_width_m(pulse_ns: float, group_index: float) -> float:
    """Spatial (two-way) length of a rectangular pulse: ``c * tau / (2 n)``."""
    return C_VACUUM_M_S * pulse_ns * 1e-9 / (2.0 * group_index)


def bsc_for_pulse_db(bsc_1ns_db: float, pulse_ns: float) -> float:
    """Back-scatter coefficient (dB) for a pulse of ``pulse_ns`` nanoseconds."""
    return bsc_1ns_db + 10.0 * math.log10(pulse_ns)


def fresnel_reflectance_db(refractive_index: float = 1.4682) -> float:
    """Reflectance (dB) of a perpendicular glass/air interface (open fibre end)."""
    r = ((refractive_index - 1.0) / (refractive_index + 1.0)) ** 2
    return 10.0 * math.log10(r)
