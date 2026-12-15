"""Shared helpers for the test-suite (works with or without ``pip install -e .``)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import fiberlens  # noqa: F401
except ImportError:  # running straight from a checkout
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from fiberlens.model import Acquisition, Link  # noqa: E402
from fiberlens.synth import synthesize  # noqa: E402

EXAMPLES = ROOT / "examples"


def make_link(**overrides) -> Link:
    """A small, clean reference link; any top-level key can be overridden."""
    d = {
        "name": "test link",
        "attenuation_db_km": 0.2,
        "end": {"position_m": 10000.0},
        "events": [],
    }
    d.update(overrides)
    return Link.from_dict(d)


def make_trace(link: Link, seed: int = 1, noise: bool = True, **acq_kw):
    kw = dict(pulse_width_ns=100.0, sample_spacing_m=1.0, range_m=1.25 * link.length_m, averaging_s=60.0)
    kw.update(acq_kw)
    acq = Acquisition(**kw)
    return synthesize(link, acq, np.random.default_rng(seed), noise=noise), acq
