"""Trace container and a plain-text CSV format.

The CSV format is deliberately boring so that traces exported from any OTDR
software can be converted with a one-liner::

    # fiberlens-trace-v1
    # wavelength_nm: 1550
    # pulse_width_ns: 100
    # sample_spacing_m: 1.0
    # group_index: 1.4682
    distance_m,power_db
    0.0,-31.20211
    ...

Lines starting with ``#`` carry ``key: value`` metadata.  Missing samples may be
written as an empty field or ``nan``.  The vertical axis is the OTDR "5 log"
display in dB (see :mod:`fiberlens.model`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_TAG = "fiberlens-trace-v1"


class TraceFormatError(ValueError):
    """Raised when a trace file cannot be parsed."""


@dataclass
class Trace:
    """One OTDR acquisition.  ``truth`` is only populated by the synthesiser."""

    y_db: np.ndarray
    spacing_m: float
    meta: dict[str, Any] = field(default_factory=dict)
    truth: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.y_db = np.asarray(self.y_db, dtype=float)
        if self.y_db.ndim != 1 or self.y_db.size < 16:
            raise TraceFormatError("a trace needs at least 16 samples in one dimension")
        if not self.spacing_m > 0.0:
            raise TraceFormatError("sample spacing must be > 0")

    @property
    def n(self) -> int:
        return int(self.y_db.size)

    @property
    def distance_m(self) -> np.ndarray:
        return np.arange(self.n) * self.spacing_m


def _parse_value(text: str) -> Any:
    text = text.strip()
    try:
        as_int = int(text)
        return as_int
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def write_csv(trace: Trace, path: str | Path) -> None:
    """Write ``trace`` to ``path`` (UTF-8, LF line endings)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {FORMAT_TAG}"]
    meta = dict(trace.meta)
    meta.setdefault("sample_spacing_m", trace.spacing_m)
    for key, value in meta.items():
        lines.append(f"# {key}: {value}")
    lines.append("distance_m,power_db")
    dist = trace.distance_m
    for d, v in zip(dist, trace.y_db):
        lines.append(f"{d:.4f}," + ("" if math.isnan(v) else f"{v:.5f}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_csv(path: str | Path) -> Trace:
    """Read a trace written by :func:`write_csv` (or any compatible export)."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceFormatError(f"cannot read {path}: {exc}") from exc
    meta: dict[str, Any] = {}
    dist: list[float] = []
    power: list[float] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                key, _, value = body.partition(":")
                meta[key.strip()] = _parse_value(value)
            continue
        parts = [p.strip() for p in line.split(",")]
        if parts[0].lower() in ("distance_m", "distance", "dist", "x"):
            continue
        try:
            if len(parts) == 1:
                power.append(float(parts[0]) if parts[0] else math.nan)
            else:
                dist.append(float(parts[0]))
                power.append(float(parts[1]) if parts[1] else math.nan)
        except ValueError as exc:
            raise TraceFormatError(f"{path}:{lineno}: cannot parse '{raw}'") from exc
    if len(power) < 16:
        raise TraceFormatError(f"{path}: fewer than 16 samples")
    if dist and len(dist) != len(power):
        raise TraceFormatError(f"{path}: mixed one- and two-column rows")
    spacing = meta.get("sample_spacing_m")
    if spacing is None:
        if len(dist) < 2:
            raise TraceFormatError(f"{path}: no 'sample_spacing_m' header and no distance column")
        spacing = float(np.median(np.diff(dist)))
    meta["sample_spacing_m"] = float(spacing)
    return Trace(np.asarray(power, dtype=float), float(spacing), meta)
