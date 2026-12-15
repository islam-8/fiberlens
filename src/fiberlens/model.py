"""Data model: fibre-link description and OTDR acquisition settings.

Conventions used everywhere in FiberLens
----------------------------------------
* Distances are metres, losses are one-way dB, reflectances are dB (<= 0).
* A trace is stored in the "5 log" display convention that OTDRs use:
  ``y = 5 * log10(P)``.  In that convention a fibre of attenuation ``a`` dB/km
  appears as a slope of ``-a`` dB/km and a one-way loss ``l`` dB appears as a
  step of ``-l`` dB.
* ``bsc_step_db`` (delta) is the extra *apparent* loss seen in the A->B direction
  at a splice between fibres with different back-scatter capture
  (mode-field-diameter mismatch).  It flips sign in the B->A direction, which is
  why bidirectional averaging recovers the true splice loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from .constants import (
    C_VACUUM_M_S,
    TYPICAL_BSC_1NS_DB,
    TYPICAL_GROUP_INDEX,
    fresnel_reflectance_db,
    nearest_typical,
)


class ModelError(ValueError):
    """Raised for an invalid link, acquisition or design description."""


EVENT_KINDS = ("connector", "splice", "bend", "splitter", "other")


def _num(d: Mapping[str, Any], key: str, default: float | None = None) -> float:
    if key not in d:
        if default is None:
            raise ModelError(f"missing required key '{key}'")
        return float(default)
    try:
        value = float(d[key])
    except (TypeError, ValueError) as exc:
        raise ModelError(f"key '{key}' must be a number, got {d[key]!r}") from exc
    if math.isnan(value) or math.isinf(value):
        raise ModelError(f"key '{key}' must be finite, got {value}")
    return value


@dataclass(frozen=True)
class LinkEvent:
    """A discrete feature of the fibre plant (connector, splice, bend, ...)."""

    kind: str
    position_m: float
    loss_db: float = 0.0
    reflectance_db: float | None = None
    bsc_step_db: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ModelError(f"unknown event kind '{self.kind}', expected one of {EVENT_KINDS}")
        if not self.position_m >= 0.0:
            raise ModelError(f"event position must be >= 0, got {self.position_m}")
        if not self.loss_db >= 0.0:
            raise ModelError(f"true event loss must be >= 0 dB, got {self.loss_db}")
        if self.reflectance_db is not None and self.reflectance_db > 0.0:
            raise ModelError(f"reflectance must be <= 0 dB, got {self.reflectance_db}")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LinkEvent":
        refl = d.get("reflectance_db")
        return cls(
            kind=str(d.get("kind", "other")),
            position_m=_num(d, "position_m"),
            loss_db=_num(d, "loss_db", 0.0),
            reflectance_db=None if refl is None else float(refl),
            bsc_step_db=_num(d, "bsc_step_db", 0.0),
            label=str(d.get("label", "")),
        )


@dataclass(frozen=True)
class FiberEnd:
    """Far end of the link.  ``reflectance_db=None`` means non-reflective."""

    position_m: float
    reflectance_db: float | None
    label: str = "far end"


@dataclass(frozen=True)
class Link:
    """Single-fibre link between the OTDR port (z = 0) and its far end."""

    name: str
    group_index: float
    attenuation_db_km: float
    bsc_1ns_db: float
    events: tuple[LinkEvent, ...]
    end: FiberEnd
    segments: tuple[tuple[float, float], ...] = ()  # (start_m, attenuation dB/km)

    def __post_init__(self) -> None:
        if not 1.3 < self.group_index < 1.7:
            raise ModelError(f"group index {self.group_index} is outside the plausible range 1.3-1.7")
        if not 0.0 <= self.attenuation_db_km < 5.0:
            raise ModelError(f"attenuation {self.attenuation_db_km} dB/km is outside 0-5 dB/km")
        if not self.end.position_m > 0.0:
            raise ModelError("link length must be > 0")
        last = -1.0
        for ev in self.events:
            if ev.position_m < last:
                raise ModelError("events must be sorted by position")
            if ev.position_m >= self.end.position_m:
                raise ModelError(
                    f"event '{ev.label or ev.kind}' at {ev.position_m} m is not before the far end "
                    f"({self.end.position_m} m)"
                )
            last = ev.position_m
        prev = -1.0
        for start, alpha in self.segments:
            if start < prev or start < 0.0 or start >= self.end.position_m:
                raise ModelError("segments must have increasing start positions inside the link")
            if not 0.0 <= alpha < 5.0:
                raise ModelError(f"segment attenuation {alpha} dB/km is outside 0-5 dB/km")
            prev = start

    @property
    def length_m(self) -> float:
        return self.end.position_m

    def partition(self) -> list[tuple[float, float, float]]:
        """Return ``(start, stop, attenuation dB/km)`` intervals covering the link."""
        parts: list[tuple[float, float, float]] = []
        cur, cur_alpha = 0.0, self.attenuation_db_km
        for start, alpha in self.segments:
            if start > cur:
                parts.append((cur, start, cur_alpha))
            cur, cur_alpha = start, alpha
        parts.append((cur, self.length_m, cur_alpha))
        return parts

    def reversed(self) -> "Link":
        """The same plant seen from the far end (B->A direction)."""
        length = self.length_m
        events = tuple(
            replace(e, position_m=length - e.position_m, bsc_step_db=-e.bsc_step_db)
            for e in reversed(self.events)
        )
        parts = sorted((length - stop, length - start, a) for start, stop, a in self.partition())
        segments = tuple((start, a) for start, _stop, a in parts)
        return Link(
            name=self.name + " (reverse)",
            group_index=self.group_index,
            attenuation_db_km=parts[0][2],
            bsc_1ns_db=self.bsc_1ns_db,
            events=events,
            end=FiberEnd(length, self.end.reflectance_db, "near end (reverse)"),
            segments=segments,
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Link":
        wavelength = _num(d, "wavelength_nm", 1550.0)
        end_d = d.get("end")
        if not isinstance(end_d, Mapping):
            raise ModelError("link needs an 'end' mapping with at least 'position_m'")
        n = _num(d, "group_index", nearest_typical(TYPICAL_GROUP_INDEX, wavelength))
        if "reflectance_db" in end_d:
            r = end_d["reflectance_db"]
            end_refl = None if r is None else float(r)
        else:
            end_refl = fresnel_reflectance_db(n)  # open (cleaved/PC) end by default
        end = FiberEnd(_num(end_d, "position_m"), end_refl, str(end_d.get("label", "far end")))
        events = tuple(
            sorted((LinkEvent.from_dict(e) for e in d.get("events", [])), key=lambda e: e.position_m)
        )
        segments = tuple(
            (_num(s, "start_m"), _num(s, "attenuation_db_km"))
            for s in sorted(d.get("segments", []), key=lambda s: float(s.get("start_m", 0.0)))
        )
        return cls(
            name=str(d.get("name", "unnamed link")),
            group_index=n,
            attenuation_db_km=_num(d, "attenuation_db_km", 0.21),
            bsc_1ns_db=_num(d, "bsc_1ns_db", nearest_typical(TYPICAL_BSC_1NS_DB, wavelength)),
            events=events,
            end=end,
            segments=segments,
        )


def load_link(path: str | Path) -> Link:
    """Load a link description (YAML) from ``path``."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping) or "link" not in data:
        raise ModelError(f"{path}: expected a top-level 'link:' mapping")
    return Link.from_dict(data["link"])


@dataclass(frozen=True)
class Acquisition:
    """OTDR instrument settings plus the receiver model used by the synthesiser.

    ``dr_ref_db`` is the RMS dynamic range (5 log convention, relative to the
    launch back-scatter level) at the reference pulse width / averaging time.
    It scales as ``5 log10(pulse / pulse_ref) + 2.5 log10(avg / avg_ref)``.
    """

    wavelength_nm: float = 1550.0
    pulse_width_ns: float = 100.0
    sample_spacing_m: float = 1.0
    range_m: float = 30_000.0
    averaging_s: float = 60.0
    group_index_set: float = 1.4682
    dr_ref_db: float = 34.0
    dr_ref_pulse_ns: float = 10_000.0
    dr_ref_averaging_s: float = 180.0
    rx_fraction: float = 0.15
    saturation_reflectance_db: float = -35.0
    recovery_fraction: float = 0.002
    recovery_length_pulses: float = 0.5
    port_reflectance_db: float = -35.0
    baseline_sigma: float = 3.0
    shot_noise_factor: float = 0.05
    ghosts: bool = True

    def __post_init__(self) -> None:
        if not self.pulse_width_ns > 0.0:
            raise ModelError("pulse_width_ns must be > 0")
        if not self.sample_spacing_m > 0.0:
            raise ModelError("sample_spacing_m must be > 0")
        if not self.range_m > 2.0 * self.sample_spacing_m:
            raise ModelError("range_m must exceed two sample spacings")
        if not self.averaging_s > 0.0:
            raise ModelError("averaging_s must be > 0")
        if not 1.3 < self.group_index_set < 1.7:
            raise ModelError("group_index_set outside the plausible range 1.3-1.7")
        if not 0.0 <= self.rx_fraction <= 1.0:
            raise ModelError("rx_fraction must be within [0, 1]")
        if self.recovery_fraction < 0.0 or self.recovery_length_pulses <= 0.0:
            raise ModelError("recovery parameters must be non-negative / positive")

    @property
    def n_samples(self) -> int:
        return int(round(self.range_m / self.sample_spacing_m))

    @property
    def pulse_width_m(self) -> float:
        """Pulse length in metres as the instrument reports it (set index)."""
        return C_VACUUM_M_S * self.pulse_width_ns * 1e-9 / (2.0 * self.group_index_set)

    @property
    def dynamic_range_db(self) -> float:
        """RMS dynamic range (5 log) for this pulse width and averaging time."""
        return (
            self.dr_ref_db
            + 5.0 * math.log10(self.pulse_width_ns / self.dr_ref_pulse_ns)
            + 2.5 * math.log10(self.averaging_s / self.dr_ref_averaging_s)
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Acquisition":
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(d) - allowed
        if unknown:
            raise ModelError(f"unknown acquisition keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = {k: v for k, v in d.items()}
        if "ghosts" in kwargs:
            kwargs["ghosts"] = bool(kwargs["ghosts"])
        for key, value in list(kwargs.items()):
            if key != "ghosts":
                kwargs[key] = float(value)
        return cls(**kwargs)
