"""Bidirectional analysis: match events of an A->B and a B->A trace and average.

At a splice between fibres with different back-scatter capture the A->B trace shows
``l + d`` and the B->A trace ``l - d`` (``d`` = back-scatter step, see
:mod:`fiberlens.model`).  The average ``(l_AB + l_BA) / 2`` is the true splice loss;
half the difference estimates ``d``.  A unidirectional measurement can therefore be
wrong by ``d`` and can even show a "gainer" (negative loss).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .analyze import AnalysisResult, Event, forced_loss


@dataclass
class BidirEvent:
    """One matched (or single-direction) event in A-side coordinates."""

    index: int
    kind: str
    position_m: float
    position_sigma_m: float
    seen_in: str  # "both" | "A->B only" | "B->A only"
    loss_db: float | None = None
    loss_sigma_db: float | None = None
    loss_ab_db: float | None = None
    loss_ba_db: float | None = None
    backscatter_step_db: float | None = None
    backscatter_step_sigma_db: float | None = None
    reflectance_db: float | None = None
    reflectance_sigma_db: float | None = None
    flags: list[str] = field(default_factory=list)
    members_m: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BidirResult:
    events: list[BidirEvent]
    link_length_m: float | None
    span_loss_db: float | None
    span_loss_sigma_db: float | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["events"] = [e.to_dict() for e in self.events]
        return d


def _lin_mean_db(values: list[float]) -> float:
    return 10.0 * math.log10(sum(10.0 ** (v / 10.0) for v in values) / len(values))


def combine(fwd: AnalysisResult, rev: AnalysisResult, *, link_length_m: float | None = None) -> BidirResult:
    """Match and combine a forward (A->B) and a reverse (B->A) analysis."""
    warnings: list[str] = []
    f_events = [e for e in fwd.events if e.kind != "end"]
    r_events = [e for e in rev.events if e.kind != "end"]
    len_f = fwd.link_length_m if fwd.end_found else None
    len_r = rev.link_length_m if rev.end_found else None
    if link_length_m is not None:
        len_f = len_f or link_length_m
        len_r = len_r or link_length_m
    if len_f is None or len_r is None:
        raise ValueError(
            "bidirectional matching needs the far end in both traces (or an explicit link length): "
            f"forward end {'found' if len_f else 'missing'}, reverse end {'found' if len_r else 'missing'}"
        )
    scale = len_f / len_r
    if abs(scale - 1.0) > 0.003:
        warnings.append(
            f"the two traces disagree on the link length by {100 * abs(scale - 1):.2f} % "
            "(group-index setting or cable-slack difference); reverse positions were rescaled"
        )

    def a_pos(e: Event) -> float:
        return len_f - e.position_m * scale

    tol_base = 2.0 * max(fwd.pulse_width_m, rev.pulse_width_m)
    big = 1e9
    cost = np.full((len(f_events), len(r_events)), big)
    for i, ef in enumerate(f_events):
        for j, er in enumerate(r_events):
            d = abs(ef.position_m - a_pos(er))
            tol = max(tol_base, 3.0 * math.hypot(ef.position_sigma_m, er.position_sigma_m), 2.0 * fwd.spacing_m)
            if d <= tol:
                cost[i, j] = d
    pairs: list[tuple[int, int]] = []
    if cost.size:
        rows, cols = linear_sum_assignment(cost)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < big]
    matched_f = {i for i, _ in pairs}
    matched_r = {j for _, j in pairs}

    out: list[BidirEvent] = []
    for i, j in pairs:
        ef, er = f_events[i], r_events[j]
        pos = 0.5 * (ef.position_m + a_pos(er))
        pos_sigma = 0.5 * math.hypot(ef.position_sigma_m, er.position_sigma_m)
        flags = sorted(set(ef.flags) | set(er.flags))
        kind = "cluster" if "cluster" in (ef.kind, er.kind) else (
            "reflective" if "reflective" in (ef.kind, er.kind) else "non-reflective"
        )
        if ef.kind != er.kind and {ef.kind, er.kind} == {"reflective", "non-reflective"}:
            flags.append("reflection_seen_in_one_direction")
        be = BidirEvent(0, kind, pos, pos_sigma, "both", flags=flags)
        be.loss_ab_db, be.loss_ba_db = ef.loss_db, er.loss_db
        if ef.loss_db is not None and er.loss_db is not None and ef.loss_sigma_db is not None and er.loss_sigma_db is not None:
            be.loss_db = 0.5 * (ef.loss_db + er.loss_db)
            be.loss_sigma_db = 0.5 * math.hypot(ef.loss_sigma_db, er.loss_sigma_db)
            be.backscatter_step_db = 0.5 * (ef.loss_db - er.loss_db)
            be.backscatter_step_sigma_db = be.loss_sigma_db
            if min(ef.loss_db, er.loss_db) < 0.0 <= be.loss_db:
                be.flags.append("gainer_in_one_direction")
        else:
            be.flags.append("loss_unavailable_in_one_direction")
        refl = [e.reflectance_db for e in (ef, er) if e.reflectance_db is not None]
        if refl:
            be.reflectance_db = _lin_mean_db([float(r) for r in refl])
            sig = [e.reflectance_sigma_db for e in (ef, er) if e.reflectance_sigma_db is not None]
            be.reflectance_sigma_db = float(np.mean(sig)) if sig else None
        if kind == "cluster":
            be.members_m = sorted(set(ef.members_m) | {len_f - m * scale for m in er.members_m})
        out.append(be)

    def single(e: Event, seen: str, pos: float, other: AnalysisResult, other_pos: float) -> BidirEvent:
        """An event detected in one direction only: measure it in the other direction, guided."""
        be = BidirEvent(
            0, e.kind, pos, e.position_sigma_m, seen,
            reflectance_db=e.reflectance_db, reflectance_sigma_db=e.reflectance_sigma_db,
            flags=list(e.flags), members_m=list(e.members_m),
        )
        own = (e.loss_db, e.loss_sigma_db)
        guided = forced_loss(other, other_pos)
        if seen == "A->B only":
            be.loss_ab_db = own[0]
            be.loss_ba_db = guided[0] if guided else None
        else:
            be.loss_ba_db = own[0]
            be.loss_ab_db = guided[0] if guided else None
        if own[0] is not None and own[1] is not None and guided is not None:
            be.loss_db = 0.5 * (own[0] + guided[0])
            be.loss_sigma_db = 0.5 * math.hypot(own[1], guided[1])
            be.backscatter_step_db = 0.5 * ((own[0] - guided[0]) if seen == "A->B only" else (guided[0] - own[0]))
            be.backscatter_step_sigma_db = be.loss_sigma_db
            be.flags.append("other_direction_by_guided_LSA")
        else:
            be.loss_db, be.loss_sigma_db = own
            be.flags.append("unidirectional_only")
        return be

    for i, ef in enumerate(f_events):
        if i not in matched_f:
            out.append(single(ef, "A->B only", ef.position_m, rev, (len_f - ef.position_m) / scale))
    for j, er in enumerate(r_events):
        if j not in matched_r:
            out.append(single(er, "B->A only", a_pos(er), fwd, a_pos(er)))
    out.sort(key=lambda e: e.position_m)
    for n, e in enumerate(out, start=1):
        e.index = n

    # Bias-free span loss: bidirectional event losses plus the mean fibre attenuation over the
    # same distance (a unidirectional span loss carries the sum of all back-scatter steps).
    span = span_sigma = None
    alphas = [a for a in (fwd.mean_attenuation_db_km, rev.mean_attenuation_db_km) if a is not None]
    if alphas:
        alpha = float(np.mean(alphas))
        alpha_sigma = max(0.001, abs(alphas[0] - alphas[-1]) / 2.0)
        z0 = out[0].position_m if out else 0.0
        d_km = max(len_f - z0, 0.0) / 1000.0
        losses = [e.loss_db for e in out if e.loss_db is not None]
        sigmas = [e.loss_sigma_db or 0.0 for e in out if e.loss_db is not None]
        span = float(sum(losses) + alpha * d_km)
        span_sigma = float(math.sqrt(sum(s * s for s in sigmas) + (alpha_sigma * d_km) ** 2))
    return BidirResult(out, len_f, span, span_sigma, warnings)
