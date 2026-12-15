"""Link-acceptance verification: measured event table versus a design specification.

The decision logic is deliberately uncertainty-aware.  A value ``x`` with 1-sigma
``s`` is compared with an upper limit ``L`` using ``k`` sigma (``decision_sigma``):

* ``PASS``      ``x + k s <= L``  (compliant with margin)
* ``FAIL``      ``x - k s >  L``  (confidently over the limit)
* ``MARGINAL``  otherwise          (re-measure: longer averaging, other direction)

Expected events that are *not* detected are only declared missing when the
instrument could have seen them: events inside the launch dead zone, inside the
dead zone of a strong reflection or beyond the usable range are ``UNVERIFIED``.
A missing splice whose loss is below the local minimum detectable loss (MDL) is a
``PASS`` (it is smaller than anything the trace can resolve), provided the MDL is
itself below the limit.  The overall verdict is ``FAIL`` if any check fails, else
``INCONCLUSIVE`` if anything is marginal or unverified, else ``PASS``.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from .analyze import AnalysisResult
from .bidir import BidirResult, combine
from .model import ModelError

PASS, FAIL, MARGINAL, UNVERIFIED, INFO = "PASS", "FAIL", "MARGINAL", "UNVERIFIED", "INFO"
EXIT_CODES = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}


@dataclass(frozen=True)
class Criteria:
    max_splice_loss_db: float = 0.10
    max_connector_loss_db: float = 0.50
    max_other_loss_db: float = 0.50
    max_connector_reflectance_db: float = -45.0
    max_fiber_attenuation_db_km: float | None = None
    max_span_loss_db: float | None = None
    unexpected_loss_db: float = 0.10
    unexpected_reflectance_db: float = -45.0
    position_tolerance_m: float = 30.0
    decision_sigma: float = 2.0
    min_section_m_for_attenuation: float = 500.0
    require_bidirectional_for_splices: bool = False
    unidirectional_splice_sigma_db: float = 0.05


@dataclass(frozen=True)
class DesignEvent:
    id: str
    kind: str
    position_m: float
    tolerance_m: float
    max_loss_db: float | None = None
    max_reflectance_db: float | None = None
    expect_reflective: bool = False


@dataclass(frozen=True)
class Design:
    name: str
    wavelength_nm: float
    length_m: float | None
    length_tolerance_m: float
    criteria: Criteria
    events: tuple[DesignEvent, ...]


def _opt(d: Mapping[str, Any], key: str) -> float | None:
    value = d.get(key)
    return None if value is None else float(value)


def design_from_dict(d: Mapping[str, Any]) -> Design:
    crit_d = dict(d.get("criteria", {}) or {})
    allowed = set(Criteria.__dataclass_fields__)  # type: ignore[attr-defined]
    unknown = set(crit_d) - allowed
    if unknown:
        raise ModelError(f"unknown criteria keys: {sorted(unknown)}")
    crit = Criteria(**{k: (bool(v) if k == "require_bidirectional_for_splices" else (None if v is None else float(v))) for k, v in crit_d.items()})
    events: list[DesignEvent] = []
    seen: set[str] = set()
    for i, e in enumerate(d.get("events", []) or []):
        kind = str(e.get("kind", "other"))
        eid = str(e.get("id", f"E{i + 1}"))
        if eid in seen:
            raise ModelError(f"duplicate design event id '{eid}'")
        seen.add(eid)
        events.append(
            DesignEvent(
                id=eid,
                kind=kind,
                position_m=float(e["position_m"]),
                tolerance_m=float(e.get("tolerance_m", crit.position_tolerance_m)),
                max_loss_db=_opt(e, "max_loss_db"),
                max_reflectance_db=_opt(e, "max_reflectance_db"),
                expect_reflective=bool(e.get("expect_reflective", kind == "connector")),
            )
        )
    events.sort(key=lambda e: e.position_m)
    return Design(
        name=str(d.get("name", "unnamed design")),
        wavelength_nm=float(d.get("wavelength_nm", 1550.0)),
        length_m=_opt(d, "length_m"),
        length_tolerance_m=float(d.get("length_tolerance_m", 2.0 * crit.position_tolerance_m)),
        criteria=crit,
        events=tuple(events),
    )


def load_design(path: str | Path) -> Design:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping) or "design" not in data:
        raise ModelError(f"{path}: expected a top-level 'design:' mapping")
    return design_from_dict(data["design"])


@dataclass
class Check:
    id: str
    category: str  # "global" | "event" | "unexpected"
    status: str
    message: str
    measured: float | None = None
    sigma: float | None = None
    limit: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    design: str
    verdict: str
    bidirectional: bool
    checks: list[Check] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)

    def to_dict(self) -> dict[str, Any]:
        return {
            "design": self.design,
            "verdict": self.verdict,
            "bidirectional": self.bidirectional,
            "counts": {s: self.count(s) for s in (PASS, FAIL, MARGINAL, UNVERIFIED, INFO)},
            "checks": [c.to_dict() for c in self.checks],
            "warnings": self.warnings,
        }


def judge_upper(value: float, sigma: float, limit: float, k: float) -> str:
    """Compare ``value +/- sigma`` with an upper ``limit`` using ``k`` sigma."""
    if value + k * sigma <= limit:
        return PASS
    if value - k * sigma > limit:
        return FAIL
    return MARGINAL


def _downgrade(status: str) -> str:
    return MARGINAL if status == PASS else status


def _fmt(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _min_distance(ev: Any, pos: float) -> float:
    members = list(getattr(ev, "members_m", []) or []) + [ev.position_m]
    return min(abs(m - pos) for m in members)


def verify(design: Design, fwd: AnalysisResult, rev: AnalysisResult | None = None) -> VerificationReport:
    """Verify one (or two, for bidirectional) analysed traces against ``design``."""
    crit = design.criteria
    k = crit.decision_sigma
    report = VerificationReport(design.name, "PASS", rev is not None)
    checks = report.checks
    report.warnings.extend(fwd.warnings)
    bidir: BidirResult | None = None
    len_f = fwd.link_length_m if fwd.end_found else None
    if rev is not None:
        report.warnings.extend(f"reverse: {w}" for w in rev.warnings)
        try:
            bidir = combine(fwd, rev, link_length_m=design.length_m if len_f is None else None)
        except ValueError as exc:
            report.warnings.append(f"bidirectional combination skipped: {exc}")
    events: Sequence[Any] = bidir.events if bidir is not None else [e for e in fwd.events if e.kind != "end"]
    report.bidirectional = bidir is not None
    scale = 1.0
    len_r = rev.link_length_m if rev is not None and rev.end_found else None
    if bidir is not None and len_f is not None and len_r is not None:
        scale = len_f / len_r

    # -------- global checks ----------------------------------------------------------
    end_ev = fwd.end_event
    if design.length_m is not None:
        if end_ev is None or not fwd.end_found:
            checks.append(Check("link length", "global", UNVERIFIED, "far end not visible (range or dynamic-range limit)"))
        else:
            err = end_ev.position_m - design.length_m
            sig = end_ev.position_sigma_m
            tol = design.length_tolerance_m
            status = PASS if abs(err) + k * sig <= tol else (FAIL if abs(err) - k * sig > tol else MARGINAL)
            checks.append(
                Check("link length", "global", status,
                      f"measured {end_ev.position_m:.1f} m vs design {design.length_m:.1f} m (error {err:+.1f} m, tolerance +/-{tol:.1f} m)",
                      end_ev.position_m, sig, design.length_m)
            )
    span = bidir.span_loss_db if bidir is not None and bidir.span_loss_db is not None else fwd.span_loss_db
    span_sigma = (bidir.span_loss_sigma_db if bidir is not None and bidir.span_loss_db is not None else fwd.span_loss_sigma_db) or 0.0
    if crit.max_span_loss_db is not None:
        if span is None:
            checks.append(Check("span loss", "global", UNVERIFIED, "span loss could not be measured"))
        else:
            status = judge_upper(span, span_sigma, crit.max_span_loss_db, k)
            checks.append(Check("span loss", "global", status,
                                f"{span:.2f} +/- {span_sigma:.2f} dB vs limit {crit.max_span_loss_db:.2f} dB",
                                span, span_sigma, crit.max_span_loss_db))
    if crit.max_fiber_attenuation_db_km is not None:
        for label, res in (("A->B", fwd), ("B->A", rev)):
            if res is None:
                continue
            worst, worst_sec = PASS, None
            order = {PASS: 0, MARGINAL: 1, FAIL: 2}
            n_checked = 0
            for sec in res.sections:
                if sec["stop_m"] - sec["start_m"] < crit.min_section_m_for_attenuation:
                    continue
                n_checked += 1
                st = judge_upper(sec["attenuation_db_km"], sec["sigma_db_km"], crit.max_fiber_attenuation_db_km, k)
                if order[st] > order[worst] or worst_sec is None:
                    if order[st] >= order[worst]:
                        worst, worst_sec = st, sec
            if n_checked == 0 or worst_sec is None:
                checks.append(Check(f"fibre attenuation {label}", "global", UNVERIFIED, "no section long enough to measure attenuation"))
            else:
                checks.append(Check(
                    f"fibre attenuation {label}", "global", worst,
                    f"worst of {n_checked} sections: {worst_sec['attenuation_db_km']:.3f} +/- {worst_sec['sigma_db_km']:.3f} dB/km "
                    f"({worst_sec['start_m']:.0f}-{worst_sec['stop_m']:.0f} m) vs limit {crit.max_fiber_attenuation_db_km:.3f} dB/km",
                    worst_sec["attenuation_db_km"], worst_sec["sigma_db_km"], crit.max_fiber_attenuation_db_km))

    # -------- shadows: where an expected event cannot be seen --------------------------
    def shadows_of(res: AnalysisResult, mirrored: bool) -> list[tuple[float, float, str]]:
        out: list[tuple[float, float, str]] = []
        launch = res.launch_dead_zone_m
        lo, hi = (0.0, launch)
        if mirrored and len_f is not None:
            lo, hi = len_f - launch * scale, len_f
        out.append((lo, hi, "launch dead zone"))
        for e in res.events:
            if e.dead_zone_m:
                a, b = e.position_m, e.position_m + e.dead_zone_m
                if mirrored and len_f is not None:
                    a, b = len_f - b * scale, len_f - a * scale
                out.append((a, b, f"dead zone of the reflection at {e.position_m:.0f} m"))
        return out

    dir_shadows = [shadows_of(fwd, False)] + ([shadows_of(rev, True)] if bidir is not None and rev is not None else [])

    def usable(res: AnalysisResult, pos: float, mirrored: bool) -> bool:
        if res.end_found:
            return True
        limit = res.usable_end_m
        if mirrored and len_f is not None:
            return pos >= len_f - limit * scale
        return pos <= limit

    def unverifiable(pos: float, tol: float) -> str | None:
        reasons: list[str] = []
        dirs = [(fwd, False)] + ([(rev, True)] if bidir is not None and rev is not None else [])
        for (res, mirrored), shadows in zip(dirs, dir_shadows):
            why = None
            end_e = res.end_event
            if res.end_found and end_e is not None and not mirrored and pos > end_e.position_m + tol:
                why = f"beyond the measured far end ({end_e.position_m:.0f} m)"
            elif not usable(res, pos, mirrored):
                why = "beyond the usable range"
            else:
                for lo, hi, text in shadows:
                    if lo - tol <= pos <= hi + tol:
                        why = text
                        break
            if why is None:
                return None
            reasons.append(why)
        return "; ".join(sorted(set(reasons)))

    def mdl_at(pos: float) -> float | None:
        vals = []
        m = fwd.mdl_at(pos)
        if m is not None:
            vals.append(m)
        if bidir is not None and rev is not None and len_f is not None:
            m2 = rev.mdl_at((len_f - pos) / scale)
            if m2 is not None:
                vals.append(m2)
        if not vals:
            return None
        return float(0.5 * math.hypot(*vals)) if len(vals) == 2 else vals[0]

    # -------- match design events to measured events ---------------------------------
    big = 1e9
    cost = np.full((len(design.events), len(events)), big)
    for i, de in enumerate(design.events):
        for j, me in enumerate(events):
            d = _min_distance(me, de.position_m)
            if d <= de.tolerance_m + 2.0 * me.position_sigma_m:
                cost[i, j] = d / max(de.tolerance_m, 1e-9)
    assign: dict[int, int] = {}
    if cost.size:
        rows, cols = linear_sum_assignment(cost)
        assign = {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < big}
    used = set(assign.values())

    for i, de in enumerate(design.events):
        limit_loss = de.max_loss_db
        if limit_loss is None:
            limit_loss = {"splice": crit.max_splice_loss_db, "connector": crit.max_connector_loss_db}.get(de.kind, crit.max_other_loss_db)
        if i in assign:
            me = events[assign[i]]
            notes = []
            if "unresolved_cluster" in me.flags or me.kind == "cluster":
                notes.append("unresolved cluster: loss is the total of several features")
            if me.loss_db is None or me.loss_sigma_db is None:
                checks.append(Check(f"{de.id} loss", "event", UNVERIFIED, "loss could not be measured (section too short or event unresolved)"))
            else:
                sigma_eff = me.loss_sigma_db
                directional = bidir is None or "unidirectional_only" in me.flags
                if de.kind == "splice" and directional:
                    # a one-way splice loss includes the unknown back-scatter step d: widen the uncertainty
                    sigma_eff = math.hypot(sigma_eff, crit.unidirectional_splice_sigma_db)
                    notes.append(f"unidirectional: +/-{crit.unidirectional_splice_sigma_db:.2f} dB back-scatter-step uncertainty included")
                status = judge_upper(me.loss_db, sigma_eff, limit_loss, k)
                if (
                    "unresolved_cluster" in me.flags or me.kind == "cluster"
                    or any(f.startswith(("poor_step_fit", "extended_dead_zone")) for f in me.flags)
                ):
                    status = _downgrade(status)
                    if any(f.startswith("extended_dead_zone") for f in me.flags):
                        notes.append("extended dead zone: a neighbouring event may be included in this loss")
                if de.kind == "splice" and crit.require_bidirectional_for_splices and directional:
                    status = _downgrade(status)
                checks.append(Check(f"{de.id} loss", "event", status,
                                    f"{me.loss_db:.3f} +/- {sigma_eff:.3f} dB at {me.position_m:.1f} m vs limit {limit_loss:.3f} dB"
                                    + (f" [{'; '.join(notes)}]" if notes else ""),
                                    me.loss_db, sigma_eff, limit_loss))
            r_limit = de.max_reflectance_db
            if r_limit is None and de.kind == "connector":
                r_limit = crit.max_connector_reflectance_db
            if r_limit is not None:
                if me.reflectance_db is None:
                    status = MARGINAL if de.expect_reflective else PASS
                    msg = ("no reflection detected although one was expected" if de.expect_reflective
                           else "no reflection above the detection threshold")
                    checks.append(Check(f"{de.id} reflectance", "event", status, msg, None, None, r_limit))
                else:
                    sig = me.reflectance_sigma_db or 1.0
                    status = judge_upper(me.reflectance_db, sig, r_limit, k)
                    saturated = any(f.startswith("reflectance_saturated") for f in me.flags)
                    extra = ""
                    if saturated:
                        status = FAIL if status == FAIL else MARGINAL
                        extra = " [receiver saturated: true reflectance is higher]"
                    checks.append(Check(f"{de.id} reflectance", "event", status,
                                        f"{me.reflectance_db:.1f} +/- {sig:.1f} dB vs limit {r_limit:.1f} dB{extra}",
                                        me.reflectance_db, sig, r_limit))
        else:
            why = unverifiable(de.position_m, de.tolerance_m)
            if why is not None:
                checks.append(Check(f"{de.id} presence", "event", UNVERIFIED, f"not detected; position lies in/after: {why}"))
            elif de.expect_reflective or de.kind == "connector":
                checks.append(Check(f"{de.id} presence", "event", FAIL,
                                    f"expected {de.kind} at {de.position_m:.0f} m +/- {de.tolerance_m:.0f} m was not found"))
            else:
                mdl = mdl_at(de.position_m)
                if mdl is None:
                    checks.append(Check(f"{de.id} presence", "event", UNVERIFIED, "not detected; local detection limit unknown"))
                elif mdl <= limit_loss:
                    checks.append(Check(f"{de.id} loss", "event", PASS,
                                        f"not detected: loss is below the local detection limit of {mdl:.3f} dB (limit {limit_loss:.3f} dB)",
                                        None, None, limit_loss))
                else:
                    checks.append(Check(f"{de.id} loss", "event", UNVERIFIED,
                                        f"not detected, but the detection limit ({mdl:.3f} dB) exceeds the loss limit ({limit_loss:.3f} dB): "
                                        "increase pulse width / averaging", None, None, limit_loss))

    # -------- unexpected events -----------------------------------------------------------
    for j, me in enumerate(events):
        if j in used:
            continue
        tag = f"unexpected event at {me.position_m:.1f} m"
        if any(f.startswith("ghost_suspected") for f in me.flags):
            checks.append(Check(tag, "unexpected", INFO, "suspected ghost (multiple reflection): ignored"))
            continue
        worst, msgs = INFO, []
        if me.loss_db is not None and me.loss_sigma_db is not None:
            st = judge_upper(me.loss_db, me.loss_sigma_db, crit.unexpected_loss_db, k)
            msgs.append(f"loss {me.loss_db:.3f} +/- {me.loss_sigma_db:.3f} dB (threshold {crit.unexpected_loss_db:.2f} dB)")
            worst = {PASS: INFO}.get(st, st)
        if me.reflectance_db is not None:
            sig = me.reflectance_sigma_db or 1.0
            st = judge_upper(me.reflectance_db, sig, crit.unexpected_reflectance_db, k)
            msgs.append(f"reflectance {me.reflectance_db:.1f} dB (threshold {crit.unexpected_reflectance_db:.0f} dB)")
            if st == FAIL or (st == MARGINAL and worst == INFO):
                worst = st
        if me.loss_db is None and me.reflectance_db is None:
            worst = MARGINAL
            msgs.append("loss unavailable")
        checks.append(Check(tag, "unexpected", worst, "; ".join(msgs) or "no loss or reflection measured"))

    if not fwd.noise_found or (rev is not None and not rev.noise_found):
        # Without a visible noise floor the usable range, the far end and every finding near it are
        # unreliable: such global / unexpected-event FAILs are downgraded instead of rejecting the link.
        for c in checks:
            if c.status == FAIL and c.category in ("global", "unexpected"):
                c.status = MARGINAL
                c.message += " [noise floor not found: result unreliable]"
    statuses = {c.status for c in checks}
    if FAIL in statuses:
        report.verdict = "FAIL"
    elif statuses & {MARGINAL, UNVERIFIED}:
        report.verdict = "INCONCLUSIVE"
    else:
        report.verdict = "PASS"
    if not fwd.noise_found:
        report.warnings.append("no noise floor visible: a PASS verdict cannot be fully trusted")
        if report.verdict == "PASS":
            report.verdict = "INCONCLUSIVE"
    return report
