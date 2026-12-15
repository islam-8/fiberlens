"""Plain-text / Markdown renderers for analysis and verification results."""
from __future__ import annotations

from .analyze import AnalysisResult
from .bidir import BidirResult
from .budget import VerificationReport


def _f(v: float | None, nd: int = 3, sigma: float | None = None) -> str:
    if v is None:
        return "-"
    s = f"{v:.{nd}f}"
    if sigma is not None:
        s += f" +/-{sigma:.{nd}f}"
    return s


def summary_lines(res: AnalysisResult) -> list[str]:
    lines = [
        f"samples: {res.n_samples}   spacing: {res.spacing_m:g} m   pulse width: {res.pulse_width_m:.2f} m   "
        f"launch dead zone: {res.launch_dead_zone_m:.1f} m",
        f"noise floor: {'found' if res.noise_found else 'NOT found'}   usable range: {res.usable_end_m:.0f} m   "
        f"far end: {'found' if res.end_found else 'NOT found'}",
    ]
    if res.link_length_m is not None:
        lines.append(f"link length: {res.link_length_m:.1f} m")
    if res.span_loss_db is not None:
        lines.append(f"span loss (first event to far end): {_f(res.span_loss_db, 3, res.span_loss_sigma_db)} dB")
    if res.mean_attenuation_db_km is not None:
        lines.append(f"mean fibre attenuation: {res.mean_attenuation_db_km:.4f} dB/km")
    return lines


def event_table_text(res: AnalysisResult) -> str:
    header = f"{'#':>3} {'type':<15} {'position (m)':>18} {'loss (dB)':>16} {'refl. (dB)':>12} {'atten (dB/km)':>14} {'dead zone':>10}  flags"
    rows = [header, "-" * len(header)]
    for e in res.events:
        rows.append(
            f"{e.index:>3} {e.kind:<15} {_f(e.position_m, 1, e.position_sigma_m):>18} "
            f"{_f(e.loss_db, 3, e.loss_sigma_db):>16} {_f(e.reflectance_db, 1):>12} "
            f"{_f(e.section_attenuation_db_km, 3):>14} {_f(e.dead_zone_m, 1):>10}  {', '.join(e.flags)}"
        )
    return "\n".join(rows)


def analysis_text(res: AnalysisResult) -> str:
    parts = ["\n".join(summary_lines(res)), "", event_table_text(res)]
    if res.warnings:
        parts += ["", "warnings:"] + [f"  - {w}" for w in res.warnings]
    return "\n".join(parts)


def bidir_table_text(b: BidirResult) -> str:
    header = (f"{'#':>3} {'type':<15} {'position (m)':>16} {'loss A>B':>10} {'loss B>A':>10} "
              f"{'bidir loss (dB)':>18} {'bs-step d':>10} {'refl.':>7}  seen / flags")
    rows = [header, "-" * len(header)]
    for e in b.events:
        rows.append(
            f"{e.index:>3} {e.kind:<15} {_f(e.position_m, 1, e.position_sigma_m):>16} {_f(e.loss_ab_db):>10} {_f(e.loss_ba_db):>10} "
            f"{_f(e.loss_db, 3, e.loss_sigma_db):>18} {_f(e.backscatter_step_db):>10} {_f(e.reflectance_db, 1):>7}  "
            f"{e.seen_in}{'; ' if e.flags else ''}{', '.join(e.flags)}"
        )
    out = ["\n".join(rows)]
    if b.span_loss_db is not None:
        out.append(f"\nspan loss: {_f(b.span_loss_db, 3, b.span_loss_sigma_db)} dB   link length: {_f(b.link_length_m, 1)} m")
    out += [f"warning: {w}" for w in b.warnings]
    return "\n".join(out)


def verification_markdown(rep: VerificationReport) -> str:
    counts = {s: rep.count(s) for s in ("PASS", "FAIL", "MARGINAL", "UNVERIFIED", "INFO")}
    lines = [
        f"# Acceptance report: {rep.design}",
        "",
        f"**Verdict: {rep.verdict}**  ({'bidirectional' if rep.bidirectional else 'unidirectional'} measurement)",
        "",
        "| status | count |",
        "|---|---|",
    ] + [f"| {s} | {n} |" for s, n in counts.items()]
    lines += ["", "| check | status | detail |", "|---|---|---|"]
    for c in rep.checks:
        lines.append(f"| {c.id} | {c.status} | {c.message} |")
    if rep.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in rep.warnings]
    return "\n".join(lines) + "\n"


def verification_text(rep: VerificationReport) -> str:
    out = [f"design: {rep.design}", f"verdict: {rep.verdict} ({'bidirectional' if rep.bidirectional else 'unidirectional'})", ""]
    width = max((len(c.id) for c in rep.checks), default=10)
    for c in rep.checks:
        out.append(f"[{c.status:<10}] {c.id:<{width}}  {c.message}")
    for w in rep.warnings:
        out.append(f"warning: {w}")
    return "\n".join(out)
