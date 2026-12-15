"""Command-line interface (``fiberlens`` / ``python -m fiberlens``).

Exit codes: 0 = PASS, 1 = FAIL, 2 = INCONCLUSIVE (``verify`` / ``validate``), 3 = usage or I/O error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from . import __version__
from .analyze import AnalysisConfig, AnalysisError, analyze
from .bidir import combine
from .budget import load_design, verify
from .model import Acquisition, ModelError, load_link
from .report import analysis_text, bidir_table_text, verification_markdown, verification_text
from .synth import synthesize
from .traceio import TraceFormatError, read_csv, write_csv

_SPACINGS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    return obj


def _write_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_json_safe(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _config(args: argparse.Namespace) -> AnalysisConfig:
    kwargs: dict[str, Any] = {}
    if getattr(args, "z", None) is not None:
        kwargs["z_detect"] = args.z
    if getattr(args, "min_loss", None) is not None:
        kwargs["min_loss_db"] = args.min_loss
    return AnalysisConfig(**kwargs)


def _analysis_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {"pulse_width_ns": args.pulse_ns, "group_index": args.index, "bsc_1ns_db": args.bsc_db}


def _cmd_synth(args: argparse.Namespace) -> int:
    link = load_link(args.link)
    if args.reverse:
        link = link.reversed()
    base: dict[str, Any] = {}
    if args.acq:
        with open(args.acq, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        base.update(data.get("acquisition", data))
    for key, attr in (
        ("pulse_ns", "pulse_width_ns"), ("spacing", "sample_spacing_m"), ("range", "range_m"),
        ("averaging", "averaging_s"), ("wavelength", "wavelength_nm"), ("set_index", "group_index_set"),
        ("dr_ref_db", "dr_ref_db"),
    ):
        value = getattr(args, key)
        if value is not None:
            base[attr] = value
    base.setdefault("range_m", float(round(link.length_m * 1.25, -2)))
    base.setdefault("group_index_set", link.group_index)
    if "sample_spacing_m" not in base:
        need = base["range_m"] / 30000.0
        base["sample_spacing_m"] = next((s for s in _SPACINGS if s >= need), _SPACINGS[-1])
    if args.no_ghosts:
        base["ghosts"] = False
    acq = Acquisition.from_dict(base)
    rng = np.random.default_rng(args.seed)
    trace = synthesize(link, acq, rng, direction="B->A" if args.reverse else "A->B")
    trace.meta["source"] = f"synthetic (fiberlens synth, seed={args.seed})"
    write_csv(trace, args.output)
    print(
        f"wrote {args.output}: {trace.n} samples, spacing {acq.sample_spacing_m:g} m, pulse {acq.pulse_width_ns:g} ns "
        f"({acq.pulse_width_m:.1f} m), dynamic range {acq.dynamic_range_db:.1f} dB"
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    trace = read_csv(args.trace)
    res = analyze(trace, _config(args), **_analysis_kwargs(args))
    print(analysis_text(res))
    if args.json:
        _write_json(args.json, res.to_dict())
    return 0


def _cmd_bidir(args: argparse.Namespace) -> int:
    cfg = _config(args)
    fwd = analyze(read_csv(args.forward), cfg, **_analysis_kwargs(args))
    rev = analyze(read_csv(args.reverse), cfg, **_analysis_kwargs(args))
    out = combine(fwd, rev)
    print(bidir_table_text(out))
    if args.json:
        _write_json(args.json, out.to_dict())
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    design = load_design(args.design)
    cfg = _config(args)
    fwd = analyze(read_csv(args.forward), cfg, **_analysis_kwargs(args))
    rev = analyze(read_csv(args.reverse), cfg, **_analysis_kwargs(args)) if args.reverse else None
    rep = verify(design, fwd, rev)
    print(verification_text(rep))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(verification_markdown(rep), encoding="utf-8")
    if args.json:
        _write_json(args.json, rep.to_dict())
    return rep.exit_code


def _cmd_validate(args: argparse.Namespace) -> int:
    from . import validate as v

    outdir = Path(args.outdir)
    if args.action == "run":
        names = args.experiment or list(v.EXPERIMENTS)
        v.run_experiments(names, quick=args.quick, outdir=outdir, seed=args.seed, trials=args.trials)
    ok, text = v.build_report(outdir, plots=not args.no_plots)
    print(text)
    if args.quick:
        print("quick mode is a smoke test: trial counts are too small for the statuses above to be meaningful")
        return 0
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fiberlens", description="OTDR digital twin, event analysis and link-acceptance verifier")
    p.add_argument("--version", action="version", version=f"fiberlens {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_analysis_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--pulse-ns", type=float, default=None, help="pulse width (ns) if absent from the trace header")
        sp.add_argument("--index", type=float, default=None, help="group index if absent from the trace header")
        sp.add_argument("--bsc-db", type=float, default=None, help="back-scatter coefficient for 1 ns (dB), default typical G.652")
        sp.add_argument("--z", type=float, default=None, help="detection threshold in sigma (default 5.5)")
        sp.add_argument("--min-loss", type=float, default=None, help="smallest loss event to report (dB, default 0.02)")

    s = sub.add_parser("synth", help="synthesise a trace from a link description")
    s.add_argument("link", help="link YAML (see examples/)")
    s.add_argument("-o", "--output", required=True, help="output trace CSV")
    s.add_argument("--reverse", action="store_true", help="measure from the far end (B->A)")
    s.add_argument("--acq", help="YAML file with acquisition settings")
    s.add_argument("--pulse-ns", type=float)
    s.add_argument("--spacing", type=float, help="sample spacing (m)")
    s.add_argument("--range", type=float, help="trace range (m), default 1.25 x link length")
    s.add_argument("--averaging", type=float, help="averaging time (s)")
    s.add_argument("--wavelength", type=float)
    s.add_argument("--set-index", type=float, help="group index set on the instrument (default: true index)")
    s.add_argument("--dr-ref-db", type=float, help="reference RMS dynamic range (dB) at 10 us / 180 s")
    s.add_argument("--no-ghosts", action="store_true")
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(func=_cmd_synth)

    a = sub.add_parser("analyze", help="detect and measure events in a trace")
    a.add_argument("trace")
    a.add_argument("--json", help="also write the result as JSON")
    add_analysis_opts(a)
    a.set_defaults(func=_cmd_analyze)

    b = sub.add_parser("bidir", help="combine an A->B and a B->A trace")
    b.add_argument("forward")
    b.add_argument("reverse")
    b.add_argument("--json")
    add_analysis_opts(b)
    b.set_defaults(func=_cmd_bidir)

    v = sub.add_parser("verify", help="verify trace(s) against a design specification")
    v.add_argument("design", help="design YAML")
    v.add_argument("forward", help="A->B trace")
    v.add_argument("reverse", nargs="?", help="optional B->A trace (enables bidirectional averaging)")
    v.add_argument("--report", help="write a Markdown report")
    v.add_argument("--json")
    add_analysis_opts(v)
    v.set_defaults(func=_cmd_verify)

    t = sub.add_parser("validate", help="run the Monte-Carlo validation suite and check the pass/fail requirements")
    t.add_argument("action", nargs="?", choices=["run", "report"], default="run",
                   help="'run' executes experiments then reports; 'report' only re-evaluates stored results")
    t.add_argument("--outdir", default="results", help="directory for experiment JSON, figures and the report")
    t.add_argument("--experiment", action="append", help="experiment name (repeatable); default all")
    t.add_argument("--quick", action="store_true", help="small trial counts (CI smoke test)")
    t.add_argument("--trials", type=int, default=None, help="override the number of Monte-Carlo trials")
    t.add_argument("--seed", type=int, default=20240601)
    t.add_argument("--no-plots", action="store_true")
    t.set_defaults(func=_cmd_validate)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ModelError, TraceFormatError, AnalysisError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
