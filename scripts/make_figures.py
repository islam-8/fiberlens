"""Render the documentation figures from the committed example traces (needs matplotlib)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fiberlens.analyze import analyze  # noqa: E402
from fiberlens.bidir import combine  # noqa: E402
from fiberlens.model import load_link  # noqa: E402
from fiberlens.traceio import read_csv  # noqa: E402

TRACES = ROOT / "examples" / "traces"
OUT = ROOT / "docs" / "images"


def trace_with_events() -> None:
    tr = read_csv(TRACES / "metro_faulty_fwd.csv")
    res = analyze(tr)
    link = load_link(ROOT / "examples" / "metro_24km_faulty.yaml")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(tr.distance_m / 1000.0, tr.y_db, lw=0.6, color="0.35")
    top = float(np.nanpercentile(tr.y_db, 99.5))
    for e in res.events:
        x = e.position_m / 1000.0
        if e.kind == "end":
            ax.axvline(x, color="tab:green", lw=1.0, ls="--")
            ax.text(x, top + 1.0, "far end", ha="right", va="bottom", fontsize=8, color="tab:green")
            continue
        color = "tab:red" if e.kind == "reflective" else "tab:blue"
        ax.axvline(x, color=color, lw=0.7, alpha=0.6)
        label = f"{e.loss_db:.2f} dB" if e.loss_db is not None else "?"
        if e.reflectance_db is not None:
            label += f"\nR={e.reflectance_db:.0f} dB"
        ax.text(x, top + 1.0, label, rotation=90, ha="right", va="bottom", fontsize=7, color=color)
    for ev in link.events:
        if ev.loss_db >= 0.25:
            ax.plot(ev.position_m / 1000.0, top - 0.8, marker="v", color="k", ms=5)
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("trace level (dB, 5 log display)")
    ax.set_title("Faulty metro link, A->B: detected events (red: reflective, blue: loss only); black triangles: injected defects")
    ax.set_ylim(np.nanpercentile(tr.y_db, 0.5) - 1, top + 6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "trace_events.png", dpi=130)
    plt.close(fig)


def bidirectional_example() -> None:
    link = load_link(ROOT / "examples" / "metro_24km.yaml")
    f = analyze(read_csv(TRACES / "metro_healthy_fwd.csv"))
    r = analyze(read_csv(TRACES / "metro_healthy_rev.csv"))
    out = combine(f, r)
    splices = [(e, min(link.events, key=lambda t: abs(t.position_m - e.position_m))) for e in out.events if e.kind == "non-reflective"]
    names = [t.label for _e, t in splices]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.27, [e.loss_ab_db for e, _t in splices], 0.27, label="A->B only", color="tab:orange")
    ax.bar(x, [e.loss_ba_db for e, _t in splices], 0.27, label="B->A only", color="tab:purple")
    ax.bar(x + 0.27, [e.loss_db for e, _t in splices], 0.27, label="bidirectional average", color="tab:green")
    ax.plot(x, [t.loss_db for _e, t in splices], "k_", ms=22, mew=2, label="true splice loss")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x, names)
    ax.set_ylabel("measured splice loss (dB)")
    ax.set_title("Directional back-scatter steps bias one-way splice losses (even negative 'gainers'); the average does not")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "bidirectional_example.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    trace_with_events()
    bidirectional_example()
    print(f"figures written to {OUT}")
