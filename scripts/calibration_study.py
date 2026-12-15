"""Uncertainty-calibration study: how the loss-uncertainty floor changes the coverage of the reported sigma.

Re-analyses the same random traces with several values of ``AnalysisConfig.loss_floor_db`` and prints
the fraction of measured losses that lie within 1, 2 and 3 reported sigma.  Nominal Gaussian coverage
is 68.3 %, 95.4 % and 99.7 %.  Usage:  python scripts/calibration_study.py [trials]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fiberlens import validate as V  # noqa: E402
from fiberlens.analyze import AnalysisConfig, analyze  # noqa: E402
from fiberlens.synth import synthesize  # noqa: E402

FLOORS = (0.0, 0.0005, 0.001, 0.002, 0.003)


def main(trials: int = 500) -> None:
    cfgs = {f: AnalysisConfig(loss_floor_db=f) for f in FLOORS}
    rng = np.random.default_rng([20240601, sorted(V.EXPERIMENTS).index("detection")])
    zs: dict[float, list[float]] = {f: [] for f in FLOORS}
    for _ in range(trials):
        length = float(rng.uniform(5e3, 60e3))
        link, ns = V.random_link(rng, length_m=length, n_events=int(rng.integers(3, 9)))
        acq = V.pick_acquisition(rng, link, float(rng.uniform(8.0, 24.0)), pulse_ns=ns)
        tr = synthesize(link, acq, rng)
        for f, cfg in cfgs.items():
            res = analyze(tr, cfg)
            truth = tr.truth["events"]
            assign = V.match_events([e["position_m"] for e in truth], res.mid_events, V._tol(res))
            for i, t in enumerate(truth):
                if i in assign and t["snr_margin_db"] >= 8.0:
                    e = res.mid_events[assign[i]]
                    if e.loss_db is not None and e.loss_sigma_db:
                        zs[f].append((e.loss_db - t["apparent_loss_db"]) / e.loss_sigma_db)
    print(f"| loss floor (dB) | events | within 1 sigma | within 2 sigma | within 3 sigma | std of z |")
    print("|---|---|---|---|---|---|")
    for f in FLOORS:
        z = np.asarray(zs[f])
        print(f"| {f:.4f} | {z.size} | {np.mean(abs(z) <= 1):.3f} | {np.mean(abs(z) <= 2):.3f} | {np.mean(abs(z) <= 3):.4f} | {z.std():.2f} |")
    print("| nominal Gaussian | | 0.683 | 0.954 | 0.9973 | 1.00 |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
