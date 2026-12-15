# FiberLens

**OTDR digital twin, statistically qualified event analysis and link-acceptance verification for optical fibre plant.**

FiberLens turns an OTDR trace into an event table in which every number carries an uncertainty, combines the
two directions of a link so that splice loss is not biased by mode-field mismatch, and decides whether an
installed link meets its design with a verdict you can trust in a CI pipeline: `PASS`, `FAIL`, or
`INCONCLUSIVE` ("I could not see it", which is never reported as "it is fine"). A physics-based trace
synthesiser provides ground truth, so every claim in this README is *measured* by a Monte-Carlo suite
(31 pass/fail requirements, all passing).

Everything is plain Python (numpy, scipy, PyYAML), runs on any Linux box in seconds, needs no hardware and no
licences.

---

## 1. The engineering problem

Acceptance testing of installed fibre (FTTx feeders, metro rings, long-haul spans) relies on OTDR event
tables. The tables that instruments print are black boxes with known failure modes:

| failure mode | consequence | what FiberLens does |
|---|---|---|
| **No uncertainty** on loss, position or reflectance | a 0.09 dB splice "passes" a 0.10 dB limit by luck | 1-sigma on everything, verdicts use k·sigma |
| **Direction-dependent splice loss** (mode-field mismatch: A→B shows loss + δ, B→A loss − δ) | one-way readings are wrong by tens of mdB and show negative "gainers" | bidirectional matching + **guided measurement** of events seen in one direction only |
| **Dead zones** after strong reflections hide the next event and bias its loss | silent mis-measurement | recovery point measured from the data; unresolved events are clustered or flagged, never guessed |
| **Ghosts** (double reflections) look like real connectors | false defects, wasted truck rolls | ghosts located at `2·z_j − z_i` and flagged |
| **Noise floor / dynamic range limits** | a missing end of fibre or a weak splice is invisible | noise floor found from the trace, minimum-detectable-loss curve, `end_uncertain`, `UNVERIFIED` checks |
| **Closely spaced events** merge | one 0.6 dB "event" instead of two 0.3 dB ones | flagged `poor_step_fit` / `unresolved_cluster`; 99.4 % of pairs at ≥ 3 pulse widths are resolved or flagged |

## 2. What is in the box

* **`fiberlens.synth`**: a *digital twin* of an OTDR measurement: Rayleigh back-scatter, direction-dependent
  splice steps, reflections, ghosts, receiver saturation with a recovery tail, correlated signal-dependent noise,
  dynamic range that scales with pulse width and averaging time.
* **`fiberlens.analyze`**: the analysis engine: noise floor, multi-scale two-sided GLRT scan, dead-zone recovery,
  least-squares loss with correlated-noise uncertainty, reflectance, far-end logic, ghost flags, MDL curve.
* **`fiberlens.bidir` / `fiberlens.budget`**: bidirectional averaging and the acceptance verdict engine.
* **`fiberlens validate`**: six Monte-Carlo experiments and 31 requirements (`src/fiberlens/requirements.yaml`).
* **CLI**: `synth`, `analyze`, `bidir`, `verify`, `validate` with CI-friendly exit codes (0 pass, 1 fail, 2 inconclusive, 3 error).
* 97 unit and scenario tests, example links, designs, traces and acceptance reports.

## 3. Quick start (Linux)

```bash
# from the repository root
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[plots]"            # numpy, scipy, PyYAML (+ matplotlib for figures)

make test                                       # 97 tests, about 5 s
fiberlens analyze examples/traces/metro_faulty_fwd.csv
fiberlens bidir   examples/traces/metro_healthy_fwd.csv examples/traces/metro_healthy_rev.csv
fiberlens verify  examples/design_metro_24km.yaml \
                  examples/traces/metro_faulty_fwd.csv examples/traces/metro_faulty_rev.csv ; echo "exit=$?"
make validate                                   # full Monte-Carlo validation, about 2 minutes
```

Everything also runs straight from a checkout without installing: `PYTHONPATH=src python3 -m fiberlens ...`
(the Makefile and the tests set this up). Python 3.10+.

Create your own scenario in three steps:

```bash
fiberlens synth examples/metro_24km.yaml -o my_fwd.csv --pulse-ns 300 --spacing 2 --averaging 15 --seed 1
fiberlens synth examples/metro_24km.yaml -o my_rev.csv --pulse-ns 300 --spacing 2 --averaging 15 --seed 2 --reverse
fiberlens verify examples/design_metro_24km.yaml my_fwd.csv my_rev.csv
```

## 4. Worked example: a faulty 24 km metro link

`examples/metro_24km_faulty.yaml` is the healthy route plus three defects: a poor splice (FS-04, 0.31 dB), a
damaged mid-span connector (0.95 dB, −34 dB reflectance) and an undocumented bend at 16.2 km (0.85 dB).
The synthetic forward trace (300 ns pulse, 15 s average) is analysed without any knowledge of the truth:

![annotated trace](docs/images/trace_events.png)

```text
samples: 15200   spacing: 2 m   pulse width: 30.63 m   launch dead zone: 54.0 m
noise floor: found   usable range: 24518 m   far end: found
link length: 24349.8 m
span loss (first event to far end): 7.762 +/-0.005 dB
mean fibre attenuation: 0.2057 dB/km

  # type                  position (m)        loss (dB)   refl. (dB)  atten (dB/km)  dead zone  flags
-----------------------------------------------------------------------------------------------------
  1 reflective            149.7 +/-1.2   0.281 +/-0.002        -53.0          0.205       52.3  fixed_slope
  2 non-reflective       2410.0 +/-2.1   0.071 +/-0.001            -          0.202          -  
  3 non-reflective       7239.2 +/-5.3   0.051 +/-0.001            -          0.205          -  
  4 non-reflective       9659.1 +/-6.8   0.359 +/-0.002            -          0.206          -  
  5 reflective          12149.7 +/-8.6   0.949 +/-0.002        -33.9          0.208       54.3  reflectance_saturated(lower_bound)
  6 non-reflective     16199.5 +/-11.3   0.848 +/-0.004            -          0.208          -  
  7 non-reflective     17009.1 +/-12.1   0.120 +/-0.004            -          0.208          -  
  8 non-reflective     21846.0 +/-15.7   0.111 +/-0.005            -          0.206          -  
  9 end                24349.8 +/-17.1                -        -19.4              -          -  reflectance_saturated(lower_bound)
```

The forward-only table shows why one direction is not enough: FS-02, FS-05 and FS-07 are *invisible* (their
back-scatter steps cancel their loss) and the visible splices are biased by up to ±0.07 dB. Healthy link,
both directions combined (`fiberlens bidir`): every splice recovered, and the back-scatter step δ is estimated too.

```text
  # type                position (m)   loss A>B   loss B>A    bidir loss (dB)  bs-step d   refl.  seen / flags
--------------------------------------------------------------------------------------------------------------
  1 reflective          149.9 +/-8.5      0.280      0.282     0.281 +/-0.014     -0.001   -53.1  both; fixed_slope
  2 non-reflective     2409.0 +/-2.1      0.069     -0.009     0.030 +/-0.001      0.039       -  A->B only; other_direction_by_guided_LSA
  3 non-reflective    4823.8 +/-13.8     -0.009      0.113     0.052 +/-0.002     -0.061       -  B->A only; other_direction_by_guided_LSA
  4 non-reflective     7239.8 +/-5.4      0.050     -0.010     0.020 +/-0.001      0.030       -  A->B only; other_direction_by_guided_LSA
  5 non-reflective     9659.1 +/-6.8      0.112      0.010     0.061 +/-0.001      0.051       -  A->B only; other_direction_by_guided_LSA
  6 reflective        12149.9 +/-6.1      0.419      0.420     0.420 +/-0.001     -0.000   -49.0  both
  7 non-reflective    14590.8 +/-7.0      0.011      0.071     0.041 +/-0.001     -0.030       -  B->A only; other_direction_by_guided_LSA
  8 non-reflective   17010.8 +/-12.0      0.118     -0.018     0.050 +/-0.001      0.068       -  A->B only; other_direction_by_guided_LSA
  9 non-reflective    19429.4 +/-3.9      0.009      0.051     0.030 +/-0.001     -0.021       -  B->A only; other_direction_by_guided_LSA
 10 non-reflective    21849.8 +/-7.9      0.106      0.030     0.068 +/-0.002      0.038       -  both

span loss: 5.997 +/-0.037 dB   link length: 24349.8 m
```

![bidirectional example](docs/images/bidirectional_example.png)

Acceptance verification of the faulty link against `examples/design_metro_24km.yaml` (exit code 1):

```text
design: Metro A-B 24.35 km acceptance
verdict: FAIL (bidirectional)

[PASS      ] link length                    measured 24349.8 m vs design 24350.0 m (error -0.2 m, tolerance +/-60.0 m)
[FAIL      ] span loss                      7.64 +/- 0.03 dB vs limit 6.60 dB
[PASS      ] fibre attenuation A->B         worst of 8 sections: 0.205 +/- 0.000 dB/km (206-2384 m) vs limit 0.250 dB/km
[PASS      ] fibre attenuation B->A         worst of 9 sections: 0.205 +/- 0.000 dB/km (54-2470 m) vs limit 0.250 dB/km
[PASS      ] ODF-A loss                     0.285 +/- 0.017 dB at 149.9 m vs limit 0.500 dB
[PASS      ] ODF-A reflectance              -53.1 +/- 1.0 dB vs limit -45.0 dB
[PASS      ] FS-01 loss                     0.031 +/- 0.002 dB at 2410.0 m vs limit 0.100 dB
[PASS      ] FS-02 loss                     0.049 +/- 0.002 dB at 4824.3 m vs limit 0.100 dB
[PASS      ] FS-03 loss                     0.021 +/- 0.002 dB at 7239.2 m vs limit 0.100 dB
[FAIL      ] FS-04 loss                     0.310 +/- 0.001 dB at 9659.7 m vs limit 0.100 dB
[FAIL      ] ODF-MID loss                   0.949 +/- 0.002 dB at 12149.9 m vs limit 0.500 dB
[FAIL      ] ODF-MID reflectance            -34.0 +/- 1.0 dB vs limit -45.0 dB [receiver saturated: true reflectance is higher]
[PASS      ] FS-05 loss                     0.039 +/- 0.001 dB at 14591.6 m vs limit 0.100 dB
[PASS      ] FS-06 loss                     0.050 +/- 0.002 dB at 17008.9 m vs limit 0.100 dB
[PASS      ] FS-07 loss                     0.030 +/- 0.002 dB at 19431.8 m vs limit 0.100 dB
[PASS      ] FS-08 loss                     0.071 +/- 0.002 dB at 21847.7 m vs limit 0.100 dB
[FAIL      ] unexpected event at 16199.9 m  loss 0.849 +/- 0.002 dB (threshold 0.10 dB)
```

The healthy link on the same design gives (exit code 0):

```text
design: Metro A-B 24.35 km acceptance
verdict: PASS (bidirectional)

...
```

With only one direction the same healthy link is `INCONCLUSIVE` (exit code 2): FS-04 reads 0.11 dB one way
against a 0.10 dB limit and, with the unknown back-scatter step included, cannot be accepted or rejected.
Reports for all examples, including a fibre cut and an 80 km span at the edge of the dynamic range, are in
[`examples/reports/`](examples/reports/).

## 5. How it works

```mermaid
flowchart LR
  LK["link.yaml + acquisition"] --> SY["synth.py<br/>physics forward model"] --> TR[("trace CSV")]
  FIELD["field OTDR export"] --> TR
  TR --> PR["noise floor, usable range,<br/>local noise + correlation"]
  PR --> SC["multi-scale two-sided GLRT<br/>loss steps + reflections"]
  SC --> GR["grouping, dead-zone recovery,<br/>far-end logic"]
  GR --> ME["LSA loss, reflectance,<br/>position, sigma, MDL"]
  ME --> BI["bidirectional matching<br/>+ guided LSA"]
  ME --> VE["verdict engine"]
  BI --> VE
  DS["design.yaml"] --> VE
  VE --> OUT["PASS / FAIL / INCONCLUSIVE<br/>report + exit code"]
  SY -. ground truth .-> VA["Monte-Carlo validation<br/>31 requirements"]
  ME -. compared with truth .-> VA
```

The derivations (OTDR equation, pulse response, noise and correlation estimators, detection statistics, loss
uncertainty, ghosts, dead zones, bidirectional estimator, verdict logic) are in [`docs/THEORY.md`](docs/THEORY.md);
module responsibilities and file formats in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the reasons behind each
major choice in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## 6. Verified performance

Measured by `fiberlens validate` on random links with known truth (111 s on one core; Python 3.12.3,
numpy 2.5.4, scipy 1.18.1, seed 20240601). Full table: [`docs/results/validation_report.md`](docs/results/validation_report.md);
methodology, calibration study and the list of defects the suite found: [`docs/VALIDATION.md`](docs/VALIDATION.md).

| quantity | result | requirement |
|---|---|---|
| False events in event-free fibre | **0 in 63408 km** (1500 links) | ≤ 0.5 / 100 km |
| P(detect), loss ≥ 0.15 dB, ≥ 8 dB SNR margin | **99.9 %** (5456 events) | ≥ 95 % |
| P(detect), loss ≥ 0.5 dB; connectors ≥ −55 dB | **100 %** | ≥ 99 % / 95 % |
| Loss error: bias / RMS / 95th percentile | **-0.0001 / 0.0039 / 0.0064 dB** | |bias| ≤ 0.01, RMS ≤ 0.03 dB |
| Reported-sigma coverage at 1σ / 2σ / 3σ | **80.1 / 95.2 / 98.2 %** (Gaussian: 68.3 / 95.4 / 99.7) | 60–90 % / ≥ 92 % / ≥ 97 % |
| Reflectance error (unsaturated): median / p95 | **0.06 / 0.28 dB** | p95 ≤ 1 dB |
| Event position error, p95 | **0.16 pulse widths** | ≤ 0.75 |
| Far end: found / position error p95 | **99.6 % / 0.05 pulse widths** | ≥ 95 % / ≤ 0.75 |
| Span-loss error p95 / attenuation error p95 | **0.011 dB / 0.0022 dB/km** | ≤ 0.1 dB / ≤ 0.01 dB/km |
| One-way splice-loss RMS error → bidirectional | **0.080 → 0.0021 dB** (38×, 1992 splices) | ≤ 0.02 dB, ≥ 3× |
| Pairs of events (≥ 3 pulse widths) mis-measured with no warning flag | **0.6 %** | ≤ 2 % |
| Healthy links rejected / clean PASS / INCONCLUSIVE | **0 % / 85.3 % / 14.7 %** (300 links) | ≤ 2 % rejected |
| Defective links rejected (bad splice, bad or dirty connector, undocumented bend, cut) | **100 %** (274 links) | ≥ 95 % |

![detection and calibration](docs/results/figures/detection_and_calibration.png)

Analysis time: about 0.05 s for a 15 000-sample trace and 0.4 s for 100 000 samples (one core).

## 7. Specifications and operating envelope

| item | specification |
|---|---|
| Input | trace CSV (5 log dB, `# key: value` header), link YAML (`synth`), design YAML (`verify`); formats in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Event types | reflective, non-reflective (splice / bend), cluster, far end (reflective, non-reflective, fracture) |
| Reported per event | position ± σ, loss ± σ, reflectance ± σ, section attenuation, dead zone, SNR margin, z-score, method, flags |
| Link level | far-end position, span loss ± σ, mean attenuation, per-section attenuation, launch dead zone, minimum-detectable-loss curve |
| Detection | z ≥ 5.5 on a statistic with known null distribution, \|Δ\| ≥ 0.02 dB, confirmation \|loss\|/σ ≥ 4 |
| Validated range | 3–80 km links, pulses 30 ns–3 µs, 1 000–100 000 samples, far-end SNR margin 5–24 dB (5 log) |
| Resolution | ≥ 8 pulse widths for loss/reflection pairs, ≥ 16 behind a saturating reflection; closer events are flagged |
| Verdict | `PASS` x + 2σ ≤ L · `FAIL` x − 2σ > L · else `MARGINAL`; overall `FAIL` > `INCONCLUSIVE` > `PASS` |
| Dependencies | Python ≥ 3.10, numpy ≥ 1.24, scipy ≥ 1.10, PyYAML ≥ 6 (matplotlib optional) |

## 8. Design trade-offs (summary)

* **Statistics over thresholds**: every result has an uncertainty and a known false-alarm rate (D2).
* **Synthetic ground truth with an independent forward model**, because no field data can be shipped; the
  generator is itself tested against closed-form physics (D3).
* **Prefix-sum, two-sided line fits** instead of CUSUM / PELT / wavelets: the same estimator the instrument uses
  for loss, O(N), with explicit guards against its known weaknesses (D4).
* **Second-difference noise and correlation estimation** because block-residual estimates were biased and made
  uncertainties 30 % too small (D5).
* **Three-valued verdicts** so that "not visible" is never "fine" and never "broken" (D9).
* **CSV + YAML, no SOR parser**: a binary parser that cannot be validated offline is a liability (D10).

## 9. Honest scope

* Validation is on **synthetic** traces (Gaussian, stationary noise). Real instruments add quantisation,
  non-linearity and drift; run FiberLens on your own known links before relying on a verdict.
* Single wavelength, single-mode, point events; PON splitters, distributed bends and wavelength-dependent
  effects are not modelled.
* Reflectance depends on the back-scatter coefficient (±1 dB is added to its sigma); saturating reflections
  are lower bounds.
* The first pulse width of the trace (launch dead zone) is never analysed; use a launch cable.

## 10. Repository layout

```text
src/fiberlens/       constants, model, traceio, synth, stats, analyze, bidir, budget, report, validate, cli
                     requirements.yaml  (the 31 validation requirements)
tests/               97 tests: physics, statistics, analysis scenarios, bidirectional/verdict logic, I/O + CLI, harness
examples/            link descriptions, designs, synthetic traces (traces/) and acceptance reports (reports/)
docs/                THEORY.md, ARCHITECTURE.md, DECISIONS.md, VALIDATION.md, results/ (reference run), images/
scripts/             make_examples.sh, make_figures.py, calibration_study.py
.github/workflows/   CI: tests on Python 3.10-3.13 and the full Monte-Carlo validation
```

## 11. Reproducibility

All randomness is seeded (`fiberlens validate run --seed N`; default 20240601) and every example trace is
regenerated byte-for-byte by `make examples` with the same numpy version. Other numpy versions may draw
different random numbers; the requirement thresholds leave several standard errors of margin for that.

## 12. License

MIT (see [`LICENSE`](LICENSE)). Contributions: see [`CONTRIBUTING.md`](CONTRIBUTING.md); changes: [`CHANGELOG.md`](CHANGELOG.md).
