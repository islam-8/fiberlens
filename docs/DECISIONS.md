# Design decisions and trade-offs

Each entry states the context, the decision, what it costs, and where it is verified. Entries are ordered
from the most to the least consequential.

## D1. Domain: OTDR trace analytics and link acceptance (optical fibre)

*Context.* The brief allowed networking, embedded/IC or optical-fibre projects. Free, hardware-free, Linux-only
reproducibility rules out cycle-accurate or RF/optical co-simulation that needs proprietary tools (Proteus,
Cisco images) and favours a problem whose *physics can be written down and validated numerically*.
*Decision.* Optical-fibre testing. Acceptance testing of installed fibre is a real, recurring job (FTTx, metro,
long-haul), the vendor tools that do it are closed event tables without uncertainties, and the failure modes
(dead zones, ghosts, direction-dependent splice loss, missing noise floor) are subtle enough to need
statistics rather than a script.
*Consequence.* There is no field data in the repository; see D3.

## D2. Statistically qualified results instead of thresholds on a derivative

*Context.* The classical approach (first/second derivative of the trace against a loss threshold) cannot say how
sure it is.
*Decision.* Every event carries a z-score, a 1-sigma on loss, position and reflectance, and the verdict logic
(`PASS / FAIL / INCONCLUSIVE`) uses them. Detection is a generalised-likelihood-ratio scan with a known null
distribution, so the false-alarm rate is a design parameter ($z \ge 5.5$) that the validation suite measures
(0 false events in 63 400 km of event-free fibre).
*Cost.* More code and a noise model; an uncertain event can make a verdict inconclusive, which is the point.

## D3. Validation by synthetic ground truth, with an independent forward model

*Context.* Without instruments or field traces the only quantitative ground truth is simulation. Simulation can
fool its author: if the analyser is tuned to the generator, the metrics are meaningless.
*Decision.* (a) `synth.py` and `analyze.py` share only constants and the data model, and the analyser is written
from the instrument's point of view (header metadata, no truth); (b) the generator contains effects the
analyser does not model exactly (signal-dependent noise, baseline offset, saturation tails, ghosts, index
mismatch); (c) the generator itself is verified against closed-form physics in `tests/test_physics.py`;
(d) requirements were written before tuning and are listed in `requirements.yaml`; (e) every bug the validation
found is logged in `docs/VALIDATION.md`.
*Cost / limit.* The results are an upper bound on field performance: real traces have non-Gaussian noise,
ADC artefacts and instrument non-linearity. The README says so plainly.

## D4. Two-sided window statistics with prefix sums (not CUSUM, PELT or wavelets)

*Alternatives.* Sequential CUSUM (late detection, no symmetric power), optimal partitioning with a BIC penalty
(O(N²) or heavy pruning, awkward for pulse-shaped features), wavelets (poor for the linear-in-dB baseline and
for estimating loss in dB).
*Decision.* For each sample, fit a line on each side and test the extrapolated difference. Prefix sums make
every window O(1): a 15 000-sample trace is analysed in about 0.05 s and a 100 000-sample trace in 0.4 s (numpy, one core). It is the same estimator
(least-squares approximation) that instruments use for loss, which keeps the detection and measurement stages
consistent. Weaknesses (steps inside windows, side lobes) are handled explicitly: consistency checks, the
"explained run" rule and re-evaluation with stronger events excluded.

## D5. Noise from second differences, correlation by back-substitution

*Context.* Receiver noise is correlated over several samples; ignoring that makes uncertainties 30–40 % too
small, and estimating it from line-fit residuals in short blocks is biased (the fit removes part of the
correlation) and polluted by events.
*Decision.* Robust block percentiles of $|y_{i+k}-2y_i+y_{i-k}|$ for the local SD and a closed-form lag solution
for the autocorrelation (THEORY §6.1). On the reference link the estimate matches the true Gaussian correlation to 0.01 and the
variance-inflation factor to 1 % (5.38 vs 5.43); `tests/test_stats.py` guards it with looser tolerances.
*Cost.* A scalar inflation factor instead of the full Toeplitz covariance: slightly conservative for short
windows (the calibration study shows 80 % coverage at 1σ against 68 % nominal).

## D6. Reflectance model includes the step under the pulse

*Context.* The first implementation used the pre-event back-scatter as the base of the spike; a 0.6 dB loss
under a weak reflection biased reflectance by up to 3 dB.
*Decision.* Model the base with both section lines and the pulse-shaped step, then fit the spike amplitude
(THEORY §3). 95th-percentile reflectance error fell from 1.8 dB to 0.28 dB.
*Residual limit.* The back-scatter coefficient is a calibration constant; ±1 dB is added to the reported sigma.

## D7. Dead zones are measured from the data, not taken from a datasheet

*Decision.* After a reflection the recovery point is located against the far-side line (THEORY §7.3). Events
inside the dead zone are not guessed; they are reported as unresolved clusters or as `UNVERIFIED` design events.
*Consequence.* The engine does not claim to have measured what it could not see: only 6 of 960 event-pair trials
(0.6 %, spacing ≥ 3 pulse widths) were mis-measured *without* any warning flag (requirement R-RES-4).

## D8. Bidirectional measurement is a first-class mode, with guided measurement

*Decision.* Matching, averaging, estimation of the back-scatter step $\delta$, and a **guided LSA** that
measures events at the mapped position in the opposite trace even when nothing was detected there.
Unidirectional splice losses carry an extra 0.05 dB uncertainty in the verdict.
*Why.* Without guided measurement a splice with $\delta \approx -\ell$ is simply missing from one direction.
Unidirectional RMS error 0.080 dB → bidirectional 0.0021 dB (37.8×).

## D9. Verdicts have three outcomes, and a missing event is not a failure

*Decision.* `INCONCLUSIVE` (exit code 2) exists so that "I could not see it" is never reported as "it is fine"
or "it is broken". 14.7 % of healthy links are inconclusive in the validation (mostly splice-loss and reflectance checks that sit
within 2σ of their limit), 0 % are rejected, and 100 % of defective links (bad splice, bad or dirty
connector, undocumented bend, cable cut) are rejected.

## D10. Open, boring file formats

*Decision.* Traces are CSV with a `# key: value` header, link descriptions and designs are YAML, results are
JSON/Markdown. Telcordia SR-4731 (`.sor`) is *not* parsed: I could not validate a binary parser against real
instrument files offline, and a parser that "mostly works" on proprietary variants is worse than a documented
conversion step. Converting SOR to this CSV is a ten-line script with any existing SOR reader.

## D11. Python, numpy/scipy/PyYAML only, `unittest`

*Alternatives.* C/Rust (fast, but the per-trace cost is already ~30 ms and the algorithms are vectorisable),
pandas/xarray (heavy for 1-D arrays), pytest-only features (an extra dependency for no gain).
*Decision.* Three runtime dependencies; tests are `unittest` so they run with zero extras and are collected
unchanged by pytest; `argparse` CLI. Matplotlib is optional (figures only).

## D12. One-milli-dB loss-uncertainty floor

*Context.* The statistical uncertainty at very high SNR can be 0.0003 dB, smaller than the model-misfit the
validation measured (hidden sub-threshold steps inside the fit windows, pulse-shape mismatch).
*Decision.* Add 1 mdB (the OTDR data resolution) in quadrature. The calibration study
(`scripts/calibration_study.py`) shows this gives 95.1 % coverage at 2σ (nominal 95.4 %); 0 dB gives 92.5 %
(tails too heavy), 3 mdB gives 98.3 % (needlessly conservative).

## D13. Requirements first; thresholds are only widened with a written reason

Thresholds are in `src/fiberlens/requirements.yaml`. Two were changed after the first full run and the reason is
recorded in `docs/VALIDATION.md` ("History of thresholds"); none was changed to hide a failure.
