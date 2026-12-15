# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses semantic versioning.

## [1.0.0]

First complete release.

### Added
- **Digital twin** (`fiberlens.synth`): physics-based OTDR trace synthesiser (Rayleigh back-scatter,
  direction-dependent splice steps, reflections, ghosts, receiver saturation with recovery tail,
  band-limited signal-dependent noise, dynamic-range scaling).
- **Event analysis** (`fiberlens.analyze`): noise-floor and local-noise estimation, multi-scale two-sided
  GLRT scan for loss and reflective events, dead-zone recovery, least-squares-approximation loss with
  correlated-noise uncertainty, reflectance, far-end location (reflective, non-reflective, ghosts beyond
  the end), ghost flagging and a minimum-detectable-loss curve.
- **Bidirectional analysis** (`fiberlens.bidir`): event matching, averaging, guided LSA in the opposite
  direction and bias-free span loss.
- **Acceptance verification** (`fiberlens.budget`): uncertainty-aware PASS / FAIL / INCONCLUSIVE verdicts
  against a YAML design, with dead-zone and detection-limit reasoning for events that were not detected.
- **Command line** (`fiberlens synth | analyze | bidir | verify | validate`) with CI-friendly exit codes.
- **Monte-Carlo validation suite** (`fiberlens validate`): six experiments and 31 pass/fail requirements.
- 97 unit and scenario tests, example links, designs, traces and acceptance reports.
