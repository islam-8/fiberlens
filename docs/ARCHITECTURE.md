# Architecture and interfaces

## 1. Data flow

```mermaid
flowchart LR
  subgraph twin["Digital twin (ground truth)"]
    LK["link.yaml<br/>events, attenuation, end"] --> SY["synth.py<br/>forward model"]
    AQ["acquisition settings<br/>pulse, spacing, averaging"] --> SY
  end
  SY --> TR[("trace CSV<br/>5 log dB + header")]
  FIELD["field OTDR export<br/>(converted to the same CSV)"] --> TR
  TR --> PR["analyze._prepare<br/>noise floor, usable range,<br/>local noise + correlation"]
  PR --> SC["analyze._scan<br/>multi-scale two-sided GLRT"]
  SC --> GR["grouping, dead-zone recovery,<br/>far-end logic"]
  GR --> ME["LSA measurement<br/>loss, reflectance, position, sigma"]
  ME --> EV["event table + MDL curve"]
  EV --> BI["bidir.py<br/>matching, guided LSA"]
  EV --> VE["budget.py<br/>verdict engine"]
  BI --> VE
  DS["design.yaml"] --> VE
  VE --> OUT["text / Markdown / JSON<br/>exit code 0 / 1 / 2"]
  SY -. truth .-> VA["validate.py<br/>Monte-Carlo experiments"]
  EV -. compared with truth .-> VA
  VA --> RQ["requirements.yaml<br/>31 pass/fail checks"]
```

The dotted path is the only place where ground truth and analysis meet; `synth.py` and `analyze.py` share
nothing but `constants.py` and the data classes in `model.py` / `traceio.py`.

## 2. Modules

| module | responsibility | key entry points |
|---|---|---|
| `constants.py` | physical constants, typical G.652 index / back-scatter values | `pulse_width_m`, `fresnel_reflectance_db` |
| `model.py` | `Link`, `LinkEvent`, `FiberEnd`, `Acquisition`; strict validation; YAML loading; link reversal | `load_link`, `Link.reversed` |
| `traceio.py` | `Trace` container; CSV reader/writer with `# key: value` header | `read_csv`, `write_csv` |
| `synth.py` | forward model: plateau, reflections, ghosts, pulse, saturation + recovery, correlated signal-dependent noise | `synthesize` |
| `stats.py` | pulse kernels, noise-floor / local-noise estimators, prefix-sum regression | `PrefixRegression`, `estimate_local_noise` |
| `analyze.py` | scan, grouping, recovery, LSA, far end, ghosts, MDL, guided measurement | `analyze`, `forced_loss`, `AnalysisConfig` |
| `bidir.py` | match A→B and B→A events, average, back-scatter step, bias-free span | `combine` |
| `budget.py` | design loading, uncertainty-aware checks, dead-zone / MDL reasoning, verdict | `verify`, `load_design` |
| `report.py` | text and Markdown rendering | `analysis_text`, `verification_markdown` |
| `validate.py` | random scenarios, six experiments, requirement evaluation, figures | `run_experiments`, `build_report` |
| `cli.py` | `argparse` front-end, JSON export, exit codes | `main` |

## 3. File formats

### 3.1 Trace CSV

```
# fiberlens-trace-v1
# wavelength_nm: 1550.0
# pulse_width_ns: 300.0
# sample_spacing_m: 2.0
# group_index: 1.4682
# averaging_s: 15.0
# bsc_1ns_db: -82.0
# saturation_reflectance_db: -35.0
# direction: A->B
# source: synthetic (fiberlens synth, seed=11)
distance_m,power_db
0.0000,-34.43862
2.0000,-33.42045
4.0000,-32.59525
6.0000,-31.92857
```

(the first lines of `examples/traces/metro_healthy_fwd.csv`)

* `power_db` is the OTDR **5 log display** in dB (`5·log10(P)`); an empty field or `nan` is a missing sample.
  A single column without distances is accepted when `sample_spacing_m` is given.
* Required: `pulse_width_ns` (or `--pulse-ns`) and a spacing. Optional: `wavelength_nm` (default 1550),
  `group_index` (typical for the wavelength), `bsc_1ns_db` (typical for the wavelength; sets the reflectance
  scale), `saturation_reflectance_db` (enables the "saturated, lower bound" flag), `averaging_s`, `direction`,
  `link`, `source` (informational). Unknown keys are preserved.
* The range should be at least 1.2× the link length so a noise floor is visible after the far end.
* Converting a vendor `.sor` file is a few lines with any SOR reader: write the vendor's dB trace and the header above.

### 3.2 Link description (`synth`)

```yaml
link:
  name: "Metro A-B"
  wavelength_nm: 1550          # selects typical index / back-scatter if not given
  group_index: 1.4682
  attenuation_db_km: 0.205
  bsc_1ns_db: -82.0            # optional
  segments:                    # optional piecewise-constant attenuation overrides
    - {start_m: 5000, attenuation_db_km: 0.30}
  end: {position_m: 24350.0}   # open end: Fresnel reflection computed from the index
                               # {position_m: ..., reflectance_db: -28}  partial fracture
                               # {position_m: ..., reflectance_db: null} non-reflective end
  events:
    - {kind: splice, position_m: 2410, loss_db: 0.03, bsc_step_db: 0.04, label: FS-01}
    - {kind: connector, position_m: 150, loss_db: 0.28, reflectance_db: -53, label: ODF-A}
```

`kind` ∈ `connector, splice, bend, splitter, other`. `loss_db ≥ 0` is the true (reciprocal) loss;
`bsc_step_db` is the direction-dependent apparent extra loss in the A→B direction (it changes sign in the
reverse direction).

### 3.3 Acquisition settings

`--pulse-ns --spacing --range --averaging --wavelength --set-index --dr-ref-db`, or a YAML file
(`acquisition:` mapping, see `examples/acq_longhaul.yaml`) with any `model.Acquisition` field:
`dr_ref_db` (34 dB RMS dynamic range at `dr_ref_pulse_ns` = 10 µs and `dr_ref_averaging_s` = 180 s),
`rx_fraction` (0.15), `saturation_reflectance_db` (−35), `recovery_fraction` (0.002),
`recovery_length_pulses` (0.5), `port_reflectance_db` (−35), `baseline_sigma` (3), `shot_noise_factor` (0.05),
`ghosts` (true), `group_index_set` (instrument index, may differ from the true index).

### 3.4 Design specification (`verify`)

```yaml
design:
  name: "Metro A-B acceptance"
  length_m: 24350
  length_tolerance_m: 60
  criteria:                           # defaults in brackets
    max_splice_loss_db: 0.10          # [0.10]
    max_connector_loss_db: 0.50       # [0.50]
    max_other_loss_db: 0.50           # [0.50]
    max_connector_reflectance_db: -45 # [-45]
    max_fiber_attenuation_db_km: 0.25 # [none]
    max_span_loss_db: 6.6             # [none]  first event to far end
    unexpected_loss_db: 0.10          # [0.10]  loss that makes an undocumented event a failure
    unexpected_reflectance_db: -45    # [-45]
    position_tolerance_m: 40          # [30]
    decision_sigma: 2.0               # [2.0]   k in PASS / FAIL / MARGINAL
    min_section_m_for_attenuation: 500          # [500]
    require_bidirectional_for_splices: false    # [false]
    unidirectional_splice_sigma_db: 0.05        # [0.05]
  events:
    - {id: ODF-A, kind: connector, position_m: 150, tolerance_m: 40}
    - {id: FS-01, kind: splice, position_m: 2410, max_loss_db: 0.08}   # per-event override
```

### 3.5 Results

`fiberlens analyze --json` writes `AnalysisResult.to_dict()`: link-level fields (`end_found`,
`link_length_m`, `span_loss_db`, `mean_attenuation_db_km`, `launch_dead_zone_m`, `usable_end_m`, `warnings`,
`sections`, the `mdl_*` curve, the configuration) and an `events` list. Each event has `kind`
(`reflective | non-reflective | cluster | end`), `position_m ± position_sigma_m`, `loss_db ± loss_sigma_db`,
`reflectance_db ± reflectance_sigma_db`, `section_attenuation_db_km`, `dead_zone_m`, `snr_margin_db`,
`z_score`, `method` (`LSA | LSA-fixed-slope | none`) and `flags`.

Flags: `fixed_slope`, `gainer`, `low_snr`, `loss_unavailable`, `unresolved_cluster`, `too_close_to_far_end`,
`poor_step_fit(...)`, `extended_dead_zone(...)`, `no_recovery`, `reflectance_saturated(lower_bound)`,
`ghost_suspected(of … m)`, `end_uncertain`, `merged_with_preceding_event`, `N_feature(s)_beyond_end_ignored(...)`.

### 3.6 Exit codes

| code | meaning |
|---|---|
| 0 | `verify`: PASS · `validate`: all requirements pass · other commands: success |
| 1 | `verify`: FAIL · `validate`: a requirement failed |
| 2 | `verify`: INCONCLUSIVE (marginal or unverifiable checks, nothing failed) |
| 3 | usage, I/O or analysis error (message on stderr) |

## 4. Extension points

* **New defect or event model** — add the physics to `synth.py` (with a closed-form test in
  `tests/test_physics.py`), then teach `analyze.py` only what the *instrument* can observe.
* **New experiment** — write `exp_name(rng, trials) -> {"metrics": {...}}` in `validate.py`, register it in
  `EXPERIMENTS` / `DEFAULT_TRIALS` / `QUICK_TRIALS`, add requirements in `requirements.yaml`;
  `tests/test_validation.py` fails if a requirement refers to a metric that no experiment produces.
* **Other trace formats** — implement a reader that returns a `traceio.Trace`.
* **Other acceptance rules** — extend `budget.Criteria` and the checks in `budget.verify`.
