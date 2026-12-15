#!/bin/sh
# Regenerate the synthetic example traces and the acceptance reports in examples/.
# Deterministic: every trace has a fixed seed.  Run from the repository root.
set -eu
PY="${PY:-python3}"
export PYTHONPATH="${PYTHONPATH:-src}"
FL="$PY -m fiberlens"
T=examples/traces
R=examples/reports
mkdir -p "$T" "$R"
METRO="--pulse-ns 300 --spacing 2 --averaging 15"

$FL synth examples/metro_24km.yaml        -o $T/metro_healthy_fwd.csv $METRO --seed 11
$FL synth examples/metro_24km.yaml        -o $T/metro_healthy_rev.csv $METRO --seed 12 --reverse
$FL synth examples/metro_24km_faulty.yaml -o $T/metro_faulty_fwd.csv  $METRO --seed 13
$FL synth examples/metro_24km_faulty.yaml -o $T/metro_faulty_rev.csv  $METRO --seed 14 --reverse
$FL synth examples/metro_24km_cut.yaml    -o $T/metro_cut_fwd.csv     $METRO --seed 15 --range 30000
$FL synth examples/longhaul_80km.yaml     -o $T/longhaul_fwd.csv --acq examples/acq_longhaul.yaml --seed 21
$FL synth examples/longhaul_80km.yaml     -o $T/longhaul_rev.csv --acq examples/acq_longhaul.yaml --seed 22 --reverse

# acceptance reports (exit status 1 / 2 is an expected verdict here, not an error)
$FL analyze $T/metro_faulty_fwd.csv > $R/metro_faulty_events_fwd.txt
$FL bidir   $T/metro_healthy_fwd.csv $T/metro_healthy_rev.csv > $R/metro_healthy_bidirectional.txt
$FL verify examples/design_metro_24km.yaml $T/metro_healthy_fwd.csv $T/metro_healthy_rev.csv --report $R/metro_healthy.md --json $R/metro_healthy.json >/dev/null || true
$FL verify examples/design_metro_24km.yaml $T/metro_healthy_fwd.csv --report $R/metro_healthy_one_direction.md >/dev/null || true
$FL verify examples/design_metro_24km.yaml $T/metro_faulty_fwd.csv $T/metro_faulty_rev.csv --report $R/metro_faulty.md --json $R/metro_faulty.json >/dev/null || true
$FL verify examples/design_metro_24km.yaml $T/metro_cut_fwd.csv --report $R/metro_cut.md >/dev/null || true
$FL verify examples/design_longhaul_80km.yaml $T/longhaul_fwd.csv $T/longhaul_rev.csv --report $R/longhaul.md >/dev/null || true
echo "examples regenerated in $T and $R"
