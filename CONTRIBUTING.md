# Contributing

Thank you for helping to improve FiberLens. The project values *measured* correctness over claimed
correctness, so the workflow below is deliberately strict.

## Development setup (Linux)

```bash
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[dev]"
make test            # ~5 s
make validate-quick  # ~10 s smoke test of the validation harness
make validate        # ~2 min: full Monte-Carlo validation, must end with "Overall: PASS"
```

Everything also runs straight from a checkout without installing (`PYTHONPATH=src`, which the
Makefile and the tests set up automatically).

## Rules

1. **Behaviour changes need a test.** Physics goes into `tests/test_physics.py`, numerical helpers into
   `tests/test_stats.py`, analysis behaviour into `tests/test_analyze.py`, decision logic into
   `tests/test_bidir_budget.py`. A bug fix starts with a failing regression test.
2. **Do not tune on the validation seed.** If you change an algorithm, run `make validate` and look at the
   metrics, not just at pass/fail. Requirement thresholds live in `src/fiberlens/requirements.yaml`; relaxing
   one needs a written justification in `docs/VALIDATION.md` (see "History of thresholds").
3. **The synthesiser and the analyser must stay independent.** They share only `constants.py` and the data
   model. Do not import analysis code into `synth.py` or use truth information inside `analyze.py`.
4. **No silent failures.** A situation the engine cannot handle must produce a flag, a warning or an
   exception, never a plausible-looking number.
5. Keep dependencies at numpy, scipy and PyYAML (matplotlib is optional and only used for figures).
6. Python 3.10+; type hints on public functions; `from __future__ import annotations` in every module.

## Reporting a bug

Please attach the trace CSV (or the `synth` command and seed that reproduces it), the command you ran, and the
output. Traces are plain text, so they can be shared and committed as test data.
