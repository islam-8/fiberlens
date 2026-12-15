"""Trace file format and the command-line interface (exit codes, files, error handling)."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

import common  # noqa: F401
from common import EXAMPLES, make_link, make_trace
from fiberlens.cli import main
from fiberlens.traceio import Trace, TraceFormatError, read_csv, write_csv


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main([str(a) for a in argv])
        except SystemExit as exc:  # argparse --version / usage errors
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


class TraceCsv(unittest.TestCase):
    def test_round_trip_keeps_samples_and_metadata(self):
        link = make_link(events=[{"kind": "splice", "position_m": 3000.0, "loss_db": 0.3}])
        tr, _ = make_trace(link, seed=2, sample_spacing_m=2.0, range_m=12500.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "t.csv"
            write_csv(tr, p)
            back = read_csv(p)
        np.testing.assert_allclose(back.y_db, tr.y_db, atol=6e-6)
        self.assertEqual(back.spacing_m, 2.0)
        for key in ("pulse_width_ns", "wavelength_nm", "group_index", "bsc_1ns_db", "direction"):
            self.assertEqual(back.meta[key], tr.meta[key])

    def test_reads_generic_exports(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "generic.csv"
            rows = ["# pulse_width_ns: 100", "distance_m,power_db"] + [f"{i * 0.5},{-30.0 - 0.001 * i}" for i in range(100)]
            rows[21] = "9.5,"  # data row i=19 with an empty field is a missing sample
            p.write_text("\n".join(rows) + "\n")
            tr = read_csv(p)
            self.assertAlmostEqual(tr.spacing_m, 0.5)
            self.assertTrue(math.isnan(tr.y_db[19]))
            self.assertEqual(tr.n, 100)

    def test_single_column_needs_a_spacing_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "one.csv"
            p.write_text("\n".join(f"{-30.0 - 0.001 * i}" for i in range(50)) + "\n")
            with self.assertRaises(TraceFormatError):
                read_csv(p)
            p.write_text("# sample_spacing_m: 4\n" + "\n".join(f"{-30.0 - 0.001 * i}" for i in range(50)) + "\n")
            self.assertEqual(read_csv(p).spacing_m, 4.0)

    def test_malformed_files_raise_clear_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            p.write_text("# sample_spacing_m: 1\n1,2\n3,abc\n")
            with self.assertRaises(TraceFormatError):
                read_csv(p)
            p.write_text("# sample_spacing_m: 1\n" + "\n".join(f"{i},{-i}" for i in range(5)) + "\n")
            with self.assertRaises(TraceFormatError):
                read_csv(p)  # fewer than 16 samples
            with self.assertRaises(TraceFormatError):
                read_csv(Path(d) / "missing.csv")

    def test_trace_validates_itself(self):
        with self.assertRaises(TraceFormatError):
            Trace(np.zeros(4), 1.0)
        with self.assertRaises(TraceFormatError):
            Trace(np.zeros(100), -1.0)


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        common_args = ["--pulse-ns", 300, "--spacing", 2, "--averaging", 15]
        for name, seed, extra in (("h_fwd", 11, []), ("h_rev", 12, ["--reverse"])):
            code, _, err = run_cli("synth", EXAMPLES / "metro_24km.yaml", "-o", cls.dir / f"{name}.csv", *common_args, "--seed", seed, *extra)
            assert code == 0, err
        for name, seed, extra in (("f_fwd", 13, []), ("f_rev", 14, ["--reverse"])):
            code, _, err = run_cli("synth", EXAMPLES / "metro_24km_faulty.yaml", "-o", cls.dir / f"{name}.csv", *common_args, "--seed", seed, *extra)
            assert code == 0, err

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_version_and_help(self):
        code, out, _ = run_cli("--version")
        self.assertEqual(code, 0)
        self.assertIn("fiberlens", out)
        code, _, _ = run_cli()
        self.assertNotEqual(code, 0)

    def test_synth_writes_a_reverse_trace_with_direction_metadata(self):
        self.assertEqual(read_csv(self.dir / "h_rev.csv").meta["direction"], "B->A")
        self.assertEqual(read_csv(self.dir / "h_fwd.csv").meta["direction"], "A->B")

    def test_analyze_prints_a_table_and_writes_json(self):
        js = self.dir / "res.json"
        code, out, _ = run_cli("analyze", self.dir / "h_fwd.csv", "--json", js)
        self.assertEqual(code, 0)
        self.assertIn("reflective", out)
        self.assertIn("far end: found", out)
        data = json.loads(js.read_text())
        self.assertTrue(data["end_found"])
        self.assertGreaterEqual(len(data["events"]), 6)
        self.assertNotIn("_ctx", data)

    def test_bidir_command(self):
        js = self.dir / "bi.json"
        code, out, _ = run_cli("bidir", self.dir / "h_fwd.csv", self.dir / "h_rev.csv", "--json", js)
        self.assertEqual(code, 0)
        self.assertIn("bidir loss", out)
        self.assertEqual(len(json.loads(js.read_text())["events"]), 10)

    def test_verify_exit_codes_and_reports(self):
        design = EXAMPLES / "design_metro_24km.yaml"
        rep = self.dir / "r" / "healthy.md"
        js = self.dir / "healthy.json"
        code, out, _ = run_cli("verify", design, self.dir / "h_fwd.csv", self.dir / "h_rev.csv", "--report", rep, "--json", js)
        self.assertEqual((code, json.loads(js.read_text())["verdict"]), (0, "PASS"))
        self.assertIn("**Verdict: PASS**", rep.read_text())
        code, out, _ = run_cli("verify", design, self.dir / "f_fwd.csv", self.dir / "f_rev.csv")
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)
        code, _, _ = run_cli("verify", design, self.dir / "h_fwd.csv")
        self.assertEqual(code, 2)

    def test_errors_return_exit_code_3_with_a_message(self):
        code, _, err = run_cli("analyze", self.dir / "does_not_exist.csv")
        self.assertEqual(code, 3)
        self.assertIn("error:", err)
        code, _, err = run_cli("verify", EXAMPLES / "metro_24km.yaml", self.dir / "h_fwd.csv")
        self.assertEqual(code, 3)
        code, _, err = run_cli("synth", EXAMPLES / "metro_24km.yaml", "-o", self.dir / "x.csv", "--pulse-ns", -1)
        self.assertEqual(code, 3)

    def test_acquisition_yaml_is_honoured(self):
        out = self.dir / "lh.csv"
        code, text, _ = run_cli("synth", EXAMPLES / "longhaul_80km.yaml", "-o", out, "--acq", EXAMPLES / "acq_longhaul.yaml", "--seed", 5)
        self.assertEqual(code, 0)
        expected = yaml.safe_load((EXAMPLES / "acq_longhaul.yaml").read_text())["acquisition"]["pulse_width_ns"]
        self.assertEqual(read_csv(out).meta["pulse_width_ns"], expected)


class ShippedExampleTraces(unittest.TestCase):
    """The CSV files committed in examples/traces must stay analysable and consistent."""

    def test_committed_traces_load_and_pass_or_fail_as_documented(self):
        traces = EXAMPLES / "traces"
        if not traces.exists():
            self.skipTest("example traces not generated")
        design = EXAMPLES / "design_metro_24km.yaml"
        code, _, _ = run_cli("verify", design, traces / "metro_healthy_fwd.csv", traces / "metro_healthy_rev.csv")
        self.assertEqual(code, 0)
        code, _, _ = run_cli("verify", design, traces / "metro_faulty_fwd.csv", traces / "metro_faulty_rev.csv")
        self.assertEqual(code, 1)
        code, _, _ = run_cli("verify", design, traces / "metro_cut_fwd.csv")
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
