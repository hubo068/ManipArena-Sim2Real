"""Public regression fixtures. The end-to-end gate runs in the private workflow."""
import importlib.util
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location("acceptance", Path(__file__).with_name("acceptance.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class Acceptance(unittest.TestCase):
    def test_evidence_is_create_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"proof.json"
            a.save(path, {"status": "FAIL"})
            with self.assertRaises(FileExistsError):
                a.save(path, {"status": "PASS"})
            self.assertEqual(a.read(path), {"status": "FAIL"})
            bad = path.with_name("bad.json")
            bad.write_text('{"score":3,"score":4}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                a.read(bad)

    def test_cannot_omit_shards_or_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            for experiment, docs in (({}, {"study": {}}), ({"shards": "map.json"}, {})):
                with self.assertRaisesRegex(ValueError, "shards and final documents"):
                    a.run_gate(folder, folder, experiment, docs)

    def test_missing_skills_block_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                a.run_gate(folder, folder,
                           {"shards": "map.json", "run_id": "fixture"}, {"study": {}})
            self.assertFalse((Path(folder)/"gate-evidence.json").exists())

    def test_metric_swap_and_changed_latency(self):
        payload = dict(mean=4., half=2., end=7., late=6., follow=.2, goal=12., to_goal=1.,
                       d2=.4, arrival=20., residual=3., caps=0, ik=0)
        rows = [dict(payload, timer=[1., 2.]), dict(payload, timer=[3., 4.])]
        summary = dict(payload, count=2, calls=4, median_ms=2.5, p95_ms=3.85)
        a.metrics(rows, summary, "fixture")
        for change in ({"mean": .2, "follow": 4.}, {"residual": .2}, {"p95_ms": 4.}):
            with self.assertRaisesRegex(ValueError, "summary mismatch"):
                a.metrics(rows, dict(summary, **change), "fixture")

    def test_mismatch_is_positional(self):
        grid = a.tables("| Name | Value |\n|---|---:|\n| a | 4 |\n| b | 4 |\n")
        self.assertEqual(len(grid[0]), 3)
        expected = grid[0][1:]
        for wrong in ([["a", "4"]]*2, expected[:1], expected+[expected[1]]):
            with self.assertRaisesRegex(ValueError, "table item"):
                a.compare(wrong, expected, "table")

    def test_chart_rejects_value_encoded_by_wrong_width(self):
        stats = {t: {"sets": {"clean": {m: {"mean": 3.} for m in a.MODE}}} for t in a.TASK}
        bars = '<rect width="12"><title>积木 · 线性引导 3.00</title></rect>'*12
        page = f'<svg viewBox="0 0 1 1">{bars}</svg>'*5
        with self.assertRaisesRegex(ValueError, "value or scale"):
            a.figures(page, stats)
