"""Aggregate-only, synthetic safety checks for the V1.1 report."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import report11 as r


def sample():
    tasks = {}
    for t, n, m in zip(r.TASK, [72, 129, 107], [99, 100, 132]):
        paired = {k: dict(diff=.15, ci=[-.05, .35], seeds=[.15]*7, seed_win=0,
                          better=0, equal=0, worse=n, best=.1, worst=.2) for k in r.CONTRAST}
        row = dict(count=n*7, mean=2., end=3., follow=.75, arrival=1., residual=.1, p95=4.,
                   p95_ms=1.2, ik=6, caps=2)
        sets = {s: {c: {k: row.copy() for k in r.CASE} for c in r.CTRL} for s in r.SOURCE}
        goals = {d: {s: 1.5 for s in r.SOURCE} for d in ("real", "sim")}
        example = dict(goals=goals["real"], sets={
            s: {c: dict(clean=2., pulse=3., residual=.1) for c in r.CTRL} for s in r.SOURCE})
        strata = dict(median=1.5, low_n=n//2, tracking_low=.1, tracking_high=.2,
                      recovery_low=.1, recovery_high=.2)
        tasks[t] = dict(real_n=n, sim_n=m, paired=paired, sets=sets, goals=goals,
                        strata=strata, example=example)
    return dict(tasks=tasks, score_sha256="a"*64, decisions=dict.fromkeys(r.PRIMARY, False),
                seeds=list(range(261270, 261277)))


class Report11Tests(unittest.TestCase):
    def setUp(self):
        self.doc = sample()
        self.tasks = self.doc["tasks"]
        self.training = {"tasks": {t: {"goal_head_p95_ms": 1.1} for t in r.TASK}}
        model = dict(steps=2400, parameters=20614, loss=[.1]*6)
        self.models = {(t, i): {"models": dict(state=model, vision=model)}
                       for t in r.TASK for i in self.doc["seeds"]}

    def test_negative_hypothesis_and_stale_conclusion(self):
        main = r.study(self.doc)
        self.assertIn("未达到跨三任务", main)
        self.assertIn("积木、水果、按钮区间覆盖零", main)
        self.assertIn("261276", r.appendix(self.doc, self.training, self.models))
        self.doc["decisions"]["tracking"] = True
        with self.assertRaisesRegex(ValueError, "verdict"):
            r.study(self.doc)

    def test_missing_branch(self):
        self.tasks["fruit"]["sets"]["vision"]["guided"]["pulse"]["count"] -= 1
        with self.assertRaisesRegex(ValueError, "branch"):
            r.study(self.doc)

    def test_figure_mark_and_label(self):
        page = "".join(r.figure(self.tasks, k) for k in r.PRIMARY)
        r.audit_figures(page, self.tasks)
        for bad in (page.replace('x1="', 'x1="1', 1), page.replace("+0.150", "+0.123", 1)):
            with self.assertRaisesRegex(ValueError, "plot"):
                r.audit_figures(bad, self.tasks)

    def test_edited_cell(self):
        source = [r.table("P95", [["0.543"]])]
        page = "<table><tr><th>P95</th></tr><tr><td>0.543</td></tr></table>"
        self.assertEqual(r.audit_tables(page, source), 2)
        with self.assertRaisesRegex(ValueError, "cell"):
            r.audit_tables(page.replace("0.543", "0.123"), source)

    @unittest.skipUnless(find_spec("markdown_it"), "requires the A10 Markdown renderer")
    def test_html_all_tables(self):
        main = r.study(self.doc)
        extra = r.appendix(self.doc, self.training, self.models)
        page = r.render(main, extra, self.tasks)
        r.audit_figures(page, self.tasks)
        self.assertGreater(r.audit_tables(page, [main, extra]), 1000)


if __name__ == "__main__":
    unittest.main()
