"""Regress the V23_tables.md registration typo on the actual supervisor plan."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import flow


class ReportContract(unittest.TestCase):
    def test_exact_file_contract_and_zero_cost(self):
        plan = json.loads((HERE/"workflow.json").read_bytes())
        w = HERE.parents[1]/".sim-work/runs"/plan["run_id"]
        stages = flow.stages(w)
        expected = {w/"publish/reports/v2.4"/p for p in ("V24.md","V24_tables.md")}
        for steps in (stages,flow.prospective(w)):
            self.assertEqual(steps[-1]["name"],"report")
            self.assertEqual({p for p in steps[-1]["outputs"] if p.suffix==".md"},expected)
        if plan["mode"]=="replay":
            self.assertEqual([s["name"] for s in stages],["preflight","pilot","verify","science","report"])
            self.assertEqual(sum(s["cost"] for s in stages),0)
            self.assertEqual(sum(s["cost"] for s in flow.prospective(w)),plan["origin_budget"])
        if (w/"cohort.json").exists():
            cohort = json.loads((w/"cohort.json").read_bytes())
            self.assertEqual({Path(v["file"]) for v in cohort["documents"].values()},expected)
