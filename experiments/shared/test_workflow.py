"""Release boundaries and a disposable, data-free future version via the real shell."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
import sim
import publication

TOY = r'''
import hashlib, json, sys
from pathlib import Path

def stages(w):
    def step(name, ins, outs, **kw):
        return dict(name=name, inputs=[Path(__file__).resolve(), *(w/k for k in ins)],
                    outputs=[w/k for k in outs],
                    cmd=[sys.executable, "-B", str(Path(__file__).resolve()), name, str(w)], **kw)
    return [step("preflight", [], ["info"], always=True),
            step("pilot", ["info"], ["input","cohort.json"]),
            step("fit_a", ["cohort.json","input"], ["head"], kind="train", cost=2),
            step("execute_a", ["head","cohort.json"], ["raw"], kind="rollout", cost=1),
            step("verify", ["raw"], ["scores","shards.json"]),
            step("science", ["scores"], ["science.json"]),
            step("report", ["cohort.json","science.json","shards.json","scores"],
                 ["checks.json","publish/reports/v98.4/V984.md"])]

if __name__ == "__main__":
    name, w = sys.argv[1], Path(sys.argv[2])
    doc = w/"publish/reports/v98.4/V984.md"
    def save(f,x):
        (w/f).write_text(json.dumps(x), encoding="utf8")
    def load(f):
        return json.loads((w/f).read_text(encoding="utf8"))
    def sha(f):
        return hashlib.sha256((w/f).read_bytes()).hexdigest()
    if name == "preflight":
        save("info", "synthetic")
    elif name == "pilot":
        save("input", {"example": 0})
        exp = dict(run_id="toy", expected_ids=["one"], input_sha256=sha("input"),
                   input=str(w/"input"),results=str(w/"scores"),
                   shards=str(w/"shards.json"),min_score=0,max_score=10)
        save("cohort.json", dict(experiment=exp,
             documents=dict(study=dict(file=str(doc), required=["Synthetic", "unsupported"]))))
    elif name == "fit_a":
        save("head", 1)
    elif name == "execute_a":
        save("raw", dict(status="ok", id="one", run_id="toy", score=load("head"),
                         input_sha256=load("cohort.json")["experiment"]["input_sha256"]))
    elif name == "verify":
        save("scores", load("raw"))
        save("shards.json", dict(shards={"raw":sha("raw")}))
    elif name == "science":
        save("science.json", dict(decisions={"improves":load("scores")["score"] < 1},
                                  level="offline",metrics=["demonstration_mm"],
                                  score_sha256=sha("scores"),
                                  statistics={"improves":{"all":load("scores")["score"]}}))
    elif name == "report":
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text("Synthetic unsupported", encoding="utf8")
        save("checks.json", load("cohort.json"))
'''


class Workflow(unittest.TestCase):
    def test_no_hardware_or_substitute_metric(self):
        d, p = sim.description("v1.0")
        import runpy
        stages = runpy.run_path(str(d/"flow.py"))["stages"](ROOT/"synthetic")
        sim.contract(p, stages)
        for plan in (dict(level="hardware"), dict(level="real"), dict(metrics=["success"]),
                     dict(mode="replay", budget=1), dict(hypotheses=[])):
            with self.assertRaises(ValueError):
                sim.contract({**p, **plan}, stages)
        with self.assertRaises(ValueError):
            sim.contract(p, stages[1:])

    def test_closed_publication(self):
        for f in ("experiments/shared/private.json", ".sim-work/receipts/v1.0.json",
                  "experiments/v1.1/data/raw.jsonl", "experiments/v1.1/weights/seed.pt",
                  "reports/v1.0/V10.html"):
            self.assertFalse(publication.ALLOWED.fullmatch(f))
        with tempfile.TemporaryDirectory() as d, patch.object(publication,"ROOT",Path(d)):
            with self.assertRaises(FileNotFoundError):
                publication.verify_receipts(["experiments/v1.0/flow.py"], lambda k:b"")

    @unittest.skipUnless(sys.platform == "linux" and (sim.SKILLS/sim.SCRIPTS["gate"]).is_file(),
                         "needs Linux deployment and installed checkers")
    def test_future_version(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp).resolve()
            ex = p/"experiments/v98.4"
            ex.mkdir(parents=True)
            for f in ("tools/sim.py","tools/sim.sh","tools/evidence.py","experiments/shared/runner.py",
                      "experiments/shared/acceptance.py","run.sh"):
                (p/f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/f, p/f)
            # Test in a portable root: private deployment guards in run.sh stay intact.
            (ex/"flow.py").write_text(TOY)
            (ex/"PROTOCOL.md").write_text("Synthetic regression only")
            (p/"prior.md").write_text("Synthetic history")
            plan = dict(version="v98.4",run_id="toy",budget=3,mode="prospective",level="offline",
                        metrics=["demonstration_mm"],goal="test",criteria="score < 1",next="stop",
                        population="fixture",history=["prior.md"],baseline="1",hypotheses=["improves"],
                        rules={"improves":dict(threshold=1,groups=["all"],direction="lt")},
                        protocol="experiments/v98.4/PROTOCOL.md")
            (ex/"workflow.json").write_text(json.dumps(plan))
            env = dict(os.environ,SIM_SKILLS=str(sim.SKILLS))
            work = p/".sim-work/runs/toy"
            def invoke():
                r = subprocess.run(["bash","tools/sim.sh","v98.4"],cwd=p,env=env,
                                   capture_output=True,text=True)
                if r.returncode:
                    logs = [f.read_text()[-350:] for f in (work/".runner").glob("*/command.log")]
                    self.fail((r.stderr,logs))
                return json.loads(r.stdout.splitlines()[-1])
            out = invoke()
            self.assertEqual((out["spent"],out["decisions"]), (3,{"improves":False}))
            again = invoke()
            self.assertEqual(out["evidence"],again["evidence"])
            proof = sim.read(work/"acceptance.json")
            ev = work/"evidence"/proof["directory"]/"gate-evidence.json"
            ev.rename(ev.with_suffix(".missing"))
            renewed = invoke()
            self.assertNotEqual(out["evidence"], renewed["evidence"])
            events = [json.loads(s) for s in (work/"events.jsonl").read_text().splitlines()]
            self.assertEqual([e["name"] for e in events if e["event"]=="launch" and
                              e["name"] in ("fit_a","execute_a")],["fit_a","execute_a"])
            subprocess.run([sys.executable,"-B","tools/evidence.py","v98.4"],cwd=p,env=env,check=True)
            with patch.object(publication,"ROOT",p):
                report = "reports/v98.4/V984.md"
                def view(f):
                    return ((work/"publish" if f == report else p)/f).read_bytes()
                publication.verify_receipts([report],view)
                with self.assertRaises(SystemExit):
                    publication.verify_receipts([report],lambda f:b"corrupt" if f == report else view(f))


if __name__ == "__main__":
    unittest.main()
