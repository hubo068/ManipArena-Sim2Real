"""Synthetic CPU units. Run this file with --demo NEW_DIRECTORY to keep receipts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import BusyError, RunError, Supervisor, exclusive, load, normalize, run, write


def stage(work, name, body, **kw):
    prelude = "from pathlib import Path\nimport os,time,sys\nw=Path(sys.argv[1])\no=Path(sys.argv[2])\n"
    path = str(work / name)
    cmd = [sys.executable, "-B", "-c", prelude + body, str(work), path]
    return dict(name=name, cmd=cmd, outputs=[path], **kw)


def events(work):
    return [json.loads(l) for l in (work / "events.jsonl").read_bytes().splitlines()]


def wait_for(test, timeout=40):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if test():
            return
        time.sleep(.05)
    raise AssertionError("fixture timed out")


def contract(w):
    p = dict(run_id="synthetic-resume", budget=2)
    steps = [
        stage(w, "prepare", "o.write_text('frozen')", always=True),
        stage(w, "seed1", """
assert os.environ['CUDA_VISIBLE_DEVICES']==''
with (w/'executions').open('a') as f:
    print('once',file=f)
until=time.monotonic()+40
while not (w/'release').exists() and time.monotonic()<until:
    time.sleep(.05)
o.write_text('negative')
""", kind="train", cost=2, inputs=[str(w / "prepare")]),
        stage(w, "conclusion", "o.write_text((w/'seed1').read_text())", inputs=[str(w / "seed1")]),
    ]
    return w, w, p, steps


def interruption(w):
    """Exit the client process mid-stage, then invoke the ordinary API twice."""
    client = [sys.executable, "-B", str(Path(__file__).resolve()), "--client", str(w)]
    before = subprocess.run(client, timeout=55, check=False)
    if before.returncode != 91:
        raise AssertionError("injected client exit did not occur")
    try:
        run(*contract(w))
        raise AssertionError("did not block duplicate")
    except BusyError:
        pass
    finally:
        (w / "release").touch()
    wait_for(lambda: load(w / "state.json")["status"] == "PASS")
    wait_for(lambda: not alive_or_locked(w))
    after = run(*contract(w))
    evidence = dict(injected_exit=before.returncode, duplicate_blocked=True,
                    completed=len(after["completed"]), status=after["status"], spent=after["spent"],
                    conclusion=(w / "conclusion").read_text(),
                    calls=(w / "executions").read_text().splitlines(),
                    reused=[e["name"] for e in events(w) if e["event"] == "reuse"])
    write(w / "observation.json", evidence)
    return evidence


def alive_or_locked(w):
    try:
        with exclusive(w / ".runner" / "owner.lock"):
            return False
    except BusyError:
        return True


class Lifecycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Path(tmp.name).resolve()
        self.plan = dict(run_id="test", budget=0)

    def test_short_reader_lock(self):
        with patch.object(Path, "read_bytes", side_effect=[PermissionError(), b'{"status":"RUNNING"}']):
            self.assertEqual(load(self.w / "state.json")["status"], "RUNNING")

    def test_disconnect_busy_resume_negative(self):
        obs = interruption(self.w)
        self.assertEqual(obs, dict(injected_exit=91, duplicate_blocked=True, completed=3,
                                  status="PASS", spent=2, conclusion="negative", calls=["once"],
                                  reused=["seed1", "conclusion"]))
        self.assertFalse(any(e["event"] == "quarantine" for e in events(self.w)))
        (self.w / "conclusion").write_text("altered")
        run(*contract(self.w))
        self.assertEqual((self.w / "conclusion").read_text(), "negative")
        broken = list((self.w / ".runner" / "quarantine").rglob("conclusion"))
        self.assertEqual([p.read_text() for p in broken], ["altered"])
        (self.w / "seed1").write_text("tampered")
        with self.assertRaisesRegex(RunError, "charged output"):
            run(*contract(self.w))
        self.assertEqual((self.w / "executions").read_text().splitlines(), ["once"])

    def test_bound_and_diagnostics(self):
        w = self.w
        s = stage(w, "bad", "o.write_text('broken')\nsys.exit('explicit failure')")
        for _ in range(2):
            with self.assertRaisesRegex(RunError, "explicit failure"):
                run(w, w, self.plan, [s])
        failures = [e for e in events(w) if e["event"] == "failure"]
        self.assertEqual([e["count"] for e in failures], [1, 2])
        self.assertEqual(len(list((w / ".runner" / "quarantine").rglob("bad"))), 2)

    def test_frozen_alternative(self):
        w = self.w
        fallback = stage(w, "report", "o.write_text('trusted')")["cmd"]
        s = stage(w, "report", "o.write_text('wrong')", fallback_cmd=fallback)
        with self.assertRaisesRegex(RunError, "fallback"):
            run(w, w, self.plan, [s])
        s["expected"] = {s["outputs"][0]: hashlib.sha256(b"trusted").hexdigest()}
        a = run(w, w, self.plan, [s])
        self.assertEqual(a["status"], "PASS")
        self.assertEqual([e["fallback"] for e in events(w) if e["event"] == "launch"],
                         [False, False, True])
        self.assertEqual((w / "report").read_text(), "trusted")
        with self.assertRaisesRegex(RunError, "drift"):
            run(w, w, dict(self.plan, budget=3), [s])

    def test_freeze_budget_and_output_scope(self):
        w = self.w
        x = w / "input"
        x.write_text("frozen")
        s = stage(w, "y", "o.write_text('value')", inputs=[str(x)])
        for bad in [dict(cost=1), dict(outputs=[str(w.parent / "unsafe")]),
                    dict(kind="train"), dict(kind="hardware"), dict(outputs=[str(x)])]:
            with self.assertRaises(RunError):
                run(w, w, self.plan, [dict(s, **bad)])
        run(w, w, self.plan, [s])
        x.write_text("changed")
        with self.assertRaisesRegex(RunError, "frozen input"):
            run(w, w, self.plan, [s])

    def test_ops_is_mandatory_when_configured(self):
        w = self.w
        fake = w / "blocking_checker.py"
        fake.write_text("raise SystemExit(1)")
        p = dict(self.plan, ops=dict(script=str(fake), sha256=hashlib.sha256(fake.read_bytes()).hexdigest()))
        steps = [stage(w, "unit", "o.write_text('ok')")]
        with self.assertRaisesRegex(RunError, "ops blocked"):
            run(w, w, p, steps)
        self.assertEqual(load(w / "state.json")["status"], "BLOCKED")
        self.assertFalse((w / "ops.json").exists())
        fake.write_text("raise SystemExit(0)")
        with self.assertRaisesRegex(RunError, "ops checker drift"):
            run(w, w, p, steps)

    def test_prospective_freezes_late_inputs_before_spending(self):
        w = self.w / "prospective"
        w.mkdir()
        x = self.w / "late-input"
        x.write_text("frozen")
        p = dict(self.plan, mode="prospective", budget=1)
        steps = [stage(w, "pilot", "(w.parent/'late-input').write_text('changed')\no.write_text('ok')"),
                 stage(w, "fit", "o.write_text('paid')", cost=1, kind="train", inputs=[w / "pilot"]),
                 stage(w, "verify", "o.write_text('done')", inputs=[x, w / "fit"])]
        with self.assertRaisesRegex(RunError, "undeclared work input"):
            run(self.w, w, p, [*steps[:-1], dict(steps[-1], inputs=[w / "extra"])])
        with self.assertRaisesRegex(RunError, "prospective source drift"):
            run(self.w, w, p, steps)
        self.assertEqual(load(w / "state.json")["spent"], 0)
        self.assertEqual(load(w / "plan.json")["sources"][str(x)], hashlib.sha256(b"frozen").hexdigest())
        with self.assertRaisesRegex(RunError, "drift"):
            run(self.w, w, p, steps)
        self.assertFalse((w / "fit").exists())

    def test_new_verified_input_unblocks_only_derived_unit(self):
        w = self.w
        p = dict(self.plan, mode="prospective", budget=1)
        steps = [stage(w, "fit", "o.write_text('paid')", cost=1, kind="train"),
                 stage(w, "repair", "o.write_text('fixed' if (w/'fixed').exists() else 'bad')",
                       inputs=[w / "fit"], always=True),
                 stage(w, "report", "if (w/'repair').read_text()!='fixed':sys.exit('invalid')\n"
                       "o.write_text('done')", inputs=[w / "repair"])]
        with self.assertRaisesRegex(RunError, "invalid"):
            run(w, w, p, steps)
        (w / "repair").write_text("fixed")  # unauthenticated change cannot unlock the consumer
        with self.assertRaisesRegex(RunError, "invalid"):
            run(w, w, p, steps)
        (w / "fixed").touch()
        a = run(w, w, p, steps)
        self.assertEqual((a["status"], a["spent"], a["remaining"]), ("PASS", 1, 0))
        self.assertEqual(len(a["failed_inputs"]["report"]), 1)
        history = events(w)
        self.assertEqual([e["count"] for e in history if e["event"] == "failure"], [1, 2])
        self.assertEqual(len([e for e in history if e["event"] == "new_evidence"]), 1)
        launched = [e["name"] for e in history if e["event"] == "launch"]
        self.assertEqual((launched.count("fit"), launched.count("report")), (1, 3))

    def test_receipt_after_supervisor_error(self):
        w = self.w
        (w / ".runner").mkdir()
        p = dict(self.plan, budget=2)
        stages = [stage(w, "unit", "o.write_text('ok')", cost=2, kind="rollout")]
        with exclusive(w / ".runner" / "owner.lock") as fd:
            d = Supervisor(normalize(w, w, p, stages), w, fd)
            with patch.object(d, "finish", side_effect=OSError("injected crash")):
                with self.assertRaises(OSError):
                    d.execute()
        a = run(w, w, p, stages)
        self.assertEqual((a["status"], a["spent"], a["remaining"]), ("PASS", 2, 0))
        self.assertEqual([e["name"] for e in events(w) if e["event"] == "launch"], ["unit"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--client":
        work = Path(sys.argv[2])

        def drop():
            wait_for((work / "executions").exists)
            os._exit(91)  # intentional exit of this synthetic front end alone

        threading.Thread(target=drop, daemon=True).start()
        run(*contract(work))
    elif len(sys.argv) == 3 and sys.argv[1] == "--demo":
        target = Path(sys.argv[2]).resolve()
        target.mkdir(parents=True)
        print(json.dumps(interruption(target), indent=2))
    else:
        unittest.main()
