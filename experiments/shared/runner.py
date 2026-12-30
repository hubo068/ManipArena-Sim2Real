"""Crash-aware CPU execution for trusted Sim adapters (one stage per unit).

run(root, work, plan, stages) freezes the plan and command arrays. Each stage
declares name, cmd, inputs and outputs. Paths are absolute or relative to root.
Only derived stages may be replayed. A nonzero cost is reserved before execution
and never charged twice. The lock and the supervising process outlive the client.
Commands come only from audited project code, never from an incoming request.
They must run synchronously, use no shell expansion here, and declare inputs,
including code, data and protocol. No secrets belong in arguments or env.
"""
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


class RunError(RuntimeError):
    """Blocked run. See state.json and the append-only event stream."""


class BusyError(RunError):
    """A live supervisor or child already owns this run."""


def require(ok, message):
    if not ok:
        raise RunError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def load(path):
    for i in range(4):
        try:
            return json.loads(path.read_bytes())
        except PermissionError:
            if i == 3:
                raise
            time.sleep(.04 * (i + 1))  # Windows read during atomic replacement


def write(path, value):
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    with tmp.open("xb") as f:
        f.write(encoded(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    for i in range(4):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 3:
                raise
            time.sleep(.04 * (i + 1))  # brief Windows reader lock


def digests(files):
    result = {}
    for raw in files:
        p = Path(raw)
        require(p.resolve() == p and p.is_file(), f"missing or linked file {p}")
        with p.open("rb") as f:
            result[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


@contextlib.contextmanager
def exclusive(path):
    with path.open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise BusyError("another supervisor holds the run lock") from e
        yield f.fileno()


def alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as wt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wt.HANDLE
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER
        try:
            return kernel.WaitForSingleObject(wt.HANDLE(handle), 0) != 0
        finally:
            kernel.CloseHandle(wt.HANDLE(handle))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def normalize(root, work, plan, stages):
    def file(v):
        p = Path(os.path.abspath(root / v))
        require(p == p.resolve(), f"linked path {v}")
        return str(p)

    require(isinstance(plan.get("run_id"), str) and plan["run_id"].strip(), "run_id")
    require(type(plan.get("budget")) is int and plan["budget"] >= 0, "budget")
    reserved = {".runner", "events.jsonl", "state.json", "plan.json", "heartbeat.json",
                "progress.json", "ops.json"}
    names, outputs, inputs, result = set(), set(), set(), []
    for raw in stages:
        s = dict(cost=0, kind="derived", always=False, env={}, expected={}, inputs=[])
        s.update(raw)
        name = s["name"]
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name)
                and name.casefold() not in names, "invalid/duplicate stage name")
        names.add(name.casefold())
        for cmd in (s["cmd"], s.get("fallback_cmd", s["cmd"])):
            require(isinstance(cmd, list) and cmd and all(isinstance(v, str) for v in cmd),
                    "argument array required")
        require(s["kind"] in ("derived", "train", "rollout") and type(s["cost"]) is int
                and s["cost"] >= int(s["kind"] != "derived"), "CPU stages and cost only")
        require(type(s["always"]) is bool and not (s["always"] and s["cost"]), "paid replay")
        if "timeout" in s:
            require(s["timeout"] > 0, "timeout")
        for k in ("inputs", "outputs"):
            require(isinstance(s[k], list), k)
            s[k] = [file(p) for p in s[k]]
        s["expected"] = {file(k): v for k, v in s["expected"].items()}
        require(s["outputs"] and set(s["expected"]) <= set(s["outputs"]), "output contract")
        if "fallback_cmd" in s:
            require(not s["cost"] and set(s["expected"]) == set(s["outputs"]),
                    "a fallback requires exact frozen digests on all derived outputs")
        inputs.update(map(Path, s["inputs"]))
        for p in map(Path, s["outputs"]):
            require(work in p.parents and p.relative_to(work).parts[0].casefold() not in reserved
                    and p not in outputs | inputs, f"unsafe or reused output {p}")
            outputs.add(p)
        result.append(s)
    require(result and sum(s["cost"] for s in result) <= plan["budget"], "stage count or budget")
    doc = dict(root=str(root), work=str(work), plan=plan, stages=result, python=sys.version,
               executable=sys.executable, runner=digests([str(Path(__file__).resolve())]))
    if plan.get("mode") == "prospective" or any(s["cost"] for s in result):
        # Future units may depend on files the first producer never opens. Bind
        # every such file before the first command, not on first consumption.
        external = inputs - outputs
        require(all(work not in p.parents for p in external), "undeclared work input")
        doc["sources"] = digests(sorted(external))
    return doc


class Supervisor:
    def __init__(self, doc, work, lock):
        self.doc, self.work, self.lock = doc, work, lock
        self.version = hashlib.sha256(encoded(doc)).hexdigest()
        self.path = work / "state.json"
        self.progress = []
        self.name = ""
        self.plan = doc["plan"]
        self.stages = {s["name"]: s for s in doc["stages"]}
        frozen = work / "plan.json"
        if not frozen.exists():
            require(not self.path.exists() and not (work / "events.jsonl").exists(), "missing plan")
            write(frozen, doc)
            write(self.path, dict(version=self.version, run_id=self.plan["run_id"], completed={},
                                  charged={}, spent=0, remaining=self.plan["budget"], failures={},
                                  pending=None, external=doc.get("sources", {}), failed_inputs={},
                                  total=len(self.stages)))
        require(load(frozen) == doc, "plan, command or runtime drift")
        self.state = load(self.path)
        a = self.state
        require("sources" not in doc or a["external"] == doc["sources"], "external ledger mismatch")
        require(a["version"] == self.version and a["run_id"] == self.plan["run_id"]
                and a["spent"] == sum(self.stages[n]["cost"] for n in a["charged"])
                and a["spent"] + a["remaining"] == self.plan["budget"], "ledger mismatch")

    def event(self, event, **fields):
        a = self.state
        a.update(updated=now(), stage=self.name, supervisor=os.getpid())
        write(self.path, a)
        item = dict(at=a["updated"], event=event, run_id=a["run_id"], name=self.name,
                    spent=a["spent"], remaining=a["remaining"], **fields)
        with (self.work / "events.jsonl").open("ab") as f:
            f.write(encoded(item) + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def advance(self, n):
        # Feed workflow-recheck's progress checker only accepted, rehashed units.
        stamp = now()
        while self.progress and self.progress[-1]["at"] >= stamp:
            time.sleep(.001)
            stamp = now()
        self.progress.append(dict(run_id=self.state["run_id"], version=self.version, at=stamp,
                                  completed=n, state="done" if n == len(self.stages) else "running"))
        write(self.work / "progress.json", self.progress)

    def archive(self, stage, why):
        group = self.work / ".runner" / "quarantine" / uuid.uuid4().hex
        preserved = {}
        for p in map(Path, stage["outputs"]):
            require(p.resolve() == p, "linked output in quarantine")
            if p.exists():
                require(p.is_file(), "unexpected output directory")
                target = group / p.relative_to(self.work)
                target.parent.mkdir(parents=True, exist_ok=True)
                p.rename(target)
                preserved.update(digests([target]))
        self.event("quarantine", reason=why, preserved=preserved)

    def finish(self, pending):
        """Adopt an atomic receipt even if the controller exited before recording success."""
        s = self.stages[pending["name"]]
        self.name = s["name"]
        folder = self.work / ".runner" / pending["attempt"]
        receipt = folder / "receipt.json"
        if not receipt.is_file():
            pid = pending.get("pid")
            if pid and alive(pid):
                raise BusyError(f"child still running: {pid}")
            # A surviving POSIX child inherits the flock. On Windows a missing
            # PID while spawning is ambiguous, so preserve the reservation.
            require(pid is not None or os.name == "posix", f"uncertain spawn, inspect {folder}")
            result = dict(error="interrupted without exit receipt")
        else:
            result = load(receipt)
            require(result["attempt"] == pending["attempt"], "foreign receipt")
        a = self.state
        a["pending"] = None
        fingerprint = hashlib.sha256(encoded(pending["inputs"])).hexdigest()
        failed = a["failed_inputs"].setdefault(self.name, {})
        if "error" not in result:
            a["completed"][self.name] = dict(inputs=pending["inputs"], outputs=result["outputs"],
                                             attempt=pending["attempt"])
            a["failures"].pop(self.name, None)
            failed.pop(fingerprint, None)
            self.event("accept", attempt=pending["attempt"])
            return
        previous = failed.get(fingerprint, {})
        reason = result["error"]
        errors = previous.get("errors", {})
        errors[reason] = errors.get(reason, 0) + 1
        failed[fingerprint] = a["failures"][self.name] = dict(
            error=reason, count=errors[reason], errors=errors, attempt=pending["attempt"],
            input_sha256=fingerprint, total=sum(errors.values()), fallback=pending.get("fallback", False))
        self.event("failure", **a["failures"][self.name])
        if not s["cost"]:
            self.archive(s, reason)

    def launch(self, s, inputs, fallback):
        a = self.state
        attempt = uuid.uuid4().hex
        folder = self.work / ".runner" / attempt
        folder.mkdir()
        pending = dict(name=self.name, attempt=attempt, inputs=inputs, fallback=fallback)
        a["pending"] = pending
        a["completed"].pop(self.name, None)
        if s["cost"]:
            require(a["remaining"] >= s["cost"] and self.name not in a["charged"], "paid replay")
            a["charged"][self.name] = attempt
            a["spent"] += s["cost"]
            a["remaining"] -= s["cost"]
        self.event("launch", attempt=attempt, fallback=fallback)
        env = {**os.environ, **s["env"], "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONOPTIMIZE": "",
               "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1"}
        options = dict(pass_fds=(self.lock,)) if os.name == "posix" else {}
        result = dict(attempt=attempt)
        start = time.monotonic()
        with (folder / "command.log").open("xb") as log:
            try:
                cmd = s["fallback_cmd"] if fallback else s["cmd"]
                child = subprocess.Popen(cmd, cwd=self.doc["root"], env=env,
                                         stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, **options)
            except OSError as e:
                result.update(error=str(e))
            else:
                pending["pid"] = child.pid
                self.event("running", pid=child.pid, attempt=attempt)
                # A warning never cancels another job or spends another training budget.
                warned = False
                while True:
                    elapsed = time.monotonic() - start
                    if not warned and elapsed > s.get("timeout", 900):
                        self.event("stalled", seconds=elapsed, attempt=attempt)
                        warned = True
                    write(self.work / "heartbeat.json",
                          dict(stage=self.name, pid=child.pid, checked_at=now(), elapsed=elapsed,
                               completed=len(self.progress)-1, stalled=warned, attempt=attempt))
                    try:
                        result["code"] = child.wait(timeout=3)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                try:
                    if result["code"]:
                        with (folder / "command.log").open("rb") as f:
                            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
                            lines = f.read().decode("utf8", "replace").strip().splitlines()
                        hint = lines[-1][-300:] if lines else "no diagnostic"
                        hint = re.sub(r"\b[0-9a-f]{32}\b", "<attempt>", hint)
                        raise RunError(f"command exit {result['code']}: {hint}")
                    require(digests(s["inputs"]) == inputs, "inputs changed during stage")
                    outputs = digests(s["outputs"])
                    require(all(outputs[k] == v for k, v in s["expected"].items()), "output digest")
                    result["outputs"] = outputs
                except (RunError, OSError) as e:
                    result["error"] = str(e)
        result.update(elapsed=time.monotonic()-start, ended=now())
        write(folder / "receipt.json", result)
        self.finish(pending)

    def check_progress(self):
        spec = self.plan.get("ops")
        if not spec:
            return
        folder = self.work / ".runner" / ("ops-" + uuid.uuid4().hex)
        folder.mkdir()
        self.name = "ops_check"
        self.event("ops_check", evidence=str(folder))
        script = spec["script"]
        require(Path(script).is_absolute() and digests([script])[str(Path(script))] == spec["sha256"],
                "ops checker drift")
        src = self.work / "progress.json"
        require(load(src) == self.progress, "progress changed")
        write(folder / "progress.json", self.progress)
        cfg = folder / "config.json"
        write(cfg, dict(progress=dict(events="progress.json", run_id=self.state["run_id"],
                                      expected_version=self.version, expected_total=len(self.stages),
                                      require_done=True, max_age_s=900, max_idle_s=900)))
        result = subprocess.run([sys.executable, "-B", script, str(cfg)], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=60, check=False)
        receipt = folder / "evidence.json"
        receipt.write_bytes(result.stdout)
        (folder / "stderr.log").write_bytes(result.stderr)
        require(result.returncode == 0, f"ops blocked, see {receipt}")
        report = load(receipt)
        data = report["evidence"]["progress"]
        require(report["status"] == "PASS" and not report["errors"]
                and data["state"] == "done" and data["version"] == self.version
                and data["completed"] == data["total"] == len(self.stages)
                and digests([script])[str(Path(script))] == spec["sha256"]
                and load(src) == load(folder / "progress.json") == self.progress, "ops evidence")
        self.state["ops"] = str(receipt)
        write(self.work / "ops.json", dict(**report, run_id=self.state["run_id"],
                                           sha256=digests([receipt, cfg, src, script])))

    def execute(self):
        a = self.state
        try:
            if a["pending"]:
                self.finish(a["pending"])
            a.update(status="RUNNING", reason="")
            a.pop("ops", None)
            self.event("open")
            self.advance(0)
            upstream = {}
            checked_budget = False
            for i, s in enumerate(self.stages.values(), 1):
                self.name = s["name"]
                inputs = digests(s["inputs"])
                for p, h in inputs.items():
                    if p in upstream:
                        require(upstream[p] == h, f"unverified upstream change {p}")
                    elif "sources" in self.doc:
                        require(a["external"].get(p) == h, f"frozen input changed {p}")
                    else:
                        require(a["external"].setdefault(p, h) == h, f"frozen input changed {p}")
                old = a["completed"].get(self.name)
                if old:
                    try:
                        same = old["inputs"] == inputs and old["outputs"] == digests(s["outputs"])
                    except RunError:
                        same = False
                    if same and not s["always"]:
                        upstream.update(old["outputs"])
                        self.event("reuse", attempt=old["attempt"])
                        if i < len(self.stages):
                            self.advance(i)
                        continue
                    if not same:
                        require(not s["cost"], "charged output or dependency changed, restore evidence")
                        self.archive(s, "dependency or output changed")
                else:
                    require(not s["cost"] or self.name not in a["charged"], "charged retry refused")
                    if any(Path(p).exists() for p in s["outputs"]) and not s["always"]:
                        require(not s["cost"] and self.name in a["failures"], "unowned output")
                        self.archive(s, "unfinished output")
                if s["cost"] and not checked_budget:
                    require(digests(a["external"]) == a["external"], "prospective source drift")
                    checked_budget = True
                fingerprint = hashlib.sha256(encoded(inputs)).hexdigest()
                prior = a["failures"].get(self.name)
                if prior and prior["input_sha256"] != fingerprint:
                    self.event("new_evidence", previous=prior["input_sha256"], current=fingerprint)
                for _ in range(4):
                    failure = a["failed_inputs"].get(self.name, {}).get(fingerprint, {})
                    # Two matching errors stop this path. Limit even variable
                    # diagnostics to three primary attempts per input.
                    fallback = failure.get("count", 0) >= 2 or failure.get("total", 0) >= 3
                    require(not failure.get("fallback") and (not fallback or "fallback_cmd" in s),
                            f"retry bound reached: {failure.get('error')}")
                    require(digests(s["inputs"]) == inputs, "inputs changed before launch")
                    self.launch(s, inputs, fallback)
                    if self.name in a["completed"]:
                        break
                    require(not s["cost"], "charged task failed, inspect receipt")
                require(self.name in a["completed"], "replay failed, inspect command log")
                upstream.update(a["completed"][self.name]["outputs"])
                if i < len(self.stages):
                    self.advance(i)
            for name, s in self.stages.items():
                record = a["completed"][name]
                require(record["inputs"] == digests(s["inputs"])
                        and record["outputs"] == digests(s["outputs"]), f"final drift {name}")
            self.advance(len(self.stages))
            self.check_progress()
            a["status"] = "PASS"
            self.event("done")
        except BusyError:
            raise
        except Exception as e:
            a.update(status="BLOCKED", reason=str(e))
            self.event("blocked", reason=str(e))
            raise


def run(root, work, plan, stages):
    """Run sequential CPU units under an OS lock. Raises BusyError or RunError.

    Only pass plans and adapters you trust. 'timeout' is a no-progress alarm
    in seconds, never authority to kill a job. Seed-level train/rollout stages
    require positive integer cost. always=True rechecks a derived stage in place.
    A frozen fallback_cmd may reconstruct derived files after two failures,
    with identical required SHA-256 checks on every output of both paths.
    """
    root, work = Path(root).resolve(), Path(work).resolve()
    require(root.is_dir(), "missing project")
    doc = normalize(root, work, plan, stages)
    meta = work / ".runner"
    meta.mkdir(parents=True, exist_ok=True)
    require(meta.resolve() == meta, "linked metadata")
    path = meta / ("controller-" + uuid.uuid4().hex + ".log")
    options = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW |
                    subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt"
               else dict(start_new_session=True))
    with path.open("xb") as log:
        client = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve())],
                                  stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **options)
        client.communicate(encoded(doc))
    if client.returncode:
        error = BusyError if client.returncode == 75 else RunError
        raise error(path.read_text(encoding="utf8", errors="replace").strip()[-1000:])
    return load(work / "state.json")


if __name__ == "__main__":
    try:
        if os.name == "posix":
            os.nice(15)
        config = json.loads(sys.stdin.buffer.read())
        target = Path(config["work"])
        with exclusive(target / ".runner" / "owner.lock") as fd:
            Supervisor(config, target, fd).execute()
    except Exception as exc:
        print(type(exc).__name__, str(exc), file=sys.stderr)
        sys.exit(75 if isinstance(exc, BusyError) else 1)
