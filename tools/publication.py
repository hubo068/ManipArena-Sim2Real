"""Validate an explicit staged Sim Agent update before publishing through GitHub.

Read-only. Never runs add, commit, push, or credential commands. Review the
staged diff separately. An empty stage is a no-op in the default mode.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = "hubo068/ManipArena-Sim2Real"
ALLOWED = re.compile(
    r"(?:\.agents/skills/sim-experiment/SKILL\.md|tools/sim\.sh|"
    r"experiments/shared/(?:README\.md|(?:test_)?(?:runner|acceptance|science10|faults|workflow)\.py)|"
    r"experiments/v1\.0/(?:workflow\.json|flow\.py)|reports/v1\.0/V10_workflow\.md)|"
    r"(?:experiments/v(?!1\.0/)[1-9]\d*\.\d+(?:\.\d+)?/(?:README\.md|PROTOCOL\.md|workflow\.json|"
    r"flow\.py|run\d+\.sh|configs/v\d+\.json|(?:src|tests)/[a-zA-Z0-9_]+\d+\.py)|"
    r"reports/v(?!1\.0/)[1-9]\d*\.\d+(?:\.\d+)?/V\d+(?:_[a-zA-Z0-9_]+)?\.md)|"
    r"(?:experiments/(?:README\.md|test_layout\.py)|reports/README\.md|"
    r"experiments/v1\.0/(?:(?:src|tests)/[a-zA-Z0-9_]+10\.py|run10\.sh|configs/v10\.json|README\.md|PROTOCOL\.md)|"
    r"reports/v1\.0/V10(?:_tables)?\.md)|"
    r"(?:v[0-9]+/)?(?:README\.md|AGENTS\.md|requirements\.txt|\.gitignore|"
    r"(?:run|acquire)[0-9]*\.(?:sh|ps1)|"
    r"(?:src|tests|tools)/[a-zA-Z0-9_-]+\.py|"
    r"reports/[a-zA-Z0-9_.-]+\.md|configs/v[0-9]+\.json)"
)
PRIVATE = re.compile(
    r"(?i)(?:\b(?:hf_|github_pat_|gh[pousr]_)[A-Za-z0-9_-]{16,}|"
    r"-{5}BEGIN [^\r\n]*PRIVATE KEY-{5}|https?://[^/\s<>]+:[^/\s<>]+@|"
    r"\bBearer[ ]+[\w.-]{16,}|(?:password|secret|api_key|token)\s*=\s*['\"][\w.-]{14,}|"
    r"\b(?:10|127)\.\d+\.\d+\.\d+\b|\b192\.168\.\d+\.\d+\b|"
    r"\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b|"
    r"[a-z]:[\\/](?:users|hubo)[\\/]|/(?:root|home|data/hubo)/|"
    r"\.server[_]automation|id_(?:ed25519|rsa|ecdsa)|(?:test|blind|blind_ids)['\"]?\s*:\s*\[\s*\d+)"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def value(*args):
    return git(*args).decode("utf-8").strip()


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def validate(path, mode, data):
    require(ALLOWED.fullmatch(path) and ".." not in path, "Unexpected path: " + path)
    require(mode in ("100644", "100755"), "Unexpected mode: " + path)
    require(len(data) <= 512 * 1024 and b"\0" not in data, "Large or binary file: " + path)
    text = data.decode("utf-8")
    require(not PRIVATE.search(text), "Review sensitive content in " + path)
    return text


def verify_receipts(entries, view):
    """Require a private, freshly exported A10 receipt for experiment changes."""
    versions = set()
    for name in entries:
        m = re.match(r"(?:experiments|reports)/(v\d+\.\d+(?:\.\d+)?)/", name)
        if m:
            versions.add(m[1])
        if name.startswith("experiments/shared/") or name in (
                "tools/sim.py", "tools/sim.sh", "tools/evidence.py", "tools/publication.py"):
            versions.add("v1.0")
    for version in versions:
        doc = json.loads((ROOT/".sim-work/receipts"/(version+".json")).read_bytes())
        require(doc["status"] == "PASS" and doc["version"] == version and doc["valid"] > 0
                and all(re.fullmatch("[a-f0-9]{64}", doc[k]) for k in
                        ("gate", "study", "ops", "input", "scores", "protocol")), "Missing evidence")
        base = "experiments/"+version+"/"
        need = [base+name for name in ("workflow.json", "PROTOCOL.md", "flow.py")]
        need.extend(("experiments/shared/runner.py", "experiments/shared/acceptance.py",
                     "tools/sim.py", "tools/sim.sh"))
        need.extend(k for k in entries if k.startswith(base) and k.endswith((".py", ".json")))
        if version == "v1.0":
            need.extend((base+"run10.sh", "experiments/shared/science10.py", "reports/v1.0/V10.md",
                         "reports/v1.0/V10_tables.md"))
            require(doc["valid"] == 38808 and doc["decisions"] ==
                    {"tracking": False, "recovery": True}, "historical replay mismatch")
        else:
            need.extend(k for k in entries if k.startswith("reports/"+version+"/"))
        require(doc["files"].get(base+"PROTOCOL.md") == doc["protocol"], "protocol")
        for k in sorted(set(need)):
            require(doc["files"].get(k) == hashlib.sha256(view(k)).hexdigest(),
                    "Staged file has no matching validation receipt: "+k)
        cfg = json.loads(view(base+"workflow.json"))
        require(doc["run_id"] == cfg["run_id"] and set(doc["decisions"]) == set(cfg["hypotheses"]),
                "different plan or decisions")


def prepare():
    require(Path(value("rev-parse", "--show-toplevel")).resolve() == ROOT,
            "Use the independent public checkout")
    allowed = {"https://github.com/" + REPO, "git@github.com:" + REPO}
    for flags in ([], ["--push"]):
        remote = value("remote", "get-url", *flags, "--all", "origin").removesuffix(".git")
        require(remote in allowed, "Unexpected remote")
    head = value("rev-parse", "HEAD")
    require(value("branch", "--show-current") == "main" and
            head == value("rev-parse", "origin/main"), "Refresh and reconcile main first")
    git("diff", "--cached", "--check")
    tree = value("write-tree")
    parent = value("rev-parse", "HEAD^{tree}")
    names = git("diff", "--name-only", "--no-renames", "-z", parent, tree).split(b"\0")
    entries = []
    for name in filter(None, names):
        path = name.decode("utf8")
        require(ALLOWED.fullmatch(path), "Unapproved path: " + path)
        raw = git("ls-tree", "-z", tree, "--", path)
        require(raw, "Deletion needs individual review: " + path)
        fields, actual = raw.rstrip(b"\0").split(b"\t", 1)
        mode, kind, sha = fields.decode().split()
        require(kind == "blob" and actual == name, "Unexpected staged entry")
        content = validate(path, mode, git("cat-file", "blob", sha))
        entries.append(dict(path=path, type="blob", mode=mode, content=content))
    verify_receipts([e["path"] for e in entries], lambda k: git("show", tree+":"+k))
    return dict(repository_full_name=REPO, parent_sha=head, base_tree_sha=parent,
                expected_tree=tree, tree_elements=entries)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--github-tree", action="store_true")
    result = prepare()
    if args.parse_args().github_tree:
        require(result["tree_elements"], "Nothing to publish")
        sys.stdout.buffer.write(json.dumps(result, ensure_ascii=True).encode("ascii"))
    else:
        for e in result["tree_elements"]:
            print(e["mode"], e["path"])
        print(len(result["tree_elements"]), "staged changes. Tree", result["expected_tree"])
