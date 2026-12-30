"""Jump-host acceptance adapter. Only the fresh evidence directory is writable.

run_gate() is the version-independent interface. The V1.0 adapter also checks
native shard scores, tables, figure geometry and visible text. Physics replay
and independent confidence interval estimation are separate required stages.
"""
import argparse
import hashlib
import html
import json
import math
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

TASK = dict(blocks="积木", fruit="水果", buttons="按钮")
MODE = dict(one="单包", smooth="接续", linear_goal="线性引导", blind="去目标",
            guided="目标头", reflect="反向目标")
CASE = dict(clean="主起点", pulse="人工扰动", alternate="第二起点", warm="初速回填")
METRIC = dict(mean="整秒均值", end="末点", residual="恢复残差")
SCRIPTS = {"research": "research-replay/scripts/research_check.py",
           "content": "deliverable-check/scripts/content_check.py",
           "ops": "workflow-recheck/scripts/ops_check.py",
           "gate": "workflow-recheck/scripts/gate.py"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON keys")
    return obj


def read(path):
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def run_gate(skills, out, experiment, documents, ops=None):
    """Run the installed skills from their own directories, proving the job set.

    experiment is the inner research_check experiment object with shards.
    documents maps labels to content_check text objects. ops, if supplied,
    is a complete ops_check object. Relative paths resolve from out.
    """
    base, out = Path(skills).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(experiment.get("shards") and documents, "shards and final documents required")
    jobs = []

    def add(label, kind, config):
        filename = f"{kind}-{len(jobs)}.json"
        save(out/filename, config)
        jobs.append(dict(id=label, type=kind, config=filename))

    add("branches", "research", {"experiment": experiment})
    for name, rule in documents.items():
        add(name, "content", {"text": rule})
    if ops is not None:
        require(ops, "empty ops check")
        add("progress", "ops", ops)
    plan = out/"gate.json"
    evidence = out/"gate-evidence.json"
    save(plan, dict(run_id=experiment["run_id"], checks=jobs))
    hashes = {k: sha(base/SCRIPTS[k]) for k in sorted({"gate", *(j["type"] for j in jobs)})}
    save(out/"checkers.json", hashes)
    proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(base/SCRIPTS["gate"]),
                           str(plan), str(evidence)], capture_output=True, encoding="utf8",
                          timeout=1805*len(jobs))
    if not evidence.exists():
        raise RuntimeError(f"gate did not return evidence: {(proc.stderr or proc.stdout)[:500]}")
    result = read(evidence)
    failed = {k: v.get("errors", [])[:3] for k, v in result["results"].items()
              if v.get("status") != "PASS"}
    require(not proc.returncode and result["status"] == "PASS" and not failed,
            f"skill acceptance failed {failed}")
    require(result["run_id"] == experiment["run_id"] and result["plan_sha256"] == sha(plan)
            and list(result["results"]) == [j["id"] for j in jobs], "gate plan drift")
    for job in jobs:
        rec = result["results"][job["id"]]
        key = job["type"]
        require(rec.get("evidence") and rec["config_sha256"] == sha(out/job["config"])
                and rec["checker_sha256"] == hashes[key] == sha(base/SCRIPTS[key]),
                f"{job['id']} evidence or checker drift")
    require(hashes["gate"] == sha(base/SCRIPTS["gate"]), "gate changed during validation")
    proof = result["results"]["branches"]["evidence"]["experiment"]
    require(proof["shard_comparison"] is True and not proof["unresolved_ids"]
            and proof["valid"] == proof["planned"] == len(experiment["expected_ids"])
            and proof["input_sha256"] == experiment["input_sha256"]
            and proof["results_sha256"] == sha(out/experiment["results"]), "unresolved branches")
    return result


def compare(actual, expected, label):
    for i, (a, b) in enumerate(zip_longest(actual, expected), 1):
        require(a == b, f"{label} item {i}: found {a!r}, expected {b!r}")


def metrics(rows, stats, label):
    """Recompute aggregate columns from raw records, independent of summary."""
    timers = [v for r in rows for v in r["timer"]]
    values = dict(count=len(rows), calls=len(timers), median_ms=statistics.median(timers),
                  p95_ms=statistics.quantiles(timers, n=100, method="inclusive")[94])
    for key in ("caps", "ik"):
        values[key] = sum(r[key] for r in rows)
    for key in ("mean", "half", "end", "late", "follow", "goal", "to_goal", "d2",
                "arrival", "residual"):
        values[key] = statistics.fmean(r[key] for r in rows)
    for key, val in values.items():
        require(math.isfinite(val) and math.isclose(val, stats[key], rel_tol=0, abs_tol=1e-9),
                f"summary mismatch {label} {key}")


def project(root, out):
    """Use the frozen plan, never the observed result set, to define coverage."""
    ex = root/"experiments/v1.0"
    data = ex/"data"
    config = ex/"configs/v10.json"
    cfg, frozen = read(config), read(data/"frozen.json")
    summary = read(data/"summary.json")
    require(frozen["config"] == summary["config"] == sha(config)
            and summary["manifest"] == sha(data/"frozen.json")
            and frozen["run_id"] == cfg["run"], "frozen manifest")
    for name in ("expected.json", "input.jsonl"):
        require(sha(data/name) == frozen["hash"][name], f"input drift {name}")
    require(sha(data/"scored.jsonl") == summary["scores"], "scored.jsonl digest")
    obs = [json.loads(s, object_pairs_hook=unique) for s in
           (data/"input.jsonl").read_text(encoding="utf8").splitlines()]
    for row in obs:
        require(set(row) == {"id", "task", "index", "sign", "main", "other"}
                and row["sign"] in (-1, 1) and abs(row["main"]["row"]-row["other"]["row"]) >= 21,
                "input schema, sign or overlap")
        for start in (row["main"], row["other"]):
            require(set(start) == {"x", "start", "row"} and len(start["x"]) == 52
                    and len(start["start"]) == 2, "future or extra input fields")
    require(len(obs) == len({o["id"] for o in obs}) == frozen["n"] == 308
            and set(cfg["tasks"]) == set(summary["tasks"]) == set(TASK)
            and len(set(cfg["seeds"])) == len(cfg["seeds"]) == 7, "task, seed or trajectory plan")
    expected = read(data/"expected.json")
    require(len(expected) == len(set(expected)) == frozen["branches"] == 38808, "branch count")
    modes = [(case, m) for case, names in cfg["cases"].items() for m in names]
    planned = (f"{o['task']}_{seed}_{o['index']:03d}_{c}_{m}" for o in obs
               for seed in cfg["seeds"] for c, m in modes)
    compare(expected, planned, "expected.json")
    files, training = {}, defaultdict(list)
    for task, size in cfg["tasks"].items():
        z = summary["tasks"][task]
        grouped = defaultdict(list)
        for seed in cfg["seeds"]:
            stem = f"{task}_{seed}"
            marker, raw = data/(stem+".done.json"), data/(stem+".jsonl")
            require(sha(marker) == z["shards"][marker.name], f"changed {marker.name}")
            done = read(marker)
            require(done["file"] == sha(raw) and done["freeze"] == summary["manifest"],
                    f"untrusted shard {raw.name}")
            train = data/("train_"+stem+".json")
            if train.exists():
                require(sha(train) == done["training"], f"training digest {train.name}")
                rec = read(train)
                require(rec["seed"] == seed and rec["task"] == task and rec["n"] == z["fit_n"],
                        "training metadata")
                for m in cfg["heads"]:
                    info = rec["models"][m]
                    require(info["steps"] == cfg["steps"] and info["parameters"] == 8902,
                            "training budget")
                    training[task, m].append(info["loss"][-1])
            projection = out/(stem+".adapter.jsonl")
            lines = raw.read_text(encoding="utf8").splitlines()
            require(len(lines) == done["n"] == size*len(modes), f"shard size {raw.name}")
            with projection.open("x", encoding="utf8", newline="\n") as f:
                for i, line in enumerate(lines):
                    row = json.loads(line, object_pairs_hook=unique)
                    idx, j = divmod(i, len(modes))
                    case, m = modes[j]
                    key = f"{stem}_{idx:03d}_{case}_{m}"
                    require(row["id"] == key, f"{raw.name} row {i+1} expected {key}")
                    grouped[case, m].append(row)
                    score = dict(id=key, score=row["mean"], status="ok", run_id=cfg["run"],
                                 input_sha256=frozen["hash"]["input.jsonl"])
                    print(json.dumps(score, allow_nan=False), file=f)
            files[projection.name] = sha(projection)
        for (case, m), rows in grouped.items():
            metrics(rows, z["sets"][case][m], f"{task}/{case}/{m}")
            if case == "clean":
                require(all(rows[0][k] == v for k, v in z["example"][m].items()), "example drift")
    require(not training or sum(map(len, training.values())) == 42, "partial training records")
    save(out/"shards.json", {"shards": files})
    experiment = dict(run_id=cfg["run"], input=str(data/"input.jsonl"),
                      input_sha256=frozen["hash"]["input.jsonl"], expected_ids=expected,
                      results=str(data/"scored.jsonl"), min_score=0, max_score=10000,
                      shards="shards.json")
    return experiment, summary["tasks"], training


def tables(text):
    blocks = re.findall(r"^\|[^\n]+(?:\n\|[^\n]+)+", text, re.M)
    return [[[cell.strip() for cell in row[1:-1].split("|")]
             for row in block.splitlines() if not row.startswith("|---")] for block in blocks]


def audit_tables(study, detail, stats, training):
    """Address each result by task, condition, metric and method before rounding."""
    require(len(study) == 14 and len(detail) == 12, "wrong table layout")
    body, extra = defaultdict(list), defaultdict(list)

    def add(dest, i, *cells):
        dest[i].append([f"{v:.3f}" if isinstance(v, float) else str(v) for v in cells])

    def trend(v):
        return f"{v['better']}/{v['equal']}/{v['worse']}"

    def series(vals):
        return " / ".join(f"{x:.3f}" for x in vals)

    def ci(v):
        lo, hi = v["ci"]
        return f"{v['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for task, title in TASK.items():
        z = stats[task]
        clean, pulse = z["sets"]["clean"], z["sets"]["pulse"]
        means = z["paired"]["clean"]["mean"]
        b = means["blind"]
        guided = clean["guided"]
        d, n = z["diagnosis"], z["n"]
        add(body, 0, title, {"blocks": 402, "fruit": 401, "buttons": 528}[task],
            f"{z['fit_n']:,}", n, 2*n, f"{n*7*18:,}")
        add(body, 2, title, n, *(clean[m]["mean"] for m in MODE))
        add(body, 3, title, ci(b), f"{b['seed_win']}/7", trend(b), ci(means["smooth"]))
        add(body, 4, title, *(clean[m]["end"] for m in MODE), guided["goal"])
        add(body, 5, title, ci(means["linear_goal"]), ci(means["reflect"]),
            ci(z["paired"]["clean"]["end"]["blind"]))
        add(body, 6, title, *(pulse[m]["residual"] for m in MODE),
            ci(z["paired"]["pulse"]["residual"]["blind"]))
        add(body, 7, title, *(pulse[m]["mean"] for m in MODE), pulse["guided"]["arrival"])
        add(body, 8, title, *(ci(z["paired"][c]["mean"]["blind"])
                               for c in ("pulse", "alternate", "warm")))
        add(body, 9, title, clean["blind"]["p95_ms"], guided["p95_ms"],
            f"{guided['caps']}/{n*21:,}", f"{guided['ik']}/{n*210:,}")
        add(body, 10, title, *(z["example"][m]["mean"] for m in MODE), z["example"]["one"]["goal"])
        add(body, 13, title, d["median"], f"{d['low_n']}/{n}",
            *(f"{d[k]:+.3f}" for k in ("low", "high", "best", "worst")))
        if training:
            for m in ("blind", "guided"):
                add(extra, 0, title, MODE[m], z["fit_n"], 8902, series(training[task, m]))
        for m in MODE:
            a, v = clean[m], pulse[m]
            add(extra, 5, title, MODE[m], v["count"], v["arrival"], v["residual"],
                v["mean"]-a["mean"], v["end"]-a["end"])
        for i, (case, name) in enumerate(CASE.items()):
            for m, v in z["sets"][case].items():
                add(extra, i+1, title, MODE[m], v["count"], *(v[k] for k in
                    ("mean", "half", "end", "late", "follow", "goal", "to_goal", "d2")))
                caps = "—" if m in ("one", "smooth") else f"{v['caps']}/{v['calls']-v['count']}"
                add(extra, 10, title, name, MODE[m], v["calls"], v["median_ms"], v["p95_ms"],
                    f"{v['ik']}/{v['count']*30}", caps)
            for metric, tests in z["paired"][case].items():
                for m, v in tests.items():
                    add(extra, i+6, title, METRIC[metric], MODE[m], v["b"], v["a"], v["diff"],
                        series(v["ci"]), v["seed_win"], trend(v), series(v["seeds"]))
        add(extra, 11, title, n, *(d[k] for k in ("median", "low_n", "low", "high", "best", "worst")))
    add(body, 0, "合计", "1,331", "775,295", 308, 616, "38,808")
    add(body, 11, "每方法固定执行", *(["2,156"]*6))
    add(body, 11, "策略自主选中次数", *(["未设置"]*6))
    for name, src, spec in (("V10.md", study, body), ("V10_tables.md", detail, extra)):
        for idx, expected in spec.items():
            compare(src[idx][1:], expected, f"{name} table {idx+1} row")
    compare([r[1] for r in study[12][1:]], ["已完成"]*2+["未运行"]*3, "scope of evidence")


def figures(page, stats):
    charts = [ET.fromstring(s) for s in re.findall(r"<svg .*?</svg>", page, flags=re.S)]
    require(len(charts) == 5, "expected five charts")
    for i, case, key, names in (
            (0, "clean", "mean", ["linear_goal", "smooth", "blind", "guided"]),
            (2, "clean", "end", ["linear_goal", "reflect", "blind", "guided"]),
            (3, "pulse", "residual", ["linear_goal", "smooth", "blind", "guided"]),
            (4, "alternate", "mean", ["smooth", "blind", "guided"])):
        svg = charts[i]
        vals = [(name, MODE[m], stats[t]["sets"][case][m][key])
                for t, name in TASK.items() for m in names]
        top = math.ceil(max(v for _, _, v in vals)*1.05)
        labels = [MODE[m] for m in names]+[f"{top*j/4:g}" for j in range(5)]
        rects = [r for r in svg.findall("rect") if r.find("title") is not None]
        require(len(rects) == len(vals), f"chart {i+1} bars")
        for j, (r, (t, m, value)) in enumerate(zip(rects, vals)):
            if j % len(names) == 0:
                labels.append(t)
            label = f"{value:.2f}" if value > .01 else f"{value:.5f}"
            labels.append(label)
            require(r.findtext("title") == f"{t} · {m} {label}" and
                    float(r.get("width")) == round(max(.4, 620*value/top), 3),
                    f"chart {i+1} {t}/{m} value or scale")
        compare([r.text for r in svg.findall("text")], labels, f"chart {i+1} visible label")
    rows = [(name, MODE[m], stats[t]["paired"]["clean"]["mean"][m])
            for t, name in TASK.items() for m in ("blind", "smooth", "one")]
    unit = math.ceil(max(abs(x) for _, _, v in rows for x in v["ci"])*.55)
    labels = [str(j*unit) for j in range(-2, 3)]
    points, paths = charts[1].findall("circle"), charts[1].findall("path")[5:]
    require(len(points) == len(paths) == len(rows), "interval count")
    for j, (name, mode, v) in enumerate(rows):
        labels.extend([f"{name} · 对{mode}", f"{v['diff']:+.3f}"])
        x, y, right = map(float, re.match(r"M(\S+) (\S+)H(\S+)", paths[j].get("d")).groups())
        yy = 54+38*j+10*(j//3)
        require(y == yy == float(points[j].get("cy")) and
                all(abs(a-(465+133*b/unit)) < 1e-8 for a, b in
                    zip((x, right, float(points[j].get("cx"))), (*v["ci"], v["diff"]))),
                f"{name} {mode} CI endpoints")
    compare([r.text for r in charts[1].findall("text")], labels, "contrast plot")


def audit_claims(study, stats):
    """Independently reconstruct V1.0 prose claims even after a fresh HTML render."""
    def claim(fragment):
        require(fragment in study, f"V10.md missing or altered claim: {fragment}")

    blocks, fruit, buttons = [stats[t] for t in TASK]
    a, b, c = [z["paired"]["clean"]["mean"]["blind"]["diff"] for z in (blocks, fruit, buttons)]
    claim(f"平均位置误差分别增加 {a:.3f}、{c:.3f} mm，水果减少 {-b:.3f} mm")
    recovery = [stats[t]["paired"]["pulse"]["residual"]["blind"] for t in TASK]
    claim("末十拍恢复残差分别减少 "+"、".join(f"{-r['diff']:.3f}" for r in recovery)+" mm")
    claim("改善轨迹分别为 "+"、".join(f"{r['better']}/{stats[t]['n']}" for t, r in zip(TASK, recovery)))
    change = [stats[t]["sets"]["warm"]["guided"]["mean"]-stats[t]["sets"]["clean"]["guided"]["mean"]
              for t in TASK]
    claim("绝对均值分别变化 "+"、".join(f"{x:.3f}" for x in change).replace("-", "−")+" mm")
    claim(f"区间下界未舍入值为 {buttons['paired']['alternate']['mean']['blind']['ci'][0]:+.6f} mm")
    ex = blocks["example"]
    g = ex["guided"]["mean"]
    claim(f"与示范相差 {ex['guided']['goal']:.3f} mm")
    claim(f"一秒均值为 {g:.3f} mm，比去目标头多 {g-ex['blind']['mean']:.3f} mm，"
          f"比接续少 {ex['smooth']['mean']-g:.3f} mm")
    claim(f"分别退化 {blocks['diagnosis']['high']:.3f}、{buttons['diagnosis']['high']:.3f} mm")
    claim(f"高偏差组的改善只有 {-fruit['diagnosis']['high']:.3f} mm")
    claim(f"按钮最差单轨增加了 {buttons['diagnosis']['worst']:.3f} mm")
    gaps = [stats[t]["sets"]["clean"]["guided"]["goal"] for t in TASK]
    claim(f"平均相差 {min(gaps):.0f}–{max(gaps):.0f} mm")


def audit_report(folder, stats, training):
    study, detail, page = [(folder/f).read_text(encoding="utf8")
                           for f in ("V10.md", "V10_tables.md", "V10.html")]
    a, b = tables(study), tables(detail)
    audit_tables(a, b, stats, training)
    audit_claims(study, stats)
    cells = [cell for table in a+b for row in table for cell in row]
    visible = [html.unescape(re.sub(r"<[^>]*>", "", cell)).strip()
               for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", page)]
    require(page.count("<table>") == len(a+b), "HTML table count")
    compare(visible, cells, "HTML table cell")
    for key, source in (("study", study), ("tables", detail)):
        article = page.split(f'<article id="{key}">')[1].split("</article>")[0]
        body = re.sub("<figure>.*?</figure>", "", article, flags=re.S)
        body = html.unescape(re.sub(r"<[^>]+>", " ", body))
        source = re.sub(r"\]\([^)]+\)", "]", source)
        source = re.sub(r"^\d+\. ", "", source, flags=re.M)
        pattern = r"[+−-]?\d+(?:\.\d+)?"
        compare(re.findall(pattern, body), re.findall(pattern, source), f"{key} HTML number")
    figures(page, stats)
    return dict(tables=len(a+b), cells=len(cells), figures=5, methods=6, conditions=4)


def accept(root, out, skills):
    folder = root/"reports/v1.0"
    docs = {"study": dict(file=str(folder/"V10.md"), count="trim",
                          required=["## 摘要", "## 一、实验目的与假设", "## 二、实验原理",
                                    "## 三、实验设计", "## 四、实验过程", "## 五、实验结果",
                                    "## 六、结果分析", "## 七、实验结论", "## 八、下一步研究计划",
                                    "38,808", "45 条盲测", "MuJoCo", "官方 Isaac Sim", "V10_tables.md"],
                          forbidden=["TODO", "待填写", "{{", "[占位]"]),
            "appendix": dict(file=str(folder/"V10_tables.md"),
                             required=["Sim V1.0", "积木", "水果", "按钮", "去目标", "反向",
                                       "95%", "261270", "261276"], forbidden=["TODO", "待填写"])}
    files = [folder/f for f in ("V10.md", "V10_tables.md", "V10.html")]
    initial = {f.name: sha(f) for f in files}
    experiment, stats, training = project(root, out)
    gate = run_gate(skills, out, experiment, docs)
    checked = audit_report(folder, stats, training)
    require(initial == {f.name: sha(f) for f in files}, "report changed while checking")
    return dict(status="PASS", run_id=gate["run_id"], gate_sha256=sha(out/"gate-evidence.json"),
                checkers_sha256=sha(out/"checkers.json"), reports=initial,
                shards=len(read(out/"shards.json")["shards"]),
                branches=gate["results"]["branches"]["evidence"]["experiment"]["valid"],
                training_heads=sum(map(len, training.values())), **checked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--skills", required=True, type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "use an empty evidence directory")
    try:
        result = accept(args.root.resolve(), out, args.skills)
    except Exception as exc:
        result = dict(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    save(out/"receipt.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
