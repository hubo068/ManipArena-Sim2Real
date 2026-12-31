"""Run the checks around the charged steps. No training or policy selection here."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from base21 import (CFG, HERE, ROOT, SEEDS, SUBSETS, TASKS, V10, PREV, check, digest,
                    rows, observed, images, archived, partition, cache_path)
from base21 import bounds
from runner import load, write, digests


from study13 import validate_cache


def shots():
    import shots21
    data = {}
    videos = set()
    for task in TASKS:
        record = shots21.validate(task)
        hashes = set(record["sha256"].tolist())
        check(len(hashes)==48 and not videos.intersection(hashes),"duplicate real fit clip")
        videos.update(hashes)
        data[task] = dict(n=3072,episodes=48,digest=digest(shots21.CACHE/f"{task}_real_fit.npz"))
    return data


def preflight(work):
    import torch
    import mujoco
    import markdown_it
    from base10 import upstream
    from train05 import setup
    from freeze10 import frozen
    setup()
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
          and os.nice(0) >= 10 and torch.get_num_threads() == 1 and mujoco.__version__ == "3.2.7"
          and shutil.disk_usage(work).free > 2**30, "A10 CPU environment or space")
    receipt = ROOT/".sim-work/receipts/v2.0.json"
    check(digest(receipt) == CFG["receipt20"] and load(receipt)["status"] == "PASS"
          and digest(PREV/"science.json") == CFG["study20"] == load(receipt)["study"]
          and digest(PREV/"input.jsonl") == CFG["input20"] == load(receipt)["input"]
          and digest(PREV/"state.json") == CFG["state20"], "V2.0 receipt")
    state = load(PREV/"state.json")
    check(state["status"] == "PASS" and len(state["completed"]) == 7, "prior run integrity")
    for key, h in digests(images()).items():
        check(state["completed"]["pilot"]["outputs"][key] == h, "changed media")
    upstream()
    frozen()
    summary = V10/"data/summary.json"
    check(digest(summary) == CFG["summary10"], "baseline archive")
    seen, unique, samples = set(), set(), 0
    for task in TASKS:
        for seed in SEEDS:
            stem = f"{task}_{seed}"
            prior = state["completed"]["pilot"]["outputs"]
            check(all(prior[k] == v for k,v in digests(archived(stem)).items()),
                  "V2.0 model or prediction drift")
            loop = PREV/f"loop_{stem}.npz"
            check(state["completed"]["pilot"]["outputs"][str(loop)] == digest(loop),
                  "V2.0 closed baseline")
        for tag in SUBSETS:
            names, hashes, count = validate_cache(PREV/f"frames_{task}_{tag}.npz", task, tag)
            with np.load(cache_path(task,tag),allow_pickle=False) as z, \
                    np.load(PREV/f"frames_{task}_{tag}.npz",allow_pickle=False) as frames:
                bounds(frames["rows"],z["sizes"])
            check(not seen.intersection(names) and not unique.intersection(hashes), "shared video")
            seen.update(names)
            unique.update(hashes)
            samples += count
    check(len(seen) == len(unique) == 927 and samples == 19071, "coverage")
    from tracks19 import validate
    tracks = {t:{s:validate(t,s)["summary"] for s in SUBSETS} for t in TASKS}
    write(work/"source.json", dict(shots=shots(),tracks=tracks, videos=len(seen), samples=samples, sources=digests(images()),
          summary=digest(summary), cpu_threads=1, torch=torch.__version__, mujoco=mujoco.__version__,
          markdown=markdown_it.__version__, python=sys.version))


def pilot(work):
    import stats21 as review
    import train21 as fit
    from train05 import setup
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(HERE/"tests"),
                    "-v"], check=True)
    setup()
    manifest = load(work/"source.json")
    for path in images():
        target = work/path.name
        with path.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        check(digest(target) == manifest["sources"][str(path)], "copied frame digest")
    meta,_ = fit.upstream()
    path = work/"input.jsonl"
    from stats20 import selection
    import bridge21
    write(work/"bridge.json",bridge21.measure())
    write(work/'shots.json',manifest['shots'])
    original = iter(map(json.loads, (PREV/"input.jsonl").read_bytes().splitlines()))
    count, closed = 0, 0
    with path.open("x", encoding="utf8", newline="\n") as out:
        for task in TASKS:
            fit.unit(work,task,SEEDS[0],meta,"pilot")
            obs = observed(task)
            pick = set(selection(task).tolist())
            subset = set(review.selection(task).tolist())
            check(subset <= pick, "nested selection")
            hi, cal, ctl = partition(work, task)
            for tag in SUBSETS:
                with np.load(work/f"frames_{task}_{tag}.npz",allow_pickle=False) as f:
                    ep, frm, ix, x = f["episode"], f["frame"], f["rows"], f["x"]
                    h = dict(zip(dict.fromkeys(ep.tolist()),f["sha256"].tolist(),strict=True))
                    for i,row in enumerate(ix):
                        sign = obs[i]["sign"] if tag == "real_check" else None
                        selected = tag == "real_check" and i in pick
                        role = "check" if tag != "new_fit" else (
                            "visual" if hi[i] else "direction" if cal[i] else "controller")
                        closed += int(tag=='real_check' and i in subset)
                        entry = dict(task=task,fold=tag,row=int(row),role=role,
                                     history=[int(frm[i])+lag for lag in CFG["history"]],
                                     loop=selected,episode=int(ep[i]),frame=int(frm[i]),video=h[ep[i]],
                                     image=fit.sha(x[i]),sign=sign)
                        prior_role = role
                        check(next(original) == dict(entry,role=prior_role), "unmatched V2.0 item")
                        entry["loop"] = tag=="real_check" and i in subset
                        out.write(json.dumps(entry)+"\n")
                        count += 1
    check(next(original,None) is None, "extra input")
    expected = review.expected_ids()
    check(closed == 44 and count == manifest["samples"] and len(set(expected)) == len(expected) == 101780, "roster")
    check(digest(path)==digest(PREV/"input.jsonl")==CFG["input20"], "V2.0 windows")
    exp = dict(run_id=review.RUN, input=str(path), input_sha256=digest(path), expected_ids=expected,
               results=str(work/"scored.jsonl"), shards=str(work/"shards.json"),
               min_score=0, max_score=10000)
    pub = work/"publish/reports/v2.1"
    docs = dict(study=dict(file=str(pub/"V21.md"), count="trim",
                required=["Sim V2.1","## 摘要","## 一、实验目的","## 二、整体结论","## 三、实验方法",
                          "## 四、实验结果","## 五、问题分析","## 六、下一步计划","物体","纯真机","混合","感知","目标","学习曲线","样本呈现","H-JEPA","INTACT","水果","线性引导","预训练","45 条验证","45 条盲测","MuJoCo","官方仿真",
                          "95%","V21_tables.md"], forbidden=["TODO","待填写","[占位]"]),
                appendix=dict(file=str(pub/"V21_tables.md"),
                required=["Sim V2.1","积木","水果","按钮","261270","261276","95%"],
                forbidden=["TODO","待填写"]))
    write(work/"cohort.json", dict(experiment=exp, documents=docs))
    review.contract(work)
    check(not fit.torch.cuda.is_initialized(), "unexpected GPU")


def probe(work):
    from control21 import main
    main(work, "blocks", SEEDS[0], True)
    write(work/"probe.json", dict(task="blocks", seed=SEEDS[0], baseline_matches=2))


def verify(work):
    import train21
    import stats21
    train21.audit(work)
    stats21.verify(work)


def science(work):
    import stats21
    stats21.science(work)


def report(work):
    for name in ("report21", "independent21"):
        subprocess.run([sys.executable, "-B", str(HERE/"src"/(name+".py")), str(work)], check=True)


if __name__ == "__main__":
    methods = (preflight, pilot, probe, verify, science, report)
    {f.__name__: f for f in methods}[sys.argv[1]](Path(sys.argv[2]).resolve())
