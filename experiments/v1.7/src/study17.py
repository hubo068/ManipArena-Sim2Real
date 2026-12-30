"""Run the checks around the charged steps. No training or policy selection here."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from base17 import (CFG, HERE, ROOT, SEEDS, SUBSETS, TASKS, V10, PREV, check, digest,
                    rows, observed, images, archived, partition, cache_path)
from base17 import VISION, bounds, vision_files
from runner import load, write, digests


from study13 import validate_cache


def preflight(work):
    import torch
    import mujoco
    import markdown_it
    from base10 import upstream, heads, prev
    from train05 import setup
    from freeze10 import frozen
    from run10 import valid
    setup()
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
          and os.nice(0) >= 10 and torch.get_num_threads() == 1 and mujoco.__version__ == "3.2.7"
          and shutil.disk_usage(work).free > 2**30, "A10 CPU environment or space")
    receipt = ROOT/".sim-work/receipts/v1.6.json"
    check(digest(receipt) == CFG["receipt16"] and load(receipt)["status"] == "PASS"
          and digest(PREV/"science.json") == load(receipt)["study"]
          and digest(PREV/"input.jsonl") == CFG["input16"] == load(receipt)["input"]
          and digest(PREV/"state.json") == CFG["state16"], "V1.6 receipt")
    check(digest(ROOT/".sim-work/receipts/v1.2.json") == CFG["receipt12"]
          and digest(VISION/"state.json") == CFG["state12"], "V1.2 source")
    old_state = load(VISION/"state.json")
    state = load(PREV/"state.json")
    check(state["status"] == "PASS" and len(state["completed"]) == 51, "prior run integrity")
    for key, h in digests(images()).items():
        check(state["completed"]["pilot"]["outputs"][key] == h, "changed media")
    _, old = upstream()
    frozen()
    summary = V10/"data/summary.json"
    check(digest(summary) == CFG["summary10"], "baseline archive")
    seen, unique, samples = set(), set(), 0
    for task in TASKS:
        for seed in SEEDS:
            stem = f"{task}_{seed}"
            prior = state["completed"]["train_"+stem]["outputs"]
            check(all(prior[k] == v for k,v in digests(archived(stem)).items()),
                  "V1.6 model or prediction drift")
            loop = PREV/f"loop_{stem}.npz"
            check(state["completed"]["loop_"+stem]["outputs"][str(loop)] == digest(loop),
                  "V1.6 closed baseline")
            old_files = old_state["completed"]["train_"+stem]["outputs"]
            check(all(old_files[k] == v for k,v in digests(vision_files(stem)).items()),
                  "V1.2 visual model or prediction drift")
            valid(task, seed)
            heads(task, seed)
            prev.load(task, seed, "dq", old)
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
    from pixels17 import load as replay_pixels, pixel_file
    check({f"{t}_{s}":digest(pixel_file(t,s)) for t in TASKS for s in SUBSETS
           if s!="new_fit"}==CFG["pixels"],"frozen RGB interventions")
    masks = {t:{s:replay_pixels(t,s)[1] for s in SUBSETS if s!="new_fit"} for t in TASKS}
    check(sum(d["n"] for x in masks.values() for d in x.values())==1917, "frame coverage")
    write(work/"source.json", dict(masks=masks,videos=len(seen), samples=samples, sources=digests(images()),
          summary=digest(summary), cpu_threads=1, torch=torch.__version__, mujoco=mujoco.__version__,
          markdown=markdown_it.__version__, python=sys.version))


def pilot(work):
    import stats17 as review
    import train17 as fit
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
    meta, old = fit.upstream()
    path = work/"input.jsonl"
    from stats12 import selection
    original = iter(map(json.loads, (PREV/"input.jsonl").read_bytes().splitlines()))
    count, closed = 0, 0
    with path.open("x", encoding="utf8", newline="\n") as out:
        for task in TASKS:
            train = fit.cache(task, "new_fit", meta)
            fit.unit(work, task, SEEDS[0], meta, old, train, "pilot")
            obs = observed(task)
            pick = set(selection(task).tolist())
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
                        closed += int(selected)
                        entry = dict(task=task,fold=tag,row=int(row),role=role,
                                     history=[int(frm[i])+lag for lag in CFG["history"]],
                                     loop=selected,episode=int(ep[i]),frame=int(frm[i]),video=h[ep[i]],
                                     image=fit.sha(x[i]),sign=sign)
                        prior_role = role
                        check(next(original) == dict(entry,role=prior_role), "unmatched V1.6 item")
                        out.write(json.dumps(entry)+"\n")
                        count += 1
    check(next(original,None) is None, "extra input")
    expected = review.expected_ids()
    check(closed == 135 and count == manifest["samples"] and len(set(expected)) == len(expected) == 78750, "roster")
    check(digest(path)==CFG["input16"], "changed V1.6 windows")
    exp = dict(run_id=review.RUN, input=str(path), input_sha256=digest(path), expected_ids=expected,
               results=str(work/"scored.jsonl"), shards=str(work/"shards.json"),
               min_score=0, max_score=10000)
    pub = work/"publish/reports/v1.7"
    docs = dict(study=dict(file=str(pub/"V17.md"), count="trim",
                required=["Sim V1.7","## 摘要","## 一、实验目的","## 二、整体结论","## 三、实验方法",
                          "## 四、实验结果","## 五、问题分析","## 六、下一步计划","主动拒绝","颜色","亮度","背景","恒定滞后","持续变速","幅度匹配","运动学","水果","指令","线性引导",
                          "原 D","45 条验证","45 条盲测","MuJoCo","官方仿真",
                          "95%","V17_tables.md"], forbidden=["TODO","待填写","[占位]"]),
                appendix=dict(file=str(pub/"V17_tables.md"),
                required=["Sim V1.7","积木","水果","按钮","261270","261276","95%"],
                forbidden=["TODO","待填写"]))
    write(work/"cohort.json", dict(experiment=exp, documents=docs))
    review.contract(work)
    check(not fit.torch.cuda.is_initialized(), "unexpected GPU")


def probe(work):
    from control17 import main
    main(work, "blocks", SEEDS[0], True)
    write(work/"probe.json", dict(task="blocks", seed=SEEDS[0], baseline_matches=4))


def verify(work):
    import train17
    import stats17
    train17.audit(work)
    stats17.verify(work)


def science(work):
    import stats17
    stats17.science(work)
    from attribution17 import reconcile
    reconcile(work)


if __name__ == "__main__":
    methods = (preflight, pilot, probe, verify, science)
    {f.__name__: f for f in methods}[sys.argv[1]](Path(sys.argv[2]).resolve())
