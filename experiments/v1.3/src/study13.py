"""Run the checks around the charged steps. No training or policy selection here."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from base13 import (CFG, HERE, ROOT, SEEDS, SUBSETS, TASKS, V10, PREV, check, digest,
                    rows, observed, images, archived, partition)
from runner import load, write, digests


def validate_cache(path, task, tag):
    import frames12 as camera
    numbers, sizes, _, folder, objects = camera.membership(task, tag)
    check(len(numbers) == CFG["tasks"][task][SUBSETS.index(tag)], "fold size")
    selected = rows(sizes, tag)
    seq = np.searchsorted(sizes.cumsum(), selected, side="right")
    frame = selected-(sizes.cumsum()-sizes)[seq]+2
    keys = np.unique(seq)
    with np.load(path, allow_pickle=False) as f:
        x = f["x"]
        camera.validate(x, len(selected))
        check(frame.min() >= 2 and frame.max() < sizes.max()+22, "causal history")
        check(f["version"].item().startswith(digest(ROOT/"experiments/v1.2/src/frames12.py")+"_")
              and np.array_equal(f["rows"],selected) and np.array_equal(f["frame"],frame)
              and np.array_equal(f["episode"],np.asarray(numbers)[seq]),"time or episode")
        names, hashes = f["names"].tolist(), f["sha256"].tolist()
        lengths = sizes[keys]+22+int(tag == "real_check")
        check(len(names) == len(hashes) == len(keys) and np.array_equal(lengths, f["lengths"]),
              "video coverage")
        for i, j in enumerate(keys):
            relative = f"videos/chunk-000/observation.images.faceImg/episode_{numbers[j]:06d}.mp4"
            name = names[i]
            if tag == "real_check":
                check(name == "real/"+folder+"/"+relative, "real video")
            else:
                check(name == "sim/"+camera.FOLDERS[task]+"/"+relative and name in objects,
                      "simulation video")
    return names, hashes, len(selected)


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
    receipt = ROOT/".sim-work/receipts/v1.2.json"
    check(digest(receipt) == CFG["receipt12"] and load(receipt)["status"] == "PASS"
          and digest(PREV/"science.json") == load(receipt)["study"]
          and digest(PREV/"input.jsonl") == CFG["input12"] == load(receipt)["input"]
          and digest(PREV/"state.json") == CFG["state12"], "V1.2 receipt")
    state = load(PREV/"state.json")
    check(state["status"] == "PASS" and len(state["completed"]) == 50, "prior run integrity")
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
                  "V1.2 model or prediction drift")
            valid(task, seed)
            heads(task, seed)
            prev.load(task, seed, "dq", old)
        for tag in SUBSETS:
            names, hashes, count = validate_cache(PREV/f"frames_{task}_{tag}.npz", task, tag)
            check(not seen.intersection(names) and not unique.intersection(hashes), "shared video")
            seen.update(names)
            unique.update(hashes)
            samples += count
    check(len(seen) == len(unique) == 927 and samples == 19071, "coverage")
    write(work/"source.json", dict(videos=len(seen), samples=samples, sources=digests(images()),
          summary=digest(summary), cpu_threads=1, torch=torch.__version__, mujoco=mujoco.__version__,
          markdown=markdown_it.__version__, python=sys.version))


def pilot(work):
    import stats13 as review
    import train13 as fit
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
                            "visual" if hi[i] else "confidence" if cal[i] else "controller")
                        closed += int(selected)
                        entry = dict(task=task,fold=tag,row=int(row),role=role,
                                     history=[int(frm[i])+lag for lag in CFG["history"]],
                                     loop=selected,episode=int(ep[i]),frame=int(frm[i]),video=h[ep[i]],
                                     image=fit.sha(x[i]),sign=sign)
                        prior_role = "goal" if role=="visual" else "controller" if role=="confidence" else role
                        check(next(original) == dict(entry,role=prior_role), "unmatched V1.2 item")
                        out.write(json.dumps(entry)+"\n")
                        count += 1
    check(next(original,None) is None, "extra input")
    expected = review.expected_ids()
    check(closed == 135 and count == manifest["samples"] and len(set(expected)) == len(expected) == 34902, "roster")
    exp = dict(run_id=review.RUN, input=str(path), input_sha256=digest(path), expected_ids=expected,
               results=str(work/"scored.jsonl"), shards=str(work/"shards.json"),
               min_score=0, max_score=10000)
    pub = work/"publish/reports/v1.3"
    docs = dict(study=dict(file=str(pub/"V13.md"), count="trim",
                required=["Sim V1.3","## 摘要","## 一、实验目的","## 二、整体结论","## 三、实验方法",
                          "## 四、实验结果","## 五、问题分析","## 六、下一步计划","视觉残差","置信度融合","自适应","线性引导",
                          "原 D","45 条验证","45 条盲测","MuJoCo","官方仿真",
                          "95%","V13_tables.md"], forbidden=["TODO","待填写","[占位]"]),
                appendix=dict(file=str(pub/"V13_tables.md"),
                required=["Sim V1.3","积木","水果","按钮","261270","261276","95%"],
                forbidden=["TODO","待填写"]))
    write(work/"cohort.json", dict(experiment=exp, documents=docs))
    review.contract(work)
    check(not fit.torch.cuda.is_initialized(), "unexpected GPU")


def probe(work):
    from control13 import main
    main(work, "blocks", SEEDS[0], True)
    write(work/"probe.json", dict(task="blocks", seed=SEEDS[0], baseline_matches=4))


def verify(work):
    import train13
    import stats13
    train13.audit(work)
    stats13.verify(work)


def science(work):
    import stats13
    stats13.science(work)


if __name__ == "__main__":
    methods = (preflight, pilot, probe, verify, science)
    {f.__name__: f for f in methods}[sys.argv[1]](Path(sys.argv[2]).resolve())
