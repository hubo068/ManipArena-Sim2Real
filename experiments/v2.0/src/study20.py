"""Run the checks around the charged steps. No training or policy selection here."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from base20 import (CFG, HERE, ROOT, SEEDS, SUBSETS, TASKS, V10, PREV, check, digest,
                    rows, observed, images, archived, partition, cache_path)
from base20 import KINE, VISION, bounds, vision_files
from runner import load, write, digests


from study13 import validate_cache


def shots():
    import shots20
    data = {}
    videos = set()
    for task in TASKS:
        record = shots20.validate(task)
        hashes = set(record["sha256"].tolist())
        check(len(hashes)==12 and not videos.intersection(hashes),"duplicate real fit clip")
        videos.update(hashes)
        data[task] = dict(**record["summary"],digest=digest(shots20.CACHE/f"{task}_real_fit.npz"))
    return data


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
    receipt = ROOT/".sim-work/receipts/v1.9.json"
    check(digest(receipt) == CFG["receipt19"] and load(receipt)["status"] == "PASS"
          and digest(PREV/"science.json") == CFG["study19"] == load(receipt)["study"]
          and digest(PREV/"input.jsonl") == CFG["input19"] == load(receipt)["input"]
          and digest(PREV/"state.json") == CFG["state19"], "V1.9 receipt")
    check(digest(ROOT/".sim-work/receipts/v1.2.json") == CFG["receipt12"]
          and digest(VISION/"state.json") == CFG["state12"], "V1.2 source")
    old_state = load(VISION/"state.json")
    check(digest(KINE/"state.json")==CFG["state16"],"V1.6 K state")
    kine = load(KINE/"state.json")
    state = load(PREV/"state.json")
    check(state["status"] == "PASS" and len(state["completed"]) == 7, "prior run integrity")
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
            prior = state["completed"]["pilot"]["outputs"]
            check(all(prior[k] == v for k,v in digests(archived(stem)).items()),
                  "V1.9 model or prediction drift")
            old_k = kine["completed"]["train_"+stem]["outputs"]
            check(all(old_k[k]==v for k,v in digests([KINE/f"train_{stem}.json",
                  KINE/f"{stem}_kine.pt"]).items()),"frozen K")
            loop = PREV/f"loop_{stem}.npz"
            check(state["completed"]["pilot"]["outputs"][str(loop)] == digest(loop),
                  "V1.9 closed baseline")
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
    from tracks19 import validate
    tracks = {t:{s:validate(t,s)["summary"] for s in SUBSETS} for t in TASKS}
    import appearance20
    write(work/"source.json", dict(shots=shots(),appearance=appearance20.measure(),tracks=tracks, videos=len(seen), samples=samples, sources=digests(images()),
          summary=digest(summary), cpu_threads=1, torch=torch.__version__, mujoco=mujoco.__version__,
          markdown=markdown_it.__version__, python=sys.version))


def pilot(work):
    import stats20 as review
    import train20 as fit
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
    from stats19 import selection
    write(work/'shots.json',manifest['shots'])
    original = iter(map(json.loads, (PREV/"input.jsonl").read_bytes().splitlines()))
    count, closed = 0, 0
    with path.open("x", encoding="utf8", newline="\n") as out:
        for task in TASKS:
            train = fit.cache(task, "new_fit", meta)
            fit.unit(work, task, SEEDS[0], meta, train, "pilot")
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
                        check(next(original) == dict(entry,role=prior_role), "unmatched V1.9 item")
                        entry["loop"] = tag=="real_check" and i in subset
                        out.write(json.dumps(entry)+"\n")
                        count += 1
    check(next(original,None) is None, "extra input")
    expected = review.expected_ids()
    check(closed == 44 and count == manifest["samples"] and len(set(expected)) == len(expected) == 73227, "roster")
    check(digest(path)==digest(PREV/"input.jsonl")==CFG["input19"], "V1.9 windows")
    exp = dict(run_id=review.RUN, input=str(path), input_sha256=digest(path), expected_ids=expected,
               results=str(work/"scored.jsonl"), shards=str(work/"shards.json"),
               min_score=0, max_score=10000)
    pub = work/"publish/reports/v2.0"
    docs = dict(study=dict(file=str(pub/"V20.md"), count="trim",
                required=["Sim V2.0","## 摘要","## 一、实验目的","## 二、整体结论","## 三、实验方法",
                          "## 四、实验结果","## 五、问题分析","## 六、下一步计划","物体","纯真机","混合","感知","目标","固定增益","自适应","残差","周期","运动学","水果","指令","线性引导",
                          "原 D","45 条验证","45 条盲测","MuJoCo","官方仿真",
                          "95%","V20_tables.md"], forbidden=["TODO","待填写","[占位]"]),
                appendix=dict(file=str(pub/"V20_tables.md"),
                required=["Sim V2.0","积木","水果","按钮","261270","261276","95%"],
                forbidden=["TODO","待填写"]))
    write(work/"cohort.json", dict(experiment=exp, documents=docs))
    review.contract(work)
    check(not fit.torch.cuda.is_initialized(), "unexpected GPU")


def probe(work):
    from control20 import main
    main(work, "blocks", SEEDS[0], True)
    write(work/"probe.json", dict(task="blocks", seed=SEEDS[0], baseline_matches=4))


def verify(work):
    import train20
    import stats20
    train20.audit(work)
    stats20.verify(work)


def science(work):
    import stats20
    stats20.science(work)


def report(work):
    for name in ("report20", "independent20"):
        subprocess.run([sys.executable, "-B", str(HERE/"src"/(name+".py")), str(work)], check=True)


if __name__ == "__main__":
    methods = (preflight, pilot, probe, verify, science, report)
    {f.__name__: f for f in methods}[sys.argv[1]](Path(sys.argv[2]).resolve())
