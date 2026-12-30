"""Run the checks around the charged steps. No training or policy selection here."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from base12 import CFG, HERE, ROOT, SEEDS, SUBSETS, TASKS, V10, PREV, SOURCES, check, digest, rows, observed
from cache12 import CACHE, targets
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
        with np.load(PREV/path.name, allow_pickle=False) as old:
            check(np.array_equal(x[:,0],old["x"]) and all(np.array_equal(f[k], old[k])
                  for k in ("rows","episode","frame","names","sha256","lengths")), "V1.1 media order")
        version = f["version"].item()
        check(version.startswith(digest(HERE/"src/frames12.py")+"_")
              and np.array_equal(f["rows"], selected) and np.array_equal(f["frame"], frame)
              and np.array_equal(f["episode"], np.asarray(numbers)[seq]), "frame alignment")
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
            take = seq == j
            key = camera.sha(json.dumps([version, hashes[i], int(lengths[i]),
                                        frame[take].tolist()]).encode())
            part = CACHE/"image_parts"/path.stem/f"{j}.npz"
            check(part.resolve() == part, "linked frame part")
            with np.load(part, allow_pickle=False) as z:
                check(z["key"].item() == key and z["digest"].item() == camera.sha(x[take].tobytes())
                      and np.array_equal(x[take], z["x"]), "image part receipt")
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
    state = load(CACHE/"state.json")
    check(state["status"] == "PASS" and not load(CACHE/"ops.json")["errors"] and
          digests(targets()) == state["completed"]["feature_cache"]["outputs"], "frame receipts")
    receipt = ROOT/".sim-work/receipts/v1.1.json"
    check(digest(receipt) == CFG["receipt11"] and load(receipt)["status"] == "PASS"
          and digest(PREV/"science.json") == load(receipt)["study"] and
          digest(PREV/"input.jsonl") == CFG["input11"] == load(receipt)["input"], "V1.1 receipt")
    _, old = upstream()
    frozen()
    summary = V10/"data/summary.json"
    check(digest(summary) == CFG["summary10"], "baseline archive")
    seen, unique, samples = set(), set(), 0
    for task in TASKS:
        for seed in SEEDS:
            valid(task, seed)
            heads(task, seed)
            prev.load(task, seed, "dq", old)
        for tag in SUBSETS:
            names, hashes, count = validate_cache(CACHE/f"frames_{task}_{tag}.npz", task, tag)
            check(not seen.intersection(names) and not unique.intersection(hashes), "shared video")
            seen.update(names)
            unique.update(hashes)
            samples += count
    check(len(seen) == len(unique) == 927 and samples == 19071, "coverage")
    write(work/"source.json", dict(videos=len(seen), samples=samples, sources=digests(targets()),
          summary=digest(summary), cpu_threads=1, torch=torch.__version__, mujoco=mujoco.__version__,
          markdown=markdown_it.__version__, python=sys.version))


def pilot(work):
    import stats12 as review
    import train12 as fit
    from train05 import setup
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(HERE/"tests"),
                    "-v"], check=True)
    setup()
    manifest = load(work/"source.json")
    for path in targets():
        target = work/path.name
        with path.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        check(digest(target) == manifest["sources"][str(path)], "copied frame digest")
    meta, old = fit.upstream()
    path = work/"input.jsonl"
    count, closed = 0, 0
    with path.open("x", encoding="utf8", newline="\n") as out:
        for task in TASKS:
            teacher = fit.prev.load(task, SEEDS[0], "dq", old)
            train = fit.cache(task, "new_fit", meta)
            obs = observed(task)
            pick = set(review.selection(task).tolist())
            high, low = fit.partition(work, task)
            for tag in SUBSETS:
                z = fit.data(work, tag, task, meta, train, teacher)
                if tag == "new_fit":
                    stats = {k:fit.scale(z, high, k) for k in SOURCES}
                    check(z["y"].shape == (6144,6) and z["y"].dtype == np.float32 and
                          np.isfinite(z["y"]).all() and high.sum() == 4096 and low.sum() == 2048
                          and fit.plan(SEEDS[0],4096).shape == (2400,256), "pilot tensor budget")
                else:
                    check(z["y"] is None, "evaluation target leaked")
                goals = [z["anchor"]]
                for key in SOURCES:
                    x = fit.design(z, stats[key], key)
                    pre = fit.predict(fit.model(SEEDS[0]).eval(), x, z["anchor"])
                    check(np.linalg.norm((pre-z["anchor"]).reshape(-1,3), axis=-1).max()
                          <= CFG["cap_m"]+1e-9, "goal correction bound")
                    goals.append(pre)
                if tag == "new_fit":
                    xs, xm, y = fit.examples(train, SEEDS[0], task, fit.scaler(train), teacher,
                                             z["ix"][low], np.stack(goals, axis=1)[low])
                    check(xs.shape == xm.shape == (18432,67) and y.shape == (18432,6)
                          and not np.array_equal(xs,xm), "controller pilot")
                with np.load(work/f"frames_{task}_{tag}.npz", allow_pickle=False) as f:
                    ep, frm = f["episode"], f["frame"]
                    h = dict(zip(dict.fromkeys(ep.tolist()), f["sha256"].tolist(), strict=True))
                    for i, row in enumerate(z["ix"]):
                        sign = obs[i]["sign"] if tag == "real_check" else None
                        selected = tag == "real_check" and i in pick
                        role = ("controller" if low[i] else "goal") if tag == "new_fit" else "check"
                        closed += int(selected)
                        out.write(json.dumps(dict(task=task, fold=tag, row=int(row), role=role,
                                  history=[int(frm[i])+lag for lag in CFG["history"]], loop=selected,
                                  episode=int(ep[i]), frame=int(frm[i]), video=h[ep[i]],
                                  image=fit.sha(z["image"][i]), sign=sign))+"\n")
                        count += 1
    expected = review.expected_ids()
    check(closed == 135 and count == manifest["samples"] and len(set(expected)) == len(expected) == 34902, "roster")
    exp = dict(run_id=review.RUN, input=str(path), input_sha256=digest(path), expected_ids=expected,
               results=str(work/"scored.jsonl"), shards=str(work/"shards.json"),
               min_score=0, max_score=10000)
    pub = work/"publish/reports/v1.2"
    docs = dict(study=dict(file=str(pub/"V12.md"), count="trim",
                required=["Sim V1.2","## 摘要","## 一、实验目的","## 二、整体结论","## 三、实验方法",
                          "## 四、实验结果","## 五、问题分析","## 六、下一步计划","单帧","多帧","物体级","线性引导",
                          "原 D","45 条验证","45 条盲测","MuJoCo","官方仿真","34,902","17,010",
                          "95%","V12_tables.md"], forbidden=["TODO","待填写","[占位]"]),
                appendix=dict(file=str(pub/"V12_tables.md"),
                required=["Sim V1.2","积木","水果","按钮","261270","261276","95%"],
                forbidden=["TODO","待填写"]))
    write(work/"cohort.json", dict(experiment=exp, documents=docs))
    review.contract(work)
    check(not fit.torch.cuda.is_initialized(), "unexpected GPU")


def probe(work):
    from control12 import main
    main(work, "blocks", SEEDS[0], True)
    write(work/"probe.json", dict(task="blocks", seed=SEEDS[0], baseline_matches=4))


def verify(work):
    import train12
    import stats12
    train12.audit(work)
    stats12.verify(work)


def science(work):
    import stats12
    stats12.science(work)


if __name__ == "__main__":
    methods = (preflight, pilot, probe, verify, science)
    {f.__name__: f for f in methods}[sys.argv[1]](Path(sys.argv[2]).resolve())
