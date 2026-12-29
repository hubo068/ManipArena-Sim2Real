"""Fixed terminal fits. Only simulation training windows enter this stage."""
import time
import numpy as np
import torch
from base09 import (CFG, DATA, WEIGHTS, check, digest, save, inputs, tag, feature,
                    stamp, batch_hash, order_for, cache)
from base05 import scaler
from sampler09 import cells, stats
from coords03 import geometry
from train05 import fit, plan, setup


def main():
    setup()
    meta = inputs()
    start = time.monotonic()
    run = dict(stamp=stamp(), models={}, software=dict(numpy=np.__version__, torch=str(torch.__version__)))
    for task in CFG["tasks"]:
        z = cache(task, "new_fit", meta)
        s = scaler(z)
        desc = cells(z, geometry()['right_arm'], CFG) if task == 'fruit' else None
        y = torch.from_numpy((z["y"]-s["ym"])/s["ys"])
        for seed in CFG["seeds"]:
            uniform = plan(seed, len(y))
            initial = None
            for name in CFG["tasks"][task]:
                order = order_for(uniform, seed, name, desc)
                h = batch_hash(order)
                n = len(np.unique(order))
                label = tag(task, seed, name)
                x = torch.from_numpy(feature(z, s, task, name))
                model, record = fit(x, y, torch.from_numpy(order), seed)
                if initial is None:
                    initial = record["initial"]
                check(record["initial"] == initial and record["parameters"] == 19832, "pair")
                path = WEIGHTS/(label+".pt")
                tmp = path.with_suffix(".part")
                check(path.resolve() == path and tmp.resolve() == tmp, "linked weights")
                torch.save(model.state_dict(), tmp)
                tmp.replace(path)
                record.update(batches=h, distinct=n, file=digest(path))
                run["models"][label] = record
                if desc is not None:
                    record["sampling"] = stats(order, desc)
                print(label, round(record["loss"][-1], 6), round(time.monotonic()-start, 1), flush=True)
                del x
        del z, y
    check(len(run["models"]) == 63 and not torch.cuda.is_initialized(), "training plan")
    save(DATA/"training.json", run)
    print("OK", len(run["models"]), "fixed terminal fits on CPU")


if __name__ == "__main__":
    main()
