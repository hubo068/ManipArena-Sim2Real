"""Fixed terminal fits. Only simulation training windows enter this stage."""
import hashlib
import time
import numpy as np
import torch
from base08 import (CFG, DATA, WEIGHTS, check, digest, save, conditions, inputs, key,
                    obs, scales, stamp)
from base05 import cache
from train05 import fit, plan, setup


def main():
    setup()
    meta = inputs()
    start = time.monotonic()
    run = dict(stamp=stamp(), models={}, software=dict(numpy=np.__version__, torch=str(torch.__version__)))
    for task in CFG["tasks"]:
        z = cache(task, "new_fit", meta)
        s = scales(z)
        y = torch.from_numpy((z["y"]-s["ym"])/s["ys"])
        for seed in CFG["seeds"]:
            order = plan(seed, len(y))
            h = hashlib.sha256(order.tobytes()).hexdigest()
            n = len(np.unique(order))
            initial = None
            for name in conditions(task):
                tag = key(task, seed, name)
                x = torch.from_numpy(obs(z, s, task, name))
                model, record = fit(x, y, torch.from_numpy(order), seed)
                if initial is None:
                    initial = record["initial"]
                check(record["initial"] == initial and record["parameters"] == 19832, "pair")
                path = WEIGHTS/(tag+".pt")
                tmp = path.with_suffix(".part")
                check(path.resolve() == path and tmp.resolve() == tmp, "linked weights")
                torch.save(model.state_dict(), tmp)
                tmp.replace(path)
                record.update(batches=h, distinct=n, file=digest(path))
                run["models"][tag] = record
                print(tag, round(record["loss"][-1], 6), round(time.monotonic()-start, 1), flush=True)
                del x
        del z, y
    check(len(run["models"]) == 49 and not torch.cuda.is_initialized(), "training plan")
    save(DATA/"training.json", run)
    print("OK", len(run["models"]), "fixed terminal fits on CPU")


if __name__ == "__main__":
    main()
