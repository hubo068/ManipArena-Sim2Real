"""Counterfactual input faults, frozen D and jaw-masked D heads."""
import numpy as np
from base08 import CFG, DATA, inputs, save, check, obs, scales, digest
from base05 import cache
from train05 import setup
from evaluate08 import record, snapshot, load, predict
from gate08 import prepare, summarize
import base07

SCENARIOS = ("clean", "spike", "step", "chatter", "burst")


def combine(rows):
    result = {}
    for name in rows[0]:
        group = [r[name] for r in rows]
        rec = {}
        for k, v in group[0].items():
            vals = [x[k] for x in group]
            if v is None:
                check(all(x is None for x in vals), "denominator changed")
                rec[k] = None
            elif isinstance(v, int):
                check(len(set(vals)) == 1, "count changed")
                rec[k] = v
            else:
                rec[k] = float(np.mean(vals))
        rec["seeds"] = [r["mean"] for r in group]
        result[name] = rec
    return result


def main():
    setup()
    meta, run = inputs(), snapshot()
    check(CFG["stress_amplitude"] == .1 and CFG["jaw_threshold"] == .25, "stress")
    s = scales(cache("buttons", "new_fit", meta))
    modes = ("dq", "mask_dq")
    models = [[load("buttons", seed, name, run) for name in modes] for seed in CFG["seeds"]]
    r = record(["buttons08.py", "evaluate08.py", "gate08.py"])
    r["guard"] = digest(base07.ROOT/"src/button07.py")
    for d in CFG["subsets"]:
        z = cache("buttons", d, meta)
        rows = {}
        for scenario in SCENARIOS:
            v, info = prepare(z, scenario)
            x = [obs(v, s, "buttons", m) for m in modes]
            rows[scenario] = combine([
                summarize(z, info, *[predict(m, a, s) for m, a in zip(pair, x)])
                for pair in models])
            print(d, scenario, rows[scenario]["smooth"]["mean"])
        r["sets"][d] = rows
    save(DATA/"buttons.json", r)


if __name__ == "__main__":
    main()
