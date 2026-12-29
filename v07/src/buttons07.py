"""Frozen button heads, causal initial references and synthetic input faults."""
import numpy as np
from base07 import CFG, DATA, check, inputs, obs, scales, save
from base05 import cache
from train05 import setup
from evaluate07 import record, snapshot, load, predict
from metrics05 import episode_mean
from button07 import adapt


def score(m, x, s, y):
    p = predict(m, x, s)[:, 28:42].astype(float)
    diff = (p-y).reshape(-1, 2, 7)
    return 1000*np.linalg.norm(diff[:, :, :3], axis=2).max(1)


def analyze(z, s, nets):
    level = CFG["stress_amplitude"]
    cases = [("clean", "clean", 0.), ("bias", "bias", level),
             ("minus", "initial", -level), ("plus", "initial", level),
             ("spike", "spike", level), ("step", "step", level), ("drop", "drop", level)]
    y = z["y"][:, 28:42].astype(float)
    pos = np.arange(len(y)) - np.repeat(np.cumsum(z["sizes"])-z["sizes"], z["sizes"])+2
    hit = pos % 20 == 10
    windows = hit | (pos % 20 == 11)
    out = {}
    for tag, fault, amount in cases:
        out[tag] = {}
        for method in ("first", "median", "guard"):
            if tag == "drop" and method != "guard":
                continue
            v, diag = adapt(z, method, fault, amount)
            if tag == "clean" and method == "first":
                check(np.array_equal(v["x"], z["x"]) and np.array_equal(v["start"], z["start"]),
                      "reconstruction drift")
            row = dict(stats=diag, scores={})
            for name, models in nets.items():
                if name == "mask_dq" and method == "median":
                    continue
                x = obs(v, s, "buttons", name)
                e = np.stack([score(m, x, s, y) for m in models])
                vals = episode_mean(e.T, z["sizes"]).mean(0)
                row["scores"][name] = dict(mean=vals.mean(), seeds=vals,
                    p95=np.percentile(e, 95, axis=1).mean(), event=e[:, windows].mean())
            out[tag][method] = row
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    s = scales(cache("buttons", "new_fit", meta))
    nets = {m: [load("buttons", seed, m, run) for seed in CFG["seeds"]]
            for m in ("ee", "dq", "mask_dq")}
    r = record(["buttons07.py", "button07.py", "evaluate07.py"])
    for d in CFG["subsets"]:
        r["sets"][d] = analyze(cache("buttons", d, meta), s, nets)
        print("OK button fault replay", d, flush=True)
    save(DATA/"buttons.json", r)


if __name__ == "__main__":
    main()
