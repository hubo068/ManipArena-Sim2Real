"""Exploratory button-only fallback, after observing sustained offset failures."""
import numpy as np
from base07 import CFG, DATA, inputs, obs, scales, save, check, read, digest
from base05 import cache
from train05 import setup
from evaluate07 import record, snapshot, load
from buttons07 import score
from button07 import adapt, _LIMIT
from metrics05 import episode_mean


def use_mask(v):
    """Guard already delays a persistent change by one frame. No target required."""
    return np.max(np.abs(v["x"][:, [6, 13]]-v["start"]), axis=1) > _LIMIT


def main():
    setup()
    meta, run = inputs(), snapshot()
    s = scales(cache("buttons", "new_fit", meta))
    ref = read(DATA/"buttons.json")
    r = record(["fallback07.py", "buttons07.py", "button07.py", "evaluate07.py"])
    r["reference"] = digest(DATA/"buttons.json")
    nets = {m: [load("buttons", seed, m, run) for seed in CFG["seeds"]]
            for m in ("dq", "mask_dq")}
    for d in CFG["subsets"]:
        z = cache("buttons", d, meta)
        y = z["y"][:, 28:42].astype(float)
        lens = z["sizes"]
        rows = {}
        for tag in ("clean", "plus", "spike", "drop", "step"):
            v, diag = adapt(z, "guard", "initial" if tag == "plus" else tag, CFG["stress_amplitude"])
            gate = use_mask(v)
            errors = {}
            for m in nets:
                x = obs(v, s, "buttons", m)
                err = np.stack([score(model, x, s, y) for model in nets[m]]).T
                errors[m] = err
                check(abs(episode_mean(err, lens).mean()-
                          ref["sets"][d][tag]["guard"]["scores"][m]["mean"]) < 1e-7, "replay")
            # Both heads are frozen. Selection depends only on the current
            # inputs, so selecting their errors is equivalent for point scoring.
            selected = np.where(gate[:, None], errors["mask_dq"], errors["dq"])
            rows[tag] = dict(mean=episode_mean(selected, lens).mean(),
                             p95=np.percentile(selected, 95, axis=0).mean(),
                             pct=100*gate.mean(), n=int(gate.sum()))
        r["sets"][d] = rows
        print("fallback", d, rows["clean"], rows["step"])
    save(DATA/"fallback.json", r)


if __name__ == "__main__":
    main()
