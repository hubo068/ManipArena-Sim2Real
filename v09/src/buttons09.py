"""Evaluate brief, repeated and residual jaw offsets and recovery."""
from base09 import CFG, DATA, inputs, snapshot, record, feature, load, cache, save, digest
from base05 import scaler
from train05 import setup
from evaluate08 import predict
from buttons08 import combine
from gate09 import SCENARIOS, prepare, summarize, startup
import base07
import base08


def main():
    setup()
    meta, run = inputs(), snapshot()
    s = scaler(cache("buttons", "new_fit", meta))
    modes = ("dq", "mask_dq")
    models = [[load("buttons", seed, name, run) for name in modes] for seed in CFG["seeds"]]
    r = record("buttons", "gate")
    r["prior"] = {n: digest(base08.ROOT/"src"/(n+"08.py")) for n in ("evaluate", "buttons", "gate")}
    r["guard"] = digest(base07.ROOT/"src/button07.py")
    for d in CFG["subsets"]:
        z = cache("buttons", d, meta)
        rows = {"startup": startup(z)}
        for scenario in SCENARIOS:
            v, info = prepare(z, scenario)
            x = [feature(v, s, "buttons", m) for m in modes]
            rows[scenario] = combine([
                summarize(z, info, *[predict(m, a, s) for m, a in zip(pair, x)])
                for pair in models])
            print(d, scenario, rows[scenario]["smooth"]["post_xyz"])
        r["sets"][d] = rows
    save(DATA/"buttons.json", r)


if __name__ == "__main__":
    main()
