"""Check the released USD kinematics on aligned cached fruit observations."""
from base07 import DATA, inputs, digest, save
from base05 import cache
from coords03 import geometry, DATA as source
from pose07 import audit
from evaluate07 import record


def main():
    meta = inputs()
    chains = geometry()
    r = record(["kinematics07.py", "pose07.py"])
    r["geometry"] = digest(source/"geometry.json")
    stats = audit(*(cache("fruit", k, meta) for k in
                  ("new_fit", "real_fit", "new_check", "real_check")), chains)
    r["sets"] = stats
    save(DATA/"kinematics.json", r)
    print("FK checked", stats["samples"], stats["sim"]["aligned"], stats["real"]["aligned"])


if __name__ == "__main__":
    main()
