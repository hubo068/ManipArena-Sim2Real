"""Read the fixed H-arm asset offline. Do not instantiate a simulator."""
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
from common import MAIN, check, sha

ROOT = Path(__file__).resolve().parents[1]
asset = MAIN / "runtime/isaac04/sim/assets/bimanual_robot/bimanual_robot_H.usd"
digest = sha(asset)
check(digest == json.loads((ROOT / "configs/v03.json").read_text())["usd_sha256"], "USD revision")
stage = Usd.Stage.Open(str(asset), load=Usd.Stage.LoadNone)
check(UsdGeom.GetStageMetersPerUnit(stage) == 1., "unexpected scale")
chains = {}
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.Joint):
        continue
    j = UsdPhysics.Joint(prim)
    parent, child = [r.GetTargets()[0].name for r in (j.GetBody0Rel(), j.GetBody1Rel())]
    check(child not in chains, "multiple incoming joints")
    def anchor(pos, rot):
        q = rot.Get()
        return [list(pos.Get()), [*q.GetImaginary(), q.GetReal()]]
    chains[child] = dict(parent=parent, name=prim.GetName(), kind=prim.GetTypeName(),
                         axis=prim.GetAttribute("physics:axis").Get(),
                         a=anchor(j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                         b=anchor(j.GetLocalPos1Attr(), j.GetLocalRot1Attr()))
out = {"asset": digest, "chains": {}}
for side in ("left", "right"):
    base = side + "_arm_gripper_base_link"
    for name, start, end in (("arm", "base", base), ("camera", base, side + "_arm_gripper_camera_color_frame")):
        refs = []
        while end != start:
            step = chains[end]
            refs.append(step)
            end = step["parent"]
            check(len(refs) <= 12, "cycle")
        out["chains"][side + "_" + name] = refs[::-1]
        print(side, name, [j["name"] for j in reversed(refs)])
target = ROOT / "data/geometry.json"
tmp = target.with_suffix(".part")
tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
tmp.replace(target)
