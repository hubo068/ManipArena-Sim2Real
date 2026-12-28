"""Read authored USD parameters offline without creating a simulation."""
from pxr import Usd, UsdGeom
from common import MAIN,save,sha
usd=MAIN/'runtime/isaac04/sim/assets/bimanual_robot/bimanual_robot_H.usd'
stage=Usd.Stage.Open(str(usd), load=Usd.Stage.LoadNone)
result={"file":str(usd),"sha256":sha(usd),"usd":Usd.GetVersion(),"metersPerUnit":UsdGeom.GetStageMetersPerUnit(stage),"cameras":{}}
for p in stage.Traverse():
    if not p.IsA(UsdGeom.Camera): continue
    vals={a.GetName():str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValueOpinion()}
    vals['parent']=str(p.GetParent().GetPath())
    vals['local_to_parent_row_vectors']=str(UsdGeom.Xformable(p).GetLocalTransformation())
    vals['parent_to_parent_parent_row_vectors']=str(UsdGeom.Xformable(p.GetParent()).GetLocalTransformation())
    vals['appliedSchemas']=p.GetMetadata('apiSchemas').GetAppliedItems() if p.GetMetadata('apiSchemas') else []
    result['cameras'][str(p.GetPath())]=vals
    print(p.GetPath(),vals)
assert len(result["cameras"])>=2
save("usd.json",result)
