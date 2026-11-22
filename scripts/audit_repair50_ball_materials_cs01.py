from pathlib import Path
from pxr import Usd, UsdPhysics
import json

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019')
paths=[root/'physics607_lower_right_source/607/private_initial_scene.usdc',
       Path('/dev/shm/robobench_source_remaining18_20261017/sports_in_hand_v1/replay_balls/607/private_initial_scene.usdc')]
report=[]
for path in paths:
    stage=Usd.Stage.Open(str(path));materials=[];bindings=[]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            materials.append({'path':str(prim.GetPath()),'attributes':{str(x.GetName()):str(x.Get()) for x in prim.GetAttributes() if str(x.GetName()).startswith(('physics:','physxMaterial:'))}})
        if str(prim.GetPath()).startswith(('/World/Objects','/World/Floor')):
            for rel in prim.GetRelationships():
                if 'material:binding' in str(rel.GetName()):
                    targets=rel.GetTargets()
                    bindings.append({'path':str(prim.GetPath()),'relationship':str(rel.GetName()),
                                     'targets':[str(t) for t in targets],
                                     'all_targets_valid':all(bool(stage.GetPrimAtPath(t)) for t in targets)})
    report.append({'scene':str(path),'physics_materials':materials,'bindings':bindings})
(root/'ball_material_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
