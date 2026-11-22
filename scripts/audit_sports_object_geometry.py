"""Check scorer geometry against actual composed USD, using CPU only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from configure_sports_object_criteria import configs
ROOT=Path(__file__).resolve().parents[1]
report=dict(status='PASS',groups=[])
for group in configs():
    folder=ROOT/'motion_player/task_models/groups'/group
    config=json.loads((folder/'object_success.json').read_text())
    spec=json.loads((folder/'scene.json').read_text())
    stage=Usd.Stage.Open(str(folder/'initial.usda'));assert stage
    assert UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z'
    cache=UsdGeom.XformCache()
    row=dict(task_group=group,scene_sha256=hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest(),
             config_sha256=hashlib.sha256((folder/'object_success.json').read_bytes()).hexdigest(),objects={})
    for name in config['objects']:
        prim=stage.GetPrimAtPath(spec['objects'][name]['path'])
        assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
        mass=float(UsdPhysics.MassAPI(prim).GetMassAttr().Get());assert mass>0
        colliders=[p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()!=False]
        assert colliders
        row['objects'][name]=dict(mass_kg=mass,colliders=len(colliders),dynamic=True)
    if group in ['shoot_at_basket','bounce_ball']:
        ball=UsdGeom.Sphere(stage.GetPrimAtPath('/World/Objects/basketball/Ball'))
        assert abs(float(ball.GetRadiusAttr().Get())-config['ball_radius_m'])<1e-8
    if group=='shoot_at_basket':
        centers=[];radii=[]
        for i in range(32):
            prim=stage.GetPrimAtPath(f'/World/Supports/basketball_goal/Rim{i}')
            centers.append(np.asarray(cache.GetLocalToWorldTransform(prim).ExtractTranslation()))
            radii.append(float(UsdGeom.Cylinder(prim).GetRadiusAttr().Get()))
        centers=np.asarray(centers);center=centers.mean(axis=0)
        assert np.allclose(center,config['hoop_center_m'],atol=1e-6)
        actual_inner=float((np.linalg.norm(centers[:,:2]-center[:2],axis=1)-radii).min())
        assert config['hoop_inner_radius_m']-config['rim_margin_m']<=actual_inner
        row.update(hoop_center_m=center.tolist(),minimum_polygonal_rim_inner_radius_m=actual_inner,
                   scoring_inner_radius_with_margin_m=config['hoop_inner_radius_m']-config['rim_margin_m'])
    if group=='tennis_bat_swing':
        grip=stage.GetPrimAtPath('/World/Objects/tennis_racket/Grip')
        assert grip.HasAPI(UsdPhysics.CollisionAPI)
        strings=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects/tennis_racket')) if p.GetName().startswith('String')]
        assert strings and all(not p.HasAPI(UsdPhysics.CollisionAPI) for p in strings)
        row['strings']='visual only; swing criterion does not require ball hit'
    report['groups'].append(row)
out=ROOT/'reports/sports_object_criteria';out.mkdir(parents=True,exist_ok=True)
(out/'geometry_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('SPORT_GEOMETRY_PASS',len(report['groups']))
