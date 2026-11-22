"""Native authored hand-model consistency, not dynamic collision verification."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics

p=argparse.ArgumentParser();p.add_argument('--packages',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[];reference={}
for number in range(454,501):
    bundle=a.packages/str(number)/'input/motion_player/bundles'/f'arctic_source_{number}'
    inventory=json.loads((bundle/'checksums.json').read_text())['files']
    for item in inventory:
        file=(bundle/item['path']).resolve();assert file.is_relative_to(bundle.resolve())
        assert file.stat().st_size==item['bytes'] and sha(file)==item['sha256']
    meta=json.loads((bundle/'sample.json').read_text());stage=Usd.Stage.Open(str(bundle/'scene.usdc'))
    assert stage and not stage.GetCompositionErrors()
    hands={}
    for side in ('left','right'):
        entries=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/'+side)):
            if not prim.IsA(UsdGeom.Mesh):continue
            mesh=UsdGeom.Mesh(prim);is_collision=prim.HasAPI(UsdPhysics.CollisionAPI)
            content=hashlib.sha256()
            for attr in (mesh.GetPointsAttr(),mesh.GetFaceVertexCountsAttr(),mesh.GetFaceVertexIndicesAttr()):
                value=np.asarray(attr.Get());assert len(attr.GetTimeSamples())==0
                content.update(str(value.dtype).encode());content.update(str(value.shape).encode());content.update(value.tobytes())
            assert not mesh.GetOrderedXformOps(),'Review extra geometry transforms explicitly'
            enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() if is_collision else None
            approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if is_collision else None
            if is_collision:
                assert enabled is True and approximation=='convexHull'
            entries.append(dict(path=str(prim.GetPath()).removeprefix('/World/'+side+'/'),
                geometry_sha256=content.hexdigest(),is_collision=is_collision,
                collision_enabled=enabled,collision_approximation=approximation))
        entries.sort(key=lambda r:r['path']);assert entries
        digest=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
        reference.setdefault(side,digest);assert reference[side]==digest,f'{number} {side} differs from the cohort hand model'
        hands[side]=dict(asset_set_sha256=digest,meshes=len(entries),
            authored_enabled_collision_meshes=sum(r['is_collision'] for r in entries))
    rows.append(dict(id=number,sample_id=meta['sample_id'],native_scene_sha256=sha(bundle/'scene.usdc'),hands=hands,
        evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}'))
report=dict(schema='native_sharpa_hand_asset_consistency_v1',
    status='PASS_ALL47_SAME_AUTHORED_HAND_MESHES_AND_ENABLED_COLLIDERS',
    count=len(rows),source_motion_or_scene_modified=False,full_task_acceptances=0,
    scope='Compare embedded native-package hand mesh topology/vertices, collider flags and convex-hull mode; body poses intentionally excluded',
    limitations=['Native kinematic USD is not the initialized physical scene',
        'No dynamic collision, force, collision-cooking, tracking or grasp verification',
        'This does not prove identity/persona behavior or task success'],
    script_sha256=sha(Path(__file__)),samples=rows)
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(dict(status=report['status'],count=len(rows),hands=rows[0]['hands'],task_acceptances=0)))
