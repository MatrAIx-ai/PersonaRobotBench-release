"""CPU relocation audit of delivered native packages; no local simulation."""
from pathlib import Path
import argparse, json
import numpy as np
from pxr import Sdf, UsdUtils, UsdPhysics
from standalone_motion_reader import compose_sample, sha

p=argparse.ArgumentParser();p.add_argument('--delivery',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
receipt=json.loads((a.delivery/'local_readback_verification.json').read_text(encoding='utf-8'))
assert receipt['status']=='PRIVATE_ARCHIVE_AND_UNPACKED_MEMBERS_HASH_VERIFIED'
acceptance=json.loads((a.delivery/'evidence/arctic47_replay_acceptance_v1.json').read_text(encoding='utf-8'))
proofs={x['id']:x for x in acceptance['samples']};assert set(proofs)==set(range(454,501))
rows=[]
for n in range(454,501):
    package=a.delivery/str(n)/'input';index=json.loads((package/'motion_player/index.json').read_text(encoding='utf-8'))
    sample,=index['samples'];assert sample['number']==n
    bundle=package/'motion_player/bundles'/sample['playback']['bundle']
    stage,meta,source=compose_sample(bundle,sample['key'])
    assert not stage.GetCompositionErrors()
    assert meta['scope']=='KINEMATIC_SOURCE_MORPHOLOGY_AND_OBJECT_REVIEW_ONLY'
    assert meta['sample_id']==proofs[n]['sample_id'] and meta['user_id']==proofs[n]['user_id']
    assert meta['frames']==proofs[n]['frames']
    assert np.array_equal(source['target_times_seconds'],np.arange(meta['frames'],dtype=np.float64)/meta['fps'])
    scene=bundle/meta['animated_scene']
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene.resolve())))
    assert not assets and not unresolved
    assert all(Path(layer.realPath).resolve()==scene.resolve() for layer in layers if layer.realPath)
    collisions=[prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert collisions and all(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False for prim in collisions)
    rows.append(dict(id=n,status='PASS_LOCAL_RELOCATION_STATIC_AUDIT',sample_id=meta['sample_id'],
        frames=meta['frames'],motion_sha256=sha(bundle/meta['motion']),collision_prims=len(collisions),
        scene_dependencies_resolved=True,evidence_link=proofs[n]['evidence_link'],
        local_isaac_runtime_verified=False,complete_task_acceptance=False))
report=dict(status='PASS_ALL_47_LOCAL_PRIVATE_NATIVE_PACKAGE_RELOCATION_AUDITS',samples=rows,
    scope='CPU inventory, nominal clocks, identity, USD dependency and enabled-collider checks; not local Isaac execution or G1/physical/persona/Astra success',
    source_arrays_or_timestamps_modified=False,complete_benchmark_acceptance=False)
with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
print(report['status'],len(rows))
