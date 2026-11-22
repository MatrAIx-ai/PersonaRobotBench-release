"""Scene-only angular/linear predictive contacts for two dynamic task parts.

This is an explicit, unaccepted physics variant. Rest/contact offsets, masses,
colliders, poses, joints, motor settings, commands and source arrays stay intact.
No task tolerance is changed and no acceptance is inferred from enabling CCD.
"""
import argparse
import hashlib
import json
from pathlib import Path
try:
    from .translate_v2d_policy_object import same_layer_content
    from .v2d_arctic_policy_reference import verify_inputs,declare_binding
except ImportError:
    from translate_v2d_policy_object import same_layer_content
    from v2d_arctic_policy_reference import verify_inputs,declare_binding

REFERENCE='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/rigid_bodies.html#configure-continuous-collision-detection-on-a-rigid-body'


def adapt(scene,output,family):
    from pxr import Usd,UsdPhysics,Sdf
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    metadata=json.loads(scene.with_name('build.json').read_text());verify_inputs(metadata,family)
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent scene hash differs')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());layer=stage.GetRootLayer()
    if any(p.IsA(UsdPhysics.Scene) and p.GetAttribute('physxScene:enableDirectGPUAPI').Get() is True for p in stage.Traverse()):
        raise ValueError('Speculative CCD unsupported in Direct GPU API mode')
    before=Sdf.Layer.CreateAnonymous();before.TransferContent(layer);changes=[]
    for path in ('/World/object/bottom','/World/object/top'):
        prim=stage.GetPrimAtPath(path)
        if (not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True):
            raise ValueError('Exactly two dynamic task bodies required')
        schemas=prim.GetMetadata('apiSchemas')
        if not schemas or 'PhysxRigidBodyAPI' not in schemas.GetAppliedItems():raise ValueError('Existing PhysxRigidBodyAPI required')
        name='physxRigidBody:enableSpeculativeCCD';attr=prim.GetAttribute(name)
        previous=attr.Get() if attr else None;authored=bool(attr and attr.HasAuthoredValueOpinion())
        prim.CreateAttribute(name,Sdf.ValueTypeNames.Bool).Set(True)
        changes.append({'path':path,'attribute':name,'previous':previous,'previously_authored':authored,'new':True})
    for row in changes:
        p=stage.GetPrimAtPath(row['path'])
        if row['previously_authored']:p.GetAttribute(row['attribute']).Set(row['previous'])
        else:p.RemoveProperty(row['attribute'])
    if not same_layer_content(before,layer):raise ValueError('Change outside the two CCD attributes')
    for row in changes:stage.GetPrimAtPath(row['path']).CreateAttribute(row['attribute'],Sdf.ValueTypeNames.Bool).Set(True)
    output.mkdir(parents=True,exist_ok=False);target=output/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent scene changed during adaptation')
    metadata.update(status='EXPLICIT_SPECULATIVE_CCD_VARIANT_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
        output_scene_sha256=sha(target),speculative_ccd_changes=changes,ccd_reference=REFERENCE,
        only_two_speculative_ccd_attributes_changed=True,rest_and_contact_offsets_unchanged=True,
        geometry_pose_mass_inertia_joints_motors_unchanged=True,source_motion_modified=False,original_motion_modified=False,
        policy_binding_status='UNACCEPTED_PHYSICS_EXPERIMENT')
    (output/'build.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (output/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,family),indent=2)+'\n')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--family',choices=('laptop','box','ketchup','capsulemachine'),required=True)
    a=p.parse_args();r=adapt(a.scene,a.output,a.family)
    print(json.dumps({'status':r['status'],'changed_attributes':len(r['speculative_ccd_changes']),'scene_sha256':r['output_scene_sha256']}))
