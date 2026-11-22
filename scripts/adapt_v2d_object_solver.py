"""Explicit object-articulation solver convergence,not a task threshold edit."""
import argparse,hashlib,json
from pathlib import Path
try:
    from .translate_v2d_policy_object import same_layer_content
    from .v2d_arctic_policy_reference import verify_inputs,declare_binding
except ImportError:
    from translate_v2d_policy_object import same_layer_content
    from v2d_arctic_policy_reference import verify_inputs,declare_binding


def adapt(scene,output,family,position_iterations=128,velocity_iterations=8):
    from pxr import Usd,UsdPhysics,Sdf
    if (type(position_iterations) is not int or type(velocity_iterations) is not int
        or not 1<=position_iterations<=255 or not 0<=velocity_iterations<=255):
        raise ValueError('Object articulation solver counts must be integers in schema ranges')
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    metadata=json.loads(scene.with_name('build.json').read_text());verify_inputs(metadata,family)
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent scene hash differs')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());layer=stage.GetRootLayer();root=stage.GetPrimAtPath('/World/object/bottom')
    if not root or not root.HasAPI(UsdPhysics.ArticulationRootAPI):raise ValueError('Expected floating two-part object articulation')
    schemas=root.GetMetadata('apiSchemas')
    if not schemas or 'PhysxArticulationAPI' not in schemas.GetAppliedItems():raise ValueError('Existing PhysxArticulationAPI required')
    before=Sdf.Layer.CreateAnonymous();before.TransferContent(layer);changes=[]
    for name,value in [('physxArticulation:solverPositionIterationCount',position_iterations),('physxArticulation:solverVelocityIterationCount',velocity_iterations)]:
        attr=root.GetAttribute(name);previous=attr.Get() if attr else None;authored=bool(attr and attr.HasAuthoredValueOpinion())
        changes.append({'path':str(root.GetPath()),'attribute':name,'previous':previous,'previously_authored':authored,'new':value})
        root.CreateAttribute(name,Sdf.ValueTypeNames.Int).Set(value)
    for r in changes:
        if r['previously_authored']:root.GetAttribute(r['attribute']).Set(r['previous'])
        else:root.RemoveProperty(r['attribute'])
    if not same_layer_content(before,layer):raise ValueError('Change beyond two object solver counts')
    for r in changes:root.CreateAttribute(r['attribute'],Sdf.ValueTypeNames.Int).Set(r['new'])
    output.mkdir(parents=True,exist_ok=False);target=output/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent changed during adaptation')
    metadata.update(status='EXPLICIT_OBJECT_SOLVER_VARIANT_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
        output_scene_sha256=sha(target),object_solver_changes=changes,only_object_articulation_solver_counts_changed=True,
        object_geometry_pose_mass_contact_offsets_and_robot_unchanged=True,source_motion_modified=False,original_motion_modified=False,
        policy_binding_status='UNACCEPTED_NUMERICAL_CONVERGENCE_EXPERIMENT')
    (output/'build.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (output/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,family),indent=2)+'\n')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','output','family'):p.add_argument('--'+name,type=Path if name!='family' else str,required=True)
    p.add_argument('--position-iterations',type=int,default=128);p.add_argument('--velocity-iterations',type=int,default=8)
    a=p.parse_args();r=adapt(a.scene,a.output,a.family,a.position_iterations,a.velocity_iterations)
    print(json.dumps({'status':r['status'],'scene_sha256':r['output_scene_sha256']}))
