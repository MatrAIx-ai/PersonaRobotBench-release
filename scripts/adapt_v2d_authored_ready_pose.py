"""Author only an initial arm pose from an opt-in engineering reference.

This is a separate policy-scene initialization, never human motion replay,
trajectory replacement, retiming, source similarity or persona success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from v2d_arctic_policy_reference import verify_inputs,declare_binding


def is_arm_joint(name):
    return name.startswith(('left_','right_')) and any(part in name for part in ('shoulder','elbow','wrist'))


def adapt(scene,reference,phase,output,family):
    from pxr import Usd,UsdPhysics,Sdf
    from interaction_geometry import joint_graph,forward_kinematics,author_pose
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    scene=Path(scene).resolve(strict=True);reference=Path(reference).resolve(strict=True)
    build=json.loads((scene.parent/'build.json').read_text());verify_inputs(build,family)
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Unbound input scene')
    report=json.loads((reference/'episode.json').read_text())
    if (report.get('status')!='MEASURED_AUXILIARY_CONTROL' or report.get('model_calls')!=0 or
        report.get('original_motion_loaded') is not False or report.get('source_replay') is not False or report.get('object_family')!=family):
        raise ValueError('Only an explicitly authored same-family engineering reference is allowed')
    trace=reference/'measured_state.npz'
    if sha(trace)!=report['trace_sha256'] or sha(reference/'asset_scene.usdc')!=report['asset_scene_sha256']:raise ValueError('Reference binding differs')
    selected=next(p for p in report['phases'] if p['name']==phase);time=float(selected['end_s'])
    with np.load(trace,allow_pickle=False) as z:
        times=z['time_s'];index=int(np.argmin(abs(times-time)));names=z['joint_names'].tolist()
        if abs(times[index]-time)>1/240+1e-7 or names!=report['joint_names']:raise ValueError('Reference frame/joint order differs')
        values=dict(zip(names,z['commanded_joint_position_rad'][index].tolist()));chosen_time=float(times[index])
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());robot=stage.GetPrimAtPath('/World/Robot')
    joints=[p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints)!=43 or {p.GetName() for p in joints}!=set(names):raise ValueError('Complete matching43joint G1 required')
    root,graph=joint_graph(stage);q={p.GetName():float(np.deg2rad(UsdPhysics.DriveAPI.Get(p,'angular').GetTargetPositionAttr().Get() or 0.)) for p in joints}
    arm_joints=[p for p in joints if is_arm_joint(p.GetName())]
    if len(arm_joints)!=14:raise ValueError('Expected fourteen arm joints, excluding fingers/legs/waist')
    paths={b for a,b,name,*_ in graph if name.startswith(('left_','right_')) and any(part in name for part in ('shoulder','elbow','wrist','hand'))}
    allowed={str(p.GetPath())+'.'+name for p in arm_joints for name in ('drive:angular:physics:targetPosition','state:angular:physics:position')}
    allowed|={path+'.'+name for path in paths for name in ('xformOpOrder','xformOp:transform')}
    frozen={str(a.GetPath()):a.Get() for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetPath()) not in allowed}
    for p in arm_joints:
        value=float(values[p.GetName()]);bounds=np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()])
        if not np.isfinite(value) or not bounds[0]<=value<=bounds[1]:raise ValueError('Initial arm target outside physical bounds')
        q[p.GetName()]=value;UsdPhysics.DriveAPI.Get(p,'angular').CreateTargetPositionAttr(float(np.rad2deg(value)))
        p.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(value)))
    poses=forward_kinematics(root,graph,q);author_pose(stage,{p:m for p,m in poses.items() if p in paths})
    after={str(a.GetPath()):a.Get() for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetPath()) not in allowed}
    if frozen!=after:raise ValueError('Change beyond explicit initial arm targets/body transforms')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Parent scene changed')
    build.update(status='AUTHORED_READY_ARM_INITIALIZATION_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),
        ready_pose_adapter_sha256=sha(Path(__file__)),ready_pose_reference_trace_sha256=report['trace_sha256'],ready_pose_reference_phase=phase,
        ready_pose_reference_frame_index=index,ready_pose_reference_time_s=chosen_time,ready_pose_reference_kind='Independent authored engineering control; not human source motion',
        initial_arm_targets_rad={p.GetName():q[p.GetName()] for p in arm_joints},source_geometry_points_preserved=True,
        only_initial_object_transform_edited=False,only_initial_workstation_transforms_edited=False,only_initial_robot_arm_pose_edited=True,
        physics_properties_and_lower_body_targets_preserved=True,robot_subtree_unchanged_relative_to_parent=False,
        original_motion_modified=False,source_motion_modified=False,source_motion_used_as_controller=False,captured_query_initial_state_preserved=False)
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    (out/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,family),indent=2)+'\n')
    return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--phase',default='raise_clear_of_desk');p.add_argument('--family',choices=('laptop','ketchup','capsulemachine','box'),required=True)
    a=p.parse_args();r=adapt(a.scene,a.reference,a.phase,a.output,a.family)
    print(json.dumps({'status':r['status'],'scene_sha256':r['output_scene_sha256'],'arm_joint_count':len(r['initial_arm_targets_rad'])}))
