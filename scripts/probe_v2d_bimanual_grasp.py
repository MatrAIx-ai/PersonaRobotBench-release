"""Opt-in authored engineering control on the unchanged G1/source-CAD fixture.

Not source replay, a model episode, persona success, or an original-motion
replacement. Only rate-limited joint position targets are applied in physics.
The separate open control follows the same transport with palms kept clear.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
import v2d_laptop_episode as core
from v2d_arctic_policy_checker import contract_for,score_trace
from v2d_arctic_policy_reference import verify_inputs,family_for,GRAB_IDS,expected_action
from persona_bridge.astra import atomic_json


def control_identity(number):
    if number not in GRAB_IDS:raise ValueError('This control does not perform articulation operation; grab IDs only')
    return family_for(number),expected_action(number)


def palm_spreads(half_width):
    """Keep approach/release outside the measured object for every family."""
    if not np.isfinite(half_width) or half_width<=0:
        raise ValueError('Finite positive object half-width required')
    return {'open':max(.16,float(half_width)+.065),
            'closed':float(half_width)+.018}


def retry_control_palm(solver,stage,positions,side,point,rotation,graph_data,home):
    """Retry a numerical local minimum; never relax the25 mm pose guard."""
    best,error=solver(stage,dict(positions),side,point,rotation,graph_data=graph_data)
    if error['position_m']<=.025:return best,error
    candidates=[(best,error)]
    for elbow in (None,-.4,.4,1.2):
        seed=dict(positions)
        for name,value in home.items():
            if name.startswith(side+'_') and any(x in name for x in ('shoulder','elbow','wrist')):seed[name]=value
        if elbow is not None:seed[side+'_elbow_joint']=elbow
        result,err=solver(stage,seed,side,point,rotation,graph_data=graph_data);candidates.append((result,err))
    feasible=[x for x in candidates if x[1]['position_m']<=.025]
    best,error=min(feasible or candidates,key=lambda x:40*x[1]['position_m']+2*x[1]['rotation_rad'])
    return best,{**error,'ik_retry_seeds_tested':4}


def execute(c,report,save,control):
    from interaction_geometry import joint_graph,forward_kinematics,palm_ik
    from pxr import Usd,UsdPhysics
    core.reset(c);core.initial_placement_gate(c);c['initial_gate_passed']=True
    if c.get('ankle_controller','imu') in ('posture_pd','contact_aware_imu'):
        from v2d_robot_com_balance import install
        gated=c['ankle_controller']=='contact_aware_imu'
        report['controller_adapter'],c['finish_controller_adapter']=install(core,c,0.,imu_sign=1. if gated else 0.,hand_support_gate=gated)
    kps,kds=c['robot'].get_gains();kps=np.asarray(kps).copy();kds=np.asarray(kds).copy();updated=kds.copy()
    for i,n in enumerate(c['names']):
        if 'hand_' in n:updated[0,i]=max(updated[0,i],c.get('finger_damping_min',0.))
    efforts=np.asarray(c['robot'].get_max_efforts()).copy();speeds=np.asarray(c['robot'].get_joint_max_velocities()).copy()
    if not np.array_equal(updated,kds):c['robot'].set_gains(kps=kps,kds=updated,save_to_usd=False)
    actual_kps,actual_kds=c['robot'].get_gains()
    assert np.array_equal(actual_kps,kps)
    assert np.array_equal(c['robot'].get_max_efforts(),efforts) and np.array_equal(c['robot'].get_joint_max_velocities(),speeds)
    adapter={'joint_names':c['names'],'runtime_stiffness_before':kps[0].tolist(),'runtime_damping_before':kds[0].tolist(),
             'runtime_damping_after':np.asarray(actual_kds)[0].tolist(),'effort_and_speed_caps_unchanged':True,
             'auxiliary_command_limit_margin_rad':c.get('joint_limit_margin',0.)}
    atomic_json(c['out']/'runtime_actuator_adapter.json',adapter);report['actuator_adapter_sha256']=core.sha(c['out']/'runtime_actuator_adapter.json');save()
    if c.get('prepare_margin_seconds',0.)>0:
        target=c['target'].copy();margin=c.get('joint_limit_margin',0.);start=c['time_s']
        for i,n in enumerate(c['names']):
            if 'hand_' in n:target[i]=np.clip(target[i],c['limits'][i,0]+margin,c['limits'][i,1]-margin)
        core.advance(c,c['prepare_margin_seconds'],target);core.advance(c,c['prepare_margin_seconds'],target)
        report['phases'].append({'name':'prepare_interior_hand_targets','start_s':start,'end_s':c['time_s']});save()
    if control=='idle':
        start=c['time_s'];target=c['target'].copy();margin=c.get('joint_limit_margin',0.)
        for i,n in enumerate(c['names']):
            if 'hand_' in n:target[i]=np.clip(target[i],c['limits'][i,0]+margin,c['limits'][i,1]-margin)
        core.advance(c,c['idle_seconds'],target)
        report['phases'].append({'name':'negative_no_manipulation','start_s':start,'end_s':c['time_s']});save();return
    graph=joint_graph(c['stage'])[1]
    # Planner-only bounds avoid the inward upper-arm branch with large shoulder
    # tracking error in control01. Self-contact causality is not yet measured.
    # This second stage never enters the physics world.
    physical_bounds={p.GetName():(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())
                     for p in Usd.PrimRange(c['stage'].GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
    planning=Usd.Stage.Open(c['stage'].Flatten())
    assert planning.GetRootLayer().identifier!=c['stage'].GetRootLayer().identifier
    planning.SetEditTarget(planning.GetSessionLayer())
    for prim in Usd.PrimRange(planning.GetPrimAtPath('/World/Robot')):
        if prim.GetName()=='left_shoulder_roll_joint':UsdPhysics.RevoluteJoint(prim).CreateLowerLimitAttr(2.)
        if prim.GetName()=='right_shoulder_roll_joint':UsdPhysics.RevoluteJoint(prim).CreateUpperLimitAttr(-2.)
    report['planner_only_shoulder_roll_bounds_deg']={'left_min':2.,'right_max':-2.}
    after={p.GetName():(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())
           for p in Usd.PrimRange(c['stage'].GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
    assert physical_bounds==after,'Planner altered the physical scene limits'
    report['physical_joint_limits_modified']=False
    report['physical_stage_joint_limits_rechecked_unchanged']=True
    row=c['trace'][-1]
    root=np.eye(4);root[:3,:3]=Rotation.from_quat(row['root_quaternion_wxyz'][[1,2,3,0]]).as_matrix();root[:3,3]=row['root_position_m']
    q=dict(zip(c['names'],row['joint_position_rad']))
    fk=forward_kinematics(root,graph,q)
    errors={}
    for side in ('left','right'):
        path=f'/World/Robot/{side}_hand/{side}_hand_palm_link'
        errors[side]=float(np.linalg.norm(fk[path][:3,3]-row['body_position_m'][c['body_paths'].index(path)]))
    report['fk_readback_position_error_m']=errors
    if max(errors.values())>.003:raise RuntimeError('FK and actual body readback mismatch')
    rot=Rotation.from_quat(row['object_quaternion_wxyz'][0][[1,2,3,0]])
    vertices=rot.apply(c['geometry']['object_0'])+row['object_position_m'][0]
    lo,hi=vertices.min(0),vertices.max(0);center=(lo+hi)/2
    report['initial_base_world_bounds_m']=[lo.tolist(),hi.tolist()]
    # Both palms face the machine's sides. Their local +X fingers point forward.
    orientation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    target=c['target'].copy();previous_points=None;previous_waist=0.;grip_bias=np.zeros(2)
    def fit(positions,side,point,rotation,root):
        if c.get('ik_retries'):
            return retry_control_palm(palm_ik,planning,positions,side,point,rotation,(root,graph),dict(zip(c['names'],c['home'])))
        return palm_ik(planning,positions,side,point,rotation,graph_data=(root,graph))
    def move(name,points,hand_close=False,minimum=1.,waist_yaw=0.):
        nonlocal target,previous_points,previous_waist
        row=c['trace'][-1];root=np.eye(4)
        root[:3,:3]=Rotation.from_quat(row['root_quaternion_wxyz'][[1,2,3,0]]).as_matrix();root[:3,3]=row['root_position_m']
        positions=dict(zip(c['names'],target));fit_errors={}
        positions['waist_yaw_joint']=waist_yaw
        hand_orientation=Rotation.from_euler('z',waist_yaw).as_matrix()@orientation
        for side,point in zip(('left','right'),points):
            positions,error=fit(positions,side,np.array(point),hand_orientation,root)
            fit_errors[side]=error
        nxt=np.array([positions[n] for n in c['names']])
        for i,n in enumerate(c['names']):
            if 'hand_' not in n:continue
            sign=-1. if n.startswith('left') else 1.
            value=(sign*.45 if ('index' in n or 'middle' in n) else -sign*.8) if hand_close else 0.
            if 'thumb_0_' in n:value=0.
            if not hand_close and name in ('release','open_fingers_before_retreat') and 'hand_thumb_1_joint' in n:
                value=sign*c.get('release_thumb_abduction_rad',0.)
            margin=c.get('joint_limit_margin',0.)
            nxt[i]=np.clip(value,c['limits'][i,0]+margin,c['limits'][i,1]-margin)
        rates=np.array([1. if 'hand_' in n else .4 for n in c['names']])
        seconds=float(np.ceil(max(minimum,float(np.max(np.abs(nxt-target)/rates)))*240)/240)
        phase={'name':name,'start_s':c['time_s'],'duration_s':seconds,'ik_errors':fit_errors,
               'palm_targets_world_m':points,'command_rate_max_rad_s':float(np.max(np.abs(nxt-target)/seconds))}
        report['phases'].append(phase);save()
        if max(v['position_m'] for v in fit_errors.values())>.025:raise RuntimeError('Unreachable palm waypoint '+name)
        cartesian_phase=name in ('lift','carry','place') or (c.get('cartesian_release',False) and name in ('release','open_fingers_before_retreat'))
        if c.get('cartesian_substeps') and previous_points is not None and cartesian_phase:
            start_points=np.array(previous_points);end_points=np.array(points)
            start_center=start_points.mean(0);end_center=end_points.mean(0)
            r0=Rotation.from_matrix(Rotation.from_euler('z',previous_waist).as_matrix()@orientation)
            r1=Rotation.from_matrix(hand_orientation);delta=(r0.inv()*r1).as_rotvec()
            offsets0=r0.inv().apply(start_points-start_center);offsets1=r1.inv().apply(end_points-end_center)
            steps=int(np.ceil(seconds/.05));phase['cartesian_substeps']=steps
            for step in range(1,steps+1):
                alpha=step/steps;rotation=r0*Rotation.from_rotvec(delta*alpha)
                desired=start_center+(end_center-start_center)*alpha+rotation.apply(offsets0+(offsets1-offsets0)*alpha)
                measured=c['trace'][-1];root[:3,:3]=Rotation.from_quat(measured['root_quaternion_wxyz'][[1,2,3,0]]).as_matrix();root[:3,3]=measured['root_position_m']
                if c.get('normal_force_feedback') and control=='clamp':
                    # Privileged expert-control experiment, not model input.
                    # Closing is limited to12mm; actuator gains/efforts and
                    # collision/penetration acceptance thresholds do not change.
                    grip_bias[:]=np.clip(grip_bias+.00025*(30.-measured['hand_force_N'][0])*(seconds/steps),-.004,.012)
                    desired+=rotation.apply([[0.,-grip_bias[0],0.],[0.,grip_bias[1],0.]])
                positions=dict(zip(c['names'],target));positions['waist_yaw_joint']=previous_waist+(waist_yaw-previous_waist)*alpha
                for side,point in zip(('left','right'),desired):
                    positions,error=fit(positions,side,point,rotation.as_matrix(),root)
                    if error['position_m']>.025:
                        phase['failed_cartesian_substep']={'step':step,'total_steps':steps,'side':side,
                            'requested_palm_position_m':np.asarray(point).tolist(),'ik_error':error,
                            'measured_root_position_m':root[:3,3].tolist(),'time_s':c['time_s']}
                        save();raise RuntimeError('Unreachable Cartesian substep '+name)
                next_target=np.array([positions[n] for n in c['names']])
                for i,n in enumerate(c['names']):
                    if 'hand_' in n:next_target[i]=nxt[i]
                duration=float(np.ceil(max(seconds/steps,float(np.max(np.abs(next_target-target)/rates)))*240)/240)
                core.advance(c,duration,next_target);target=next_target
            phase['actual_duration_s']=c['time_s']-phase['start_s']
            phase['contact_feedback_palm_bias_m']=grip_bias.tolist()
        else:
            core.advance(c,seconds,nxt);target=nxt
        previous_points=points;previous_waist=waist_yaw
        phase['end_s']=c['time_s']
        rp=c['trace'][-1]['root_quaternion_wxyz'];tilt=float(np.arccos(np.clip(Rotation.from_quat(rp[[1,2,3,0]]).as_matrix()[2,2],-1,1)))
        phase['root_tilt_rad']=tilt;save()
        measured=c['trace'][-1]
        phase['object_position_m']=measured['object_position_m'].tolist()
        phase['hand_force_N']=measured['hand_force_N'].tolist()
        phase['object_support_force_N']=measured['object_support_force_N'].tolist();save()
        normal,points,normals,distance,counts,starts=c['objects'].get_contact_force_data(dt=c.get('physics_dt',1/240))
        normal=np.asarray(normal).reshape(-1);points=np.asarray(points);normals=np.asarray(normals);distance=np.asarray(distance).reshape(-1)
        contacts=[]
        for part in range(2):
            for h,path in enumerate(c['hands']):
                start=int(starts[part,h]);end=start+int(counts[part,h])
                for k in range(start,end):
                    if abs(float(normal[k]))>c['contract']['contact_N']:
                        contacts.append({'part':part,'hand_link':path,'normal_force_N':float(normal[k]),
                                         'point_world_m':points[k].tolist(),'normal_world':normals[k].tolist(),'distance_m':float(distance[k])})
        c.setdefault('contact_snapshots',[]).append({'phase':name,'time_s':c['time_s'],'contacts':contacts})
        if tilt>c['contract']['root_tilt_rad']:raise RuntimeError('Stop unsafe leaning control at '+name)
    x,y,z=map(float,center);front=float(lo[1]-.025)
    width=float((hi[0]-lo[0])/2)
    spreads=palm_spreads(width);opened=spreads['open']
    report['authored_palm_half_spreads_m']=spreads
    if c.get('release_full_open'):
        report['authored_release_extra_half_spread_m']=spreads['open']-spreads['closed']
    save()
    def palms(spread,*,dx=0.,dy=0.,dz=0.,front_y=front,turn=0.):
        rotation=Rotation.from_euler('z',turn)
        return [(np.array([x+dx,y+dy,z+dz])+rotation.apply([sign*spread,front_y-y,0.])).tolist() for sign in (-1,1)]
    if c.get('safe_approach'):
        # Independent expert approach: raise/retract before crossing the desk
        # apron. Initial palm rotations are measured separately for each hand.
        initial=c['trace'][-1];starts=[];rotations=[]
        for side in ('left','right'):
            idx=c['body_paths'].index(f'/World/Robot/{side}_hand/{side}_hand_palm_link')
            starts.append(initial['body_position_m'][idx].copy())
            rotations.append(Rotation.from_quat(initial['body_quaternion_wxyz'][idx][[1,2,3,0]]))
        goal_rotation=Rotation.from_matrix(orientation);begin=c['time_s'];worst=0.
        rates=np.array([1. if 'hand_' in n else .4 for n in c['names']])
        for step in range(1,21):
            u=step/20;measured=c['trace'][-1];root=np.eye(4)
            root[:3,:3]=Rotation.from_quat(measured['root_quaternion_wxyz'][[1,2,3,0]]).as_matrix();root[:3,3]=measured['root_position_m']
            positions=dict(zip(c['names'],target))
            for j,side in enumerate(('left','right')):
                point=starts[j]+np.array([0.,-.03*u,(z+.16-starts[j][2])*u])
                rotation=rotations[j]*Rotation.from_rotvec((rotations[j].inv()*goal_rotation).as_rotvec()*u)
                positions,error=palm_ik(planning,positions,side,point,rotation.as_matrix(),graph_data=(root,graph))
                worst=max(worst,error['position_m'])
                if error['position_m']>.025:raise RuntimeError('Unreachable safe-approach palm')
            nxt=np.array([positions[n] for n in c['names']])
            seconds=float(np.ceil(max(.1,float(np.max(abs(nxt-target)/rates)))*240)/240)
            core.advance(c,seconds,nxt);target=nxt
            rq=c['trace'][-1]['root_quaternion_wxyz']
            if np.arccos(np.clip(Rotation.from_quat(rq[[1,2,3,0]]).as_matrix()[2,2],-1,1))>c['contract']['root_tilt_rad']:
                raise RuntimeError('Stop unsafe safe-approach leaning')
        report['phases'].append({'name':'pre_raise_behind_desk','start_s':begin,'end_s':c['time_s'],
            'maximum_position_ik_error_m':worst,'source_motion_loaded':False});save()
    move('raise_clear_of_desk',palms(max(.19,opened+.03),dz=.16,front_y=-.49))
    move('approach_above',palms(opened,dz=.16))
    move('lower_outside',palms(opened),hand_close=True)
    spread=spreads['closed'] if control=='clamp' else opened
    move('clamp' if control=='clamp' else 'clear_negative',palms(spread),hand_close=control=='clamp',minimum=2.)
    core.advance(c,1.,target)
    lift=c.get('lift_height_m',.10)
    move('lift',palms(spread,dz=lift),hand_close=control=='clamp',minimum=2.)
    core.advance(c,1.,target)
    dx,dy=c.get('carry_delta_xy_m',(.22,0.))
    turn=c.get('carry_yaw_rad',-.5)
    move('carry',palms(spread,dx=dx,dy=dy,dz=lift,turn=turn),hand_close=control=='clamp',minimum=3.,waist_yaw=turn)
    lowering=c.get('place_lowering_m',0.)
    release_height=c.get('place_clearance_m',0.)-lowering
    move('place',palms(spread,dx=dx,dy=dy,dz=release_height,turn=turn),hand_close=control=='clamp',minimum=2.,waist_yaw=turn)
    retreat=c.get('release_retreat_m',0.)
    release_spread=opened if c.get('release_full_open') else (min(opened,spread+.01) if retreat else opened)
    if retreat:move('open_fingers_before_retreat',palms(release_spread,dx=dx,dy=dy,dz=release_height,turn=turn),minimum=c.get('release_open_seconds',1.),waist_yaw=turn)
    release=palms(release_spread,dx=dx,dy=dy-retreat,dz=release_height,turn=turn) if retreat else palms(opened,dx=dx,dy=dy,dz=release_height,turn=turn)
    move('release',release,minimum=2.,waist_yaw=turn)
    core.advance(c,2.,target)


def seal_control(c,report,*,checker=score_trace):
    """Keep initialization rejection even if no task trajectory can be scored."""
    try:
        if c['trace']:
            out=c['out'];atomic_json(out/'contact_snapshots.private.json',c.get('contact_snapshots',[]))
            core.replay(c);report['trace_sha256']=core.sha(out/'measured_state.npz')
            report['physical_runtime_joint_limits_rechecked_unchanged']=bool(np.array_equal(np.asarray(c['robot'].get_dof_limits())[0],c['limits']))
            if not report['physical_runtime_joint_limits_rechecked_unchanged']:raise RuntimeError('Runtime joint limits changed')
            start=int(c.get('start_index',len(c['trace'])))
            report.update(provenance=c['provenance'],joint_names=c['names'],joint_limits_rad=c['limits'].tolist(),start_index=start,asset_scene_sha256=core.sha(out/'asset_scene.usdc'))
            if c.get('initial_gate_passed') and len(c['trace'])-start>=3:
                x={k:np.asarray([r[k] for r in c['trace']]) for k in c['trace'][0]}
                report['diagnostic_score']=checker(x,start_index=start,limits=c['limits'],provenance=c['provenance'],contract=c['contract'],geometry=c['geometry'])
            else:
                report['diagnostic_score']={'task_status':'NOT_EVALUATED','reason':'Initialization rejected/incomplete; no accepted task trajectory'}
        report['source_scene_unchanged']=core.sha(c['scene'])==report['source_scene_sha256']
    except BaseException:
        report.update(status='ENGINEERING_ERROR',sealing_error=traceback.format_exc())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('scene','output','shared-lock'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--control',choices=('clamp','open','idle'),required=True)
    p.add_argument('--id',type=int,choices=sorted(GRAB_IDS),default=456,help='Explicit grab-family engineering control; use tasks require separate operation controls')
    p.add_argument('--carry-x',type=float,default=.22,help='Authored auxiliary placement displacement in world X, meters; not a source-motion edit')
    p.add_argument('--carry-yaw',type=float,default=-.5,help='Explicit authored auxiliary turn, radians; original human motion is never loaded')
    p.add_argument('--carry-y',type=float,default=0.,help='Authored auxiliary placement displacement in world Y, meters')
    p.add_argument('--lift-height',type=float,default=.10,help='Explicit authored auxiliary lift target in meters; task clearance threshold unchanged')
    p.add_argument('--release-retreat',type=float,default=0.,help='If positive, authored open-finger release withdraws both palms toward robot in world Y instead of spreading farther sideways')
    p.add_argument('--place-lowering',type=float,default=0.,help='Explicit authored seating offset,0–10mm; actual contacts/limits must still pass')
    p.add_argument('--place-clearance',type=float,default=0.,help='Opt-in authored release palm height0–60mm above initial grip height. Object settles under gravity; no object pose/attachment or source-motion edit. Exclusive with seating offset; all frozen placement/contact checks still apply.')
    p.add_argument('--release-open-seconds',type=float,default=1.,help='Explicit authored opening phase before withdrawal,1–3s; source timestamps are never loaded')
    p.add_argument('--release-full-open',action='store_true',help='Independent authored control: clear both side grip faces using the full approach spread before withdrawing; original source data are never loaded')
    p.add_argument('--release-thumb-abduction',type=float,default=0.,help='Explicit auxiliary Dex3 release:abduct left/right thumb1 by opposite angles0–0.6rad instead of neutral zero. Physical limits/rates remain enforced;grasp/carry/source data unchanged.')
    p.add_argument('--safe-approach',action='store_true',help='Independent measured-palm Cartesian raise/retract before crossing the desk apron')
    p.add_argument('--ik-retries',action='store_true',help='Independent auxiliary numerical IK multi-start; physical bounds and25mm guard unchanged')
    p.add_argument('--execute-auxiliary',action='store_true');p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--cartesian-substeps',action='store_true',help='Independent rigid bimanual path interpolation, not source-motion interpolation')
    p.add_argument('--cartesian-release',action='store_true',help='Opt-in authored release:interpolate palm clearance as well as lift/carry/place,avoiding a joint-space release sweep. Requires Cartesian substeps;never source replay.')
    p.add_argument('--normal-force-feedback',action='store_true',help='Privileged auxiliary expert control using measured base/hand normal contacts, not Astra observations')
    p.add_argument('--ankle-controller',choices=('imu','posture_pd','contact_aware_imu'),default='imu',help='Explicit independent free-base ankle controller; default retains original IMU feedback')
    p.add_argument('--finger-damping-min',type=float,default=0.,help='Independent hand-drive damping adapter in runtime API units; stiffness and motor caps unchanged')
    p.add_argument('--joint-limit-margin',type=float,default=0.,help='Authored hand targets remain this far inside the unchanged physical limits, in radians')
    p.add_argument('--idle-seconds',type=float,default=24.,help='Duration of a matched no-manipulation negative control')
    p.add_argument('--prepare-margin-seconds',type=float,default=0.,help='Move and settle authored open-hand targets inside limits before arm motion; no source motion is loaded')
    p.add_argument('--initial-hand-margin',type=float,default=0.,help='Explicit initial-state adapter, before any recorded physics, not a change to source trajectories')
    p.add_argument('--zero-initial-joint-velocities',action='store_true',help='Independent reset-velocity experiment; not applied implicitly with a pose margin')
    p.add_argument('--physics-hz',type=int,choices=(240,480,960),default=240,help='Independent solver-step convergence control; authored waypoints/durations unchanged')
    p.add_argument('--solver-position-iterations',type=int,default=64);p.add_argument('--solver-velocity-iterations',type=int,default=4)
    a=p.parse_args()
    if os.name!='posix' or not a.execute_auxiliary:p.error('Explicit Linux auxiliary execution required')
    if not np.isfinite([a.carry_x,a.carry_y]).all() or not 0<=a.carry_x<=.35 or abs(a.carry_y)>.2:p.error('Invalid authored auxiliary placement displacement')
    if a.normal_force_feedback and not a.cartesian_substeps:p.error('Force feedback requires the independent Cartesian control')
    if a.cartesian_release and not a.cartesian_substeps:p.error('Cartesian release requires the independent Cartesian control')
    if not np.isfinite(a.release_thumb_abduction) or not 0<=a.release_thumb_abduction<=.6:p.error('Release thumb abduction must be0–0.6rad')
    if not 0<=a.finger_damping_min<=1 or not 0<=a.joint_limit_margin<=.03 or not .5<=a.idle_seconds<=60 or not 0<=a.prepare_margin_seconds<=1:p.error('Invalid explicit auxiliary actuator/duration adapter')
    if a.prepare_margin_seconds and a.joint_limit_margin<=0:p.error('Open-hand preparation needs an explicit interior margin')
    if not 0<=a.initial_hand_margin<=.03 or not 4<=a.solver_position_iterations<=255 or not 1<=a.solver_velocity_iterations<=128:p.error('Invalid explicit initial-state/numerical adapter')
    if not np.isfinite(a.carry_yaw) or abs(a.carry_yaw)>.5:p.error('Authored carry yaw must be finite and within +/-0.5 rad')
    if not np.isfinite([a.lift_height,a.release_retreat]).all() or not .05<=a.lift_height<=.20 or not 0<=a.release_retreat<=.15:
        p.error('Authored lift must be50–200mm and retreat0–150mm')
    if not np.isfinite([a.place_lowering,a.release_open_seconds]).all() or not 0<=a.place_lowering<=.01 or not 1<=a.release_open_seconds<=3:
        p.error('Explicit authored seating/opening parameters outside0–10mm and1–3s')
    if not np.isfinite(a.place_clearance) or not 0<=a.place_clearance<=.06 or (a.place_clearance and a.place_lowering):
        p.error('Authored release clearance must be0–60mm and cannot combine with seating offset')
    scene=a.scene.resolve(strict=True);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    build=json.loads((scene.parent/'build.json').read_text());assert core.sha(scene)==build['output_scene_sha256']
    assert build['source_geometry_points_preserved']
    family,action=control_identity(a.id);verify_inputs(build,family)
    c={'scene':scene,'out':out,'trace':[],'time_s':0.,'contract':contract_for(a.id),'terminated':False,'cartesian_substeps':a.cartesian_substeps,'cartesian_release':a.cartesian_release,'normal_force_feedback':a.normal_force_feedback}
    c['ankle_controller']=a.ankle_controller
    c['release_thumb_abduction_rad']=a.release_thumb_abduction
    c.update(place_lowering_m=a.place_lowering,place_clearance_m=a.place_clearance,release_open_seconds=a.release_open_seconds)
    c.update(finger_damping_min=a.finger_damping_min,joint_limit_margin=a.joint_limit_margin,idle_seconds=a.idle_seconds)
    c['carry_delta_xy_m']=(a.carry_x,a.carry_y)
    c['carry_yaw_rad']=a.carry_yaw
    c.update(lift_height_m=a.lift_height,release_retreat_m=a.release_retreat,release_full_open=a.release_full_open)
    c['safe_approach']=a.safe_approach
    c['ik_retries']=a.ik_retries
    c['prepare_margin_seconds']=a.prepare_margin_seconds
    c.update(physics_hz=a.physics_hz,initial_hand_margin=a.initial_hand_margin,initialize_joint_velocities_zero=a.zero_initial_joint_velocities,
             solver_position_iterations=a.solver_position_iterations,solver_velocity_iterations=a.solver_velocity_iterations)
    report={'status':'QUEUED','owner_pid':os.getpid(),'id':a.id,'owner':'Zongtan Li','batch':'B07','control':a.control,
            'object_family':family,'source_semantic_action':action,
            'authored_transport_delta_xy_m':[a.carry_x,a.carry_y],
            'authored_carry_yaw_rad':a.carry_yaw,
            'authored_lift_height_m':a.lift_height,'authored_release_retreat_m':a.release_retreat,
            'authored_release_extra_half_spread_m':None if a.release_full_open else (.01 if a.release_retreat else 0.),
            'authored_release_full_open':a.release_full_open,
            'release_thumb_abduction_rad':a.release_thumb_abduction,
            'safe_approach':a.safe_approach,
            'ik_retries':a.ik_retries,
            'scope':__doc__,'source_scene_sha256':core.sha(scene),'driver_sha256':core.sha(Path(__file__)),
            'model_calls':0,'source_replay':False,'original_motion_loaded':False,'original_motion_modified':False,
            'complete_workflow_acceptance':False,'persona_status':'NOT_EVALUATED','phases':[],
            'cartesian_substeps':a.cartesian_substeps,'normal_force_feedback':a.normal_force_feedback,
            'cartesian_release':a.cartesian_release,
            'privileged_auxiliary_observations':['initial source-CAD bounds','measured robot root pose']+(['base/hand normal contact forces'] if a.normal_force_feedback else []),
            'runtime_hand_object_constraints':0,'runtime_object_pose_commands':0,'external_object_forces':0}
    report.update(finger_damping_min=a.finger_damping_min,joint_limit_margin_rad=a.joint_limit_margin)
    report['ankle_controller']=a.ankle_controller
    report.update(authored_place_lowering_m=a.place_lowering,authored_place_clearance_m=a.place_clearance,authored_release_open_seconds=a.release_open_seconds)
    report['prepare_margin_seconds']=a.prepare_margin_seconds
    report.update(initial_hand_margin_rad=a.initial_hand_margin,solver_position_iterations=a.solver_position_iterations,solver_velocity_iterations=a.solver_velocity_iterations)
    report['zero_initial_joint_velocities']=a.zero_initial_joint_velocities
    report['physics_hz']=a.physics_hz
    save=lambda:atomic_json(out/'episode.json',report)
    save();(out/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes());atomic_json(out/'frozen_contract.json',c['contract'])
    report['dependency_sha256']={}
    for name in ('v2d_laptop_episode','v2d_arctic_policy_checker','v2d_laptop_checker','interaction_geometry','v2d_arctic_policy_reference','v2d_laptop_reference','v2d_profile_handoff','v2d_episode_persona')+(('v2d_robot_com_balance',) if a.ankle_controller!='imu' else ()):
        path=Path(__file__).parent/(name+'.py');target=out/('dependency_'+name+'.py');target.write_bytes(path.read_bytes())
        report['dependency_sha256'][name]=core.sha(target)
    import fcntl,subprocess
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy; do not run concurrently')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=6));c['app']=app
        try:
            report['status']='RUNNING_AUXILIARY_CONTROL';save();execute(c,report,save,a.control)
            report['status']='MEASURED_AUXILIARY_CONTROL'
        except BaseException:
            report.update(status='AUXILIARY_CONTROL_STOPPED' if c.get('initial_gate_passed') else 'INITIALIZATION_REJECTED',error=traceback.format_exc())
        finally:
            if c.get('finish_controller_adapter'):
                try:report['controller_adapter']=c['finish_controller_adapter']()
                except BaseException:report.update(status='ENGINEERING_ERROR',controller_adapter_sealing_error=traceback.format_exc())
            seal_control(c,report)
            try:save()
            finally:app.close()
    return 0 if report['status']=='MEASURED_AUXILIARY_CONTROL' else 1


if __name__=='__main__':raise SystemExit(main())
