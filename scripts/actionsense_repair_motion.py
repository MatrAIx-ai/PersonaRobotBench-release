#!/usr/bin/env python3
"""Derived ActionSense hand motion with explicit provenance and CPU FK checks.

Utilities deliberately separate published sensor observations, estimated camera
registration, authored temporal constraints and the resulting robot trajectory.
Original dataset, reconstruction and accepted replay artifacts are never edited.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from contextlib import nullcontext
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation

DEFAULT_GATES = {'palm_step_deg': 15., 'finger_step_deg': 8.,
                 'scope': 'Declared engineering continuity gates, not measured human-motion limits or task success.'}


def artifact(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def verified(ref):
    p=Path(ref['path']).resolve()
    if not p.is_file() or artifact(p)['sha256']!=ref['sha256']:
        raise ValueError(f'Artifact hash mismatch: {p}')
    return p


def hand_fk(urdf, qpos_xyzw, joint_names):
    """Compute every original physical link from original URDF, no mesh scaling."""
    tree=ET.parse(urdf).getroot();names=[x.attrib['name'] for x in tree.findall('link')]
    q=np.asarray(qpos_xyzw,float);jn=list(joint_names)
    if (q.ndim!=2 or q.shape[1]!=7+len(jn) or not np.isfinite(q).all()
            or len(jn)!=len(set(jn)) or not np.allclose(np.linalg.norm(q[:,3:7],axis=-1),1,atol=1e-8)):
        raise ValueError('Invalid hand free-root/joint payload')
    joints=tree.findall('joint');children={j.find('child').attrib['link'] for j in joints}
    roots=set(names)-children
    if len(roots)!=1 or {j.attrib['name'] for j in joints if j.attrib['type']!='fixed'}!=set(jn):
        raise ValueError('Hand joint/link mapping differs from original URDF')
    transforms={roots.pop():(q[:,:3],Rotation.from_quat(q[:,3:7]))}
    todo=list(joints)
    while todo:
        progressed=False
        for j in list(todo):
            par=j.find('parent').attrib['link'];child=j.find('child').attrib['link']
            if par not in transforms:continue
            attrs={} if j.find('origin') is None else j.find('origin').attrib
            xyz=np.fromstring(attrs.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(attrs.get('rpy','0 0 0'),sep=' ')
            p,r=transforms[par];base=r*Rotation.from_euler('xyz',rpy)
            if j.attrib['type']=='revolute':
                i=jn.index(j.attrib['name']);lim=j.find('limit').attrib
                if np.any(q[:,7+i]<float(lim['lower'])-1e-8) or np.any(q[:,7+i]>float(lim['upper'])+1e-8):
                    raise ValueError('Hand joint outside original URDF bounds')
                axis=np.fromstring(j.find('axis').attrib['xyz'],sep=' ')
                base=base*Rotation.from_rotvec(q[:,7+i,None]*axis)
            elif j.attrib['type']!='fixed':raise ValueError('Unsupported hand joint type')
            transforms[child]=(p+r.apply(xyz),base);todo.remove(j);progressed=True
        if not progressed:raise ValueError('Disconnected original hand model')
    return names,np.stack([transforms[n][0] for n in names],axis=1),np.stack([transforms[n][1].as_quat(scalar_first=True) for n in names],axis=1)


def smooth_bounded(values, lower, upper, max_step, *, acceleration_weight=30., jerk_weight=10., tolerance=1e-7, max_iterations=5000):
    """Whole-sequence convex quadratic fit with hard value/step constraints.

    ADMM solves a single bounded trajectory problem, never clips solved frames
    independently. All samples/timestamps are retained. Regularization weights
    are explicit engineering choices; callers must report observation deviation.
    """
    y=np.asarray(values,float)
    if y.ndim==1:y=y[:,None]
    if y.ndim!=2 or len(y)<4 or not np.isfinite(y).all():raise ValueError('Need finite whole-sequence targets')
    n,d=y.shape;eye=np.eye(n);D1=np.diff(eye,axis=0);D2=np.diff(eye,n=2,axis=0);D3=np.diff(eye,n=3,axis=0)
    lo=np.broadcast_to(np.asarray(lower,float),(n,d));hi=np.broadcast_to(np.asarray(upper,float),(n,d));step=np.broadcast_to(np.asarray(max_step,float),(n-1,d))
    if np.any(lo>hi) or np.any(step<=0) or not np.isfinite(step).all():raise ValueError('Invalid trajectory bounds')
    A=np.vstack([eye,D1]);low=np.vstack([lo,-step]);high=np.vstack([hi,step])
    rho=10.;H=eye+acceleration_weight*(D2.T@D2)+jerk_weight*(D3.T@D3)
    factor=cho_factor(H+rho*(A.T@A),check_finite=False)
    x=y.copy();z=np.clip(A@x,low,high);u=np.zeros_like(z)
    try:
        from threadpoolctl import threadpool_limits
        context=threadpool_limits(limits=1)
    except ImportError:
        context=nullcontext()
    with context:
        for it in range(max_iterations):
            x=cho_solve(factor,y+rho*A.T@(z-u),check_finite=False)
            ax=A@x;old=z.copy();z=np.clip(ax+u,low,high);u+=ax-z
            primal=float(np.max(np.abs(ax-z)));dual=float(np.max(np.abs(rho*A.T@(z-old))))
            if max(primal,dual)<tolerance:break
        else:raise ValueError(f'Whole-sequence optimizer did not converge: {primal}, {dual}')
    return x,{'method':'whole_sequence_convex_quadratic_ADMM','acceleration_weight':acceleration_weight,'jerk_weight':jerk_weight,'iterations':it+1,'primal_residual':primal,'dual_residual':dual,'rms_target_deviation':float(np.sqrt(np.mean((x-y)**2))),'max_target_deviation':float(np.max(np.abs(x-y)))}


def smooth_rotations(quaternions_xyzw, max_step_rad, **kwargs):
    """Optimize a single SO(3) log chart; reject a branch cut instead of wrapping."""
    rotations=Rotation.from_quat(quaternions_xyzw);reference=rotations.mean()
    logs=(reference.inv()*rotations).as_rotvec()
    if np.max(np.linalg.norm(logs,axis=-1))>=np.pi-.01:raise ValueError('Rotation chart crosses antipodal branch')
    log_steps=np.linalg.norm(np.diff(logs,axis=0),axis=-1)
    true_steps=(rotations[:-1].inv()*rotations[1:]).magnitude()
    if np.any((log_steps>np.pi)&(log_steps-true_steps>1.)):
        raise ValueError('Rotation chart has a branch discontinuity; a different explicit motion model is required')
    fit,diag=smooth_bounded(logs,-np.inf,np.inf,max_step_rad/np.sqrt(3),**kwargs)
    out=reference*Rotation.from_rotvec(fit);step=(out[:-1].inv()*out[1:]).magnitude()
    if np.max(step)>max_step_rad+1e-6:raise ValueError('SO3 continuity gate failed')
    diag.update(rotation_chart='mean-reference SO3 logarithm; no Euler-angle or quaternion-sign smoothing',max_target_orientation_deviation_rad=float(np.max((rotations.inv()*out).magnitude())))
    return out.as_quat(),diag


def continuity(qpos_xyzw,times):
    q=np.asarray(qpos_xyzw,float);t=np.asarray(times,float);dt=np.diff(t)
    if t.shape!=(len(q),) or not np.isfinite(t).all() or np.any(dt<=0):raise ValueError('Invalid unchanged sample clock')
    r=Rotation.from_quat(q[:,3:7]);rv=(r[:-1].inv()*r[1:]).as_rotvec();finger=np.diff(q[:,7:],axis=0)
    def diff_stats(v):
        velocity=v/dt[:,None];acc=np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)[:,None]
        jerk=np.diff(acc,axis=0)/((dt[2:]+dt[1:-1]+dt[:-2])/3)[:,None]
        return {'max_speed_norm':float(np.max(np.linalg.norm(velocity,axis=-1))),'rms_acceleration':float(np.sqrt(np.mean(acc**2))),'rms_jerk':float(np.sqrt(np.mean(jerk**2)))}
    return {'palm_step_deg_max':float(np.degrees(np.linalg.norm(rv,axis=-1)).max()),'finger_step_deg_max':float(np.degrees(abs(finger)).max()),'position_step_m_max':float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=-1).max()),'angular_diagnostics':diff_stats(rv),'finger_diagnostics':diff_stats(finger),'translation_diagnostics':diff_stats(np.diff(q[:,:3],axis=0))}


def load_hand_override(original, evidence_path):
    """Hash/FK-bound optional targets; original source metadata remains traceable."""
    from scene_motion_tracks import ActorTrack,MotionTracks
    report=json.loads(Path(evidence_path).read_text())
    if report.get('status')!='PASS_DERIVED_HAND_CONTINUITY':raise ValueError('Hand repair gates have not passed')
    for key in ('dataset','sample_id','user_id','semantic_action'):
        if report.get(key)!=original.metadata.get(key):raise ValueError('Hand repair identity mismatch: '+key)
    accepted=report['accepted_replay'];verified(accepted)
    if accepted['sha256']!=original.metadata['source_replay_evidence_sha256']:raise ValueError('Different accepted source replay')
    if report['source_motion_sha256']!=original.metadata['source_motion_sha256']:raise ValueError('Different original source motion')
    if report['frames']!=original.frame_count or report['fps']!=original.fps:raise ValueError('Hand repair changes sample clock')
    for ref in report['source_artifacts']:verified(ref)
    for ref in report['urdfs'].values():verified(ref)
    actors=dict(original.actors)
    with np.load(verified(report['motion']),allow_pickle=False) as z:
        times=original.source_timestamps_seconds if original.source_timestamps_seconds is not None else original.playback_times_seconds
        if not np.array_equal(z['source_frame_indices'],original.source_frame_indices) or not np.array_equal(z['timestamps_seconds'],times):raise ValueError('Hand repair frame/timestamp mismatch')
        for side in ('left','right'):
            urdf=verified(report['urdfs'][side])
            if artifact(urdf)['sha256']!=original.actors[side].provenance['urdf_sha256']:raise ValueError('Hand robot model differs')
            names,p,q=hand_fk(urdf,z[side+'_qpos_xyzw'],z[side+'_finger_joint_names'].tolist())
            if names!=z[side+'_link_names'].tolist() or names!=original.actors[side].link_names:raise ValueError('Hand link names differ')
            if not np.allclose(p,z[side+'_positions_m'],atol=1e-10,rtol=0) or not np.allclose(q,z[side+'_quaternions_wxyz'],atol=1e-10,rtol=0):raise ValueError('Derived hand FK mismatch')
            c=continuity(z[side+'_qpos_xyzw'],times);g=report['gates']
            if any(not 0 < g[key] <= DEFAULT_GATES[key] for key in ('palm_step_deg','finger_step_deg')):raise ValueError('Continuity gates were relaxed')
            if c['palm_step_deg_max']>g['palm_step_deg']+1e-4 or c['finger_step_deg_max']>g['finger_step_deg']+1e-4:raise ValueError('Derived hand continuity gate failed')
            actors[side]=ActorTrack(original.actors[side].converted_usd,names,p,q,{**original.actors[side].provenance,'hand_repair_evidence':artifact(evidence_path),'derived_motion_corrected':True,'correction_method':report['method']})
        if report.get('derived_object_motion_corrected'):
            original_object=original.actors['object'];bound=report['object_asset_unchanged']
            if bound!=original_object.provenance:raise ValueError('Derived object asset binding mismatch')
            if z['object_link_names'].tolist()!=original_object.link_names or len(original_object.link_names)!=1:raise ValueError('Derived object link topology mismatch')
            p=z['object_positions_m'];q=z['object_quaternions_wxyz'];pose=z['object_root_qpos_xyzw']
            if (p.shape!=(original.frame_count,1,3) or q.shape!=(original.frame_count,1,4)
                    or not np.isfinite(p).all() or not np.isfinite(q).all()
                    or not np.allclose(np.linalg.norm(q,axis=-1),1,atol=1e-8)
                    or not np.array_equal(p[:,0],pose[:,:3])
                    or not np.allclose(q[:,0],Rotation.from_quat(pose[:,3:7]).as_quat(scalar_first=True),atol=1e-10)):
                raise ValueError('Malformed derived rigid object motion')
            rotations=Rotation.from_quat(q[:,0],scalar_first=True)
            if np.max((rotations[:-1].inv()*rotations[1:]).magnitude())>np.deg2rad(DEFAULT_GATES['palm_step_deg'])+1e-6:raise ValueError('Derived object orientation continuity gate failed')
            actors['object']=ActorTrack(original_object.converted_usd,original_object.link_names,p.copy(),q.copy(),{**bound,'hand_repair_evidence':artifact(evidence_path),'derived_object_motion_corrected':True})
        elif any(k.startswith('object_') for k in z.files):
            raise ValueError('Unbound object override is prohibited')
    meta={**original.metadata,'hand_repair_evidence':artifact(evidence_path),'derived_motion_corrected':True,'derived_object_motion_corrected':bool(report.get('derived_object_motion_corrected')),'original_source_files_modified':False,'hand_repair_method':report['method']}
    return MotionTracks(original.fps,original.frame_count,actors,meta,original.source_frame_indices,original.source_timestamps_seconds)


def trajectory_comparison(before,after,times):
    """Deviation plus low-frequency task motion, without selecting a best lag."""
    from scipy.ndimage import gaussian_filter1d
    a=np.asarray(before,float);b=np.asarray(after,float)
    low_a=gaussian_filter1d(a,2.,axis=0,mode='nearest');low_b=gaussian_filter1d(b,2.,axis=0,mode='nearest')
    aa=low_a-low_a.mean(0);bb=low_b-low_b.mean(0)
    denom=np.linalg.norm(aa)*np.linalg.norm(bb)
    rms_a=float(np.sqrt(np.mean(aa**2)));rms_b=float(np.sqrt(np.mean(bb**2)))
    return {'rms_position_deviation_m':float(np.sqrt(np.mean((a-b)**2))),'maximum_position_deviation_m':float(np.linalg.norm(a-b,axis=-1).max()),'source_xyz_range_m':np.ptp(a,axis=0).tolist(),'derived_xyz_range_m':np.ptp(b,axis=0).tolist(),'low_frequency_zero_lag_correlation':None if denom<1e-12 else float(np.sum(aa*bb)/denom),'low_frequency_centered_rms_ratio':None if rms_a<1e-12 else rms_b/rms_a,'low_frequency_definition':'Gaussian sigma2 frames diagnostic only; no time alignment optimization','retimed':False}


def native_finger_fit(urdf,joint_names,native_positions,native_rotations,hand_rotation,native_indices,initial):
    """Fit actual phalanx directions; no missing native fingertip is synthesized."""
    import pinocchio as pin
    from scipy.optimize import least_squares
    model=pin.buildModelFromUrdf(str(urdf),pin.JointModelFreeFlyer());data=model.createData();root=ET.parse(urdf).getroot()
    entries={j.attrib['name']:j for j in root.findall('joint') if j.attrib['type']=='revolute'}
    lower=np.array([float(entries[n].find('limit').attrib['lower']) for n in joint_names]);upper=np.array([float(entries[n].find('limit').attrib['upper']) for n in joint_names])
    qids=[model.joints[model.getJointId(n)].idx_q for n in joint_names]
    side='left' if joint_names[0].startswith('left') else 'right'
    chains=[['thumb_MC','thumb_PP','thumb_DP','thumb_fingertip']]+[[f'{f}_PP',f'{f}_MP',f'{f}_DP',f'{f}_fingertip'] for f in ['index','middle','ring','pinky']]
    ids=[[model.getFrameId(side+'_'+name) for name in chain] for chain in chains]
    targets=[]
    sign=1. if side=='left' else -1.
    for chain in native_indices:
        vectors=[]
        for k,idx in enumerate(chain):
            if k<2:v=native_positions[:,chain[k+1]]-native_positions[:,idx]
            else:v=native_rotations[idx].apply([0.,sign,0.])
            vectors.append(hand_rotation.inv().apply(v/np.linalg.norm(v,axis=-1,keepdims=True)))
        targets.extend(vectors)
    targets=np.stack(targets,axis=1)
    q=pin.neutral(model);prev=np.minimum(np.maximum(initial,lower+1e-9),upper-1e-9);out=[];fits=[]
    def directions(x):
        q[qids]=x;pin.forwardKinematics(model,data,q);pin.updateFramePlacements(model,data)
        dirs=[]
        for chain in ids:
            p=np.stack([data.oMf[i].translation.copy() for i in chain]);v=np.diff(p,axis=0);dirs.extend(v/np.linalg.norm(v,axis=-1,keepdims=True))
        return np.asarray(dirs)
    for f in range(len(native_positions)):
        prior=prev.copy()
        def objective(x):return np.r_[(directions(x)-targets[f]).ravel(),.04*(x-prior),.01*(x-initial)]
        result=least_squares(objective,prev,bounds=(lower+1e-10,upper-1e-10),max_nfev=100,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        prev=result.x;out.append(prev.copy());angles=np.arccos(np.clip(np.sum(directions(prev)*targets[f],axis=-1),-1,1))
        fits.append({'frame':f,'converged':bool(result.success),'max_direction_error_deg':float(np.degrees(angles).max()),'median_direction_error_deg':float(np.degrees(np.median(angles)))})
    return np.asarray(out),lower,upper,fits


def repair(config_path,output):
    from scipy.spatial.transform import Slerp
    import pyarrow.parquet as pq
    import time
    from scene_motion_tracks import load_motion_tracks
    start=time.monotonic();config=json.loads(Path(config_path).read_text());output=Path(output)
    if output.exists():raise ValueError('Use a fresh derived output directory')
    original=load_motion_tracks(verified(config['accepted_replay']));meta=original.metadata
    if meta['dataset']!='actionsense':raise ValueError('Repair is scoped to ActionSense')
    native_report=json.loads(verified(config['native_evidence']).read_text());native_file=verified(native_report['output'])
    quality=verified(config['native_quality']);native=np.load(native_file,allow_pickle=False)
    for key in ('sample_id','user_id'):
        if native_report[key]!=meta[key]:raise ValueError('Native sensor identity mismatch')
    if native_report['action']!=meta['semantic_action']:raise ValueError('Native sensor action mismatch')
    baseline=json.loads(verified(config['baseline_humanoid']).read_text());z=np.load(verified(baseline['motion']),allow_pickle=False)
    if baseline['metadata']['source_motion_sha256']!=meta['source_motion_sha256']:raise ValueError('Unrelated baseline motion')
    if not np.array_equal(native['target_camera_epoch_ns'],z['source_timestamps_ns']):raise ValueError('Native/video clocks differ')
    times=original.playback_times_seconds;clock=native['segment_positions_cm_epoch_s']-native['target_camera_epoch_ns'][0]/1e9
    if times[0]<clock[0] or times[-1]>clock[-1]:raise ValueError('Native sensor extrapolation prohibited')
    p=native['segment_positions_cm']/100.
    points=np.stack([np.interp(times,clock,v) for v in p.reshape(len(p),-1).T],axis=-1).reshape(len(times),63,3)
    orientations=[Slerp(clock,Rotation.from_quat(native['segment_orientations_wxyz'][:,i],scalar_first=True))(times) for i in range(63)]
    # A constant, explicitly estimated metric SE3. Segment origins are fitted
    # to corresponding camera-body landmarks; the residual is reported, not
    # described as recovered camera calibration.
    a=points[:,[8,9,10,12,13,14,15,19]].reshape(-1,3);b=z['source_keypoints_replay_world_m'][:,[6,8,41,5,7,62,10,9]].reshape(-1,3)
    registration,_=Rotation.align_vectors(b-b.mean(0),a-a.mean(0));translation=b.mean(0)-registration.apply(a.mean(0))
    reg_error=np.linalg.norm(registration.apply(a)+translation-b,axis=-1)
    row=pq.read_table(meta['source_artifacts'][0]['path']).to_pylist()[0]
    arrays={'timestamps_seconds':times,'source_frame_indices':original.source_frame_indices,'original_camera_epoch_ns':native['target_camera_epoch_ns'],'native_segment_positions_replay_world_m':(points.reshape(-1,3)@registration.as_matrix().T+translation).reshape(points.shape)}
    diagnostics={};urdfs={}
    for side,sid,base in [('left',14,24),('right',10,44)]:
        print('Fitting native',side,flush=True)
        actor=original.actors[side];urdf=Path(actor.provenance['urdf']);urdfs[side]=artifact(urdf);names=row[side+'_robot_finger_joint_names']
        oldq=np.asarray(row['robot_'+side+'_finger_joints']);q0=np.median(oldq,axis=0)
        observed=registration*orientations[sid]
        accepted=Rotation.from_quat(actor.quaternions_wxyz[:,0],scalar_first=True)
        fixed_offset=(observed.inv()*accepted).mean()
        target_rot=observed*fixed_offset
        raw_rot=target_rot.as_quat();rot,rotation_diag=smooth_rotations(raw_rot,np.deg2rad(DEFAULT_GATES['palm_step_deg']),acceleration_weight=1.,jerk_weight=.5)
        target_pos=registration.apply(points[:,sid])+translation
        # Sensor hand-origin versus fitted robot palm-origin morphology offset,
        # constant over the entire clip. It does not remove temporal differences.
        position_offset=np.median(actor.positions[:,0]-target_pos,axis=0);target_pos+=position_offset
        pos,position_diag=smooth_bounded(target_pos,-np.inf,np.inf,.025/np.sqrt(3),acceleration_weight=1.,jerk_weight=.5)
        # Published phalanx orientation axes are measured from proximal-to-next
        # origins: +Y left/-Y right. Distal direction uses that same published
        # frame axis, not an invented distal endpoint.
        chains=[[base,base+1,base+2]]+[[base+4+4*i,base+5+4*i,base+6+4*i] for i in range(4)]
        global_rotations=[registration*x for x in orientations]
        raw_fingers,lower,upper,fit=native_finger_fit(urdf,names,arrays['native_segment_positions_replay_world_m'],global_rotations,target_rot,chains,q0)
        fingers,finger_diag=smooth_bounded(raw_fingers,lower,upper,np.deg2rad(DEFAULT_GATES['finger_step_deg']))
        qpos=np.column_stack([pos,rot,fingers]);link_names,fp,fq=hand_fk(urdf,qpos,names)
        if link_names!=actor.link_names:raise ValueError('Original physical hand link order differs')
        for key,value in [('qpos_xyzw',qpos),('finger_joint_names',np.asarray(names)),('link_names',np.asarray(link_names)),('positions_m',fp),('quaternions_wxyz',fq),('native_direction_fit_joints_rad',raw_fingers)]:arrays[side+'_'+key]=value
        oldpose=np.column_stack([actor.positions[:,0],Rotation.from_quat(actor.quaternions_wxyz[:,0],scalar_first=True).as_quat(),oldq])
        diagnostics[side]={'before':continuity(oldpose,times),'after':continuity(qpos,times),'position_fit':position_diag,'rotation_fit':rotation_diag,'finger_fit':finger_diag,'native_direction_ik':fit,'constant_sensor_palm_rotation_offset_xyzw':fixed_offset.as_quat().tolist(),'constant_palm_origin_offset_m':position_offset.tolist(),'position_vs_accepted_rgb':trajectory_comparison(actor.positions[:,0],pos,times),'position_vs_native_registered':trajectory_comparison(target_pos,pos,times),'native_sensor_pose_status':'Released fused sensor-model observation; some finger channels constant and left index jumps. Derived robot fit is not finger ground truth.'}
    actor=original.actors['object']
    if len(actor.link_names)!=1:raise ValueError('This repair only supports the existing rigid knife')
    anchor=int(config.get('object_reference_frame',22))
    if not 0<=anchor<len(times):raise ValueError('Object reference frame outside source sequence')
    # Explicitly derived constant-relative pose hypothesis. A separate geometric
    # grip solve must pass before any refinement is accepted. Preserve action timing
    # instead of making the measured hand follow a noisy RGB knife trajectory.
    right=arrays['right_qpos_xyzw'];palm=Rotation.from_quat(right[:,3:7])
    old_object=Rotation.from_quat(actor.quaternions_wxyz[:,0],scalar_first=True)
    relative_rotation=palm[anchor].inv()*old_object[anchor]
    relative_position=palm[anchor].inv().apply(actor.positions[anchor,0]-right[anchor,:3])
    derived_rotation=palm*relative_rotation
    pos=right[:,:3]+palm.apply(relative_position);quat=derived_rotation.as_quat()
    rerr=(old_object.inv()*derived_rotation).magnitude()
    pdiag={'method':'constant relative knife pose following derived native right palm','source_anchor_frame':anchor,'palm_relative_translation_m':relative_position.tolist()}
    rdiag={'method':'constant relative knife pose following derived native right palm','palm_relative_rotation_xyzw':relative_rotation.as_quat().tolist(),'rms_vs_original_orientation_rad':float(np.sqrt(np.mean(rerr**2))),'max_vs_original_orientation_rad':float(rerr.max())}
    arrays.update(object_link_names=np.asarray(actor.link_names),object_positions_m=pos[:,None],object_quaternions_wxyz=Rotation.from_quat(quat).as_quat(scalar_first=True)[:,None],object_root_qpos_xyzw=np.column_stack([pos,quat]))
    diagnostics['object']={'position_fit':pdiag,'rotation_fit':rdiag,'position_vs_accepted':trajectory_comparison(actor.positions[:,0],pos,times),'estimated_rigid_trajectory_only':True,'grip_or_contact_validated':False,'pose_rule':'Authored constant-relative-pose kinematic hypothesis, anchored to original knife at one source frame; not sensor-measured object motion and not a simulated attachment.'}
    output.mkdir(parents=True);motion=output/'hand_motion.npz';np.savez_compressed(motion,**arrays)
    code=output/'repair_script_snapshot.py';code.write_bytes(Path(__file__).read_bytes())
    report={'schema_version':1,'status':'PASS_DERIVED_HAND_CONTINUITY',**{k:meta[k] for k in ('dataset','sample_id','user_id','semantic_action','source_motion_sha256')},'accepted_replay':config['accepted_replay'],'frames':original.frame_count,'fps':original.fps,'motion':artifact(motion),'urdfs':urdfs,'gates':DEFAULT_GATES,'source_artifacts':[config['native_evidence'],config['native_quality'],artifact(native_file),config['baseline_humanoid'],baseline['motion'],artifact(config_path),artifact(code)],'method':'Native synchronized Xsens/Manus segment position/direction constraints; estimated constant camera registration and robot-palm convention; whole-sequence bounded robot-joint/SO3/translation optimization. Left native outliers regularized, missing distal endpoints never synthesized as observations. Knife follows derived native right-palm motion with an explicit constant relative pose hypothesis anchored at one original frame; not contact physics.','native_registration':{'rotation':registration.as_matrix().tolist(),'translation_m':translation.tolist(),'scale':1.,'residual_median_m':float(np.median(reg_error)),'residual_max_m':float(reg_error.max()),'calibrated':False},'derived_motion_corrected':True,'derived_object_motion_corrected':True,'object_asset_unchanged':actor.provenance,'changed_fields':['hand global positions','hand global orientations','finger joint trajectories','rigid knife global positions','rigid knife global orientations'],'original_source_files_modified':False,'time_grid_unchanged':True,'diagnostics':diagnostics,'physics_success':'NOT_EVALUATED','task_success':'NOT_EVALUATED','elapsed_seconds':time.monotonic()-start,'limitations':['Native hand sensors have documented reliability limitations; constant channels are not proof of static real fingers.','Derived fitted poses and temporal constraints are engineering estimates, not relabeled human ground truth.','Cross-sensor camera registration is estimated with reported residuals, not calibrated.','Original knife tracker is noisy; derived object motion is an explicit constant relative pose hypothesis, not recovered object ground truth.','No grasp, contact, self-collision, balance or goal-state success is established by these continuity checks.']}
    for side in ('left','right'):
        d=diagnostics[side]['after']
        if d['palm_step_deg_max']>DEFAULT_GATES['palm_step_deg']+1e-4 or d['finger_step_deg_max']>DEFAULT_GATES['finger_step_deg']+1e-4:report['status']='FAIL_DERIVED_HAND_CONTINUITY'
    evidence=output/'repair_evidence.json';evidence.write_text(json.dumps(report,indent=2)+'\n')
    if report['status'].startswith('PASS'):load_hand_override(original,evidence)
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=repair(a.config,a.output);print(json.dumps({'status':r['status'],'elapsed_seconds':r['elapsed_seconds'],'hands':{s:r['diagnostics'][s]['after'] for s in ('left','right')}},indent=2))
