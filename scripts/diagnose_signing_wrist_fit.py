#!/usr/bin/env python3
"""Bounded CPU diagnosis of two failed signing frames; never an accepted retarget.

The production objective and source targets are held fixed. Static unrestricted
joint-speed experiments are explicitly diagnostic; only the neighbour-bounded
mode can replace one frame without violating the existing velocity limits.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import humanoid_source_retarget as source


def interval_bounds(lower, upper, previous, following, dt_previous, dt_next, limits, mode):
    lo, hi = np.asarray(lower, float) + 1e-7, np.asarray(upper, float) - 1e-7
    if mode not in ('static_position_limits_only', 'same_incoming_velocity', 'both_neighbour_velocities'):
        raise ValueError('Unknown diagnostic mode')
    if mode != 'static_position_limits_only':
        if dt_previous <= 0 or np.any(np.asarray(limits) <= 0):
            raise ValueError('Invalid source timestep or velocity limits')
        lo, hi = np.maximum(lo, previous-limits*dt_previous), np.minimum(hi, previous+limits*dt_previous)
    if mode == 'both_neighbour_velocities':
        if dt_next <= 0:
            raise ValueError('Invalid following timestep')
        lo, hi = np.maximum(lo, following-limits*dt_next), np.minimum(hi, following+limits*dt_next)
    if np.any(lo >= hi):
        raise ValueError('No nonempty bounded interval')
    return lo, hi


def diagnose(entry, output, max_nfev=120):
    before = {k: source.verified(entry[k]) for k in ('config', 'motion', 'retarget_evidence', 'source_video', 'accepted_hand_replay', 'source_body_prediction')}
    config = json.loads(before['config'].read_text())
    report = json.loads(before['retarget_evidence'].read_text())
    tracks, world, inside, inputs = source.load_inputs(config)
    assert tracks.metadata['sample_id'] == entry['sample_id']
    with np.load(before['motion'], allow_pickle=False) as z:
        saved = {k:z[k].copy() for k in z.files}
    assert np.array_equal(saved['source_keypoints_replay_world_m'], world)
    assert np.array_equal(saved['target_inside_image'], inside)
    model = mujoco.MjModel.from_xml_path(str(inputs['mjcf']))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [model.joint(i).name for i in range(1,model.njnt)]
    assert names == saved['joint_names'].tolist()
    ids = {model.body(i).name:i for i in range(model.nbody)}
    frozen = report['diagnostics']['unobserved_robot_dofs_at_declared_neutral']
    active = np.array([i for i,n in enumerate(names) if n not in frozen])
    limits = source.verified_velocity_limits(inputs['mjcf'], inputs['paths']['velocity_limit_urdf'])
    assert np.array_equal(limits, saved['documented_joint_velocity_limits_rad_s'])
    mounts = {k:np.asarray(v,float) for k,v in report['mounts'].items()}
    f = int(entry['diagnosis']['worst_frame_offset'])
    assert 0 < f < tracks.frame_count-1
    previous, original, following = saved['joint_positions_rad'][[f-1,f,f+1]]
    times = saved['target_times_seconds']
    dt_previous, dt_next = times[f]-times[f-1], times[f+1]-times[f]
    data.qpos[:3], data.qpos[3:7] = saved['root_position_m'][f], saved['root_quaternion_wxyz'][f]
    segments = []
    for side,idx in (('left',(5,7,62,9,11,13)),('right',(6,8,41,10,12,14))):
        for tag,parent,child,a,b in [('upper_arm','shoulder_roll_link','elbow_link',idx[0],idx[1]),('forearm','elbow_link','wrist_yaw_link',idx[1],idx[2]),('thigh','hip_pitch_link','knee_link',idx[3],idx[4]),('shin','knee_link','ankle_pitch_link',idx[4],idx[5])]:
            segments.append((side+'_'+tag,ids[side+'_'+parent],ids[side+'_'+child],a,b))
    goals = np.stack([source.unit(world[f,b]-world[f,a]) for _,_,_,a,b in segments])
    weights = saved['segment_target_weights'][f]
    pelvis = world[f,[9,10]].mean(0)
    torso_z = source.unit(world[f,[5,6]].mean(0)-pelvis)
    torso_y = source.unit(world[f,5]-world[f,6])
    target_rot = {s:Rotation.from_quat(tracks.actors[s].quaternions_wxyz[f,0],scalar_first=True).as_matrix() for s in ('left','right')}

    def residual(x):
        # Exact fit_body residual at this source frame; no added priorities.
        data.qpos[7:] = model.qpos0[7:]
        data.qpos[7+active] = x
        mujoco.mj_forward(model,data)
        dirs = source.unit(np.asarray([data.xpos[b]-data.xpos[a] for _,a,b,_,_ in segments]))
        result = [((dirs-goals)*weights[:,None]).ravel()]
        for side in ('left','right'):
            bid = ids[side+'_wrist_yaw_link']; rr = data.xmat[bid].reshape(3,3)
            handp = data.xpos[bid]+rr@mounts[side][:3,3]
            handr = rr@mounts[side][:3,:3]
            result.extend([10*(handp-tracks.actors[side].positions[f,0]), .25*(handr-target_rot[side]).ravel()])
        torso = data.xmat[ids['torso_link']].reshape(3,3)
        result.extend([.4*(torso[:,2]-torso_z),.25*(torso[:,1]-torso_y),.025*(x-previous[active]),.002*x])
        return np.concatenate(result)

    def metrics(q):
        r = residual(q[active]); perr=[];oerr=[]
        for side in ('left','right'):
            bid=ids[side+'_wrist_yaw_link'];rr=data.xmat[bid].reshape(3,3)
            perr.append(float(np.linalg.norm(data.xpos[bid]+rr@mounts[side][:3,3]-tracks.actors[side].positions[f,0])))
            oerr.append(float((Rotation.from_matrix(rr@mounts[side][:3,:3]).inv()*Rotation.from_matrix(target_rot[side])).magnitude()))
        incoming=np.abs(q-previous)/dt_previous;outgoing=np.abs(following-q)/dt_next
        return {'objective_cost':float(.5*r@r),'wrist_position_error_m':perr,'wrist_rotation_error_rad':oerr,
                'frame_pose_gates_pass':max(perr)<=config['wrist_position_gate_m'] and max(oerr)<=config['wrist_rotation_gate_rad'],
                'incoming_speed_violations':int(np.sum(incoming>limits+1e-7)), 'outgoing_speed_violations':int(np.sum(outgoing>limits+1e-7)),
                'max_incoming_speed_rad_s':float(incoming.max()),'max_outgoing_speed_rad_s':float(outgoing.max()),
                'max_joint_change_from_original_rad':float(np.max(np.abs(q-original)))}

    baseline=metrics(original)
    assert np.allclose(baseline['wrist_position_error_m'],saved['wrist_target_position_error_m'][f],atol=1e-10)
    assert np.allclose(baseline['wrist_rotation_error_rad'],saved['wrist_target_rotation_error_rad'][f],atol=1e-10)
    assert np.isclose(baseline['objective_cost'],report['diagnostics']['fits'][f]['cost'],atol=1e-10)
    candidates=[]; qrows=[]; start=time.monotonic()
    for mode in ('same_incoming_velocity','both_neighbour_velocities','static_position_limits_only'):
        lo,hi=interval_bounds(model.jnt_range[1:,0][active],model.jnt_range[1:,1][active],previous[active],following[active],dt_previous,dt_next,limits[active],mode)
        # Deterministic bounded seeds, not exhaustive search or a feasibility proof.
        rng=np.random.default_rng(20261005)
        seeds=[('previous',previous[active]),('original',original[active]),('neutral',model.qpos0[7:][active]),('midpoint',(lo+hi)/2)]
        seeds.extend((f'bounded_seed_{i}',lo+(hi-lo)*rng.uniform(.15,.85,len(active)))for i in range(2))
        for label,seed in seeds:
            sol=least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            q=model.qpos0[7:].copy();q[active]=sol.x; row=metrics(q)
            row.update(mode=mode,seed=label,converged=bool(sol.success),nfev=int(sol.nfev),npz_row=len(qrows))
            candidates.append(row);qrows.append(q)
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'diagnostic_candidates.npz',joint_names=np.array(names),source_frame_index=saved['source_frame_indices'][f],original_joint_positions_rad=original,candidate_joint_positions_rad=np.asarray(qrows))
    for k,p in before.items():assert source.sha256(p)==entry[k]['sha256']
    result={'sample_id':entry['sample_id'],'user_id':entry['user_id'],'semantic_action':entry['semantic_action'],'worst_source_frame_offset':f,'worst_side':entry['diagnosis']['worst_side'],
            'baseline':baseline,'candidates':candidates,'source_inputs':{k:source.artifact(p)for k,p in before.items()},'model':source.artifact(inputs['mjcf']),
            'dt_previous_seconds':float(dt_previous),'dt_next_seconds':float(dt_next),'documented_velocity_limits_rad_s':limits.tolist(),'source_inputs_unchanged':True,
            'diagnostic_motion':source.artifact(output/'diagnostic_candidates.npz'),'elapsed_cpu_wall_seconds':time.monotonic()-start,
            'accepted_motion_written':False,'full_sequence_solved':False,'primary_metric':'NOT_EVALUATED'}
    (output/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    audit_path=Path(a.audit);audit=json.loads(audit_path.read_text());pool=audit['new_humanoid_failures']
    selected=[min(pool,key=lambda x:x['diagnosis']['maximum_rotation_error_rad']),max(pool,key=lambda x:x['diagnosis']['maximum_rotation_error_rad'])]
    rows=[diagnose(x,out/x['sample_id'])for x in selected]
    result={'schema':'bounded_signing_wrist_static_diagnosis_v1','created_utc':datetime.now(timezone.utc).isoformat(),'audit':source.artifact(audit_path),
            'selection':'Nearest rotation-gate failure and largest rotation-gate failure among the frozen 16 new AUTSL failures. This does not sample all 19 old+new failures.',
            'samples':rows,'source_solver':source.artifact(Path(source.__file__)),'diagnostic_code':source.artifact(Path(__file__)),
            'limits':['No original pose, root, source coordinate, target, gate or velocity limit was altered.','Static mode removes temporal bounds only to diagnose cause and is never a valid trajectory repair.','At most six deterministic starts per mode/frame; failure is not a proof of infeasibility.','A better isolated frame does not demonstrate full-sequence feasibility; no GPU or accepted replacement was produced.'],'primary_metric':'NOT_EVALUATED'}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'DIAGNOSTIC_COMPLETE','report':source.artifact(out/'summary.json')}))


if __name__=='__main__':main()
