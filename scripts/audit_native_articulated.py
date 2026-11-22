"""Read measured505 physics and exact native target/FK traces; never rescore."""
import argparse
import bisect
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from interaction_geometry import joint_graph
from components_g1_mounted_tool import PALM,tool_from_palm


def palm_chain(stage,names):
    root,graph=joint_graph(stage);by_child={j[1]:j for j in graph};path=PALM;chain=[]
    while path!='/World/Robot/pelvis':
        parent,_,name,j0,j1,axis=by_child[path]
        chain.append((names.index(name) if axis else None,j0,np.linalg.inv(j1),axis));path=parent
    chain.reverse()
    def fk(q):
        result=root.copy()
        for index,j0,j1,axis in chain:
            turn=np.eye(4)
            if axis:
                theta=q[index];c,s=np.cos(theta),np.sin(theta)
                turn[:3,:3]=({'X':[[1,0,0],[0,c,-s],[0,s,c]],'Y':[[c,0,s],[0,1,0],[-s,0,c]],'Z':[[c,-s,0],[s,c,0],[0,0,1]]})[axis]
            result=result@j0@turn@j1
        return result
    return fk


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evidence',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-task',choices=['PASS','FAIL'],default='PASS')
    parser.add_argument('--expected-contact',choices=['required','absent','either'],default='required')
    args=parser.parse_args();e=args.evidence
    read=lambda name:json.loads((e/name).read_text())
    result=read('verification.json');scene=read('scene.json');paths=read('native_paths.json');trace=read('trace.json')
    names=result['native_live_settings']['joint_names'];assert len(names)==43 and len(set(names))==43
    fk=palm_chain(Usd.Stage.Open(str(e/'initial.usda')),names);binding=scene['native_g1']
    rows={};previous=None;step_count=0;contacts=[];all_finite=True;all_readbacks=True;max_rate=0.;max_velocity=0.;max_actual_velocity=0.
    complete_clock=True;complete_shapes=True;unit_quaternions=True
    starts=[p['start_s'] for p in paths]
    with gzip.open(e/'native_steps.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']=='contact':contacts.append(row);continue
            step_count+=1
            q=np.array(row['joint_positions_rad']);target=np.array(row['commanded_joint_positions_rad']);velocity=np.array(row['commanded_joint_velocities_rad_s'])
            pos=np.array(row['tool_position_m']);quat=np.array(row['tool_quaternion_wxyz'])
            complete_clock &= row['step']==step_count and abs(row['t']-step_count/480)<1e-7
            complete_shapes &= q.shape==target.shape==velocity.shape==(43,) and np.shape(row['joint_velocities_rad_s'])==(43,) and pos.shape==(3,) and quat.shape==(4,)
            unit_quaternions &= abs(np.linalg.norm(quat)-1)<1e-5
            values=np.r_[q,target,velocity,pos,quat,row['joint_velocities_rad_s'],row['furniture_position'],row['furniture_velocity']]
            all_finite &= bool(np.isfinite(values).all());all_readbacks &= row['target_readback_verified'] is True
            if previous is not None:
                dt=row['t']-previous[0];max_rate=max(max_rate,float(abs(target-previous[1]).max()/dt))
            previous=(row['t'],target)
            max_velocity=max(max_velocity,float(abs(velocity).max()));max_actual_velocity=max(max_actual_velocity,float(np.max(abs(np.array(row['joint_velocities_rad_s'])))))
            desired,desired_rotation=tool_from_palm(fk(target),binding['mount_position_palm'],binding['mount_rotation_palm'])
            measured_fk,_=tool_from_palm(fk(q),binding['mount_position_palm'],binding['mount_rotation_palm'])
            actual_rotation=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
            pe=float(np.linalg.norm(pos-desired));re=float(Rotation.from_matrix(desired_rotation.T@actual_rotation).magnitude())
            closure=float(np.linalg.norm(pos-measured_fk));qe=float(abs(q-target).max())
            i=bisect.bisect_right(starts,row['t']-1e-9)-1
            key=str(i)+':'+row['phase']
            summary=rows.setdefault(key,dict(phase=row['phase'],path_index=i,samples=0,first_time_s=row['t'],last_time_s=row['t'],
                max_tool_position_error_m=0.,max_tool_rotation_error_rad=0.,max_measured_fk_closure_m=0.,max_joint_target_error_rad=0.))
            summary['samples']+=1;summary['last_time_s']=row['t']
            if pe>summary['max_tool_position_error_m']:summary.update(max_tool_position_error_m=pe,max_position_error_time_s=row['t'])
            summary['max_tool_rotation_error_rad']=max(summary['max_tool_rotation_error_rad'],re)
            summary['max_measured_fk_closure_m']=max(summary['max_measured_fk_closure_m'],closure)
            summary['max_joint_target_error_rad']=max(summary['max_joint_target_error_rad'],qe)
    body_finite=all(np.isfinite(np.r_[np.asarray(r['native_body_positions_m']).ravel(),np.asarray(r['native_body_quaternions_wxyz']).ravel()]).all() for r in trace)
    body_paths=result['native_body_paths'];body_count=len(body_paths)
    body_complete=bool(trace) and body_count>0 and len(set(body_paths))==body_count and all(
        r['native_body_paths']==body_paths and np.shape(r['native_body_positions_m'])==(body_count,3)
        and np.shape(r['native_body_quaternions_wxyz'])==(body_count,4) for r in trace)
    raw=result['raw_contact_pairs'];unexpected=[r for r in raw if r['category']=='unintended' and r['impulse_sum_Ns']>0]
    expected=[r for r in raw if r['category']=='sphere_handle' and r['impulse_sum_Ns']>0]
    checks=dict(original_task_expected=result['task_checker']['outcome']==args.expected_task,completed=result['status']=='EXECUTED' and not result.get('error'),
        expected_sphere_handle_contact=True if args.expected_contact=='either' else bool(expected) if args.expected_contact=='required' else not expected,no_reported_unintended_impulse=not unexpected,
        finite_native_state=all_finite and bool(body_finite),all_native_targets_read_back=all_readbacks,
        complete_480hz_native_trace=complete_clock and complete_shapes and step_count==round(result['final_sim_seconds']*480),
        complete_native_body_poses=body_complete,unit_tool_quaternions=unit_quaternions,
        native_target_rate_bound=max_rate<=.45+2e-7*480,native_velocity_target_bound=max_velocity<=.450001,
        no_mount_break=result.get('mount_break') is None,no_contact_report_error=result.get('contact_report_error') is None,
        no_furniture_commands_or_pose_writes=all(result.get(k)==0 for k in ['target_joint_commands_after_reset','object_pose_updates_after_reset','external_object_forces','robot_object_constraints']))
    checks={name:bool(value) for name,value in checks.items()}
    report=dict(scope='Read-only full-rate native/contact diagnosis; original checker retained, no model admission',
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        expected_task_outcome=args.expected_task,expected_sphere_contact=args.expected_contact,
        status='REQUIRES_TRACKING_REVIEW' if all(checks.values()) else 'REJECTED_MECHANICAL_OR_TASK_CHECK',checks=checks,
        original_task=result['task_checker'],physics_seconds=result['final_sim_seconds'],full_rate_samples=step_count,
        maximum_commanded_joint_rate_rad_s=max_rate,maximum_commanded_joint_velocity_rad_s=max_velocity,
        maximum_actual_joint_velocity_rad_s=max_actual_velocity,per_phase_tracking=list(rows.values()),
        full_rate_contact_events=len(contacts),sphere_handle_pairs=expected,unintended_pairs=unexpected,
        all_reported_contact_pairs=raw,live_native_settings=result['native_live_settings'],
        endpoint_tracking=[dict(phase=p['phase'],start_s=p['start_s'],**p['measured_endpoint']) for p in paths if 'measured_endpoint' in p],
        tracking_scope='Actual tool pose vs FK of issued native target at every480Hz recorded step; measured-joint FK closure is separate. No new threshold or task score.',
        input_sha256={name:hashlib.sha256((e/name).read_bytes()).hexdigest() for name in
            ('verification.json','scene.json','initial.usda','native_paths.json','trace.json','native_steps.jsonl.gz')})
    encoded=json.dumps(report,indent=2,allow_nan=False)+'\n'
    with args.out.open('x') as stream:stream.write(encoded)
    print(json.dumps(dict(status=report['status'],checks=checks,full_rate_samples=step_count,
        unexpected_pairs=unexpected,max_tracking_error_m=max(r['max_tool_position_error_m'] for r in rows.values())),indent=2))


if __name__=='__main__':main()
