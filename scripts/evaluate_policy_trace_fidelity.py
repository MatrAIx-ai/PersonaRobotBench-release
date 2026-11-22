"""Measure actual articulated execution against immutable original records."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
meta=json.loads((a.scene/'policy_scene.json').read_text());trace=json.loads(a.trace.read_text());frames=trace['frames'];times=np.asarray([f['t'] for f in frames])
with np.load(meta['source_motion_path'],allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
original_t=source['target_times_seconds'];source_hash=hashlib.sha256(Path(meta['source_motion_path']).read_bytes()).hexdigest();assert source_hash==meta['source_sha256']
actual_q=np.asarray([f['joint_positions_rad'] for f in frames]);actual_p=np.asarray([f['robot_link_positions_m'] for f in frames]);actual_quat=np.asarray([f['robot_link_quaternions_wxyz'] for f in frames])
def point(actor,name):
    index=source[actor+'_link_names'].tolist().index(name);raw=source[actor+'_positions_m'][:,index]
    return np.stack([np.interp(times,original_t,raw[:,k]) for k in range(3)],axis=1)
def orientation(actor,name):
    index=source[actor+'_link_names'].tolist().index(name)
    return Slerp(original_t,Rotation.from_quat(source[actor+'_quaternions_wxyz'][:,index][:,[1,2,3,0]]))(times)
def measured(name,actor='g1'):
    path=meta['source_actor_paths'][actor][name];index=trace['robot_paths'].index(path)
    return actual_p[:,index],Rotation.from_quat(actual_quat[:,index][:,[1,2,3,0]])
body_names=source['joint_names'].tolist();target_q=np.stack([np.interp(times,original_t,source['joint_positions_rad'][:,i]) for i in range(len(body_names))],axis=1)
body_q=actual_q[:,[trace['joint_names'].index(n) for n in body_names]]
upper=[i for i,n in enumerate(body_names) if n.startswith('waist_') or any(v in n for v in ['shoulder','elbow','wrist'])]
err=np.rad2deg(body_q[:,upper]-target_q[:,upper]);pr,rr=measured('pelvis');source_pr=point('g1','pelvis');source_rr=orientation('g1','pelvis')
wrist=[];world_wrist=[]
for side in ['left','right']:
    name=side+'_wrist_yaw_link';w,r=measured(name);reference=point('g1',name)
    wrist.append(np.linalg.norm(rr.inv().apply(w-pr)-source_rr.inv().apply(reference-source_pr),axis=1))
    world_wrist.append(np.linalg.norm(w-reference,axis=1))
wrist=np.asarray(wrist)
result={'scope':'Measured execution: body-relative, root/world and finger fidelity are separate; no exact-equivalence claim',
        'source_sha256':source_hash,'source_unchanged':True,'upper_body_rmse_deg':float(np.sqrt(np.mean(err**2))),
        'upper_body_within_10deg_percent':float(np.mean(abs(err)<=10)*100),
        'pelvis_relative_wrist_rms_cm':float(np.sqrt(np.mean(wrist**2))*100),
        'world_wrist_rms_cm':float(np.sqrt(np.mean(np.asarray(world_wrist)**2))*100),
        'root_translation_rms_cm':float(np.sqrt(np.mean(np.sum((pr-source_pr)**2,axis=1)))*100),
        'root_rotation_max_deg':float(np.rad2deg((source_rr.inv()*rr).magnitude()).max()),
        'duration_ratio':float(times[-1]/original_t[-1]),'root_motion_preserved':False,
        'full_world_motion_equivalent':False}
with np.load(a.scene/meta['reference_coordinates'],allow_pickle=False) as z:
    ref_names=z['joint_names'].tolist();rt=z['times'];rq=z['joint_positions_rad']
    hand_names=[n for n in ref_names if n not in body_names]
    if hand_names:
        ref=np.stack([np.interp(times,rt,rq[:,ref_names.index(n)]) for n in hand_names],axis=1)
        measured_q=actual_q[:,[trace['joint_names'].index(n) for n in hand_names]];error=np.rad2deg(measured_q-ref)
        result['finger_joint_comparison']={'scope':'Joint angles inferred from original observed link poses',
            'rmse_deg':float(np.sqrt(np.mean(error**2))),'maximum_error_deg':float(abs(error).max()),
            'within_10deg_percent':float(np.mean(abs(error)<=10)*100)}
result['body_retention_gate_pass']=bool(result['upper_body_within_10deg_percent']>=90 and result['upper_body_rmse_deg']<=10 and result['pelvis_relative_wrist_rms_cm']<=5 and .9<=result['duration_ratio']<=1.1)
result['all_body_rmse_deg']=float(np.sqrt(np.mean(np.rad2deg(body_q-target_q)**2)))
result['base_mode']='fixed' if meta['fixed_base'] else 'mobile'
result['root_retention_gate_pass']=bool(not meta['fixed_base'] and result['root_translation_rms_cm']<=5 and result['root_rotation_max_deg']<=10)
result['mobile_motion_retention_gate_pass']=bool(result['body_retention_gate_pass'] and result['root_retention_gate_pass'] and result['world_wrist_rms_cm']<=5)
result['finger_observations_available']=bool(hand_names)
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
