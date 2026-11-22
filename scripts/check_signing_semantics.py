"""Fail-closed semantic evidence screen v0.1; never certifies an uncalibrated sign.

Consumes only measured trace geometry and verified source identity, not model
rationale, English prompt text, reference trajectories, or legacy owner waiver.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_signing_inference import audit
ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/'configs/signing_semantics/contracts_v0.1.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def measured_features(report,trace):
    if not trace:raise ValueError('Empty trace cannot establish semantics')
    names=[Path(p).name for p in report['link_paths']]
    if len(names)!=len(set(names)):raise ValueError('Duplicate measured link names')
    times=np.array([f['t'] for f in trace],dtype=float)
    if not np.isfinite(times).all() or len(times)<2 or not np.allclose(np.diff(times),1/30,atol=1e-8):raise ValueError('Incomplete, reordered or invalid measured clock')
    pos=np.array([f['link_positions_m'] for f in trace],dtype=float)
    if pos.shape!=(len(trace),len(names),3) or not np.isfinite(pos).all():raise ValueError('Invalid measured link positions')
    q=np.array([f['joint_positions_rad'] for f in trace],dtype=float)
    if q.shape!=(len(trace),len(report['joint_names'])) or not np.isfinite(q).all():raise ValueError('Invalid measured joint positions')
    def link(n):
        if n not in names:raise ValueError('Missing required link: '+n)
        return pos[:,names.index(n)]
    shoulder=(link('left_shoulder_pitch_link')+link('right_shoulder_pitch_link'))/2
    span=np.linalg.norm(link('left_shoulder_pitch_link')-link('right_shoulder_pitch_link'),axis=1)
    if np.any(span<=0):raise ValueError('Degenerate shoulder frame')
    output=dict(frames=len(trace),first_time_s=float(times[0]),last_time_s=float(times[-1]),joint_excursion_rad=float(np.max(np.ptp(q,axis=0))),shoulder_span_m=[float(span.min()),float(span.max())],face_landmarks_measured=False,hands={})
    for side in ('left','right'):
        palm=link(side+'_hand_C_MC');tips=np.stack([link(side+'_'+f+'_fingertip') for f in ('thumb','index','middle','ring','pinky')],axis=1)
        output['hands'][side]=dict(palm_path_length_m=float(np.linalg.norm(np.diff(palm,axis=0),axis=1).sum()),palm_vertical_range_m=float(np.ptp(palm[:,2])),max_fingertip_height_relative_to_shoulders_m=float(np.max(tips[:,:,2]-shoulder[:,None,2])),palm_height_relative_to_shoulders_m=[float(np.min(palm[:,2]-shoulder[:,2])),float(np.max(palm[:,2]-shoulder[:,2]))],finger_straightness_range={})
        for finger in ('index','middle','ring','pinky'):
            points=[link(side+'_'+finger+'_'+part) for part in ('PP','MP','DP','fingertip')]
            length=sum(np.linalg.norm(b-a,axis=1) for a,b in zip(points,points[1:]))
            if np.any(length<=0):raise ValueError('Degenerate finger chain')
            ratio=np.linalg.norm(points[-1]-points[0],axis=1)/length
            output['hands'][side]['finger_straightness_range'][finger]=[float(ratio.min()),float(ratio.max())]
    return output

def evaluate(folder,expected_id,contract_path=CONTRACT):
    registry=read(contract_path)
    if registry['version']!='signing-semantics-0.1.0-exploratory':raise ValueError('Unknown checker contract version')
    row=next(r for r in read(ROOT/'motion_player/index.json')['samples'] if r['number']==expected_id)
    language={'autsl':'TID','wlasl':'ASL'}.get(row['dataset'])
    key=language+':'+row['action'];contract=registry['contracts'][key]
    if contract['semantic_pass_enabled'] or contract['validation_status']!='DEFINITION_ONLY_NOT_CALIBRATED':raise ValueError('Unvalidated promotion of exploratory contract')
    if sha(ROOT/contract['source_path'])!=contract['source_sha256']:raise ValueError('Independent definition evidence corrupted')
    output=dict(id=expected_id,language=language,gloss=row['action'],checker_version=registry['version'],checker_sha256=sha(Path(__file__)),contract_sha256=sha(contract_path),source_contract=contract,prospective=False,evaluation_role='POSTHOC_EXPLORATORY',semantic_status='NOT_VALIDATED',acceptance='NOT_ACCEPTED',source_persona_success='N/A',no_owner_waiver=True,missing_criteria=contract['remaining_criteria'],blocking_dependencies=registry['blocked_dependencies'])
    if folder is None:
        output.update(semantic_status='BLOCKED',reason='No executed episode; prospective rollout gated on independently validated frozen semantic criterion')
        return output
    folder=Path(folder);protocol=read(folder/'protocol.json')
    if protocol['clip']!=expected_id or protocol['source_sample']!=row:raise ValueError('Wrong label/source/episode binding')
    provenance=audit(folder);e=folder/'job/evidence';v=read(e/'verification.json')
    if not (1<=provenance['model_calls']<=2 and 1<=provenance['executed_actions']<=12 and 0<v['simulated_seconds']<=20.000001):raise ValueError('Frozen execution budget exceeded')
    execution=read(folder/'execution.json')
    if execution['driver_exit']!=0 or execution['broker_exit']!=0:raise ValueError('Episode process failure')
    if not all(sha(folder/'job'/p)==h for p,h in protocol['source_files'].items()):raise ValueError('Frozen script corruption')
    if v['status']!='EXECUTED' or not v['physical_state_finite'] or v['pose_updates_after_reset']!=0:raise ValueError('Physical episode invalid')
    events=read(e/'autonomous_events.json')
    if not events or any(x['result']['status']!='success' for x in events):raise ValueError('Physical action failure')
    trace=read(e/'trace.json')
    rotations=np.asarray([f['link_quaternions_wxyz'] for f in trace],dtype=float)
    if not np.isfinite(rotations).all():raise ValueError('Nonfinite measured rotation')
    if any(not np.isfinite(x['result']['max_joint_target_error_rad']) or x['result']['max_joint_target_error_rad']>=.2 for x in events):raise ValueError('Physical tracking threshold failure')
    metrics=measured_features(v,trace)
    output.update(physics_status='VALID_DIAGNOSTIC',provenance_status=provenance['status'],model_calls=provenance['model_calls'],executed_actions=provenance['executed_actions'],metrics=metrics,trace_sha256=sha(e/'trace.json'),verification_sha256=sha(e/'verification.json'),protocol_sha256=sha(folder/'protocol.json'),legacy_episode=str(folder),runtime=protocol['runtime'],commit=protocol['commit'],diff_sha256=protocol['diff_sha256'],seed=v['seed'])
    face_regions=('chin','chin_cheek','eyes','head','mouth','temple')
    upper=max(h['max_fingertip_height_relative_to_shoulders_m'] for h in metrics['hands'].values())
    if contract['region'] in face_regions:
        output['exploratory_location_screen']=dict(required_region=contract['region'],all_fingertip_origins_below_shoulder_midpoint=upper<0,upper_height_margin_m=upper,threshold_m=0,interpretation='Descriptive shoulder-plane screen only; not a calibrated mouth/face criterion. Missing anatomical landmarks prevent formal semantic scoring.')
    output['reason']='Definition available, but complete independent semantic calibration and robot landmark mapping are absent; diagnostic success cannot be promoted'
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);p.add_argument('--id',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=evaluate(a.run,a.id)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
