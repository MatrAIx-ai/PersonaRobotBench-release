"""Opt-in Dex3 category mapping; source body and clock remain immutable.

Open/closed Kinect categories are observations, but all Dex3 angles are derived.
Unknown, not-tracked and unsupported lasso samples never become observations.
By default missing categories retain the last inferred command, initially the
approved geometry adapter. Optional source-downstroke inference opens missing
samples after release. A rate cap applies only to this separate finger layer.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--initial-adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--max-rate-rad-s',type=float,default=6.)
p.add_argument('--release-from-source-downstroke',action='store_true',help='For 607 only: infer open fingers during missing-category samples after a causal observed source-hand downward stroke')
a=p.parse_args();assert a.number in [605,606,607] and 0<a.max_rate_rad_s<=6.
assert not a.release_from_source_downstroke or a.number==607
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
source,source_file,source_sha=source_for(a.number)
refs,record=load_adapter(a.initial_adapter,source,source_sha,a.number)
assert record['schema']=='inferred-dex3-constant-v1'
state_report=base/'ntu3_source_hand_states_v1/report.json'
provenance=json.loads(state_report.read_text());binding=next(r for r in provenance['samples'] if r['id']==a.number)
assert binding['baseline_motion_sha256']==source_sha
state_file=state_report.parent/f'{a.number}_private_source_hand_states.npz'
with np.load(state_file,allow_pickle=False) as archive:states={k:archive[k].copy() for k in archive.files}
times=source['target_times_seconds'];assert np.array_equal(states['target_times_seconds'],times)
index=json.loads((root/'motion_player/task_models/index.json').read_text())['samples']
model=next(r for r in index if r['number']==a.number)
stage=Usd.Stage.Open(str(root/model['scene']/'initial.usda'))
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
names=list(refs[0]);values={name:[] for name in names};desired={name:[] for name in names}
observation_masks={};last_categories={};rate_caps={}
released=False;release_event=None;down_count=0
source_hand_y=source['source_positions_m'][:,11,1]
running_max=float(source_hand_y[0])
for side in ['left','right']:
    observed=states[side+'_usable_categorical_observation']&np.isin(states[side+'_state'],[2,3])
    observation_masks[side]=observed.tolist();last_categories[side]=None
for name in names:
    joint=joints[name];lo,hi=np.deg2rad([joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()])
    preload=record.get('finger_drive_preload_rad',{}).get(name,0.)
    assert lo<=preload<=hi,'Neutral open template with preload is outside mechanical limits'
    rate_caps[name]=a.max_rate_rad_s
for k,t in enumerate(times):
    if a.release_from_source_downstroke:
        running_max=max(running_max,float(source_hand_y[k]))
        speed=float((source_hand_y[k]-source_hand_y[k-1])/(times[k]-times[k-1])) if k else 0.
        down_count=down_count+1 if speed<-.03 else 0
        # This affects only unobserved finger angles. Two observed native hand
        # downward steps after an initial rise define a causal motion phase;
        # no ball state, trial score, task threshold, or future sample is read.
        if not released and running_max-float(source_hand_y[0])>=.08 and down_count>=2:
            released=True;release_event=dict(frame=k,time_s=float(t),source_hand_y_speed_m_s=speed)
    for side in ['left','right']:
        if observation_masks[side][k]:last_categories[side]=int(states[side+'_state'][k])
        elif side=='right' and a.release_from_source_downstroke and released:last_categories[side]=2
    for name in names:
        side=name.split('_')[0]
        target=0. if last_categories[side]==2 else refs[0][name]
        desired[name].append(target)
        previous=values[name][-1] if k else refs[0][name]
        maximum=rate_caps[name]*float(t-times[k-1]) if k else 0.
        actual=float(np.clip(target,previous-maximum,previous+maximum))
        values[name].append(actual)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'deriver_snapshot.py').write_bytes(Path(__file__).read_bytes())
(a.output/'initial_finger_adapter.json').write_bytes(a.initial_adapter.read_bytes())
record.update(schema='inferred-dex3-native-times-v1',times_seconds=times.tolist(),finger_positions_rad=values,
    provenance='Independent inferred Dex3 angles constrained by source high-confidence open/closed categories; not observed joint angles',
    categorical_source=dict(raw_skeleton_sha256=binding['raw_skeleton_sha256'],
        source_hand_state_npz_sha256=hashlib.sha256(state_file.read_bytes()).hexdigest(),
        audit_report_sha256=hashlib.sha256(state_report.read_bytes()).hexdigest(),
        mapped_open_closed_observation_masks=observation_masks,unsupported_lasso_is_missing=True,
        missing_policy='Carry last inferred command; initial command is the supplied independent geometry adapter',
        open_angle_template='Zero Dex3 joint angles plus existing explicit preload, not a human-angle measurement'),
    inferred_finger_rate_limit_rad_s=a.max_rate_rad_s,source_archive_modified=False,
    task_outcomes_used=False,physical_success='NOT_VALIDATED',
    deriver_sha256=hashlib.sha256((a.output/'deriver_snapshot.py').read_bytes()).hexdigest())
if a.release_from_source_downstroke:
    record['categorical_source']['missing_policy']='Before inferred release carry last inferred command; after release infer open on missing samples; high-confidence open/closed observations take precedence'
    record['inferred_release_phase']=dict(source_hand_joint_index=11,vertical_coordinate='Archived Kinect camera Y',
        event=release_event,minimum_initial_source_hand_rise_m=.08,consecutive_source_downward_steps=2,source_downward_speed_m_s=.03,
        category_precedence='High-confidence open/closed observations retained; after release, missing categories infer open instead of indefinite closed carry',
        thresholds_are_inference_parameters_not_task_success_thresholds=True,object_state_or_task_outcomes_used=False)
(a.output/'finger_adapter.json').write_text(json.dumps(record,indent=2))
load_adapter(a.output/'finger_adapter.json',source,source_sha,a.number)
print(json.dumps(dict(number=a.number,frames=len(times),changed_native_finger_frames=sum(any(abs(values[n][k]-refs[0][n])>1e-9 for n in names) for k in range(len(times))),
    source_arrays_or_timestamps_modified=False,physical_success='NOT_VALIDATED'),indent=2))
