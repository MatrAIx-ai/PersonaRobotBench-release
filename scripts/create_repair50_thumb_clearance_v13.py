"""Derived unobserved thumb collision adapter; original body and wrists frozen."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
base=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
target=root/'scripts/fit_repair50_thumb_clearance_v13_cs01.py'
s=base.read_text(encoding='utf-8')
def sub(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
sub("fingers,_=load_fingers(a.fingers,source,source_sha,a.number)","fingers,finger_record=load_fingers(a.fingers,source,source_sha,a.number)")
sub("times=source['target_times_seconds'];values={n:[] for n in NAMES};audit=[];previous=None", "NAMES=['left_hand_thumb_'+str(i)+'_joint' for i in range(3)]\nlow,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in NAMES]).T\nthumb_shapes=[shape for shape in moving if '/left_hand/left_hand_thumb_' in shape['owner']]\nthumb_pairs=[(x,y) for x in thumb_shapes for y in moving if x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]\ntimes=source['target_times_seconds'];values={n:[] for n in NAMES};audit=[];previous=None")
sub("    for name,m in forward_kinematics(body['/World/Robot/pelvis'],graph,all_joints).items():", "    all_joints.update(warm[k])\n    for name,m in forward_kinematics(body['/World/Robot/pelvis'],graph,all_joints).items():")
sub(" not in adjacent]+cross", " not in adjacent]+cross+thumb_pairs")
sub("base=np.array([prior[k][n] for n in NAMES])", "base=np.array([fingers[k][n] for n in NAMES])")
sub("starts=[np.array([warm[k][n] for n in NAMES]),base if previous is None else previous]", "starts=[base,base if previous is None else previous]\n    if k>=50:starts += [np.random.default_rng(606000+k).uniform(lo+1e-8,hi-1e-8)]")
start=s.index('record.update(wrist_positions_rad=values,')
end=s.index('report=dict(number=',start)
s=s[:start]+'''record=finger_record.copy()
finger_values={name:[float(fingers[k][name]) for k in range(len(times))] for name in fingers[0]}
for name in NAMES:finger_values[name]=values[name]
record.update(schema='inferred-dex3-native-times-v1',times_seconds=times.tolist(),finger_positions_rad=finger_values,
    provenance='Independent unobserved left-thumb clearance projection; existing source categorical right-hand adapter preserved; source body23 and inferred wrists unchanged',
    clearance_projection=dict(max_delta_per_axis_rad=.7,rate_limit_rad_s=6.,optimized_joint_names=NAMES,frames=audit,object_or_task_goals_used=False),
    parent_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),
    fixed_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),
    source_archive_modified=False,task_goals_used=False,code_sha256=hashlib.sha256(code).hexdigest())
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
(a.output/'finger_adapter.json').write_text(json.dumps(record,indent=2))
''' + s[end:]
s=s.replace("scope='Cross-hand and hand/body only; same-hand intrinsic collision filtering not newly validated'", "scope='Cross-hand/hand-body plus left-thumb nonadjacent hand links; other same-hand intrinsic pairs not newly audited; wrists frozen'")
compile(s,str(target),'exec');target.write_text(s,encoding='utf-8',newline='\n')
print(json.dumps(dict(baseline_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_edits=False,optimized_joints='Unobserved left thumb only',object_task_goals_used=False),indent=2))
