"""Freeze all-native-and-runtime-substep geometry audit, no optimization."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
base=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
s=base.read_text(encoding='utf-8').split("times=source['target_times_seconds'];values=")[0]
s+='''
from source_pose_sampling import between_positions,between_quaternions
left_fingers=[s for s in moving if '/left_hand/' in s['owner'] and 'palm_link' not in s['owner']]
same=[(x,y) for x in left_fingers for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values())
shape_ids={s['path']:i for i,s in enumerate(shapes)};pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
times=source['target_times_seconds'];all_clock=[(0,0.,float(times[0]))]
for frame in range(len(times)-1):
    clock=float(times[frame]);end=float(times[frame+1])
    while clock<end-1e-10:
        clock+=min(1/240,end-clock);all_clock.append((frame,(clock-times[frame])/(times[frame+1]-times[frame]),clock))
audit=[];sample_times=[]
for step_index,(frame,u,t) in enumerate(all_clock):
    body={};pos=between_positions(source['g1_positions_m'][frame],source['g1_positions_m'][frame+1],u);quat=between_quaternions(source['g1_quaternions_wxyz'][frame],source['g1_quaternions_wxyz'][frame+1],u)
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,3]=pos[j];m[:3,:3]=Rotation.from_quat(quat[j][[1,2,3,0]]).as_matrix();body['/World/Robot/'+name]=m
    refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],(1-u)*source['joint_positions_rad'][frame]+u*source['joint_positions_rad'][frame+1])),**{n:(1-u)*warm[frame][n]+u*warm[frame+1][n] for n in warm[0]},**{n:(1-u)*fingers[frame][n]+u*fingers[frame+1][n] for n in fingers[0]}}
    for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(path,m)
    for side in chains:
        elbow='/World/Robot/'+side+'_elbow_link';body.update(forward_kinematics(body[elbow],chains[side],refs,elbow))
    points=[]
    for shape in shapes:
        m=body[shape['owner']];points.append(shape['vertices']@m[:3,:3].T+m[:3,3])
    lows=np.array([v.min(0) for v in points]);highs=np.array([v.max(0) for v in points]);far=(np.maximum(lows[bids]-highs[aids],lows[aids]-highs[bids])>.002).any(axis=1)
    hits=[]
    for i in np.flatnonzero(~far):
        x,y=pairs[i];gap=distance(x['coal_geometry'],body[x['owner']],y['coal_geometry'],body[y['owner']])
        if gap>=0:continue
        xv,yv=points[shape_ids[x['path']]],points[shape_ids[y['path']]];radius=depth(hull(xv),hull(yv))
        if radius>.0003:hits.append(dict(a=x['path'],b=y['path'],interior_radius_m=radius,signed_convex_gap_m=gap))
    if hits:audit.append(dict(step=step_index,time_s=t,source_frame=frame,u=float(u),overlaps=hits))
    sample_times.append(t)
    if step_index%40==0:
        progress=dict(status='RUNNING_NOT_ACCEPTED',completed_substeps=step_index+1,total_substeps=len(all_clock),steps_with_overlap=len(audit));(a.output/'progress.json').write_text(json.dumps(progress,indent=2));print('SUBSTEP_GEOMETRY',step_index+1,len(all_clock),len(audit),flush=True)
assert all(any(abs(t-v)<1e-10 for v in sample_times) for t in times)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
report=dict(number=a.number,status='CLEAR_NATIVE_AND_240HZ_HAND_GEOMETRY_CANDIDATE' if not audit else 'UNRESOLVED_REPLAY_SUBSTEP_COLLISIONS',substeps_audited=len(all_clock),native_keys_covered=len(times),source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,interpolation='Exact current linear positions and SLERP quaternions, inferred wrists/fingers linear, FK from source elbow; same as physical driver',wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),source_motion_sha256=source_sha,source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),overlap_step_count=len(audit),overlap_steps=audit,scope='Cross-hand, hand/body and all left-finger nonadjacent hand links; right same-hand intrinsic filtering not newly audited',object_contact_or_task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
'''
target=root/'scripts/audit_repair50_hand_substeps_cs01.py';compile(s,str(target),'exec');target.write_text(s,encoding='utf-8',newline='\n');print(target.name)
