"""Create source-preserving inferred-wrist window fit with runtime substeps."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
base=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
s=base.read_text(encoding='utf-8').split("times=source['target_times_seconds'];values=")[0]
s=s.replace("a=p.parse_args();", "p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);a=p.parse_args();")
s+='''
from scipy.optimize import minimize,LinearConstraint
from source_pose_sampling import between_positions,between_quaternions
times=source['target_times_seconds'];window=list(range(a.start_frame,a.end_frame+1));assert 0<=window[0]<window[-1]<len(times)
same=[(x,y) for x in moving if '/left_hand/' in x['owner'] and 'palm_link' not in x['owner'] for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values());shape_ids={shape['path']:i for i,shape in enumerate(shapes)}
pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
clock_samples=[(0,0.,float(times[0]))]
for frame in range(len(times)-1):
    clock=float(times[frame]);end=float(times[frame+1])
    while clock<end-1e-10:
        clock+=min(1/240,end-clock);clock_samples.append((frame,(clock-times[frame])/(times[frame+1]-times[frame]),clock))
scenes=[]
for frame,u,t in clock_samples:
    body={};pos=between_positions(source['g1_positions_m'][frame],source['g1_positions_m'][frame+1],u);quat=between_quaternions(source['g1_quaternions_wxyz'][frame],source['g1_quaternions_wxyz'][frame+1],u)
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,3]=pos[j];m[:3,:3]=Rotation.from_quat(quat[j][[1,2,3,0]]).as_matrix();body['/World/Robot/'+name]=m
    refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],(1-u)*source['joint_positions_rad'][frame]+u*source['joint_positions_rad'][frame+1])),**{n:(1-u)*fingers[frame][n]+u*fingers[frame+1][n] for n in fingers[0]}}
    for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(path,m)
    scenes.append((body,refs))
def geometry(sample_index,q):
    body,refs=scenes[sample_index];poses=dict(body);values={**refs,**dict(zip(NAMES,q))}
    for side in chains:
        elbow='/World/Robot/'+side+'_elbow_link';poses.update(forward_kinematics(body[elbow],chains[side],values,elbow))
    points=[]
    for shape in shapes:
        m=poses[shape['owner']];points.append(shape['vertices']@m[:3,:3].T+m[:3,3])
    return poses,points
cache={}
def gaps(sample_index,q):
    key=np.asarray(q).tobytes();old=cache.get(sample_index)
    if old is not None and old[0]==key:return old[1]
    poses,points=geometry(sample_index,q);lo=np.array([v.min(0) for v in points]);hi=np.array([v.max(0) for v in points]);far=(np.maximum(lo[bids]-hi[aids],lo[aids]-hi[bids])>.002).any(axis=1);out=np.zeros(len(pairs))
    for i in np.flatnonzero(~far):
        x,y=pairs[i];out[i]=min(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-.001,0.)
    cache[sample_index]=(key,out);return out
warm_values=np.array([[warm[k][n] for n in NAMES] for k in range(len(times))]);initial=warm_values[window].copy();baseline=np.array([[prior[k][n] for n in NAMES] for k in window])
lo=np.maximum(low[None,:],baseline-.7);hi=np.minimum(high[None,:],baseline+.7)
for row,neighbour in [(0,window[0]-1),(-1,window[-1]+1)]:
    if not 0<=neighbour<len(times):continue
    span=6*abs(times[window[row]]-times[neighbour]);lo[row]=np.maximum(lo[row],warm_values[neighbour]-span);hi[row]=np.minimum(hi[row],warm_values[neighbour]+span)
assert np.all(lo<hi)
linear=[];limits=[]
for i in range(len(window)-1):
    for j in range(6):
        row=np.zeros(initial.size);row[6*(i+1)+j]=1;row[6*i+j]=-1;linear.append(row);limits.append(6*(times[window[i+1]]-times[window[i]]))
linear=np.array(linear);limits=np.array(limits);constraint=LinearConstraint(linear,-limits,limits)
affected=[i for i,(frame,u,t) in enumerate(clock_samples) if window[0]-1<=frame<=window[-1]]
def sample_values(qwindow,sample_index):
    frame,u,t=clock_samples[sample_index]
    left=qwindow[frame-window[0]] if frame in window else warm_values[frame]
    right=qwindow[frame+1-window[0]] if frame+1 in window else warm_values[frame+1]
    return (1-u)*left+u*right
def objective(flat):
    q=flat.reshape(-1,6);residual=np.concatenate([gaps(i,sample_values(q,i)) for i in affected])
    return float(np.sum((residual*2000)**2)+.04*np.sum((q-baseline)**2)+.0025*np.sum((q-initial)**2))
iterations=[0]
def progress(flat):
    iterations[0]+=1
    if iterations[0]%5==0:
        data=dict(status='RUNNING_NOT_ACCEPTED',iterations=iterations[0],window=window,affected_substeps=len(affected),objective=objective(flat));(a.output/'progress.json').write_text(json.dumps(data,indent=2));print('CONTINUOUS_WRIST_WINDOW',iterations[0],data['objective'],flush=True)
fit=minimize(objective,np.clip(initial,lo+1e-8,hi-1e-8).ravel(),bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint],method='SLSQP',callback=progress,options=dict(maxiter=100,ftol=1e-8,eps=1e-6))
qwindow=fit.x.reshape(-1,6);output=warm_values.copy();output[window]=qwindow
max_rate=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None])));bounds_ok=bool(np.all(fit.x>=lo.ravel()-1e-8) and np.all(fit.x<=hi.ravel()+1e-8));rate_ok=max_rate<=6+1e-8
audit=[]
for sample_index,(frame,u,t) in enumerate(clock_samples):
    q=(1-u)*output[frame]+u*output[frame+1];poses,points=geometry(sample_index,q);lows=np.array([v.min(0) for v in points]);highs=np.array([v.max(0) for v in points]);far=(np.maximum(lows[bids]-highs[aids],lows[aids]-highs[bids])>.002).any(axis=1);hits=[]
    for i in np.flatnonzero(~far):
        x,y=pairs[i];gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])
        if gap>=0:continue
        radius=depth(hull(points[shape_ids[x['path']]]),hull(points[shape_ids[y['path']]]))
        if radius>.0003:hits.append(dict(a=x['path'],b=y['path'],interior_radius_m=radius))
    if hits:audit.append(dict(step=sample_index,source_frame=frame,u=float(u),time_s=t,overlaps=hits))
    if sample_index%80==0:print('CONTINUOUS_WINDOW_AUDIT',sample_index,len(audit),flush=True)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
record.update(wrist_positions_rad={n:output[:,j].tolist() for j,n in enumerate(NAMES)},derived_from_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),continuous_clearance_projection=dict(window=window,affected_substeps=len(affected),full_substeps=len(clock_samples),fixed_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),prior_bound_rad=.7,rate_limit_rad_s=6,optimizer_success=bool(fit.success),optimizer_message=str(fit.message)),source_archive_modified=False,task_goals_used=False)
if rate_ok and bounds_ok:(a.output/'wrist_adapter.json').write_text(json.dumps(record,indent=2))
report=dict(number=a.number,status='CLEAR_RUNTIME_SUBSTEP_GEOMETRY_CANDIDATE' if not audit and rate_ok and bounds_ok else 'PARTIAL_OR_REJECTED_RUNTIME_CLEARANCE',source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,window=window,substeps_audited=len(clock_samples),overlap_step_count=len(audit),overlap_steps=audit,remaining_source_intervals=sorted(set(x['source_frame'] for x in audit)),bounds_valid=bounds_ok,max_inferred_wrist_rate_rad_s=max_rate,rate_valid=rate_ok,inferred_finger_references_unchanged=True,original_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),source_motion_sha256=source_sha,task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
'''
target=root/'scripts/fit_repair50_continuous_wrist_window_v18_cs01.py';compile(s,str(target),'exec');target.write_text(s,encoding='utf-8',newline='\n');print(target.name)
