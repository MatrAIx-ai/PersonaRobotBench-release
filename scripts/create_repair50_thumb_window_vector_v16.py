"""Equivalent broad phase/cache only; no acceptance or reference changes."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1];base=root/'scripts/fit_repair50_thumb_window_v15_cs01.py'
target=root/'scripts/fit_repair50_thumb_window_vector_v16_cs01.py';s=base.read_text(encoding='utf-8')
start=s.index('def gaps(k,q):');end=s.index('baseline=np.array(',start)
s=s[:start]+'''gap_cache={}
def gaps(k,q):
    key=np.asarray(q).tobytes()
    old=gap_cache.get(k)
    if old is not None and old[0]==key:return old[1]
    poses,points,pairs=geometry(k,q);paths=list(points);lookup={path:i for i,path in enumerate(paths)}
    lo=np.array([points[path].min(0) for path in paths]);hi=np.array([points[path].max(0) for path in paths])
    pair_ids=np.array([(lookup[x['path']],lookup[y['path']]) for x,y in pairs],dtype=int);aids,bids=pair_ids.T
    far=(np.maximum(lo[bids]-hi[aids],lo[aids]-hi[bids])>.002).any(axis=1)
    values=np.zeros(len(pairs))
    for i in np.flatnonzero(~far):
        x,y=pairs[i];values[i]=min(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-.001,0.)
    gap_cache[k]=(key,values)
    return values
''' + s[end:]
old="fits=[]\nfor seed in [initial,baseline]:"
new="""fits=[];iteration=[0]
def progress(x):
    iteration[0]+=1
    if iteration[0]%5==0:
        data=dict(status='RUNNING_NOT_ACCEPTED',seed=len(fits),total_solver_iterations=iteration[0],objective=objective(x),source_arrays_or_timestamps_modified=False)
        (a.output/'progress.json').write_text(json.dumps(data,indent=2));print('WINDOW_ITERATION',iteration[0],data['objective'],flush=True)
for seed in [initial,baseline]:"""
assert s.count(old)==1;s=s.replace(old,new)
old="constraints=[constraint],method='SLSQP',options=";new="constraints=[constraint],method='SLSQP',callback=progress,options="
assert s.count(old)==1;s=s.replace(old,new)
compile(s,str(target),'exec');target.write_text(s,encoding='utf-8',newline='\n')
print(json.dumps(dict(baseline_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),changes=['Equivalent vectorized2mm AABB test','Exact perframe last-q cache','Solver iteration telemetry'],objective_bounds_and_thresholds_changed=False,source_arrays_or_timestamps_modified=False),indent=2))
