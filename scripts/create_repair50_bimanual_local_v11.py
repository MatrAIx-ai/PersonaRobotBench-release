"""Resolve the remaining inferred-wrist local minimum with fixed neighbours."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
base=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
target=root/'scripts/fit_repair50_bimanual_wrist_clearance_local_v11_cs01.py'
text=base.read_text(encoding='utf-8')
old="    if previous is not None:lo=np.maximum(lo,previous-6*(t-times[k-1]));hi=np.minimum(hi,previous+6*(t-times[k-1]))"
new="    for adjacent_frame in (k-1,k+1):\n        if 0<=adjacent_frame<len(times):\n            neighbour=np.array([warm[adjacent_frame][n] for n in NAMES]);span=6*abs(t-times[adjacent_frame]);lo=np.maximum(lo,neighbour-span);hi=np.minimum(hi,neighbour+span)"
assert text.count(old)==1;text=text.replace(old,new)
old="    starts=[np.array([warm[k][n] for n in NAMES]),base if previous is None else previous]\n    fits=[least_squares(residual,np.clip(start,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=70) for start in starts]\n    fit=min(fits,key=lambda f:np.linalg.norm(f.fun));previous=fit.x.copy();world=geometry(previous);hits=[]"
new="    initial=np.array([warm[k][n] for n in NAMES])\n    if k==59:\n        rng=np.random.default_rng(60659);starts=[initial,base]+[rng.uniform(lo+1e-8,hi-1e-8) for _ in range(10)]\n        fits=[least_squares(residual,np.clip(start,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=150) for start in starts]\n        fit=min(fits,key=lambda f:np.linalg.norm(f.fun));previous=fit.x.copy()\n    else:previous=initial.copy()\n    world=geometry(previous);hits=[]"
assert text.count(old)==1;text=text.replace(old,new)
text=text.replace("goal='Joint bimanual hand/body clearance only; no objects or task outcomes'", "goal='Remaining frame59 multistart with both unchanged native neighbours; all68 frames independently audited; no object/task goals'")
compile(text,str(target),'exec');target.write_text(text,encoding='utf-8',newline='\n')
print(json.dumps(dict(baseline_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_edits=False,rate_bound_rad_s=6,prior_bound_rad=.7,target_frame=59,neighbours_fixed=True),indent=2))
