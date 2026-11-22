"""CPU preflight for independently scripted joint controls, never policy success.
Reads released limits from an existing measured report. No clipping or target
replacement; reject malformed, duplicate, unknown, nonfinite or out-of-range data.
"""
import argparse,json,math,hashlib
from pathlib import Path

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate JSON key: '+k)
  d[k]=v
 return d

def read(path):return json.loads(Path(path).read_text(),object_pairs_hook=unique)
def number(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def check(spec,report,max_actions=12):
 limits=report['physical_spec']['limits'];names=report['joint_names']
 if len(names)!=len(set(names)):raise ValueError('duplicate measured joint names')
 if not isinstance(spec,dict) or not spec:raise ValueError('nonempty control map required')
 rows=[]
 for name,seq in spec.items():
  if seq is None:
   if name not in ['control','no_action']:raise ValueError('null sequence only for physical controls')
   rows.append(dict(name=name,builtin=True));continue
  if not isinstance(seq,list) or not 1<=len(seq)<=max_actions:raise ValueError('invalid action count: '+name)
  for a in seq:
   if not isinstance(a,dict) or not number(a.get('seconds')) or a['seconds']<=0:raise ValueError('finite positive seconds required')
   targets=a.get('targets')
   if not isinstance(targets,dict):raise ValueError('sparse target map required')
   for joint,q in targets.items():
    if joint not in names or joint not in limits:raise ValueError('unknown joint: '+joint)
    low,high=limits[joint]
    if not number(low) or not number(high) or low>high:raise ValueError('invalid independent limits')
    if not number(q) or not low<=q<=high:raise ValueError('nonfinite or out-of-range target: '+joint)
  rows.append(dict(name=name,builtin=False,actions=len(seq),requested_seconds=sum(a['seconds'] for a in seq)))
 return dict(status='PASS_STATIC_CONTROL_LIMITS',cases=rows,scope=__doc__,actual_dynamics_or_semantics_validated=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-actions',type=int,default=12);a=p.parse_args();assert not a.out.exists();r=check(read(a.spec),read(a.report),a.max_actions);r['bindings']={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [a.spec,a.report,Path(__file__)]};a.out.write_text(json.dumps(r,indent=2));print(r['status'])
if __name__=='__main__':main()
