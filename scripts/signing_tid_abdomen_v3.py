"""Necessary ACIKMAK location/palm/flatness components, never lexical PASS.
Lower torso mesh band is an engineering abdomen proxy, not organ annotation.
Explicit side is source-variant metadata, never chosen by best measured score.
"""
import json,argparse
from pathlib import Path
import numpy as np
from signing_measured_v2 import features,rotation,load_calibration,strokes,sha

def observe(trace,verification,calibration,landmarks):
 series=features(trace,verification,calibration)
 mesh=next(x for x in landmarks['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))
 corners=np.array(mesh['bbox_corners_in_torso']);lo=corners.min(axis=0);hi=corners.max(axis=0)
 names=[Path(x).name for x in verification['link_paths']];ti=names.index('torso_link')
 for f,s in zip(trace,series):
  pts=np.array(f['link_positions_m']);R=rotation(f['link_quaternions_wxyz'][ti])
  for side,h in s['hands'].items():
   palm=pts[names.index(side+'_hand_C_MC')];local=R.T@(palm-pts[ti]);width=s['shoulder_width_m']
   h['palm_torso_m']=local.tolist()
   # Mesh lower half, in front of its anterior boundary, <=0.75 shoulder widths away.
   h['abdomen_proxy']=bool(lo[2]<=local[2]<=lo[2]+.5*(hi[2]-lo[2]) and abs(local[1]-(lo[1]+hi[1])/2)<=.75*width and hi[0]-.1*width<=local[0]<=hi[0]+.75*width)
   h['flat_palm_up_at_abdomen']=h['abdomen_proxy'] and h['palm_normal_body'][2]>=.7 and all(h['digits'][d]['curvature_deg']<=25 for d in ['index','middle','ring','pinky'])
 return series

def diagnose(series,side):
 if side not in ('left','right'):raise ValueError('source-supported hand side required')
 hands=[f['hands'][side] for f in series]
 events=strokes([f['t'] for f in series],[h['palm_body'][1] for h in hands],[h['flat_palm_up_at_abdomen'] for h in hands])
 qualified=[e for e in events if e['concurrent_shape_fraction']>=.8]
 return dict(version='TID-ABDOMEN-COMPONENT-3.0',source_variant_side=side,automatic_task_success='NOT_VALIDATED',sufficient=False,component_status='COMPONENT_PASS' if any(a['direction']!=b['direction'] for a,b in zip(qualified,qualified[1:])) else 'MEASURED_CONSTRAINT_FAIL',strokes=events,gaps=['Lower-half torso mesh is an engineering proxy requiring physical anatomical-region validation.','Hand spread/thumb, detailed repetition/timing and variant equivalence remain incomplete.','Independent source annotations do not establish human recognition rates.'])

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--side',choices=['left','right'],required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--landmarks',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 trace=json.loads((a.run/'trace.json').read_text());v=json.loads((a.run/'verification.json').read_text());s=observe(trace,v,load_calibration(a.calibration),json.loads(a.landmarks.read_text()));r=diagnose(s,a.side);r.update(trace_sha256=sha(a.run/'trace.json'),verification_sha256=sha(a.run/'verification.json'),landmarks_sha256=sha(a.landmarks),checker_sha256=sha(__file__));(a.out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));(a.out/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
