"""Source-grounded authored right-hand ACIKMAK manual task, not general TID recognition.
Fixed execution order (right then left) is task-specific; dictionary says side-to-side.
"""
import json,argparse,hashlib,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as hand_geometry,sha,CAL
from signing_tid_abdomen_v3 import observe as region_geometry
from signing_measured_v2 import load_calibration,unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));LANDMARKS=ROOT/'outputs/claims/signing_semantics_v2_20261019/asset_calibration/landmarks.json'
VERSION='TID-ACIKMAK-AUTHORED-MANUAL-5.0'
def flat_directions(points,side):
 index=unit(points[side+'_index_fingertip']-points[side+'_index_PP']);radial=unit(points[side+'_index_PP']-points[side+'_pinky_PP']);distal=unit(points[side+'_middle_PP']-points[side+'_hand_C_MC']);normal=unit(np.cross(radial,distal))*(-1 if side=='left' else 1)
 directions=[unit(points[side+'_'+digit+'_fingertip']-points[side+'_'+digit+'_PP']) for digit in ['index','middle','ring','pinky']]
 parallel=min(float(x@index) for x in directions);plane=max(abs(float(x@normal)) for x in directions)
 return dict(finger_parallel_min_dot=parallel,finger_normal_max_abs_dot=plane,fingers_parallel_in_palm_plane=parallel>=.9 and plane<=.3)

def observe(trace,v):
 region=region_geometry(trace,v,load_calibration(CAL),json.loads(LANDMARKS.read_text()));hands=hand_geometry(trace,v)
 names=[Path(p).name for p in v['link_paths']]
 for raw,r,h in zip(trace,region,hands):
  points=dict(zip(names,map(np.array,raw['link_positions_m'])))
  for side in ['left','right']:
   a=r['hands'][side];b=h['hands'][side];a.update(index_axis_body=b['index_axis_body'],thumb_tip_palm_span=b['thumb_tip_palm_span'])
   a['flat_five_digits']=all(a['digits'][d]['curvature_deg']<=25 and a['digits'][d]['reach_ratio']>=.9 for d in ['thumb','index','middle','ring','pinky']) and b['thumb_tip_palm_span'][0]>=.5 and abs(b['thumb_tip_palm_span'][2])<=.5
   a.update(flat_directions(points,side))
   a['flat_five_digits']=bool(a['flat_five_digits'] and a['fingers_parallel_in_palm_plane'])
   a['manual_pose']=bool(a['flat_five_digits'] and a['abdomen_proxy'] and a['palm_normal_body'][2]>=.85 and a['index_axis_body'][1]>=.8 and abs(a['index_axis_body'][2])<=.5)
 return region

def check(s):
 if len(s)<12:raise ValueError('missing measured frames')
 t=np.array([f['t'] for f in s]);dt=np.diff(t)
 if not np.allclose(dt,1/30,atol=1e-6):raise ValueError('requires30fps')
 p=np.array([f['hands']['right']['palm_body'] for f in s]);left=np.array([f['hands']['left']['palm_body'] for f in s]);good=np.array([f['hands']['right']['manual_pose'] for f in s]);start=None
 if not all(np.isfinite(x).all() for x in [t,p,left]):raise ValueError('nonfinite measured features')
 from signing_phases_v5 import phases
 phase=phases(t,p,good);start=phase['ready_frame']
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stable_right_hand_ready':start is not None},metrics={'phase':phase})
 if start is None:return r
 last=len(s)-1;runs=phase['runs']
 if not runs:r['terms']['nonzero_lateral_strokes']=False;return r
 b=runs[-1]['last']
 r['terms'].update(exactly_one_right_left_cycle=len(runs)==2 and [x['sign'] for x in runs]==[-1,1],pose_throughout_event=bool(good[start:last+1].mean()>=.95),left_inactive=bool(np.max(np.linalg.norm(left[start:last+1]-left[start],axis=1))<=.1),final_hold=last-b>=3 and bool(good[-3:].all()) and all(phase['quiet_intervals'][-3:]))
 metrics=[]
 for k,run in enumerate(runs):
  aa,bb=run['first'],run['last'];path=p[aa:bb+1];dy=abs(path[-1,1]-path[0,1]);duration=t[bb]-t[aa];horizontal=np.ptp(path[:,[0,2]],axis=0)
  r['terms'][f'stroke{k}_extent']=bool(dy>=.15);r['terms'][f'stroke{k}_horizontal']=bool(np.max(horizontal)<=.5*dy);r['terms'][f'stroke{k}_timing']=bool(.25<=duration<=2.0)
  metrics.append(dict(direction=run['sign'],onset_s=float(t[aa]),end_s=float(t[bb]),duration_s=float(duration),lateral_shoulder_widths=float(dy),forward_vertical_range=horizontal.tolist()))
 r['metrics'].update(strokes=metrics,pose_fraction=float(good[start:last+1].mean()),ready_s=float(t[start]))
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='hungry':raise ValueError('wrong TID class binding')
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical failure')
 series=observe(trace,v);r=check(series);out.mkdir(exist_ok=False,parents=True);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False));r.update(phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
