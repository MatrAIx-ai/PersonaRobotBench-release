"""Validate authored shell-anchor reach from independent measured controls."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from signing_head_regions_v21 import load,measure
from signing_measured_v2 import unit,rotation
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--controls',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();base=ROOT/'outputs/claims/full_plan_20261022/head_regions_v21';mapping=load(base/'landmarks_candidate.json',ROOT);design=read(base/'physical_design.json');expected={x['anchor']:x for x in design['rows']};assert set(expected)=={'front_lower_rim','front_upper_rim_right'};rows=[];bindings={}
 for label,d in expected.items():
  run=a.controls/(label+'_attempt01');v=read(run/'verification.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==sha(ROOT/'scripts/components_signing_generic_v19.py')
  f=t[-1];names=[Path(x).name for x in v['link_paths']];points=dict(zip(names,map(np.array,f['link_positions_m'])));quats=dict(zip(names,f['link_quaternions_wxyz']));head=points['torso_link']+rotation(quats['torso_link'])@np.array([.0077774,.000021,.3836842]);left=unit(points['left_shoulder_pitch_link']-points['right_shoulder_pitch_link']);up=unit(head-points['pelvis']-left*((head-points['pelvis'])@left));forward=unit(np.cross(left,up));anchor=np.array(measure(f,v,mapping)['anchors_world_m'][label]);target=anchor+.02*forward;tip=points['right_index_fingertip'];error=float(np.linalg.norm(tip-target));assert error<=design['expected_bound_m']
  assert all(np.isfinite(g['link_positions_m']).all() and np.isfinite(g['joint_positions_rad']).all() and np.isfinite(g['link_quaternions_wxyz']).all() for g in t)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t)
  rows.append(dict(anchor=label,measured_tip_world_m=tip.tolist(),target_world_m=target.tolist(),error_m=error,frames=frames))
  for name in ['verification.json','trace.json','replay.mp4']:bindings[str((run/name).relative_to(ROOT))]=sha(run/name)
 review=read(a.review);assert review['viewed'] and set(review['reviewed_controls'])==set(expected) and all(review['reviewed_controls'].values())
 for p,h in review['images'].items():assert sha(ROOT/p)==h;bindings[p]=h
 for p in [base/'landmarks_candidate.json',base/'physical_design.json',ROOT/mapping['source_mesh'],ROOT/'scripts/signing_head_regions_v21.py',a.review,Path(__file__).resolve()]:bindings[str(p.relative_to(ROOT))]=sha(p)
 a.out.write_text(json.dumps(dict(status='PASS_AUTHORED_SHELL_ANCHOR_REACH',cases=rows,max_error_m=max(x['error_m'] for x in rows),bound_m=design['expected_bound_m'],bindings=bindings,scope='Released rigid robot-shell anchors and two independent reach controls only. No human facial-organ identity, lexical task success, contact-force certification or source reconstruction.'),indent=2))
if __name__=='__main__':main()
