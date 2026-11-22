"""Private object-contact diagnostics for source replay; no policy metric."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sports_object_scoring import sustained
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();rows=[]
for file in sorted(a.folder.glob('*/private_object_trace.npz')):
 with np.load(file) as z:
  t=z['time'];names=list(z['names']);j=names.index('tennis_racket') if 'tennis_racket' in names else 0;h=z['grip_force'][:,j] if 'tennis_racket' in names else z['hand_force'][:,j];intervals=sustained(h.max(1)>=.005,t,.02);end=t>=t[-1]-.15
  row={'number':int(file.parent.name),'hand_contact_peak_N':float(h.max()),'hand_contact_seconds':float((h.max(1)>=.005).sum()*np.median(np.diff(t))),'contact_intervals':[[float(t[b]),float(t[e-1])] for b,e in intervals],'end_speed_max_m_s':float(np.linalg.norm(z['linear_velocity'][end,j],axis=1).max()),'end_angular_speed_max_rad_s':float(np.linalg.norm(z['angular_velocity'][end,j],axis=1).max()),'floor_contact_seconds':float((z['floor_force'][:,j]>.005).sum()*np.median(np.diff(t)))}
  if 'tennis_racket' in names:
   head=z['position'][:,j]+Rotation.from_quat(z['quaternion_wxyz'][:,j][:,[1,2,3,0]]).apply(np.tile([0,.13,0],(len(t),1)));row['head_excursion_m']=float(np.linalg.norm(head-head[0],axis=1).max())
  rows.append(row)
(a.folder/'contact_diagnostics.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
