"""Offline generic calibration-pose design from actual rigid joints.
This is NOT an evaluated policy or a semantic checker. Proposed motor targets
require physical execution/readback; never substitute this prediction for evidence.
"""
import copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from signing_measured_v2 import rotation
from signing_arm_kinematics_v6 import JOINTS,differential

def predict(frame,v,side,target):
 f=copy.deepcopy(frame);names=[Path(x).name for x in v['link_paths']];ix={n:i for i,n in enumerate(names)};p=np.asarray(f['link_positions_m'],float);R=np.array([rotation(q) for q in f['link_quaternions_wxyz']]);q=np.asarray(f['joint_positions_rad'],float);ji={n:i for i,n in enumerate(v['joint_names'])};spec=v['physical_spec']
 for suffix,value in zip(JOINTS,target):
  name=side+'_'+suffix;m=spec['joint_frames'][name];parent=ix[m['parent']];pivot=p[parent]+R[parent]@np.array(m['local_position_m']);axis=R[parent]@rotation(m['local_rotation_wxyz'])@np.eye(3)['XYZ'.index(m['axis'])];change=Rotation.from_rotvec(axis*(value-q[ji[name]])).as_matrix();child=side+'_'+suffix.replace('_joint','_link');prefix=spec['links'][child]
  affected=[i for i,n in enumerate(names) if spec['links'][n].startswith(prefix) or (n.startswith(side+'_') and any(n.startswith(side+'_'+part) for part in ['hand_','thumb_','index_','middle_','ring_','pinky_']))]
  for i in affected:p[i]=pivot+change@(p[i]-pivot);R[i]=change@R[i]
  q[ji[name]]=value
 f['link_positions_m']=p.tolist();f['joint_positions_rad']=q.tolist();quats=Rotation.from_matrix(R).as_quat();f['link_quaternions_wxyz']=np.c_[quats[:,3],quats[:,:3]].tolist();return f

def solve(frame,v,side,goal):
 current=differential(frame,v)[side];lo,hi=np.array(current['joint_limits_rad']).T;initial=np.array(current['current_joint_rad']);goal=np.asarray(goal,float)
 if goal.shape!=(9,) or not np.isfinite(goal).all():raise ValueError('finite generic nine-feature target required')
 def residual(x):return np.array(differential(predict(frame,v,side,x),v)[side]['measured_feature'])-goal
 fit=least_squares(residual,initial,bounds=(lo+1e-5,hi-1e-5),max_nfev=180,ftol=1e-10,xtol=1e-10,gtol=1e-10)
 return dict(targets=dict(zip(current['joint_order'],fit.x.tolist())),predicted_max_error=float(abs(residual(fit.x)).max()),physical_validation_required=True)

def predict_thumb(frame,v,side,target):
 from signing_thumb_kinematics_v4 import JOINTS as THUMB
 f=copy.deepcopy(frame);names=[Path(x).name for x in v['link_paths']];ix={n:i for i,n in enumerate(names)};p=np.asarray(f['link_positions_m'],float);R=np.array([rotation(q) for q in f['link_quaternions_wxyz']]);q=np.asarray(f['joint_positions_rad'],float);ji={n:i for i,n in enumerate(v['joint_names'])};spec=v['physical_spec'];children=['CMC_VL','MC','MCP_VL','PP','DP']
 for suffix,child,value in zip(THUMB,children,target):
  name=side+'_thumb_'+suffix;m=spec['thumb_joint_frames'][name];parent=ix[m['parent']];pivot=p[parent]+R[parent]@np.array(m['local_position_m']);axis=R[parent]@rotation(m['local_rotation_wxyz'])@np.eye(3)['XYZ'.index(m['axis'])];change=Rotation.from_rotvec(axis*(value-q[ji[name]])).as_matrix();prefix=spec['links'][side+'_thumb_'+child]
  for i,n in enumerate(names):
   if spec['links'][n].startswith(prefix):p[i]=pivot+change@(p[i]-pivot);R[i]=change@R[i]
  q[ji[name]]=value
 f['link_positions_m']=p.tolist();f['joint_positions_rad']=q.tolist();quats=Rotation.from_matrix(R).as_quat();f['link_quaternions_wxyz']=np.c_[quats[:,3],quats[:,:3]].tolist();return f

def solve_thumb(frame,v,side,goal):
 from signing_thumb_kinematics_v4 import differential as thumb
 x=thumb(frame,v)[side];lo,hi=np.array(x['joint_limits_rad']).T;initial=np.clip(x['current_joint_rad'],lo+1e-5,hi-1e-5);goal=np.asarray(goal,float)
 if goal.shape!=(6,) or not np.isfinite(goal).all():raise ValueError('finite generic thumb target required')
 def residual(q):return np.array(thumb(predict_thumb(frame,v,side,q),v)[side]['measured_feature'])-goal
 fit=least_squares(residual,initial,bounds=(lo+1e-5,hi-1e-5),max_nfev=180)
 return dict(targets=dict(zip(x['joint_order'],fit.x.tolist())),predicted_features=thumb(predict_thumb(frame,v,side,fit.x),v)[side]['measured_feature'],predicted_max_error=float(abs(residual(fit.x)).max()),physical_validation_required=True)
