"""Measured robot shell anchors; never infer human facial organs or sign success."""
import hashlib,json
from pathlib import Path
import numpy as np
from signing_measured_v2 import rotation

def load(path,root):
 path=Path(path);root=Path(root);m=json.loads(path.read_text());source=root/m['source_mesh']
 if hashlib.sha256(source.read_bytes()).hexdigest()!=m['source_sha256']:raise ValueError('shell mesh binding changed')
 mesh=next(x for x in json.loads(source.read_text())['meshes'] if x['path']==m['mesh_path'])
 if mesh['rigid_parent']!=m['actual_rigid_parent'] or m['actual_rigid_parent']!='torso_link':raise ValueError('invalid shell rigid parent')
 points=np.asarray(mesh['points_in_rigid_parent_m'])
 for x in m['landmarks'].values():
  if not np.array_equal(points[x['vertex_index']],x['point_in_torso_m']):raise ValueError('anchor no longer exact released vertex')
 return m

def measure(frame,verification,mapping):
 names=[Path(x).name for x in verification['link_paths']]
 if len(names)!=len(set(names)) or names.count(mapping['actual_rigid_parent'])!=1:raise ValueError('missing/duplicate measured rigid parent')
 p=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
 if p.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('invalid measured transforms')
 i=names.index(mapping['actual_rigid_parent']);R=rotation(q[i]);points={k:(p[i]+R@np.asarray(x['point_in_torso_m'])).tolist() for k,x in mapping['landmarks'].items()}
 return dict(anchors_world_m=points,rigid_parent=mapping['actual_rigid_parent'],numerical_transform_uncertainty_m=float(8*np.finfo(np.float32).eps*max(1,np.max(abs(p)))),scope='Explicit authored robot shell points. No actual human mouth/eye/chin, task success or source-persona claim.')
