"""External upper-side robot shell anchors; authored temple-role proxies only."""
import json,hashlib
from pathlib import Path
import numpy as np
from signing_collider_regions_v29 import forward_boundary,world_point
VERSION='ACTUAL-UPPER-LATERAL-SHELL-REGIONS-30.0'
def mapping(body_map,visual_map,side='right'):
 if side not in ['left','right']:raise ValueError('explicit side required')
 body=json.loads(Path(body_map).read_text());visual=json.loads(Path(visual_map).read_text());meshes=[m for m in body['meshes'] if m['collision_enabled'] and Path(m['path']).name.startswith('head_link')]
 if len(meshes)!=1 or meshes[0]['rigid_parent']!='torso_link':raise ValueError('unique enabled head collider required')
 a=np.asarray(visual['landmarks'][side+'_upper_shell']['point_in_torso_m']);points=np.asarray(meshes[0]['points_in_rigid_parent_m']);sign=1 if side=='left' else -1;basis=np.array([[0,sign,0],[1,0,0],[0,0,1.]])
 p=basis.T@forward_boundary(points@basis.T,basis@a)
 return dict(version=VERSION,side=side,rigid_parent='torso_link',point_in_torso_m=p.tolist(),original_visual_anchor_m=a.tolist(),outward_projection_m=float(sign*(p[1]-a[1])),collision_mesh_path=meshes[0]['path'],body_map_sha256=hashlib.sha256(Path(body_map).read_bytes()).hexdigest(),visual_map_sha256=hashlib.sha256(Path(visual_map).read_bytes()).hexdigest(),scope=__doc__)
