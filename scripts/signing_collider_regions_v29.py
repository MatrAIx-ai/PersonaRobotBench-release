"""Geometry-derived external shell anchors on actual enabled convex colliders.

The lower-front anchor preserves the released visual rim's height and lateral
coordinate and projects forward to the enabled head convex boundary. It is an
explicit authored robot anatomical proxy, not an identified human chin.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from signing_measured_v2 import rotation
VERSION='ACTUAL-CONVEX-SHELL-REGIONS-29.0'
def forward_boundary(points,anchor):
 points=np.asarray(points,float);a=np.asarray(anchor,float)
 if points.ndim!=2 or points.shape[1]!=3 or a.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(a).all():raise ValueError('finite geometry required')
 planes=ConvexHull(points).equations;n,d=planes[:,:3],planes[:,3];mask=n[:,0]>1e-10
 if not mask.any():raise ValueError('no forward boundary')
 p=a.copy();p[0]=np.min((-d[mask]-n[mask,1:]@a[1:])/n[mask,0])
 if np.max(n@p+d)>1e-9 or p[0]<a[0]-1e-9:raise ValueError('anchor ray does not reach external forward hull')
 return p

def mapping(body_map,visual_map):
 body=json.loads(Path(body_map).read_text());visual=json.loads(Path(visual_map).read_text());meshes=[m for m in body['meshes'] if m['collision_enabled'] and Path(m['path']).name.startswith('head_link')]
 if len(meshes)!=1 or meshes[0]['rigid_parent']!='torso_link':raise ValueError('unique enabled rigid head collider required')
 a=visual['landmarks']['front_lower_rim']['point_in_torso_m'];p=forward_boundary(meshes[0]['points_in_rigid_parent_m'],a)
 return dict(version=VERSION,rigid_parent='torso_link',point_in_torso_m=p.tolist(),original_visual_anchor_m=a,forward_projection_m=float(p[0]-a[0]),collision_mesh_path=meshes[0]['path'],body_map_sha256=hashlib.sha256(Path(body_map).read_bytes()).hexdigest(),visual_map_sha256=hashlib.sha256(Path(visual_map).read_bytes()).hexdigest(),scope=__doc__)

def world_point(frame,v,m):
 names=[Path(x).name for x in v['link_paths']]
 if len(names)!=len(set(names)) or names.count(m['rigid_parent'])!=1:raise ValueError('unique measured rigid parent required')
 i=names.index(m['rigid_parent']);p=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
 if p.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q[i])-1)>1e-3:raise ValueError('invalid measured transform')
 return p[i]+rotation(q[i])@np.asarray(m['point_in_torso_m'])
