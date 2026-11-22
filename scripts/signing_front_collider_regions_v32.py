"""Released paired upper-front shell anchors projected onto actual convex head.
Authored paired eye-role proxies only; robot has no identified human eyes.
"""
import json,hashlib
from pathlib import Path
from signing_collider_regions_v29 import forward_boundary,world_point
VERSION='PAIRED-UPPER-FRONT-CONVEX-SHELL-32.0'
def mapping(body_map,visual_map):
 body=json.loads(Path(body_map).read_text());visual=json.loads(Path(visual_map).read_text());meshes=[m for m in body['meshes'] if m['collision_enabled'] and Path(m['path']).name.startswith('head_link')]
 if len(meshes)!=1 or meshes[0]['rigid_parent']!='torso_link':raise ValueError('unique actual head collider required')
 mesh=meshes[0];regions={}
 for side in ['right','left']:
  original=visual['landmarks']['front_upper_rim_'+side]['point_in_torso_m'];point=forward_boundary(mesh['points_in_rigid_parent_m'],original);regions[side]=dict(rigid_parent='torso_link',point_in_torso_m=point.tolist(),original_visual_anchor_m=original,forward_projection_m=float(point[0]-original[0]))
 if not regions['right']['point_in_torso_m'][1]<0<regions['left']['point_in_torso_m'][1]:raise ValueError('mirrored authored shell anchors')
 return dict(version=VERSION,regions=regions,collision_mesh_path=mesh['path'],body_map_sha256=hashlib.sha256(Path(body_map).read_bytes()).hexdigest(),visual_map_sha256=hashlib.sha256(Path(visual_map).read_bytes()).hexdigest(),scope=__doc__)
