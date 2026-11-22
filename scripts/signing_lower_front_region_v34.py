"""Authored lower-front shell mouth-role proxy, not a human anatomical claim.

The midpoint of independently mesh-identified left/right lower rim vertices
sets lateral coordinate and height. Project it to the enabled convex head
boundary; never use a concave visual indentation as an accessible contact.
No task ID, source/query motion, desired motor state or fitted trajectory.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from signing_collider_regions_v29 import forward_boundary, world_point

VERSION = 'AUTHORED-LOWER-FRONT-CONVEX-REGION-34.0'

def mapping(body_map, visual_map):
    body = json.loads(Path(body_map).read_text())
    visual = json.loads(Path(visual_map).read_text())
    meshes = [m for m in body['meshes'] if m['collision_enabled']
              and Path(m['path']).name.startswith('head_link')]
    if len(meshes) != 1 or meshes[0]['rigid_parent'] != 'torso_link':
        raise ValueError('unique enabled rigid head collider required')
    landmarks = visual['landmarks']
    right = np.asarray(landmarks['right_lower_rim']['point_in_torso_m'], float)
    left = np.asarray(landmarks['left_lower_rim']['point_in_torso_m'], float)
    chin = np.asarray(landmarks['front_lower_rim']['point_in_torso_m'], float)
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (right,left,chin)):
        raise ValueError('finite released rim landmarks required')
    if not right[1] < chin[1] < left[1] or not min(right[2],left[2]) > chin[2]:
        raise ValueError('mirrored or vertically inconsistent lower rim landmarks')
    anchor = (right + left) / 2
    point = forward_boundary(meshes[0]['points_in_rigid_parent_m'], anchor)
    return dict(version=VERSION, rigid_parent='torso_link',
                point_in_torso_m=point.tolist(), original_visual_anchor_m=anchor.tolist(),
                forward_projection_m=float(point[0]-anchor[0]),
                supporting_landmarks=['right_lower_rim','left_lower_rim','front_lower_rim'],
                collision_mesh_path=meshes[0]['path'],
                body_map_sha256=hashlib.sha256(Path(body_map).read_bytes()).hexdigest(),
                visual_map_sha256=hashlib.sha256(Path(visual_map).read_bytes()).hexdigest(),
                scope=__doc__, physical_visual_calibration='REQUIRED_BEFORE_TASK_GATE')
