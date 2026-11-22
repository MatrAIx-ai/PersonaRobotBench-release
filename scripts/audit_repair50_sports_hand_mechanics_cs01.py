"""Audit real held-control hand geometry and measured joint anchors, not task scores."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from audit_initial_prop_overlaps import solid_points
from interaction_geometry import joint_graph
from fit_racket_scene_objects import hull, depth

p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
p.add_argument('--number', type=int, required=True); p.add_argument('--output', type=Path, required=True)
a = p.parse_args(); summary = json.loads((a.run/'report.json').read_text())
row = next(x for x in summary['samples'] if x['number'] == a.number)
assert row['diagnostic_robot_mode'].startswith('held_initial'), 'Kinematic parent poses are constant only in the held control'
folder = a.run/str(a.number); scene = folder/'private_initial_scene.usdc'; trace = folder/'private_object_trace.npz'
stage = Usd.Stage.Open(str(scene)); cache = UsdGeom.XformCache()
with np.load(trace, allow_pickle=False) as z:
    paths = z['dynamic_finger_body_paths'].tolist(); times = z['time'].copy()
    poses = np.broadcast_to(np.eye(4), (len(times), len(paths), 4, 4)).copy()
    poses[:, :, :3, 3] = z['dynamic_finger_positions_m']
    poses[:, :, :3, :3] = Rotation.from_quat(z['dynamic_finger_quaternions_wxyz'][..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(len(times), len(paths), 3, 3)
excluded = set(); shapes = []
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(prim); parents = joint.GetBody0Rel().GetTargets(); children = joint.GetBody1Rel().GetTargets()
        if parents and children and not joint.GetCollisionEnabledAttr().Get():
            excluded.add(frozenset([str(parents[0]), str(children[0])]))
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False: continue
    owner = prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI): owner = owner.GetParent()
    vertices = solid_points(prim, cache)
    shapes.append((str(prim.GetPath()), str(owner.GetPath()), vertices.min(0), vertices.max(0), vertices))
overlaps = []
for i, (name, owner, lo, hi, vertices) in enumerate(shapes):
    for other, other_owner, other_lo, other_hi, other_vertices in shapes[i+1:]:
        if not (owner in paths or other_owner in paths) or owner == other_owner: continue
        if frozenset([owner, other_owner]) in excluded: continue
        if (np.minimum(hi, other_hi)-np.maximum(lo, other_lo) <= 0).any(): continue
        radius = depth(hull(vertices), hull(other_vertices))
        if radius > .0003:
            overlaps.append(dict(left=name, right=other, convex_interior_radius_m=radius))
_, graph = joint_graph(stage); anchors = []
for parent, child, name, j0, j1, axis in graph:
    if child not in paths: continue
    parent_pose = poses[:, paths.index(parent)] if parent in paths else np.broadcast_to(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T, (len(times), 4, 4))
    child_pose = poses[:, paths.index(child)]
    error = np.linalg.norm((parent_pose@j0)[:, :3, 3]-(child_pose@j1)[:, :3, 3], axis=-1)
    anchors.append(dict(joint=name, first_step_error_m=float(error[0]), p95_error_m=float(np.percentile(error, 95)), maximum_error_m=float(error.max())))
result = dict(id=a.number, status='FAIL_HAND_MECHANICAL_VALIDITY' if overlaps or any(x['maximum_error_m'] > .001 for x in anchors) else 'PASS_BOUNDED_HELD_HAND_MECHANICS_ONLY',
    scope='Initial convex collisions and held-control joint anchors only, not task or persona success',
    evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{a.number}',
    scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(), trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    initial_dynamic_finger_cross_body_overlaps=overlaps, joint_anchor_measurements=anchors,
    threshold_provenance='0.3 mm interior-radius numerical tolerance; 1 mm anchor-integrity diagnostic, not an outcome threshold',
    source_arrays_or_timestamps_modified=False)
with a.output.open('x') as stream: json.dump(result, stream, indent=2)
print(result['status'], 'initial overlaps:', len(overlaps))
