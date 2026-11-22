"""Compare reported convex-proxy overlaps with unchanged CAD triangle meshes.

Read-only diagnostic. Triangle intersection or closed-volume containment is
evidence against merely blaming the convex hull. No collision API is disabled,
no geometry is changed, and this is not a scene/physics success certificate.
"""
from pathlib import Path
import argparse
import hashlib
import json
from collections import Counter
import numpy as np
import coal
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from interaction_geometry import joint_graph, forward_kinematics
from audit_initial_prop_overlaps import solid_points
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter as load_wrists
from inferred_finger_adapter import load_adapter as load_fingers
from source_pose_sampling import between_positions, between_quaternions


def bvh(vertices, triangles):
    points = coal.StdVec_Vec3s()
    faces = coal.StdVec_Triangle()
    for point in vertices:
        points.append(point)
    for face in triangles:
        faces.append(coal.Triangle(*map(int, face)))
    model = coal.BVHModelOBBRSS()
    model.beginModel(len(triangles), len(vertices))
    model.addSubModel(points, faces)
    model.endModel()
    return model


def intersects(a, am, b, bm):
    result = coal.CollisionResult()
    count = coal.collide(a, coal.Transform3s(am[:3, :3], am[:3, 3]),
                         b, coal.Transform3s(bm[:3, :3], bm[:3, 3]),
                         coal.CollisionRequest(), result)
    return bool(count)


def winding(point, vertices, triangles):
    a, b, c = (vertices[triangles[:, i]] - point for i in range(3))
    al, bl, cl = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
    denominator = al * bl * cl + np.einsum('ij,ij->i', a, b) * cl
    denominator += np.einsum('ij,ij->i', b, c) * al + np.einsum('ij,ij->i', c, a) * bl
    return float(np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi))


def topology(vertices, triangles):
    # Weld only the topology lookup, leaving all CAD coordinates/BVH untouched.
    _, inverse = np.unique(np.round(vertices, 10), axis=0, return_inverse=True)
    welded = inverse[triangles]
    directed = Counter((int(a), int(b)) for face in welded
                       for a, b in zip(face, np.roll(face, -1)))
    closed_oriented = all(count == 1 and directed[(b, a)] == 1
                          for (a, b), count in directed.items())
    neighbours = {}
    for face in welded:
        for a, b in zip(face, np.roll(face, -1)):
            neighbours.setdefault(int(a), set()).add(int(b))
            neighbours.setdefault(int(b), set()).add(int(a))
    unseen = set(neighbours)
    representatives = []
    while unseen:
        first = next(iter(unseen))
        representatives.append(int(np.flatnonzero(inverse == first)[0]))
        todo = [first]
        unseen.remove(first)
        while todo:
            for nxt in neighbours[todo.pop()]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    todo.append(nxt)
    return closed_oriented, representatives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--number', type=int, required=True)
    parser.add_argument('--wrists', type=Path, required=True)
    parser.add_argument('--fingers', type=Path, required=True)
    parser.add_argument('--collision-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    input_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [args.wrists,args.fingers,args.collision_report]}
    (args.output / 'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
    # Analytical surface-query controls; these are not task physical controls.
    vertices = np.array([[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],
                         [-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]])
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    box = bvh(vertices, faces)
    identity = np.eye(4)
    displaced = identity.copy()
    displaced[0, 3] = 1.1
    assert not intersects(box, identity, box, displaced)
    displaced[0, 3] = .8
    assert intersects(box, identity, box, displaced)
    assert abs(abs(winding(np.zeros(3), vertices, faces)) - 1) < 1e-10
    assert abs(winding(np.array([2., 0., 0.]), vertices, faces)) < 1e-10
    assert topology(vertices, faces)[0]
    root = Path(__file__).resolve().parents[1]
    source, source_file, source_sha = source_for(args.number)
    wrists, _ = load_wrists(args.wrists, source, source_sha, args.number)
    fingers, _ = load_fingers(args.fingers, source, source_sha, args.number)
    report = json.loads(args.collision_report.read_text())
    assert report['source_motion_sha256'] == source_sha
    row = next(x for x in json.loads((root / 'motion_player/task_models/index.json').read_text())['samples']
               if x['number'] == args.number)
    scene = root / row['scene']
    stage = Usd.Stage.Open(str(scene / 'initial.usda'))
    flattened_scene_sha256=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
    scene_spec_sha256=hashlib.sha256((scene/'scene.json').read_bytes()).hexdigest()
    cache = UsdGeom.XformCache()
    spec = json.loads((scene / 'scene.json').read_text())
    _, graph = joint_graph(stage)
    chains = {side: [j for j in graph if j[2].startswith(side + '_wrist_')
                    or j[1].startswith('/World/Robot/' + side + '_hand/')]
              for side in ['left', 'right']}
    paths = {hit[key] for step in report['overlap_steps'] for hit in step['overlaps'] for key in ['a', 'b']}
    shapes = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        assert prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube), 'Only exact CAD meshes and native boxes supported'
        owner = prim
        while not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        m = np.asarray(cache.GetLocalToWorldTransform(owner)).T
        points = (solid_points(prim, cache) - m[:3, 3]) @ m[:3, :3]
        if prim.IsA(UsdGeom.Cube):
            # Map the controlled cube topology to solid_points x/y/z order.
            permutation = np.array([0,4,6,2,1,5,7,3])
            triangles = permutation[faces]
        else:
            mesh = UsdGeom.Mesh(prim)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
            triangles, start = [], 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face = indices[start:start + count]
                triangles.extend([[face[0], face[i], face[i + 1]] for i in range(1, count - 1)])
                start += count
            triangles = np.asarray(triangles)
        closed, components = topology(points, triangles)
        shapes[path] = dict(owner=str(owner.GetPath()), points=points, triangles=triangles,
                            model=bvh(points, triangles), closed_oriented=closed, representatives=components)
    results = []
    for step in report['overlap_steps']:
        k, u = step['source_frame'], step['u']
        positions = between_positions(source['g1_positions_m'][k], source['g1_positions_m'][k + 1], u)
        quaternions = between_quaternions(source['g1_quaternions_wxyz'][k], source['g1_quaternions_wxyz'][k + 1], u)
        poses = {}
        for i, name in enumerate(source['g1_link_names']):
            m = np.eye(4)
            m[:3, :3] = Rotation.from_quat(quaternions[i][[1,2,3,0]]).as_matrix()
            m[:3, 3] = positions[i]
            poses['/World/Robot/' + name] = m
        refs = {**spec['initial_joint_positions_rad'],
                **dict(zip(source['joint_names'], (1-u)*source['joint_positions_rad'][k] + u*source['joint_positions_rad'][k+1])),
                **{name: (1-u)*fingers[k][name] + u*fingers[k+1][name] for name in fingers[0]},
                **{name: (1-u)*wrists[k][name] + u*wrists[k+1][name] for name in wrists[0]}}
        for path, m in forward_kinematics(poses['/World/Robot/pelvis'], graph, refs).items():
            poses.setdefault(path, m)
        for side, chain in chains.items():
            elbow = '/World/Robot/' + side + '_elbow_link'
            poses.update(forward_kinematics(poses[elbow], chain, refs, elbow))
        for hit in step['overlaps']:
            a, b = (shapes[hit[key]] for key in ['a', 'b'])
            am, bm = poses[a['owner']], poses[b['owner']]
            surface_hit = intersects(a['model'], am, b['model'], bm)
            inside = []
            if not surface_hit:
                for outer, om, inner, im in [(a, am, b, bm), (b, bm, a, am)]:
                    if not outer['closed_oriented']:
                        continue
                    for representative in inner['representatives']:
                        point = (im[:3,:3] @ inner['points'][representative] + im[:3,3] - om[:3,3]) @ om[:3,:3]
                        value = winding(point, outer['points'], outer['triangles'])
                        if abs(value) > .5:
                            inside.append(float(value))
            classification = ('ACTUAL_CAD_SURFACE_INTERSECTION' if surface_hit else
                              'ACTUAL_CLOSED_CAD_CONTAINMENT' if inside else
                              'CONVEX_PROXY_ONLY_OVERLAP' if a['closed_oriented'] and b['closed_oriented'] else
                              'NO_SURFACE_HIT_BUT_OPEN_OR_NONMANIFOLD_VOLUME_UNRESOLVED')
            results.append(dict(step=step['step'], source_frame=k, u=u, a=hit['a'], b=hit['b'],
                                proxy_interior_radius_m=hit['interior_radius_m'], classification=classification,
                                mesh_a_closed_oriented=a['closed_oriented'], mesh_b_closed_oriented=b['closed_oriented']))
    assert hashlib.sha256(source_file.read_bytes()).hexdigest() == source_sha
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in input_hashes.items())
    assert hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()==flattened_scene_sha256
    result = dict(status='READ_ONLY_CAD_VS_CONVEX_PROXY_DIAGNOSTIC', number=args.number,
                  source_motion_sha256=source_sha, source_arrays_or_timestamps_modified=False,
                  input_file_hashes_unchanged=input_hashes,flattened_scene_sha256=flattened_scene_sha256,scene_spec_sha256=scene_spec_sha256,
                  reported_overlap_samples=len(report['overlap_steps']),unique_collider_pairs=len({tuple(sorted([x['a'],x['b']])) for x in results}),
                  colliders_or_scene_modified=False, physical_or_task_success='NOT_VALIDATED',
                  analytical_query_controls='PASS_NOT_TASK_PHYSICAL_CONTROLS',
                  classifications=dict(Counter(x['classification'] for x in results)), samples=results)
    (args.output / 'report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'samples'}), flush=True)


if __name__ == '__main__':
    main()
