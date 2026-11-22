#!/usr/bin/env python3
"""CPU-only sampled collider diagnostics; never certifies a physical grasp.

Read immutable accepted FK and original URDF geometry. Signed distances are
negative inside a watertight, consistently wound positive-volume object mesh.
Missing colliders are reported; visual geometry is an explicitly separate
diagnostic fallback. Neither kinematic poses nor proximity imply contact force.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '6')
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from scene_motion_tracks import load_motion_tracks, sha256


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def origin_transform(node):
    node = node.find('origin')
    attrs = {} if node is None else node.attrib
    xyz = np.fromstring(attrs.get('xyz', '0 0 0'), sep=' ')
    rpy = np.fromstring(attrs.get('rpy', '0 0 0'), sep=' ')
    if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
        raise ValueError('Invalid URDF geometry origin')
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def geometry_mesh(node, urdf):
    """URDF mesh scale/origin and supported standard primitives, without repair."""
    geometry = node.find('geometry')
    if geometry is None or len(geometry) != 1:
        raise ValueError('Require exactly one URDF geometry primitive')
    shape = geometry[0]
    evidence = {'type': shape.tag, 'origin_4x4': origin_transform(node).tolist()}
    if shape.tag == 'mesh':
        path = Path(shape.attrib['filename'])
        if '://' in str(path):
            raise ValueError('Resolve package mesh URIs explicitly before geometric audit')
        path = (path if path.is_absolute() else Path(urdf).parent / path).resolve(strict=True)
        if path.read_bytes()[:40].startswith(b'version https://git-lfs'):
            raise ValueError(f'Unhydrated mesh: {path}')
        scale = np.fromstring(shape.get('scale', '1 1 1'), sep=' ')
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Require three positive finite URDF mesh scales')
        # Vertex welding for STL adjacency only; no hole filling, hull or normal repair.
        mesh = trimesh.load(path, force='mesh', process=True)
        mesh.apply_scale(scale)
        evidence.update(path=str(path), sha256=sha256(path), scale=scale.tolist(),
                        preprocessing='trimesh process=True vertex welding; no repair/hull/hole filling')
    elif shape.tag == 'box':
        size = np.fromstring(shape.attrib['size'], sep=' ')
        if size.shape != (3,) or np.any(size <= 0):
            raise ValueError('Invalid box dimensions')
        mesh = trimesh.creation.box(extents=size)
        evidence['size'] = size.tolist()
    elif shape.tag == 'sphere':
        radius = float(shape.attrib['radius'])
        if radius <= 0:
            raise ValueError('Invalid sphere radius')
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        evidence.update(radius=radius, approximation='icosphere subdivisions=2')
    elif shape.tag in {'cylinder', 'capsule'}:
        radius, length = float(shape.attrib['radius']), float(shape.attrib['length'])
        if radius <= 0 or length <= 0:
            raise ValueError('Invalid cylinder/capsule dimensions')
        mesh = (trimesh.creation.cylinder(radius=radius, height=length, sections=32)
                if shape.tag == 'cylinder' else
                trimesh.creation.capsule(radius=radius, height=length, count=[16, 16]))
        evidence.update(radius=radius, length=length, approximation='tessellated primitive')
    else:
        raise ValueError(f'Unsupported URDF geometry: {shape.tag}')
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError('Empty or invalid mesh')
    mesh.apply_transform(origin_transform(node))
    evidence.update(vertices=len(mesh.vertices), faces=len(mesh.faces),
                    watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                    signed_volume_m3=float(mesh.volume))
    return mesh, evidence


@dataclass
class Collider:
    link: str
    index: int
    mesh: trimesh.Trimesh
    evidence: dict


def load_colliders(urdf, *, visual_fallback=False):
    tree = ET.parse(urdf).getroot()
    colliders, inventory = [], []
    for link in tree.findall('link'):
        name = link.attrib['name']
        collisions = link.findall('collision')
        mass = link.find('inertial/mass')
        inventory.append({'link': name, 'collision_elements': len(collisions),
                          'mass_kg': float(mass.get('value')) if mass is not None else None,
                          'mass_provenance': 'asset parameter; not asserted as measured dataset mass'})
        selected = collisions or (link.findall('visual') if visual_fallback else [])
        for index, node in enumerate(selected):
            mesh, evidence = geometry_mesh(node, urdf)
            evidence.update(link=name, index=index,
                            role='collision' if collisions else 'VISUAL_ONLY_NO_COLLIDER')
            colliders.append(Collider(name, index, mesh, evidence))
    return colliders, inventory


def surface_samples(mesh, maximum):
    """Deterministic vertices + face centroids; not exhaustive surface coverage."""
    points = np.concatenate([np.asarray(mesh.vertices), np.asarray(mesh.triangles_center)])
    indices = np.unique(np.rint(np.linspace(0, len(points) - 1, min(maximum, len(points)))).astype(int))
    return points[indices]


def signed_probes(mesh, points):
    """Return unsigned proximity and optional signed distance (negative inside)."""
    query = trimesh.proximity.ProximityQuery(mesh)
    signed_valid = bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0)
    # The reconstructed knife has 54k faces. Trimesh expands triangle candidates
    # per query point; bound each batch to avoid a large transient allocation.
    chunks = [points[i:i + 128] for i in range(0, len(points), 128)]
    if signed_valid:
        signed = -np.concatenate([np.asarray(query.signed_distance(chunk)) for chunk in chunks])
        return np.abs(signed), signed
    unsigned = np.concatenate([np.asarray(query.on_surface(chunk)[1]) for chunk in chunks])
    return unsigned, None


def diagnostic_probes(mesh, points, proximity_ceiling=.020):
    """Prune provably irrelevant outside-AABB points, retaining exact summaries.

    Nearest vertex distance minus the mesh's largest edge is a lower bound on
    surface distance. A nearest vertex supplies an upper bound on the global
    minimum. Points beyond both this upper bound and every proximity threshold
    cannot affect the reported minimum/counts. Only outside-AABB points are
    discarded, so possible interior/penetrating points are always evaluated.
    Discarded distances are infinity and must not be exported as measured data.
    """
    cached = getattr(mesh, '_prb_audit_vertex_bounds', None)
    if cached is None:
        edge_max = float(np.linalg.norm(np.asarray(mesh.vertices)[mesh.edges[:, 0]]
                         - np.asarray(mesh.vertices)[mesh.edges[:, 1]], axis=1).max())
        cached = (cKDTree(np.asarray(mesh.vertices)), edge_max)
        mesh._prb_audit_vertex_bounds = cached
    tree, edge_max = cached
    vertex_distance = tree.query(points, workers=1)[0]
    inside_aabb = np.all((points >= mesh.bounds[0]) & (points <= mesh.bounds[1]), axis=1)
    ceiling = max(float(vertex_distance.min()), proximity_ceiling)
    keep = inside_aabb | (vertex_distance - edge_max <= ceiling + 1e-12)
    unsigned = np.full(len(points), np.inf)
    selected_unsigned, selected_signed = signed_probes(mesh, points[keep])
    unsigned[keep] = selected_unsigned
    signed = None
    if selected_signed is not None:
        signed = np.full(len(points), np.inf)
        signed[keep] = selected_signed
    return unsigned, signed, int(np.sum(keep))


def joint_limit_audit(urdf, names, values):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError('Invalid named joint array')
    joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
    result = []
    for index, name in enumerate(names):
        if name not in joints:
            raise ValueError(f'Joint absent from original URDF: {name}')
        joint = joints[name]; limit = joint.find('limit')
        if joint.get('type') == 'continuous':
            result.append({'joint': name, 'type': 'continuous', 'position_violation': 0.})
            continue
        if limit is None:
            raise ValueError(f'Missing joint bounds: {name}')
        lower, upper = float(limit.get('lower')), float(limit.get('upper'))
        violation = np.maximum(np.maximum(lower - values[:, index], values[:, index] - upper), 0)
        result.append({'joint': name, 'type': joint.get('type'), 'lower': lower, 'upper': upper,
                       'observed_min': float(values[:, index].min()), 'observed_max': float(values[:, index].max()),
                       'position_violation': float(violation.max()),
                       'violating_frames_over_1e_5': int(np.sum(violation > 1e-5))})
    return {'frames_checked': len(values), 'joints': result,
            'max_position_violation': max((r['position_violation'] for r in result), default=0.)}


def load_inputs(args):
    path = args.replay_evidence
    mounted = None
    if args.humanoid_evidence:
        mounted = json.loads(args.humanoid_evidence.read_text())
        binding = mounted.get('inputs', {}).get('accepted_replay')
        if not isinstance(binding, dict) or not binding.get('path') or not binding.get('sha256'):
            raise ValueError('Humanoid evidence needs inputs.accepted_replay={path,sha256}')
        path = Path(binding['path'])
        if sha256(path) != binding['sha256']:
            raise ValueError('Humanoid accepted replay SHA mismatch')
    tracks = load_motion_tracks(path)
    report = json.loads(Path(path).read_text())
    if tracks.metadata['dataset'] not in {'arctic', 'actionsense'}:
        raise ValueError('Initial interaction audit supports object-bearing ARCTIC/ActionSense only')
    import pyarrow.parquet as pq
    source = next(Path(x['path']) for x in report['source_files'] if x['sha256'] == tracks.metadata['source_motion_sha256'])
    row = pq.read_table(source).to_pylist()[0]
    if mounted is not None:
        from humanoid_source_retarget import load_humanoid_tracks
        original_object = tracks.actors['object']
        tracks = load_humanoid_tracks(args.humanoid_evidence)
        if (not np.array_equal(tracks.actors['object'].positions, original_object.positions)
                or not np.array_equal(tracks.actors['object'].quaternions_wxyz, original_object.quaternions_wxyz)):
            raise ValueError('Mounted robot changed the accepted object motion')
    return tracks, row, report


def run(args):
    start = time.monotonic()
    tracks, row, replay = load_inputs(args)
    frames = np.unique(np.rint(np.linspace(0, tracks.frame_count - 1,
        min(args.max_frames, tracks.frame_count))).astype(int))
    actors, inventories, assets = {}, {}, []
    for name in ('left', 'right', 'object'):
        actor = tracks.actors[name]
        urdf = Path(actor.provenance['urdf'])
        colliders, inv = load_colliders(urdf, visual_fallback=name == 'object')
        if not colliders:
            raise ValueError(f'No usable geometry: {name}')
        actors[name] = colliders; inventories[name] = inv
        assets += [{'path': str(urdf), 'sha256': sha256(urdf)}]
        assets += [{'path': c.evidence['path'], 'sha256': c.evidence['sha256']}
                   for c in colliders if 'path' in c.evidence]
    report = {'status': 'RUNNING', 'dataset': tracks.metadata['dataset'],
        'sample_id': tracks.metadata['sample_id'], 'user_id': tracks.metadata['user_id'],
        'source_motion_sha256': tracks.metadata['source_motion_sha256'],
        'accepted_replay': {'path': tracks.metadata['source_replay_evidence'],
                            'sha256': tracks.metadata['source_replay_evidence_sha256']},
        'runner_sha256': sha256(__file__), 'device': 'CPU', 'physics_simulation_executed': False,
        'dynamic_grasp_status': 'NOT_EVALUATED', 'personalized_goal_state_task_success': 'NOT_EVALUATED',
        'source_motion_modified': False, 'frame_indices': frames.tolist(),
        'source_frame_count': tracks.frame_count, 'all_frames_checked': len(frames) == tracks.frame_count,
        'surface_sampling': {'points_per_collider_max': args.points_per_collider,
            'method': 'deterministic vertices and triangle-centroid subsample; original collision origin/scale applied',
            'query_pruning': 'Outside object AABB only: nearest-vertex minus largest-mesh-edge lower bound; keeps exact global minimum, <=20mm proximity counts and all potential penetration samples',
            'limitation': 'Absence of sampled penetration does not certify absence of mesh intersections.'},
        'diagnostic_thresholds': {'penetration_failure_m': args.penetration_tolerance,
            'proximity_m': [0.005, 0.010, 0.020],
            'origin': 'explicit authored diagnostic thresholds, not ground-truth contact labels'},
        'actor_geometry': {name: [c.evidence for c in cs] for name, cs in actors.items()},
        'asset_inventory': inventories, 'source_assets': assets, 'joint_limits': {},
        'handle_region': {'released_semantic_region_available': False,
            'scope': 'Distances use complete named object parts; no inferred handle-region annotation.'}}
    if args.humanoid_evidence:
        humanoid = json.loads(args.humanoid_evidence.read_text())
        report['humanoid_evidence'] = {'path': str(args.humanoid_evidence.resolve()),
            'sha256': sha256(args.humanoid_evidence), 'motion': humanoid['motion'],
            'original_object_motion_unchanged': True,
            'g1_joint_limits': 'Verified by load_humanoid_tracks against exact original MuJoCo joint ranges',
            'scope': 'Mounted hand-object geometry; body/environment and self-collisions are not covered'}
    for name in ('left', 'right'):
        report['joint_limits'][name] = joint_limit_audit(tracks.actors[name].provenance['urdf'],
            row[f'{name}_robot_finger_joint_names'], row[f'robot_{name}_finger_joints'])
    moving = [j for j in ET.parse(tracks.actors['object'].provenance['urdf']).getroot().findall('joint')
              if j.get('type') != 'fixed']
    if moving:
        if len(moving) != 1:
            raise ValueError('Current source schema requires exactly one object articulation')
        report['joint_limits']['object'] = joint_limit_audit(tracks.actors['object'].provenance['urdf'],
            [moving[0].get('name')], np.asarray(row['object_articulation']).reshape(-1, 1))
    report['source_contact_fields'] = {k: {'shape': list(np.asarray(v).shape),
        'provenance': 'V2D mesh-distance-derived MANO contact estimate, not released ground-truth physical contact'}
        for k, v in row.items() if 'contact' in k and np.asarray(v).size}
    report['contact_estimation_reference'] = {
        'file': '/home/haichao/code/video_to_data/reconstruction/modules/v2d_task_library_loader/lib/contact_utils.py',
        'function': 'approximate_contact_with_id', 'default_proximity_threshold_m': .01}
    hand_clouds = {}
    for name in ('left', 'right'):
        a = tracks.actors[name]; all_points, labels = [], []
        for c in actors[name]:
            local = surface_samples(c.mesh, args.points_per_collider)
            index = a.link_names.index(c.link)
            R = Rotation.from_quat(a.quaternions_wxyz[frames, index], scalar_first=True).as_matrix()
            all_points.append(np.einsum('tij,nj->tni', R, local) + a.positions[frames, index, None])
            labels.extend([f'{c.link}/collision{c.index}'] * len(local))
        hand_clouds[name] = (np.concatenate(all_points, axis=1), labels)
    records = []
    object_actor = tracks.actors['object']
    for obj in actors['object']:
        oi = object_actor.link_names.index(obj.link)
        R = Rotation.from_quat(object_actor.quaternions_wxyz[frames, oi], scalar_first=True).as_matrix()
        for side in ('left', 'right'):
            world, labels = hand_clouds[side]
            local = np.einsum('tji,tnj->tni', R, world - object_actor.positions[frames, oi, None])
            unsigned, signed = [], []
            for selected_index, points in enumerate(local):
                distance, sdf, _ = diagnostic_probes(obj.mesh, points)
                unsigned.append(distance)
                if sdf is not None:
                    signed.append(sdf)
            unsigned = np.asarray(unsigned); signed = np.asarray(signed) if signed else None
            for i, frame in enumerate(frames):
                near = int(unsigned[i].argmin())
                records.append({'frame': int(frame), 'hand': side, 'object_part': obj.link,
                    'geometry_role': obj.evidence['role'], 'probe_count': len(labels),
                    'minimum_surface_distance_m': float(unsigned[i, near]),
                    'nearest_hand_collision_link': labels[near],
                    'sampled_points_within_5mm': int(np.sum(unsigned[i] <= .005)),
                    'sampled_points_within_10mm': int(np.sum(unsigned[i] <= .010)),
                    'signed_penetration_available': signed is not None,
                    'max_sampled_penetration_m': float(np.maximum(-signed[i], 0).max()) if signed is not None else None,
                    'sampled_points_penetrating_over_tolerance': int(np.sum(signed[i] < -args.penetration_tolerance)) if signed is not None else None})
            print(f'Checked {side} against {obj.link}: {len(frames)} frames', flush=True)
    report['object_has_actual_colliders'] = all(c.evidence['role'] == 'collision' for c in actors['object'])
    report['signed_penetration_available_all_object_parts'] = all(r['signed_penetration_available'] for r in records)
    penetrations = [r['max_sampled_penetration_m'] for r in records if r['max_sampled_penetration_m'] is not None]
    report['summary'] = {'max_sampled_penetration_m': max(penetrations, default=None),
        'hand_part_frames_penetrating_over_tolerance': sum(bool(r['sampled_points_penetrating_over_tolerance']) for r in records),
        'frames_any_surface_proximity_10mm': len({r['frame'] for r in records if r['minimum_surface_distance_m'] <= .010}),
        'minimum_surface_distance_m': min(r['minimum_surface_distance_m'] for r in records),
        'max_joint_limit_violation': max(r['max_position_violation'] for r in report['joint_limits'].values())}
    if not report['object_has_actual_colliders']:
        report['geometry_gate'] = 'BLOCKED_OBJECT_COLLIDERS_MISSING'
    elif not report['signed_penetration_available_all_object_parts']:
        report['geometry_gate'] = 'BLOCKED_SIGNED_PENETRATION_UNRELIABLE'
    elif (report['summary']['max_sampled_penetration_m'] > args.penetration_tolerance
          or report['summary']['max_joint_limit_violation'] > 1e-5):
        report['geometry_gate'] = 'FAIL_SAMPLED_PENETRATION_OR_JOINT_LIMIT'
    else:
        report['geometry_gate'] = 'PASS_SAMPLED_GEOMETRY_ONLY'
    report['limitations'] = [
        'Pose-driven geometry audit only; no gravity, contact force, friction, grasp/release, controller, balance or task success evaluated.',
        'Signed distance is negative inside the loaded watertight positive-volume object mesh; it is not simulator contact depth.',
        'A sampled negative point proves penetration at that point; no negative samples does not prove global collision freedom.',
        'Some hand meshes are not watertight; they are used as surface query samples, not reliable reverse-containment solids.',
        'Actual URDF collision geometry is used; no artificial hull replacement. Simulator cooking may differ and needs its own verification.',
        'No person-specific grasp region or sensitive metadata is inferred. Source contact estimates are derived and remain distinct from observations.',
        'A fixed joint, welded attachment, kinematic object teleport or prewritten object trajectory cannot demonstrate a friction grasp.',
        'This does not check robot self-collision, environment clearance or all object-object collision pairs.']
    report['source_assets_unchanged'] = all(sha256(x['path']) == x['sha256'] for x in assets)
    report['status'] = 'COMPLETED_GEOMETRIC_DIAGNOSTIC'
    report['elapsed_seconds'] = time.monotonic() - start
    with (args.output / 'frame_geometry.jsonl').open('w') as f:
        for row in records:
            f.write(json.dumps(row, allow_nan=False) + '\n')
    report['frame_geometry_sha256'] = sha256(args.output / 'frame_geometry.jsonl')
    save(args.output / 'interaction_audit.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'geometry_gate', 'summary', 'elapsed_seconds')}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--replay-evidence', '--accepted-replay', dest='replay_evidence', type=Path)
    source.add_argument('--humanoid-evidence', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-frames', type=int, default=60)
    p.add_argument('--points-per-collider', type=int, default=128)
    p.add_argument('--penetration-tolerance', type=float, default=.002)
    a = p.parse_args()
    if not 1 <= a.max_frames <= 1000 or not 8 <= a.points_per_collider <= 512 or not 0 <= a.penetration_tolerance <= .02:
        p.error('Require1–1000frames,8–512points/collider and0–.02m penetration tolerance')
    a.output = a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Use a fresh output directory; earlier audit artifacts are immutable')
    a.output.mkdir(parents=True, exist_ok=True)
    try:
        run(a)
    except Exception as e:
        save(a.output / 'interaction_audit.json', {'status': 'FAIL_AUDIT', 'error': str(e),
            'traceback': traceback.format_exc(), 'physics_simulation_executed': False,
            'dynamic_grasp_status': 'NOT_EVALUATED'})
        raise


if __name__ == '__main__':
    main()
