"""Read-only input-hull diagnostic of the complete authored456 approach."""
from pathlib import Path
import argparse
import os
import itertools
import json
import sys

import numpy as np
from pxr import Usd, UsdGeom

FROZEN = Path('/home/haichao/code/PersonaRobotBench-arctic456-immutable-producer-20261114')
os.environ['PRB_ARCTIC_REGISTRY_SOURCE456']='1'
sys.path.insert(0, str(FROZEN / 'scripts'))
from arctic_g1_kinematics import load_candidate, pose_matrix
from prepare_arctic_g1_candidate import artifact, validate_action
from audit_arctic_g1_initial_collisions import inventory, convex_intersection_radius


def moved(row, delta):
    result = dict(row)
    for name in ('inner', 'outer'):
        normals = row[name][:, :3] @ delta[:3, :3].T
        result[name] = np.c_[normals, row[name][:, 3] - normals @ delta[:3, 3]]
    corners = np.array(list(itertools.product(*zip(row['low'], row['high']))))
    points = corners @ delta[:3, :3].T + delta[:3, 3]
    result['low'], result['high'] = points.min(0), points.max(0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--passive-review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--number', type=int, choices=(456,), required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    model, spec = load_candidate(args.prepared)
    assert spec['number'] == args.number
    _, colliders, _, unsupported, _ = inventory(args.prepared)
    assert not unsupported
    stage = Usd.Stage.Open(str(args.prepared / spec['scene']))
    cache = UsdGeom.XformCache()
    baseline = model.poses(spec['initial_joint_positions_rad'])
    review = json.loads(args.passive_review.read_text())
    assert review['status'] == 'PASS_OWN_CAPSULE_PASSIVE_NATIVE_READBACK_ONLY' and review['number'] == args.number and review['all_rows_valid_awake']
    for key in ('guard', 'verification', 'trace', 'job'):
        assert artifact(review[key]['path']) == review[key]
    scene = []
    for row in colliders:
        if row['role'] not in ('object', 'table'):
            continue
        if row['role'] == 'object':
            body = review['body_poses'][row['owner']]
            native_pose = pose_matrix(body['position_m'], body['quaternion_wxyz'])
            original = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])), dtype=float).T
            row = moved(row, native_pose @ np.linalg.inv(original))
        scene.append(row)
    plan = json.loads(args.plan.read_text())
    current = dict(spec['initial_joint_positions_rad'])
    samples, intersections = [], []
    robot = [row for row in colliders if row['role'] == 'robot']
    for step, action in enumerate(plan['steps']):
        target, _ = validate_action(action, spec['joints'], current)
        for fraction in np.linspace(0., 1., 25):
            q = {name: current[name] + float(fraction) * (target[name] - current[name]) for name in current}
            poses = model.poses(q)
            hits = []
            for original in robot:
                row = moved(original, poses[original['owner']] @ np.linalg.inv(baseline[original['owner']]))
                for other in scene:
                    if np.any(np.minimum(row['high'], other['high']) - np.maximum(row['low'], other['low']) < -1e-8):
                        continue
                    outer = convex_intersection_radius(row['outer'], other['outer'])
                    if outer <= 1e-7:
                        continue
                    inner = convex_intersection_radius(row['inner'], other['inner'])
                    hit = dict(step=step, fraction=float(fraction), robot_collider=row['path'], robot_owner=row['owner'],
                        scene_collider=other['path'], scene_owner=other['owner'], inner_radius_m=inner, outer_radius_m=outer)
                    hits.append(hit)
                    intersections.append(hit)
            samples.append(dict(step=step, fraction=float(fraction), positive_or_ambiguous_intersections=len(hits)))
        current = target
    nonhand = [row for row in intersections if not row['robot_owner'].startswith('/World/Robot/RightHand/')]
    table = [row for row in intersections if row['scene_owner'] == '/World/Table']
    result = dict(status='INPUT_HULL_PATH_REVIEW_COMPLETE', number=args.number, candidate=artifact(args.prepared / 'g1_candidate.json'),
        plan=artifact(args.plan), passive_review=artifact(args.passive_review), auditor=artifact(__file__),
        scope='150 sampled native joint-interpolation input hulls versus same-source measured passive object poses and unchanged table. No cooked/dynamic/contact/force or continuous-path certificate.',
        samples=samples, all_intersections=intersections, non_right_hand_intersections=nonhand, table_intersections=table,
        robot_collider_count=len(robot), scene_collider_count=len(scene), original_criteria_changed=False,
        models=0, simulations=0, source_persona_outcome='NOT_VALIDATED')
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], samples=len(samples), intersections=len(intersections), nonhand=len(nonhand), table=len(table),
        maximum_input_radius_m=max((row['outer_radius_m'] for row in intersections), default=0))))


if __name__ == '__main__':
    main()
