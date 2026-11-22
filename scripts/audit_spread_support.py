"""Inspect saved spreading particles against the frozen bread/board colliders.

Works for physical controls and model episodes. Model provenance and semantic
task scores are separate; this audit neither requires nor creates a model log.
The diagnostic uses the existing 1e-6 m numerical interior tolerance. It cannot
certify continuous collision or particle-radius contact from saved centers.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

INTERIOR_TOLERANCE_M = 1e-6


def check_trace(points, times):
    points = np.asarray(points)
    times = np.asarray(times)
    if (points.ndim != 3 or points.shape[-1] != 3 or not points.shape[0]
            or not points.shape[1] or times.shape != (points.shape[0],)):
        raise ValueError('Expected nonempty frame/particle/xyz data and matching times')
    if not np.isfinite(points).all() or not np.isfinite(times).all():
        raise ValueError('Nonfinite saved observation')
    if np.any(np.diff(times) < 0):
        raise ValueError('Saved timestamps go backwards')
    return points, times


def box_diagnostic(name, points, times, lower, upper):
    points, times = check_trace(points, times)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (lower.shape != (3,) or upper.shape != (3,)
            or not np.isfinite([lower, upper]).all() or np.any(upper <= lower)):
        raise ValueError('Invalid collider bounds')
    maximum_depth = -float('inf')
    maximum_count = frames_inside = 0
    first = worst = None
    for start in range(0, len(points), 32):
        part = points[start:start + 32]
        depth = np.minimum(part - lower, upper - part).min(axis=-1)
        maximum_depth = max(maximum_depth, float(depth.max()))
        counts = (depth > INTERIOR_TOLERANCE_M).sum(axis=1)
        frames_inside += int((counts > 0).sum())
        if counts.max() > maximum_count:
            maximum_count = int(counts.max())
            worst = start + int(counts.argmax())
        if first is None and np.any(counts > 0):
            first = start + int(np.flatnonzero(counts > 0)[0])
    return dict(name=name, world_bounds_m=[lower.tolist(), upper.tolist()],
                frames_with_centers_inside=frames_inside,
                maximum_centers_inside_in_one_frame=maximum_count,
                maximum_signed_center_depth_m=maximum_depth,
                first_time_s=None if first is None else float(times[first]),
                worst_time_s=None if worst is None else float(times[worst]))


def audit(run):
    from pxr import Usd, UsdGeom, UsdPhysics
    run = Path(run).resolve()
    evidence = run / 'job/evidence'
    read = lambda p: json.loads(p.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = read(evidence / 'result.json')
    meta = read(evidence / 'scene.json')
    initial = evidence / 'initial.usda'
    if sha(initial) != meta['scene_sha256']:
        raise ValueError('Frozen initial scene hash mismatch')
    stage = Usd.Stage.Open(str(initial))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    with np.load(evidence / 'trace.npz', allow_pickle=False) as archive:
        points, times = check_trace(archive['positions'], archive['times'])
    boxes = []
    for name, child in [('bread_slice', 'Bread'), ('cutting_board', 'Board')]:
        parent = stage.GetPrimAtPath('/World/Objects/' + name)
        prim = parent.GetChild(child)
        if (not UsdPhysics.RigidBodyAPI(parent).GetKinematicEnabledAttr().Get()
                or not UsdPhysics.CollisionAPI(prim) or not UsdGeom.Cube(prim)):
            raise ValueError('Expected kinematic cube support collider: ' + name)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        if np.max(np.abs(matrix[:3, :3] - np.diag(np.diag(matrix[:3, :3])))) >= 1e-8:
            raise ValueError('Rotated support needs an oriented-collider audit')
        bound = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        boxes.append(box_diagnostic(name, points, times, bound.GetMin(), bound.GetMax()))
    final = points[-1]
    inside = np.all(np.abs(final[:, :2] - np.asarray(meta['surface_center_m'])) <= .065, axis=1)
    z = meta['surface_z_m']
    band = (final[:, 2] >= z - .001) & (final[:, 2] <= z + .018)
    return dict(run=str(run), clip=report['parameters']['clip'], sample_count=len(points),
                support_boxes=boxes, final_height_breakdown=dict(
                    inside_bread_footprint=int(inside.sum()),
                    inside_footprint_and_height_band=int((inside & band).sum()),
                    inside_footprint_above_height_band=int((inside & (final[:, 2] > z + .018)).sum()),
                    inside_footprint_below_height_band=int((inside & (final[:, 2] < z - .001)).sum())),
                source_report_sha256=sha(evidence / 'result.json'),
                source_trace_sha256=sha(evidence / 'trace.npz'),
                frozen_initial_scene_sha256=sha(initial),
                numerical_interior_tolerance_m=INTERIOR_TOLERANCE_M,
                scope='Saved particle-center geometry only; semantic task, model provenance, '
                      'source fidelity and continuous collision remain separate.', model_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(clip=result['clip'], support_boxes=result['support_boxes'])))


if __name__ == '__main__':
    main()
