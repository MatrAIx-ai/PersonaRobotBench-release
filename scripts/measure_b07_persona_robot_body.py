"""Private retrospective geometry-proxy diagnostic from actual robot state.

Never regrades historical Persona outcomes. Future criteria must be frozen
before inference. Mechanical wrists and initial surface height are explicit
cross-embodiment proxies, not validated human behavioral preferences.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_bridge.body_features import anatomical_coordinates, derived_trace
from persona_bridge.v2d import V2DHandoff
from persona_bridge.v2d_criteria import FrozenV2DCriteria, score_v2d_episode


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measured_reference_height(scene, paths, positions, quats, upward):
    """Executed surface bounds at the first measured pose; no spec constant."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(scene))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError('Executed scene must use metres')
    cache = UsdGeom.XformCache()
    extrema, used, unsupported = [], [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        owner = prim
        while owner and not owner.IsPseudoRoot() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner or owner.IsPseudoRoot() or str(owner.GetPath()) not in paths:
            raise ValueError('Robot geometry has no measured rigid owner: '+str(prim.GetPath()))
        k = paths.index(str(owner.GetPath()))
        matrix = np.asarray(cache.ComputeRelativeTransform(prim, owner)[0])
        rotation = Rotation.from_quat(np.roll(quats[k], -1)).as_matrix()
        # local row coordinates -> owner row -> world column rotation.
        projection = matrix[:3, :3] @ rotation.T @ upward
        offset = float((matrix[3, :3] @ rotation.T + positions[k]) @ upward)
        if prim.IsA(UsdGeom.Mesh):
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError('Invalid robot mesh')
            values = vertices @ projection + offset
            low, high = float(values.min()), float(values.max())
        else:
            if prim.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
                extent = half*abs(projection).sum()
            elif prim.IsA(UsdGeom.Sphere):
                extent = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())*np.linalg.norm(projection)
            elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
                shape = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(prim)
                axis = 'XYZ'.index(shape.GetAxisAttr().Get())
                radial = np.delete(projection, axis)
                radius, half = float(shape.GetRadiusAttr().Get()), float(shape.GetHeightAttr().Get())/2
                extent = half*abs(projection[axis]) + radius*(
                    np.linalg.norm(projection) if prim.IsA(UsdGeom.Capsule) else np.linalg.norm(radial))
            else:
                unsupported.append(str(prim.GetPath()))
                continue
            low, high = float(offset-extent), float(offset+extent)
        extrema.append((low, high)); used.append(str(prim.GetPath()))
    if unsupported or not extrema:
        raise ValueError('Incomplete robot surface-height measurement: '+str(unsupported))
    low = min(x[0] for x in extrema); high = max(x[1] for x in extrema)
    return high-low, dict(method='executed_robot_mesh_and_analytic_surface_extent_in_initial_anatomical_up',
        source_sha256=sha(scene), geometry_count=len(used), geometry_paths=used,
        minimum_projection_m=low, maximum_projection_m=high,
        reference_pose='First recorded measured body poses, preceding task action window',
        interpretation='Initial fitted/robot surface stature proxy; not anthropometric ground truth or hardware validation')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('episode', 'criteria-candidate', 'handoff', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    e = read(a.episode/'episode.json')
    if (e['status'] != 'MEASURED_POLICY_EPISODE' or sha(a.episode/'measured_state.npz') != e['trace_sha256']
            or sha(a.episode/'asset_scene.usdc') != e['asset_scene_sha256']):
        raise ValueError('Actual completed hash-bound episode required')
    payload, criteria = read(a.handoff), read(a.criteria_candidate)
    handoff = V2DHandoff(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))
    if criteria['eligible_for_historical_persona_regrading'] is not False:
        raise ValueError('Candidate diagnostic must not regrade historical trials')
    with np.load(a.episode/'measured_state.npz', allow_pickle=False) as z:
        paths = z['body_paths'].tolist(); positions = z['body_position_m']; quats = z['body_quaternion_wxyz']
        clock = z['time_s']
    mapping = dict(left_hip='left_hip_pitch_link', right_hip='right_hip_pitch_link',
        left_shoulder='left_shoulder_pitch_link', right_shoulder='right_shoulder_pitch_link',
        left_wrist='left_wrist_yaw_link', right_wrist='right_wrist_yaw_link')
    points = {key: positions[:, paths.index('/World/Robot/'+suffix)] for key, suffix in mapping.items()}
    _, basis, _ = anatomical_coordinates(points, 1.)
    height, height_evidence = measured_reference_height(a.episode/'asset_scene.usdc', paths,
        positions[0], quats[0], basis[0, :, 1])
    if not .5 < height < 3:
        raise ValueError('Robot measured reference height invalid')
    # Precisely retain action-window states; exclude reset and terminal padding.
    start, end = e['actions'][0]['start_s'], e['actions'][-1]['end_s']
    selected = (clock >= start) & (clock <= end)
    points = {key: value[selected] for key, value in points.items()}
    trace = derived_trace(points, clock[selected], reference_height_m=height,
        height_evidence=height_evidence,
        binding=dict(source_dataset=payload['binding']['source_dataset'], user_id=payload['binding']['user_id'],
            sample_id=payload['binding']['query_id'], source_record_sha256=payload['binding']['source_record_sha256']),
        kind='measured_simulator_state', source_sha256=e['trace_sha256'],
        extractor='measure_b07_persona_robot_body.py:'+sha(__file__))
    trace['measurement_provenance']['actual_landmark_mapping'] = mapping
    trace['measurement_provenance']['scored_action_window_s'] = [start, end]
    trace['measurement_provenance']['landmark_limitations'] = [
        'Mechanical hip/shoulder/wrist joint origins approximate anatomical landmarks.',
        'Human neutral-template and initial robot surface heights are explicit fitted stature proxies.',
        'No hidden pose offsets, wrist registration or source array/time edits.']
    result = score_v2d_episode(FrozenV2DCriteria(json.dumps(criteria, sort_keys=True)), handoff,
        trace, task_success=e['task_success'], task_checker_evidence=dict(
            sha256=sha(a.episode/'task_checker.private.json'), checker='frozen_v2d_task_checker'))
    a.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('trace.private.json', trace), ('diagnostic_score.private.json', result)]:
        (a.output/name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    report = dict(id=e['id'], episode_sha256=sha(a.episode/'episode.json'),
        source_trace_sha256=e['trace_sha256'], robot_reference_height_m=height,
        observed_action_frames=int(selected.sum()), derived_frames=len(trace['frames']),
        proxy_diagnostic_persona_status=result['persona_status'], historical_Persona='UNVERIFIED',
        historical_scores_modified=False, benchmark_persona_validated=False,
        candidate_frozen_before_historical_inference=False, new_model_calls=0, new_physics_steps=0,
        scope=__doc__, remaining=['Prospective freeze before a future authorized trial',
            'Matched behavioral consistency/violation controls', 'Identity/action/object confound validation'])
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
