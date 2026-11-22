"""Bind an actual B07 evaluation to controls and independently checked evidence.

Reports facts and limits for delivery review. It does not grant task, physical,
persona, hardware or source-motion success, or decide publication is complete.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_b07_astra_evidence import canonical, read, sha


def exact_numeric(a, b):
    """Require lossless common representation, not approximate comparison."""
    if a.shape != b.shape or a.dtype.kind not in 'biuf' or b.dtype.kind not in 'biuf':
        return False
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    common = np.result_type(a.dtype, b.dtype)
    x, y = a.astype(common), b.astype(common)
    return bool(np.array_equal(x.astype(a.dtype), a)
        and np.array_equal(y.astype(b.dtype), b) and np.array_equal(x, y))


def measured(folder):
    e = read(folder/'episode.json')
    for filename, key in [('measured_state.npz', 'trace_sha256'), ('asset_scene.usdc', 'asset_scene_sha256')]:
        if sha(folder/filename) != e[key]:
            raise ValueError('Changed measured artifact: '+str(folder/filename))
    if e.get('contract_sha256') and canonical(read(folder/'frozen_contract.json')) != e['contract_sha256']:
        raise ValueError('Frozen contract binding differs')
    return e


def reconcile(args):
    model = measured(args.episode)
    contract = read(args.episode/'frozen_contract.json')
    positive, idle = measured(args.positive), measured(args.idle)
    if model['status'] != 'MEASURED_POLICY_EPISODE' or model['model_calls'] <= 0:
        raise ValueError('An actual measured model episode is required')
    if canonical(contract) != model.get('contract_sha256'):
        raise ValueError('The model episode must bind its frozen contract')
    controls = read(args.controls)
    if not controls.get('strict_matched_pair_acceptance'):
        raise ValueError('Freshly revalidated matched controls are required')
    for kind, root, e in [('positive', args.positive, positive), ('idle', args.idle, idle)]:
        hashes = controls[kind]['hashes']
        if any(sha(root/name) != value for name, value in hashes.items()):
            raise ValueError('Control aggregate is bound to different files')
        if controls[kind]['task_status'] != ('PASS' if kind == 'positive' else 'FAIL'):
            raise ValueError('Unexpected control result')
        if read(root/'frozen_contract.json') != contract:
            raise ValueError('Control frozen contract differs from bound model contract')
        for key in ['id', 'source_scene_sha256', 'joint_names', 'joint_limits_rad', 'start_index']:
            if e[key] != model[key]:
                raise ValueError('Model/control binding differs: '+key)
        for key in ['physics_dt_s', 'joint_max_velocities_rad_s', 'joint_max_efforts_Nm', 'joint_armatures_kg_m2']:
            if e['provenance'][key] != model['provenance'][key]:
                raise ValueError('Model/control numerical configuration differs: '+key)
    bindings = read(args.bindings)
    own = [e for e in bindings if e.get('episode_sha256') == sha(args.episode/'episode.json')]
    if len(own) != 1 or not own[0]['local_evidence_bindings_verified']:
        raise ValueError('No independently verified local Astra binding for this episode')
    score = read(args.score)
    if score != read(args.episode/'task_checker.private.json'):
        raise ValueError('Frozen Task score does not recompute exactly')
    actuators = read(args.actuators)
    if (actuators['trace_sha256'] != model['trace_sha256'] or actuators['joint_count'] != 43
            or actuators['velocity_status'] != 'PASS'):
        raise ValueError('Missing bound all-frame native speed compliance')
    if not model['physical_checks']['joint_limits']:
        raise ValueError('Joint-limit failure still needs engineering attribution')
    world = read(args.world)
    if (world['schema'] != 'b07_world_cooked_recipe_geometry.v1'
            or world['scope'] != 'ALL_RECORDED_FRAMES' or world['collision_scope'] != 'world'
            or world['trace_sha256'] != model['trace_sha256']
            or world['scene_sha256'] != model['asset_scene_sha256']
            or world['frame_count'] != world['trace_frame_count']
            or world['unsupported_colliders'] or world['unmodeled_collision_groups']
            or world['reference_penetration_tolerance_m'] != contract['loaded_penetration_m']
            or world['reference_collider_count'] != model['provenance']['collision_enabled_count']):
        raise ValueError('Incomplete world geometry audit')
    replay = read(args.replay)
    if (not replay['technical_replay_binding_verified']
            or replay['episode_sha256'] != sha(args.episode/'episode.json')
            or replay['source_trace_sha256'] != model['trace_sha256']
            or replay['video_sha256'] != sha(args.video)):
        raise ValueError('Replay decoding/binding not verified for this trace')
    handoff = read(args.episode/'frozen_source_handoff.private.json')
    criteria = read(args.episode/'frozen_source_persona_criteria.private.json')
    if canonical(handoff) != model['source_handoff_sha256'] or criteria['handoff_sha256'] != canonical(handoff):
        raise ValueError('Frozen source-persona handoff differs')
    if criteria['binding'] != handoff['binding']:
        raise ValueError('Source-persona criteria belong to another query')
    persona = read(args.episode/'source_persona_score.private.json')
    if canonical(persona) != model['source_persona_score_sha256']:
        raise ValueError('Frozen persona abstention report differs')
    initial = {}
    with np.load(args.episode/'measured_state.npz', allow_pickle=False) as m:
        times, start = m['time_s'], model['start_index']
        if len(times) != world['frame_count'] or len(times) != actuators['frame_count']:
            raise ValueError('Independent audits do not cover the complete trace')
        if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
            raise ValueError('Invalid measured clock')
        for kind, root in [('positive', args.positive), ('idle', args.idle)]:
            fields = {}
            with np.load(root/'measured_state.npz', allow_pickle=False) as c:
                for key in sorted(set(m.files) & set(c.files)):
                    a, b = m[key], c[key]
                    if a.ndim and b.ndim and a.shape[0] == len(times) and b.shape[0] == len(c['time_s']):
                        a, b = a[:start], b[:start]
                        fields[key] = dict(exact_numeric_equal=exact_numeric(a, b),
                            model_dtype=str(a.dtype), control_dtype=str(b.dtype),
                            same_storage_bytes=bool(a.dtype == b.dtype and a.tobytes() == b.tobytes()))
            if not fields or not all(row['exact_numeric_equal'] for row in fields.values()):
                raise ValueError('Model/control initialization differs: '+kind)
            initial[kind] = fields
        q, root = m['root_quaternion_wxyz'], m['root_position_m']
        tilt = np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2), -1, 1))
        tests = dict(root_tilt=tilt >= contract['root_tilt_rad'],
            root_height_drop=root[:,2] <= root[start,2]-contract['root_drop_m'])
        for key in ['loaded_hand_penetration_m', 'loaded_robot_environment_penetration_m', 'loaded_object_environment_penetration_m']:
            if key in m:
                tests[key] = m[key] > contract['loaded_penetration_m']
        timeline = {}
        for name, mask in tests.items():
            frames = np.flatnonzero(mask & (np.arange(len(times)) >= start))
            timeline[name] = float(times[frames[0]]) if len(frames) else None
    return dict(schema='b07_evaluated_episode_reconciliation.v1', id=model['id'],
        Task=model['task_status'], Persona=model['persona_status'], PhysicalQuality=model['physical_quality'],
        evidence_review_status='LOCAL_EVIDENCE_READY_FOR_DELIVERY_REVIEW',
        model_turns=own[0]['verified_completed_turns'], initialization_frames=start,
        initialization_comparisons=initial, measured_failure_timeline_s=timeline,
        task_score_recomputed_exact=True, all43_speed_caps='PASS', joint_ranges='PASS',
        world_geometry_frames=world['frame_count'], world_colliders=world['reference_collider_count'],
        world_pairs_above_tolerance=world['pairs_above_tolerance'],
        frozen_persona_constraints=len(criteria['constraints']), persona_gap=criteria.get('reason'),
        persona_missing_requirements=persona.get('missing_requirements', []),
        source_scene_sha256=model['source_scene_sha256'], trace_sha256=model['trace_sha256'],
        episode_sha256=sha(args.episode/'episode.json'), control_report_sha256=sha(args.controls),
        compared_frozen_contract_sha256=canonical(contract),
        control_contract_binding='Control frozen files compared exactly to the metadata-bound model contract;legacy control metadata lacks a separate contract digest.',
        world_report_sha256=sha(args.world), replay_video_sha256=replay['video_sha256'],
        limitations=['Local inference receipts are not independent provider attestation.',
            'Authored hand armature is not independently validated hardware inertia.',
            'Isolated model-episode drive torque remains unmeasured.',
            'World penetration after balance loss includes simulator/integration fidelity limits; no hardware-valid motion is claimed.',
            'Source/persona/task/physical success is not inferred from evidence readiness.'],
        new_model_calls=0, new_physics_steps=0, thresholds_modified=False,
        auditor_sha256=sha(Path(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['episode', 'positive', 'idle', 'controls', 'bindings', 'score', 'actuators', 'world', 'replay', 'video', 'output']:
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    result = reconcile(args)
    with args.output.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k:result[k] for k in ['id','evidence_review_status','Task','Persona','PhysicalQuality','model_turns','world_geometry_frames','measured_failure_timeline_s']}))


if __name__ == '__main__':
    main()
