"""Read-only routing of retained B07 evaluations and their declared commands.

No physics cause, repair acceptance, persona criterion or success is inferred.
Frozen thresholds and all measured artifacts remain unchanged.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_b07_astra_evidence import canonical, read, sha


def option(command, name):
    return command[command.index(name)+1]


def audit(row, spec_path):
    episode = Path(row['durable_episode'])
    root = episode.parent
    e, spec = read(episode), read(spec_path)
    contract = read(root/'frozen_contract.json')
    assert sha(episode) == row['durable_episode_sha256']
    assert canonical(contract) == e['contract_sha256']
    assert sha(root/'measured_state.npz') == e['trace_sha256']
    assert sha(root/'asset_scene.usdc') == e['asset_scene_sha256']
    execute = spec['commands']['execute']
    driver = Path(execute[execute.index('--root')-1])
    scene = Path(option(execute, '--scene'))
    command_differences = {}
    for key, value in [('source_scene_sha256', sha(scene)),
                       ('driver_sha256', sha(driver)),
                       ('max_decisions', int(option(execute, '--max-decisions'))),
                       ('horizon_s', float(option(execute, '--horizon')))]:
        if value != e[key]:
            command_differences[key] = dict(declared=value, evaluated=e[key])
    with np.load(root/'measured_state.npz', allow_pickle=False) as z:
        t, q, v = z['time_s'], z['joint_position_rad'], z['joint_velocity_rad_s']
        names, start = e['joint_names'], e['start_index']
        assert z['joint_names'].tolist() == names and q.shape == v.shape == (len(t), 43)
        assert 0 < start < len(t) and all(np.isfinite(a).all() for a in [t, q, v])
        assert (np.diff(t) > 0).all()
        caps = np.asarray(e['provenance']['joint_max_velocities_rad_s'])
        armatures = np.asarray(e['provenance']['joint_armatures_kg_m2'])
        limits = np.asarray(e['joint_limits_rad'])
        assert caps.shape == armatures.shape == (43,) and (caps > 0).all()
        assert np.isfinite(caps).all() and np.isfinite(armatures).all()
        excess = np.maximum(np.abs(v)-caps, 0)
        range_excess = np.maximum(np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0)
        peak_frame, peak_joint = np.unravel_index(np.argmax(excess), excess.shape)
        events = {}
        predicates = dict(speed_cap=excess.max(axis=1)>1e-6,
                          joint_range=range_excess.max(axis=1)>contract['joint_tolerance_rad'])
        quat = z['root_quaternion_wxyz']
        tilt = np.arccos(np.clip(1-2*(quat[:, 1]**2+quat[:, 2]**2), -1, 1))
        predicates['root_tilt'] = tilt >= contract['root_tilt_rad']
        if 'hand_force_N' in z:
            predicates['hand_object_contact'] = z['hand_force_N'].reshape(len(t), -1).sum(axis=1)>contract['contact_N']
        for key in ['loaded_hand_penetration_m', 'loaded_robot_environment_penetration_m', 'loaded_object_environment_penetration_m']:
            if key in z:
                predicates[key] = z[key]>contract['loaded_penetration_m']
        for key, mask in predicates.items():
            frames = np.flatnonzero(mask & (np.arange(len(t)) >= start))
            events[key] = float(t[frames[0]]) if len(frames) else None
        hand = np.array(['_hand_' in n for n in names])
        hand_zero = bool(hand.sum() == 14 and (armatures[hand] == 0).all())
        pending = not row.get('delivery_complete')
        route = ('DELIVERED_NEGATIVE_EVALUATION_WITH_LIMITS' if not pending else
                 'ZERO_HAND_ARMATURE_SPEED_RESPONSE_REPAIR_REVIEW' if hand_zero and events['speed_cap'] is not None else
                 'NATIVE_ARMATURE_CONTACT_POSTURE_AND_SPEED_REVIEW')
        return dict(id=row['id'], family=row['family'], episode_sha256=sha(episode),
            trace_sha256=e['trace_sha256'], interface_sha256=sha(spec_path),
            frame_count=len(t), task_start_s=float(t[start]),
            command_differences=command_differences, route=route,
            zero_armature_hand_joints=int((hand & (armatures == 0)).sum()),
            speed_peak=dict(joint=names[peak_joint], time_s=float(t[peak_frame]),
                excess_rad_s=float(excess[peak_frame, peak_joint]),
                cap_rad_s=float(caps[peak_joint]), armature_kg_m2=float(armatures[peak_joint])),
            joint_range_excess_rad=float(range_excess.max()),
            joint_range_tolerance_rad=contract['joint_tolerance_rad'],
            first_task_events_s=events, evaluated_budget=e['max_decisions'], evaluated_horizon_s=e['horizon_s'],
            Task=e['task_status'], Persona=e['persona_status'], PhysicalQuality=e['physical_quality'],
            limitations=['Event order and zero armature are observations, not a causal diagnosis.',
                'A changed scene requires independent validation and a necessary actual-model rerun.',
                'Command reconciliation alone does not repair physical execution.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['matrix', 'registry', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    registry = {x['clip_id']:Path(x['path']) for x in read(args.registry)['interfaces']}
    rows = [audit(row, registry[row['id']]) for row in read(args.matrix)]
    summary = dict(schema='b07_engineering_routes.v1', ids=len(rows),
        routes=dict(Counter(x['route'] for x in rows)),
        command_difference_ids=[x['id'] for x in rows if x['command_differences']],
        frozen_thresholds_modified=False, new_model_calls=0, new_physics_steps=0,
        matrix_sha256=sha(args.matrix), registry_sha256=sha(args.registry), auditor_sha256=sha(Path(__file__)))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('per_id.private.json', rows), ('summary.json', summary)]:
        (args.output/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
