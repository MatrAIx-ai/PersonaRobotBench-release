"""Join separately retained actual457 controls; never overwrite raw outcomes."""
import importlib
from pathlib import Path
import sys
import numpy as np
import b07_v2dfix_grab465 as c
from b07_v2dfix_grab465_assess import arrays


def main():
    bundle = c.FIX / 'controls/grab457_wrong_goal_01'
    plan = c.read(bundle / 'plan.private.json')
    runtime = Path(plan['runtime'])
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime)]
    checker = importlib.import_module('v2d_arctic_policy_checker')
    original = Path(plan['reference_episode']).parent
    roles = [('correct_reference', original, c.PACKET / 'reports/native457_world01/private/positive/world_geometry.json'),
             ('stationary_negative', original.parent / 'idle', c.PACKET / 'reports/native457_world01/private/idle/world_geometry.json'),
             ('wrong_goal_negative', Path(plan['output']), bundle / 'world_geometry.private.json')]
    rows = []
    for role, directory, world_path in roles:
        ep = c.read(directory / 'episode.json')
        trace = arrays(directory)
        contract = c.read(directory / 'frozen_contract.json')
        native = c.read(directory / 'bounded_native_actuation.json')
        world = c.read(world_path)
        with np.load(directory / 'private_geometry.npz', allow_pickle=False) as z:
            geometry = {k: z[k] for k in z.files}
        c.require(c.sha(checker.__file__) == ep['dependency_sha256']['v2d_arctic_policy_checker'], 'Scorer changed')
        score = checker.score_trace(trace, start_index=ep['start_index'], limits=np.asarray(ep['joint_limits_rad']),
                                    provenance=ep['provenance'], contract=contract, geometry=geometry)
        ratio = float(np.max(np.abs(trace['joint_velocity_rad_s']) /
                             np.asarray(ep['provenance']['joint_max_velocities_rad_s'])))
        checks = dict(fresh_frozen_score_exact=score == ep['diagnostic_score'],
                      complete_actual_measured_status=ep['status'] == 'MEASURED_AUXILIARY_CONTROL',
                      source_scene_matches=ep['source_scene_sha256'] == plan['scene_sha256'],
                      same_frozen_contract=c.sha(directory / 'frozen_contract.json') == plan['frozen_contract_sha256'],
                      trace_hash_bound=c.sha(directory / 'measured_state.npz') == ep['trace_sha256'] == world['trace_sha256'],
                      scene_hash_bound=c.sha(directory / 'asset_scene.usdc') == ep['asset_scene_sha256'] == world['scene_sha256'],
                      all_raw_physical_screens_pass=all(score['physical_checks'].values()),
                      all43_speed_caps_pass=ratio <= 1.,
                      bounded_native_verified=native['status'] == 'BOUNDED_NATIVE_ACTUATION_VERIFIED',
                      native_frame_count=native['physics_steps'] == len(trace['time_s']) == 14400,
                      native_properties_unchanged=native['runtime_caps_gains_and_types_unchanged'] and not native['mutation_attempts'],
                      full_world_recorded_frames=world['frame_count'] == world['trace_frame_count'] == 14400,
                      world_scope_complete=world['collision_scope'] == 'world' and not world['unsupported_colliders'] and not world['unmodeled_collision_groups'],
                      unchanged_world_tolerance=world['reference_penetration_tolerance_m'] == .002,
                      no_world_pairs_above_2mm=not world['pairs_above_tolerance'])
        if role == 'correct_reference':
            checks['appropriate_actual_Task'] = score['task_status'] == 'PASS' and all(score['task_checks'].values())
        elif role == 'stationary_negative':
            checks['appropriate_actual_Task'] = score['task_status'] == 'FAIL'
        else:
            checks['appropriate_actual_Task'] = score['task_status'] == 'FAIL' and score['task_checks'] == plan['expected_task_checks']
        c.require(all(checks.values()), 'Unqualified ' + role + ': ' + ','.join(k for k, v in checks.items() if not v))
        rows.append(dict(role=role, checks=checks, task_status=score['task_status'],
                         task_checks=score['task_checks'], speed_cap_ratio=ratio,
                         world_maximum_observed_penetration_m=max((x['penetration_m'] for x in world['observed_pairs']), default=0.),
                         native_component_status=native['status'], raw_physical_status_unchanged=score['physical_quality'],
                         original_world_acceptance_flag_unchanged=world['physical_quality_acceptance'],
                         references={str(x): c.sha(x) for x in [directory / 'episode.json', directory / 'measured_state.npz',
                                     directory / 'asset_scene.usdc', directory / 'bounded_native_actuation.json', world_path]}))
    c.save(bundle / 'scoped_physical_triple_review.private.json', dict(
        schema='b07_v2dfix_grab457_scoped_physical_triple.v1', status='ACTUAL_TASK_ROLES_AND_SCOPED_SIMULATION_CHECKS_VERIFIED',
        rows=rows, scope='43DOF selected simulated G1/fixture; calibrated native drive bounds, direct all-frame speeds, frozen raw screens and complete same-SDK-recooked world geometry. Not isolated motor torque, hardware equivalence, captured material calibration or original human trajectory/persona success.',
        geometry_cook_scope='Same SDK reconstructed collision recipes; historical live PhysX cooking caches are not recovered.',
        raw_Task_Persona_Physical_results_overwritten=False, wrong_object_identity_tested=False,
        complete_data_acceptance_pending_replay_and_independent_review=True, data_READY_granted=False,
        initial_input_review=dict(path=str(bundle / 'root_initial_inputs_review_02/review.private.json'),sha256=c.sha(bundle / 'root_initial_inputs_review_02/review.private.json')),
        strict_full480_history_identical=False, hidden_contact_cache_state='UNKNOWN_NOT_CLAIMED_IDENTICAL',
        added_grip_faces_total_mass_kg=.3696, producer_sha256=c.sha(__file__), new_model_calls=0, new_physics_steps=0))
    print('All3 actual roles and scoped simulation checks passed; replay/main acceptance still pending')


if __name__ == '__main__':
    main()
