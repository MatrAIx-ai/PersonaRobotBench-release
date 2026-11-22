"""Read-only frozen scoring, speed and initialization comparison for457."""
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import b07_v2dfix_control_grab457 as c


def arrays(directory):
    with np.load(directory / 'measured_state.npz', allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare_init(actual, reference):
    records = []
    for name in sorted(set(actual) & set(reference)):
        a, b = actual[name], reference[name]
        # Metadata arrays are compared whole; recorded fields use480 init frames.
        a = a[:480] if len(a) == 14400 else a
        b = b[:480] if len(b) == 14400 else b
        dtype = np.result_type(a.dtype, b.dtype)
        aa, bb = a.astype(dtype), b.astype(dtype)
        reversible = np.array_equal(aa.astype(a.dtype), a) and np.array_equal(bb.astype(b.dtype), b)
        records.append(dict(field=name, actual_dtype=str(a.dtype), reference_dtype=str(b.dtype),
                            shape=list(a.shape), reversible_common_dtype=reversible,
                            common_numeric_exact=reversible and np.array_equal(aa, bb),
                            common_bytes_exact=reversible and aa.shape == bb.shape and aa.tobytes() == bb.tobytes(),
                            original_storage_bytes_equal=a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()))
    return dict(all_common_numeric_exact=all(x['common_numeric_exact'] for x in records),
                records=records, no_tolerance_or_normalization=True)


def main():
    bundle = c.R
    plan = c.load(bundle / 'plan.private.json')
    directory = Path(plan['output'])
    ep = c.load(directory / 'episode.json')
    c.terminal(plan)
    actual = arrays(directory)
    contract = c.load(directory / 'frozen_contract.json')
    runtime = Path(plan['runtime'])
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime)]
    checker = importlib.import_module('v2d_arctic_policy_checker')
    c.require(c.sha(checker.__file__) == ep['dependency_sha256']['v2d_arctic_policy_checker'], 'Wrong frozen checker')
    with np.load(directory / 'private_geometry.npz', allow_pickle=False) as z:
        geometry = {k: z[k] for k in z.files}
    score = checker.score_trace(actual, start_index=ep['start_index'], limits=np.asarray(ep['joint_limits_rad']),
                                provenance=ep['provenance'], contract=contract, geometry=geometry)
    c.require(score == ep['diagnostic_score'], 'Fresh frozen score differs')
    ratio = float(np.max(np.abs(actual['joint_velocity_rad_s']) /
                        np.asarray(ep['provenance']['joint_max_velocities_rad_s'])))
    reference = Path(plan['reference_episode']).parent
    idle = reference.parent / 'idle'
    native = c.load(directory / 'bounded_native_actuation.json')
    old_native = c.load(reference / 'bounded_native_actuation.json')
    physical = {key: ep['provenance'].get(key) == c.load(reference / 'episode.json')['provenance'].get(key)
                for key in ['joint_max_velocities_rad_s', 'joint_max_efforts_Nm', 'joint_armatures_kg_m2']}
    physical.update(native_backend_equal=native['backend'] == old_native['backend'],
                    native_joints_caps_gains_equal=native['joints'] == old_native['joints'],
                    native_binary_hashes_equal=native['physics_binaries_sha256'] == old_native['physics_binaries_sha256'])
    positive_init = compare_init(actual, arrays(reference))
    idle_init = compare_init(actual, arrays(idle))
    result = dict(schema='b07_v2dfix_grab457_frozen_measurement_review.v1', id=457,
                  plan_sha256=c.sha(bundle / 'plan.private.json'), episode_sha256=c.sha(directory / 'episode.json'),
                  trace_sha256=c.sha(directory / 'measured_state.npz'), frozen_contract_sha256=c.sha(directory / 'frozen_contract.json'),
                  fresh_frozen_score_exact=True, task_status=score['task_status'], task_checks=score['task_checks'],
                  intended_predicates_match=score['task_checks'] == plan['expected_task_checks'],
                  raw_physical_checks=score['physical_checks'], all_raw_physical_screens_pass=all(score['physical_checks'].values()),
                  maximum_43joint_speed_cap_ratio=ratio, all43speed_caps_pass=ratio <= 1.,
                  actual_initialization_vs_positive=positive_init,
                  actual_initialization_vs_idle=idle_init,
                  actual_physical_configuration_matches_reference=physical,
                  metrics=score['metrics'], wrong_object_identity_tested=False,
                  declared_controller_change=plan['controller_change'], new_model_calls=0, new_physics_steps=0,
                  world_and_replay_qualification_pending=True,
                  SDK_postprocess_eligible=score['task_checks']==plan['expected_task_checks'] and all(score['physical_checks'].values()) and ratio<=1. and native['status']=='BOUNDED_NATIVE_ACTUATION_VERIFIED' and all(physical.values()) and positive_init['all_common_numeric_exact'] and idle_init['all_common_numeric_exact'], data_READY_granted=False,
                  producer_sha256=c.sha(__file__))
    c.save(bundle / 'frozen_measurement_review.private.json', result)
    print(json.dumps({k: result[k] for k in ['intended_predicates_match', 'all_raw_physical_screens_pass',
                                           'maximum_43joint_speed_cap_ratio']}))
    print(json.dumps({'init_positive': result['actual_initialization_vs_positive']['all_common_numeric_exact'],
                      'init_idle': result['actual_initialization_vs_idle']['all_common_numeric_exact'],
                      'physical_config': physical}))


if __name__ == '__main__':
    main()
