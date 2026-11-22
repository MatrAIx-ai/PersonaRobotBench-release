"""Fresh own406 controls for one measured thumb-load correction; no actors."""
import argparse
import json
from pathlib import Path
import sys

FROZEN = Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
sys.path.insert(0, str(FROZEN/'scripts'))
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_candidate as base

S = Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')


def prepare(out):
    old = S/'source406_controls05'
    calibration = S/'source406_cooked_load02'
    candidate = old/'candidate'
    spec = base.preflight(candidate)
    assert spec['number'] == 406 and not out.exists()
    proof = json.loads((calibration/'proof.json').read_text())
    assert proof['status'] == 'CPU_THUMB_TARGET_REACHED'
    for ref in proof['inputs']:
        assert base.artifact(ref['path']) == ref
    old_positive = json.loads((old/'positive_job/motor_plan.json').read_text())
    positive = json.loads((calibration/'positive_motor_plan.json').read_text())
    assert positive['steps'][:-1] == old_positive['steps']
    assert positive['steps'][-1]['joint_targets_rad'] == proof['thumb_targets_rad']
    assert all(k.startswith('right_thumb_') for k in positive['steps'][-1]['joint_targets_rad'])
    old_wrong = json.loads((old/'wrong_action_job/motor_plan.json').read_text())
    wrong = json.loads((calibration/'wrong_action_motor_plan.json').read_text())
    assert len(wrong['steps']) == len(old_wrong['steps']) == 1
    assert wrong['steps'][0]['duration_s'] == old_wrong['steps'][0]['duration_s']
    expected = dict(old_wrong['steps'][0]['joint_targets_rad'], **proof['thumb_targets_rad'])
    assert wrong['steps'][0]['joint_targets_rad'] == expected
    positive_path = json.loads((calibration/'positive_path.json').read_text())
    wrong_path = json.loads((calibration/'wrong_path.json').read_text())
    assert len(positive_path['samples']) == 150 and len(wrong_path['samples']) == 25
    for path in (positive_path, wrong_path):
        assert path['native_robot_colliders'] == 88
        assert not path['table_or_nonright_hand_intersections']
        for ref in path['inputs']:
            assert base.artifact(ref['path']) == ref
    assert not wrong_path['intersections']
    assert all(r['step'] >= 2 and (r['step'] > 2 or r['fraction'] >= .95)
               for r in positive_path['intersections'])
    out.mkdir(parents=True)
    refs = []
    for mode in ('positive', 'no_action', 'wrong_action'):
        plan = None if mode == 'no_action' else calibration/(mode+'_motor_plan.json')
        fresh = worker.prepare(candidate, out/mode, mode=mode, motor_plan=plan,
            selected='right_middle_elastomer', opposing='right_thumb_elastomer', part='base')
        prior = json.loads((old/(mode+'_job')/'job.json').read_text())
        for key in ('candidate_spec', 'sensors', 'reset_state', 'initial_settle_s', 'final_hold_s',
                    'motor_interpolation', 'clock', 'model_calls_allowed'):
            assert fresh[key] == prior[key], key
        refs.append(dict(job=str(out/mode)))
    base.save(out/'source_control_conditions.json', refs)
    result = dict(status='CPU_READY_FRESH_OWN406_SINGLE_THUMB_LOAD_CONTROLS', source=406,
        candidate=base.artifact(candidate/'g1_candidate.json'), scene=base.artifact(candidate/spec['scene']),
        previous_failed_package=base.artifact(old/'package.json'),
        original_task_config=spec['original_checker'], original_numeric_thresholds_changed=False,
        only_positive_plan_delta='Append one2s thumb-only native target ramp; existing five steps unchanged.',
        only_wrong_plan_delta='Same wrong outside reset/3s role, with the same prospective new thumb targets.',
        original_source_scene_reset_materials_drives_native_limits_and_sensors_unchanged=True,
        calibration=base.artifact(calibration/'proof.json'), positive_path=base.artifact(calibration/'positive_path.json'),
        wrong_path=base.artifact(calibration/'wrong_path.json'), max_commanded_input_overlap_m=positive_path['maximum_input_intersection_radius_m'],
        uncertainty='Commanded input-hull overlap is not measured penetration. All actual native part contacts remain raw; no LID aggregation.',
        role_durations_s={'positive':18., 'no_action':3., 'wrong_action':6.}, matched_horizon_claimed=False,
        source_persona_outcome='NOT_VALIDATED', qualification_inherited=False, model_calls=0, new_simulations=0,
        code=base.artifact(__file__), controls=refs)
    base.save(out/'conditions_proof.json', result)
    print(json.dumps(dict(status=result['status'], proof=base.artifact(out/'conditions_proof.json'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    prepare(p.parse_args().out.resolve())
