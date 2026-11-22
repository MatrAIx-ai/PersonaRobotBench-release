#!/usr/bin/env python3
"""Prepare own456 auxiliary positive/no-action/open-finger controls.

These authored controls qualify the simulator, never the source human motion or
an Astra trial. Original source arrays, object/support and checkers stay fixed.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

PRODUCER = Path('/home/haichao/code/PersonaRobotBench-arctic456-immutable-producer-20261114')
FINGERS = ('right_thumb_', 'right_index_', 'right_middle_', 'right_ring_', 'right_pinky_')


def open_finger_control(positive):
    """Preserve every timestep/arm target, replacing only explicit finger targets."""
    wrong = copy.deepcopy(positive)
    changed = 0
    for action in wrong['steps']:
        for name, value in action['joint_targets_rad'].items():
            if name.startswith(FINGERS):
                changed += value != 0.0
                action['joint_targets_rad'][name] = 0.0
    if not changed:
        raise ValueError('Positive control has no finger closure to ablate')
    return wrong


def prepare(candidate, plan, path_review, out):
    os.environ['PRB_ARCTIC_REGISTRY_SOURCE456'] = '1'
    sys.path.insert(0, str(PRODUCER / 'scripts'))
    import arctic_g1_grasp_run as worker
    from prepare_arctic_g1_candidate import artifact, preflight
    read = lambda p: json.loads(Path(p).read_text())
    spec = preflight(candidate)
    assert spec['number'] == 456
    assert spec['source']['source_sample']['sample_id'] == 's01/capsulemachine_grab_01'
    review = read(path_review)
    assert review['status'] == 'INPUT_HULL_PATH_REVIEW_COMPLETE'
    assert review['number'] == 456 and review['candidate'] == artifact(candidate / 'g1_candidate.json')
    assert review['plan'] == artifact(plan)
    assert not review['non_right_hand_intersections'] and not review['table_intersections']
    # Final intended fingertip contact is decided by the original native force,
    # slip and opposition checks. Input-hull overlap is not a force certificate.
    wrong = open_finger_control(read(plan))
    out.mkdir(parents=True, exist_ok=False)
    def save(p, value):
        with p.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
    wrong_path = out / 'wrong_action_motor_plan.json'
    save(wrong_path, wrong)
    rows = []
    for mode, motor_plan in [('positive', plan), ('no_action', None), ('wrong_action', wrong_path)]:
        job = out / (mode + '_job')
        worker.prepare(candidate, job, mode=mode, motor_plan=motor_plan,
                       selected='right_index_elastomer', opposing='right_thumb_elastomer', part='base')
        rows.append({'job': str(job)})
    save(out / 'source_control_conditions.json', rows)
    save(out / 'preparation.json', dict(
        status='AUXILIARY_CONTROLS_PREPARED_NOT_RUN', source=456,
        inputs=[artifact(p) for p in (plan, path_review, candidate / 'g1_candidate.json', Path(__file__))],
        negative_scope='Same arm path and timing; every explicitly commanded right-finger joint set to zero',
        original_source_motion_changed=False, original_criteria_changed=False,
        model_calls=0, simulations=0, source_persona_outcome='NOT_VALIDATED'))
    print(json.dumps({'status': 'CONTROLS_PREPARED_NOT_RUN', 'conditions': str(out / 'source_control_conditions.json')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'plan', 'path-review', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.candidate.resolve(), a.plan.resolve(), a.path_review.resolve(), a.out.resolve())
