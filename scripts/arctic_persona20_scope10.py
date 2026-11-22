"""Prospective ten-source cap; retain every earlier result and error.

This wraps only future 406/413 launches. Already running 439/456 are counted
as reserved sources and their pinned launchers are not modified. No model or
physics code runs during scope validation. A launch reservation is never reused,
including after an integration error.
"""
import argparse
import fcntl
import json
from pathlib import Path

import arctic_persona_pilot as common

SELECTED = (406, 411, 413, 414, 416, 421, 425, 439, 456, 465)
RETAINED = (411, 414, 416, 421, 425, 456, 465)
IN_FLIGHT = (439,)
FUTURE = (406, 413)
ERRORS = (412, 448)


def validate_scope(scope):
    common.require(scope.get('schema') == 'arctic.persona_scope10/1', 'Unknown scope')
    common.require(scope.get('maximum_distinct_valid_scored') == 10,
                   'The authorized maximum is ten distinct sources')
    common.require(scope.get('selected_ids') == list(SELECTED), 'Selected source set/order changed')
    common.require(scope.get('retained_valid_ids') == list(RETAINED), 'Prior valid results omitted')
    common.require(scope.get('in_flight_ids') == list(IN_FLIGHT), 'In-flight reservation omitted')
    common.require(scope.get('future_launch_ids') == list(FUTURE), 'Future admission expanded')
    common.require(scope.get('retained_error_ids_outside_valid_denominator') == list(ERRORS),
                   'Original errors must remain visible')
    original = json.loads(common.verify(scope['original_selection']).read_text())
    common.require(set(SELECTED).issubset(original['query_ids']), 'Source outside original cohort')
    common.require(len(SELECTED) == len(set(SELECTED)) == 10, 'Duplicate selected source')
    common.require(set(RETAINED + IN_FLIGHT + FUTURE) == set(SELECTED), 'Unreserved source slot')
    rows = scope['retained_results']
    common.require({r['clip_id'] for r in rows} == set(RETAINED) and len(rows) == len(RETAINED),
                   'Incomplete prior result closure')
    for row in rows:
        score = json.loads(common.verify(row['score']).read_text())
        regular = score.get('status') == 'SCORED' and score.get('action_valid') is True
        recovered = (row['clip_id'] == 416
                     and score.get('schema') == 'arctic.persona20.recovered_actual_score/1'
                     and score.get('execution_status') == 'RECOVERED_POSTEXECUTION_AUDIT_ONLY'
                     and score.get('motion_completed_once') is True
                     and score.get('valid_executions_recovered') == 1
                     and score.get('original_run_marked_completed') is False
                     and score.get('new_model_calls') == 0 and score.get('new_simulations') == 0)
        common.require(score['clip_id'] == row['clip_id'] and (regular or recovered)
                       and isinstance(score['persona_constraints_pass'], bool),
                       'Prior actual is not valid and independently scored')
        # No PASS requirement: valid FAILs consume a slot identically.
        common.require(all(row[k] == score[k] for k in
                           ('task_success', 'physical_quality', 'persona_constraints_pass')),
                       'Prior outcomes changed')
    return scope


def admit(scope, source, handoff, reservations):
    validate_scope(scope)
    common.require(source in FUTURE, 'Only the two prospective sources may launch')
    common.require(all(int(key) in FUTURE for key in reservations), 'Foreign reservation')
    common.require(str(source) not in reservations, 'One-shot source already reserved; no retry')
    common.require(len(RETAINED) + len(IN_FLIGHT) + len(reservations) < 10,
                   'All ten distinct-source slots are reserved')
    h = json.loads(handoff.read_text())
    plan = json.loads(common.verify(h['plan']).read_text())
    common.require(plan['source'] == source, 'Handoff belongs to another source')
    common.require(not (handoff.parent / 'launch_receipt.json').exists()
                   and not Path(plan['output_root']).exists(), 'Original attempt exists; no retry')
    return h


def launch(scope_path, expected, source, handoff, state_dir):
    common.require(common.sha(scope_path) == expected, 'Scope manifest changed')
    scope = json.loads(scope_path.read_text())
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / 'admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = state_dir / 'reservations.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        h = admit(scope, source, handoff, state)
        # The reservation is written before any process can start. An error is
        # retained and cannot silently create a second actual from this wrapper.
        state[str(source)] = dict(status='RESERVED_BEFORE_LAUNCH',
            scope=common.artifact(scope_path), handoff=common.artifact(handoff), plan=h['plan'])
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        common.verify(scope['original_one_shot_launcher'])
        import arctic_persona20_launch as original
        common.require(common.sha(original.__file__) == scope['original_one_shot_launcher']['sha256'],
                       'Underlying one-shot launcher changed')
        original.launch(handoff)
        state[str(source)].update(status='LAUNCHED_ONCE',
            receipt=common.artifact(handoff.parent / 'launch_receipt.json'))
        state_path.write_text(json.dumps(state, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', type=Path, required=True)
    p.add_argument('--scope-sha256', required=True)
    p.add_argument('--source', type=int, required=True)
    p.add_argument('--handoff', type=Path, required=True)
    p.add_argument('--state-dir', type=Path, required=True)
    a = p.parse_args()
    launch(a.scope.resolve(), a.scope_sha256, a.source, a.handoff.resolve(), a.state_dir.resolve())
