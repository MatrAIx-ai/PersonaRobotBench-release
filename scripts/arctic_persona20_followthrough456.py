#!/usr/bin/env python3
"""Wait for own456 controls, then prepare/execute exactly one frozen Astra episode.

Reference rejection stops before inference. Integration errors are retained;
neither control nor model episodes are retried by this observer.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import arctic_persona_pilot as common

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'


def terminal_control_status(status):
    if status == 'PASS_FRESH_SOURCE_SPECIFIC_CONTROLS':
        return 'QUALIFIED'
    if status in ('MEASURED_CONTROL_ACCEPTANCE_REJECTED', 'ERROR'):
        return 'UNQUALIFIED'
    if status in ('QUEUED_FRESH_CONTROLS', 'POSITIVE_QUEUED_OR_RUNNING',
                  'NO_ACTION_QUEUED_OR_RUNNING', 'WRONG_ACTION_QUEUED_OR_RUNNING'):
        return None
    raise ValueError('Unknown native control status: ' + status)


def execute(plan_path, expected):
    common.require(common.sha(plan_path) == expected, 'Continuation plan changed')
    plan = json.loads(plan_path.read_text());out = plan_path.parent
    common.require(plan['source'] == 456 and not (out/'state.json').exists(), 'Fresh exact456 observer only')
    state = dict(status='WAITING_FOR_OWN_CONTROLS', source=456, automatic_retries=0)
    def save():
        temp = out/'state.json.tmp';temp.write_text(json.dumps(state, indent=2)+'\n');temp.replace(out/'state.json')
    def verify():
        for ref in plan['code_inputs'] + [plan['package'], plan['geometry']]:common.verify(ref)
    def run(args, log_name, timeout):
        verify()
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        with (out/log_name).open('xb') as stream:
            result = subprocess.run([PYTHON, '-B', *map(str,args)], cwd=ROOT, env=env,
                stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        common.require(result.returncode == 0, 'Retained error, no retry: ' + str(out/log_name))
    save()
    try:
        start = time.monotonic()
        dispatch = Path(plan['package']['path']).parent/'native_controls_run01/dispatch.json'
        while True:
            common.require(time.monotonic()-start < 14400, 'Bounded control wait expired')
            verify();d = json.loads(dispatch.read_text());status = terminal_control_status(d['status'])
            if status == 'UNQUALIFIED':
                state.update(status='BLOCKED_OWN_NATIVE_CONTROL', control=common.artifact(dispatch), new_model_calls=0)
                save();return
            if status == 'QUALIFIED':break
            time.sleep(15)
        package = json.loads(Path(plan['package']['path']).read_text())
        prep = Path(plan['prepare']);actual = Path(plan['actual'])
        state.update(status='CPU_PREPARING_QUALIFIED_MODEL_TRIAL', control=common.artifact(dispatch));save()
        run([ROOT/'scripts/arctic_persona20_native456.py', '--source-contracts', plan['source_contracts'],
             '--geometry', plan['geometry']['path'], '--out', prep, '--actual', actual, '--number', '456',
             '--candidate', package['candidate'], '--controls', dispatch.parent/'controls_manifest.json'], 'prepare.log', 700)
        sequence = out/'sequence';sequence.mkdir()
        seq = dict(schema='arctic.persona20.bounded_sequence/1', sources=[456],
            handoffs=[common.artifact(prep/'review_handoff.json')], code_inputs=plan['code_inputs'],
            maximum_actuals_per_source=1, automatic_retries=0, own_qualification_required=True)
        common.write(sequence/'plan.json', seq)
        state.update(status='ONE_SHOT_NATIVE_MODEL_TRIAL');save()
        run([ROOT/'scripts/arctic_persona20_sequence.py', '--plan', sequence/'plan.json',
             '--plan-sha256', common.sha(sequence/'plan.json')], 'sequence.log', 5000)
        state.update(status='DECLARED_TRIAL_CLOSED', sequence=common.artifact(sequence/'sequence.json'));save()
    except BaseException as exc:
        state.update(status='STOPPED_RETAINED_ERROR_NO_RETRY', error=type(exc).__name__+': '+str(exc));save();raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True);a=p.parse_args();execute(a.plan.resolve(),a.plan_sha256)
