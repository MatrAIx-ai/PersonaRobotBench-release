#!/usr/bin/env python3
"""One explicit zero-model auxiliary pause control over unchanged native methods."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types


def require(value, message):
    if not value:
        raise ValueError(message)


def artifact(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def write(path, value, *, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    else:
        temporary = path.with_name(path.name+'.tmp')
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
        temporary.replace(path)


def checked_module(name, path, expected):
    path = Path(path)
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, 'Checked module changed: '+str(path))
    module = types.ModuleType(name); module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module


def verify(plan_path, expected):
    payload = Path(plan_path).read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, 'CPU proposal changed')
    plan = json.loads(payload)
    require(plan['schema'] == 'actionsense.persona20.auxiliary_pause_control_proposal/1'
            and plan['clip_id'] == 121 and plan['model_calls'] == 0
            and plan['simulation_cap_s'] == 300. and plan['proposed_active_cap_s'] == 900.,
            'Only reviewed exact121 auxiliary control is accepted')
    require(plan['explicit_action_count'] == 22 and len(plan['actions']) == 22,
            'Exact original16 plus original prehold plus five optional holds required')
    require([a['target'] for a in plan['actions'] if a['skill'] == 'peel_strip'] ==
            [f'peel_strip_{i:02d}' for i in range(16)], 'Reference order changed')
    require([a['skill'] for a in plan['actions']] == ['hold']+['peel_strip']*8+['hold']*5+['peel_strip']*8,
            'Pause insertion boundary changed')
    for item in plan['inputs']:
        require(artifact(item['path'])['sha256'] == item['sha256'], 'Frozen proposal input changed: '+item['path'])
    return plan


class SimulationBudget:
    """Forward the same native calls, refusing the first step beyond300s."""
    def __init__(self, native, cap):
        self.native, self.cap = native, cap

    def simulate(self, dt, start):
        if not all(math.isfinite(x) for x in (dt, start)) or dt <= 0 or start+dt > self.cap+1e-7:
            raise RuntimeError('Auxiliary simulation budget exhausted; partial episode is ERROR, not scored success')
        return self.native.simulate(dt, start)

    def __getattr__(self, name):
        return getattr(self.native, name)


def wrapped_environment(original, plan, output):
    """Call original execute/move/advance methods without changing their bytes."""
    output = Path(output)
    class AuxiliaryPauseEnvironment(original):
        def __init__(self, *args, **kwargs):
            self.aux_events = []
            self.aux_peels = []
            self.aux_action_index = 0
            super().__init__(*args, **kwargs)
            self.sim = SimulationBudget(self.sim, plan['simulation_cap_s'])

        def _journal(self, value):
            with (output/'auxiliary_events.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False)+'\n')
                stream.flush(); os.fsync(stream.fileno())

        def _call_original(self, action):
            require(self.aux_action_index < len(plan['actions']), 'Unexpected extra auxiliary action')
            expected = plan['actions'][self.aux_action_index]
            require(action['skill'] == expected['skill'], 'Auxiliary action skill differs from frozen plan')
            for key in ('target', 'duration_s', 'speed_scale'):
                if key in expected:
                    require(action.get(key) == expected[key], 'Auxiliary action differs: '+key)
            index = self.aux_action_index; self.aux_action_index += 1
            event = dict(index=index, action=dict(action), start_s=self.time, status='RUNNING')
            self._journal(dict(kind='action_start', **event))
            try:
                result = super().execute(action)
                event.update(status='COMPLETED', result=result)
                return result
            except BaseException as exc:
                event.update(status='ERROR', error=repr(exc))
                raise
            finally:
                event['end_s'] = self.time
                self.aux_events.append(event)
                self._journal(dict(kind='action_end', **event))
                write(output/'auxiliary_events.json', self.aux_events)

        def execute(self, action):
            result = self._call_original(action)
            if action['skill'] == 'peel_strip':
                self.aux_peels.append(action['target'])
                if len(self.aux_peels) == 8:
                    # Original reference also continues after returned failed
                    # actions. No contact/outcome selects this fixed pause.
                    for _ in range(plan['pause_design']['hold_count']):
                        self._call_original(dict(skill='hold', duration_s=plan['pause_design']['hold_duration_s']))
            return result
    return AuxiliaryPauseEnvironment


def worker(plan_path, expected, output):
    plan = verify(plan_path, expected)
    output = Path(output).resolve()
    require(not output.exists(), 'Fresh native evidence output required')
    producer = Path(plan['producer_root'])
    pins = {r['path']:r['sha256'] for r in plan['inputs']}
    sys.path.insert(0, str(producer/'scripts'))
    # Preserve the successful native producer's import order; no pxr/SDK import
    # is introduced before its SimulationApp startup.
    food = checked_module('components_food', producer/'scripts/components_food.py', pins[str(producer/'scripts/components_food.py')])
    checked_module('components_g1_mounted_tool', producer/'scripts/components_g1_mounted_tool.py', pins[str(producer/'scripts/components_g1_mounted_tool.py')])
    native = checked_module('components_food_g1', producer/'scripts/components_food_g1.py', pins[str(producer/'scripts/components_food_g1.py')])
    native.FoodG1Environment = wrapped_environment(native.FoodG1Environment, plan, output)
    prepared = json.loads((Path(plan['original_positive'])/'job/prepared.json').read_text())
    argv = list(prepared['simulation_command'][2:])
    require(argv[argv.index('--mode')+1] == 'reference' and '--planner-spool' not in argv,
            'Only original zero-model reference mode is allowed')
    argv[argv.index('--out')+1] = str(output)
    sys.argv = [str(producer/'scripts/components_food_g1.py'), *argv]
    def terminated(signum, frame):
        raise RuntimeError('Auxiliary control interrupted by signal '+str(signum))
    signal.signal(signal.SIGTERM, terminated)
    return native.main()


def execute(plan_path, expected, output, worker_hash):
    plan = verify(plan_path, expected)
    require(artifact(__file__)['sha256'] == worker_hash, 'Frozen auxiliary wrapper changed')
    output = Path(output).resolve()
    require(not output.exists(), 'One fresh auxiliary output only; no retry/overwrite')
    output.mkdir(parents=True, exist_ok=False)
    pins = {r['path']:r['sha256'] for r in plan['inputs']}
    producer = Path(plan['producer_root'])
    runtime_module = checked_module('_auxiliary_runtime', producer/'scripts/components_runtime.py', pins[str(producer/'scripts/components_runtime.py')])
    runtime = runtime_module.Runtime(**{k:Path(v) if k in ('root','python','wrapper','deps','lock_path') and v is not None else v
        for k,v in plan['runtime'].items() if k != 'process_thread_limits'})
    supervisor = checked_module('_auxiliary_process_cleanup', producer/'scripts/component_execution.py', pins[str(producer/'scripts/component_execution.py')])
    command = runtime.command(['-B', str(Path(__file__).resolve()), 'worker', '--plan', str(plan_path),
                               '--plan-sha256', expected, '--out', str(output/'evidence')])
    receipt = dict(schema='actionsense.persona20.auxiliary_pause_execution/1', status='WAITING_FOR_SHARED_LOCK',
        clip_id=121, plan=artifact(plan_path), wrapper=artifact(__file__), command=command,
        runtime=runtime.record(), active_cap_s=900., simulation_cap_s=300.,
        model_calls=0, actor_episode=False, started_at=datetime.now(timezone.utc).isoformat(),
        task_success=None, persona_constraints_pass=None, physical_quality=None)
    write(output/'execution.json', receipt, exclusive=True)
    process = None; started = None; error = None
    with runtime.lock():
        try:
            verify(plan_path, expected)
            require(artifact(__file__)['sha256'] == worker_hash, 'Wrapper changed while queued')
            receipt.update(status='RUNNING', admitted_at=datetime.now(timezone.utc).isoformat())
            write(output/'execution.json', receipt)
            environment = runtime.environment(producer)
            with (output/'physics.log').open('x') as log:
                started = time.monotonic()
                process = subprocess.Popen(command, cwd=producer, env=environment,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                process.wait(timeout=900.)
        except BaseException as exc:
            error = repr(exc)
        finally:
            supervisor.stop(process)
            receipt.update(status='ERROR' if error or process is None or process.returncode != 0 else 'EXECUTED_REQUIRES_INDEPENDENT_SCORING',
                error=error, child_exit_code=process.returncode if process else None,
                active_seconds=time.monotonic()-started if started is not None else 0.,
                finished_at=datetime.now(timezone.utc).isoformat())
            try:
                verify(plan_path, expected)
                require(artifact(__file__)['sha256'] == worker_hash, 'Wrapper changed during execution')
                receipt['input_closure_after_execution'] = True
                path = output/'evidence/verification.json'
                if path.exists():
                    native = json.loads(path.read_text()); receipt['native_verification'] = artifact(path)
                    if native.get('status') != 'EXECUTED' or native.get('error') or native.get('terminal_scoring_error'):
                        receipt['status'] = 'ERROR'
                    events_path = output/'evidence/auxiliary_events.json'
                    events = json.loads(events_path.read_text()) if events_path.exists() else []
                    receipt['completed_auxiliary_action_records'] = len(events)
                    if len(events) != plan['explicit_action_count'] or any(e['status'] != 'COMPLETED' for e in events):
                        receipt['status'] = 'ERROR'; receipt['auxiliary_action_sequence_incomplete'] = True
                else:
                    receipt['status'] = 'ERROR'; receipt['missing_native_verification'] = True
            except Exception as exc:
                receipt['status'] = 'ERROR'; receipt['closure_error'] = repr(exc)
            write(output/'execution.json', receipt)
    return 0 if receipt['status'] == 'EXECUTED_REQUIRES_INDEPENDENT_SCORING' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['worker','execute'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--wrapper-sha256')
    args = parser.parse_args()
    if args.mode == 'worker':
        raise SystemExit(worker(args.plan, args.plan_sha256, args.out))
    require(args.wrapper_sha256, 'Execution requires exact wrapper hash')
    raise SystemExit(execute(args.plan, args.plan_sha256, args.out, args.wrapper_sha256))
