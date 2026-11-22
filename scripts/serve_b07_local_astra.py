"""Run a fresh B07 episode and relay only public sensor packets to Astra Medium.

Each CLI invocation is retained once;errors stop the run without action fallback.
This host-side broker does not give the model scenes,criteria or trajectories.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from v2d_rgb_astra_decision import infer, ModelProtocolError
from persona_bridge.astra import atomic_json


def awaiting_engine_initialization(episode, request_index):
    """Only the first packet can wait in the shared GPU initialization queue."""
    if request_index != 0:
        return False
    try:
        state = json.loads((episode/'episode.json').read_text())
    except (OSError, ValueError):
        return False
    return state.get('status') == 'QUEUED' and state.get('model_calls') == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', type=Path, required=True)
    parser.add_argument('--public-root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(0,1,6,7), required=True)
    parser.add_argument('--codex', required=True)
    args = parser.parse_args()
    spec = json.loads(args.interface.read_text())
    if spec['batch'] != 'B07':raise ValueError('Explicit B07 interface required')
    command = list(spec['commands']['execute'])
    for i, value in enumerate(command):
        if value.startswith('ISAAC_GPU_INDEX='):command[i] = 'ISAAC_GPU_INDEX='+str(args.gpu)
    if '--gpu' in command:command[command.index('--gpu')+1] = str(args.gpu)
    else:command.extend(['--gpu', str(args.gpu)])
    budget = int(command[command.index('--max-decisions')+1])
    if not 1 <= budget <= 24 or command[command.index('--mode')+1] != 'external':
        raise ValueError('Use a bounded actual-model episode')
    episode = Path(command[command.index('--output')+1])
    public = args.public_root.absolute()
    if episode.exists() or public.exists():raise ValueError('Fresh episode and public directories required;inspect retained runs before any reuse')
    if any((p/'.git').exists() for p in (public,*public.parents)):
        raise ValueError('Public model workspace must be outside research Git worktrees')
    public.mkdir(parents=True, exist_ok=False)
    status = dict(status='STARTING', owner_pid=os.getpid(), episode=str(episode), completed_calls=0,
                  model='gpt-6-astra', reasoning_effort='medium', command=command,
                  broker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save = lambda:atomic_json(public/'worker_status.json', status)
    save()
    with (public/'engine.log').open('w') as log:
        engine = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        status['engine_pid'] = engine.pid
        save()
        try:
            for index in range(budget):
                exchange = episode/'policy_exchange'/f'{index:03d}'
                status.update(status='WAITING_FOR_PUBLIC_PACKET', request_index=index)
                save()
                deadline = time.monotonic()+600
                while not (exchange/'ready.json').exists():
                    if engine.poll() is not None:
                        status.update(status='ENGINE_TERMINAL', engine_returncode=engine.returncode)
                        save()
                        return engine.returncode
                    if awaiting_engine_initialization(episode, index):
                        # A live engine can legitimately wait behind another
                        # owner's simulation. No model request exists yet.
                        deadline = time.monotonic()+600
                        if status['status'] != 'WAITING_FOR_ENGINE_INITIALIZATION':
                            status.update(status='WAITING_FOR_ENGINE_INITIALIZATION')
                            save()
                    elif status['status'] == 'WAITING_FOR_ENGINE_INITIALIZATION':
                        status.update(status='WAITING_FOR_PUBLIC_PACKET')
                        save()
                    if time.monotonic() > deadline:
                        raise TimeoutError('Confirmed-live engine has not published a packet;inspect without restarting')
                    time.sleep(1)
                packet = public/f'packet_{index:03d}'
                packet.mkdir()
                for name in ('request.json', 'observation.png'):
                    shutil.copyfile(exchange/name, packet/name)
                output = public/f'inference_{index:03d}'
                status.update(status='INFERENCING', request_index=index)
                save()
                try:
                    infer(packet/'request.json', packet/'observation.png', output,
                          codex=args.codex, timeout_s=300)
                    # Publish the exact receipt first and action last atomically.
                    for name in ('invocation.json', 'action.json'):
                        temporary = exchange/(name+'.local-relay-partial')
                        shutil.copyfile(output/name, temporary)
                        temporary.replace(exchange/name)
                    status.update(status='PUBLISHED', completed_calls=index+1)
                    save()
                    print(json.dumps(dict(completed_calls=index+1)), flush=True)
                except BaseException as error:
                    receipt = json.loads((output/'invocation.json').read_text()) if (output/'invocation.json').exists() else {}
                    atomic_json(exchange/'error.json', dict(status='BROKER_ERROR', error_type=type(error).__name__,
                        error=str(error), failure_kind='MODEL_PROTOCOL' if isinstance(error,ModelProtocolError) else 'INFRASTRUCTURE',
                        completed_model_turns=receipt.get('completed_model_turns', 0)))
                    raise
            status.update(status='WAITING_FOR_ENGINE_FINISH')
            save()
            result = engine.wait(timeout=300)
            status.update(status='COMPLETE', engine_returncode=result)
            save()
            return result
        except BaseException as error:
            status.update(status='BROKER_ERROR', error_type=type(error).__name__, error=str(error))
            save()
            # A published error lets the engine stop itself without blind restart.
            try:
                result = engine.wait(timeout=90)
                status['engine_returncode'] = result
                save()
            except subprocess.TimeoutExpired:
                status['engine_still_live'] = True
                save()
            raise


if __name__ == '__main__':
    raise SystemExit(main())
