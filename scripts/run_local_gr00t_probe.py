#!/usr/bin/env python3
"""Run one real Isaac Sim sensor capture and GR00T inference on the same host.

The simulator stays loaded with physics paused during inference. Model actions
are saved, not executed. This is a resource/interface probe, not task success.
Prerequisites: Isaac Sim 6, the pinned N1.6.1 checkout, its inference environment,
and the public G1 checkpoint must already be installed locally.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def resources():
    value = {'unix_time_s': time.time()}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, _, rest = line.partition(':')
        if key in ('MemAvailable', 'MemTotal', 'SwapFree', 'SwapTotal'):
            value[key + '_kib'] = int(rest.split()[0])
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
        value['gpus'] = [dict(zip(('index', 'used_mib', 'free_mib', 'utilization_percent'),
                                  map(int, line.split(','))))
                         for line in result.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        value['gpu_query_error'] = str(error)
    return value


def stop(process):
    if process is not None and process.poll() is None:
        # Only signal the session created for this probe, never unrelated apps.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=int, choices=(1, 18), default=1)
    parser.add_argument('--persona', default='A')
    parser.add_argument('--memory-mode', choices=('whole', 'phased'), default='phased')
    parser.add_argument('--isaac-python', type=Path, default=ROOT / '.runtime/isaacsim-python')
    parser.add_argument('--gr00t-python', type=Path, default=ROOT / '.venv-gr00t/bin/python')
    parser.add_argument('--gr00t-code', type=Path, default=ROOT / '.runtime/Isaac-GR00T-N1.6.1')
    parser.add_argument('--model-path', type=Path,
                        default=ROOT / '.runtime/models/GR00T-N1.6-G1-PnPAppleToPlate')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--timeout', type=float, default=900.)
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 3600:
        parser.error('--timeout must be between 0 and 3600 seconds')
    for path in (args.isaac_python, args.gr00t_python, args.gr00t_code,
                 args.model_path / 'model.safetensors.index.json'):
        if not path.exists():
            parser.error('Required local prerequisite is missing: ' + str(path))
    # Do not resolve the Python interpreter symlink; its venv path is significant.
    isaac_python = os.path.abspath(args.isaac_python)
    gr00t_python = os.path.abspath(args.gr00t_python)
    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]
    output = (args.output or ROOT / 'outputs/local_gr00t_runs' / suffix).absolute()
    output.mkdir(parents=True, exist_ok=False)
    inputs, capture, exchange = (output / part for part in ('inputs', 'capture', 'exchange'))
    inputs.mkdir()
    exchange.mkdir()
    profile, instruction = inputs / 'profile.json', inputs / 'instruction.json'
    subprocess.run([sys.executable, '-m', 'persona_bridge', 'export-case', '--task', str(args.task),
                    '--case', args.persona, '--output', str(profile)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-m', 'persona_bridge', 'compile', '--task', str(args.task),
                    '--profile', str(profile), '--output', str(instruction)], cwd=ROOT, check=True)
    simulator_command = [isaac_python, str(ROOT / 'scripts/probe_task_inference.py'),
                         '--task', str(args.task), '--persona', args.persona,
                         '--instruction-file', str(instruction), '--output', str(capture),
                         '--exchange-dir', str(exchange), '--response-timeout', str(args.timeout),
                         '--camera-view', 'head', '--history-frames', '1', '--physics-steps', '2',
                         '--width', '320', '--height', '240', '--gpu', '0']
    model_command = [gr00t_python, str(ROOT / 'scripts/probe_gr00t_inference.py'),
                     '--gr00t-code', str(args.gr00t_code.absolute()),
                     '--model-path', str(args.model_path.absolute()),
                     '--request', str(exchange / 'sensor_ready.json'),
                     '--memory-mode', args.memory_mode, '--wait-timeout', str(args.timeout)]
    report = {'status': 'starting', 'task': args.task, 'persona': args.persona,
              'memory_mode': args.memory_mode,
              'scope': 'Real task sensors and personalized instruction to real GR00T; physics pauses during inference; no model commands executed.',
              'commands': {'simulator': simulator_command, 'model': model_command},
              'output': str(output), 'started_at_utc': datetime.now(timezone.utc).isoformat()}
    report_path = output / 'run_report.json'
    atomic_json(report_path, report)
    print(json.dumps({'event': 'probe_started', 'output': str(output)}), flush=True)
    simulator = model = None
    started = time.monotonic()
    heartbeat = started
    exit_code = 1
    try:
        with (output / 'isaac.log').open('w') as sim_log, (output / 'gr00t.log').open('w') as model_log, \
                (output / 'resources.jsonl').open('w') as resource_log:
            simulator = subprocess.Popen(simulator_command, cwd=ROOT, stdout=sim_log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                snapshot = resources()
                resource_log.write(json.dumps(snapshot) + '\n')
                resource_log.flush()
                if model is None and (exchange / 'sensor_ready.json').exists() and simulator.poll() is None:
                    model = subprocess.Popen(model_command, cwd=ROOT, stdout=model_log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    print(json.dumps({'event': 'real_sensors_ready', 'model_pid': model.pid}), flush=True)
                if simulator.poll() is not None:
                    if model is not None and model.poll() is None:
                        model.wait(timeout=20)
                    response_path = exchange / 'response.json'
                    response = json.loads(response_path.read_text()) if response_path.exists() else None
                    report.update(simulator_exit_code=simulator.returncode,
                                  model_exit_code=model.returncode if model is not None else None,
                                  inference_response=response)
                    succeeded = simulator.returncode == 0 and model is not None and model.returncode == 0 \
                        and response is not None and response.get('status') == 'ok'
                    report['status'] = 'ok' if succeeded else 'failed'
                    exit_code = 0 if succeeded else 1
                    break
                if model is not None and model.poll() is not None and not (exchange / 'response.json').exists():
                    raise RuntimeError('Model exited without publishing a response; see gr00t.log')
                elapsed = time.monotonic() - started
                if elapsed > args.timeout:
                    raise TimeoutError(f'Probe exceeded {args.timeout} seconds')
                if time.monotonic() - heartbeat > 30:
                    print(json.dumps({'event': 'probe_running', 'elapsed_s': round(elapsed),
                                      'model_started': model is not None, 'resources': snapshot}), flush=True)
                    heartbeat = time.monotonic()
                time.sleep(2)
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        if isinstance(error, KeyboardInterrupt):
            exit_code = 130
    finally:
        stop(model)
        stop(simulator)
        report['elapsed_s'] = time.monotonic() - started
        report['resources_after_exit'] = resources()
        atomic_json(report_path, report)
    print(json.dumps({'status': report['status'], 'report': str(report_path)}), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
