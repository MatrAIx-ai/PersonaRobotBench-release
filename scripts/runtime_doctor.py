#!/usr/bin/env python3
"""Check local inference prerequisites without starting Isaac or calling a model."""
import argparse
import ctypes.util
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

GIB = 1024 ** 3


def host_memory(path=Path('/proc/meminfo')):
    values = {}
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('MemAvailable', 'MemTotal', 'SwapFree', 'SwapTotal'):
            fields = value.split()
            if len(fields) != 2 or fields[1] != 'kB':
                raise ValueError('Unrecognized Linux memory units')
            values[key] = int(fields[0]) * 1024
    if 'MemAvailable' not in values or values['MemAvailable'] < 0:
        raise ValueError('Linux MemAvailable is unavailable')
    return values


def gpu_memory(index):
    result = subprocess.run(['nvidia-smi', f'--id={index}',
        '--query-gpu=memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=8, check=True)
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError('Expected exactly one selected GPU')
    free, total, utilization = (int(s.strip()) for s in lines[0].split(','))
    if not 0 <= free <= total or not 0 <= utilization <= 100:
        raise ValueError('Invalid GPU resource counters')
    return {'free_bytes': free * 1024 ** 2, 'total_bytes': total * 1024 ** 2,
            'utilization_percent': utilization}


def disk_memory(destination):
    path = Path(destination).expanduser().resolve()
    while not path.exists():
        path = path.parent
    if not path.is_dir():
        raise NotADirectoryError('An output path ancestor is a file')
    if not os.access(path, os.W_OK | os.X_OK):
        raise PermissionError('The output directory cannot be written or searched')
    return shutil.disk_usage(path).free


def inspect_runtime(*, isaac_python, out_dir, gpu=0, cameras=False):
    """Static readiness only: driver visibility cannot establish native correctness."""
    issues, waits, checks = [], [], {}
    checks['numpy_available'] = importlib.util.find_spec('numpy') is not None
    if not checks['numpy_available']:
        issues.append({'code': 'python_dependencies', 'action':
            'Install requirements-benchmark.txt in the Python environment used by the supervisor.'})
    launcher = Path(isaac_python).expanduser().resolve() if isaac_python else None
    checks['isaac_python'] = str(launcher) if launcher else None
    checks['launcher_executable'] = bool(launcher and launcher.is_file() and os.access(launcher, os.X_OK))
    if not checks['launcher_executable']:
        issues.append({'code': 'isaac_launcher', 'action':
            'Set ISAACSIM_PYTHON or --isaac-python to the installed Isaac Sim python.sh launcher.'})
    try:
        checks['host_memory'] = memory = host_memory()
        if memory['MemAvailable'] < 6 * GIB:
            waits.append({'resource': 'host_available_bytes', 'available_bytes': memory['MemAvailable'],
                'minimum_bytes': 6 * GIB, 'action': 'Free host RAM before starting another simulator.'})
    except (OSError, ValueError) as error:
        issues.append({'code': 'host_memory_probe', 'error': str(error)})
    try:
        checks['gpu'] = counters = gpu_memory(gpu)
        if counters['free_bytes'] < 3 * GIB:
            waits.append({'resource': 'gpu_free_bytes', 'available_bytes': counters['free_bytes'],
                'minimum_bytes': 3 * GIB, 'action': 'Finish other GPU workloads before starting Isaac.'})
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        issues.append({'code': 'gpu_probe', 'error_type': type(error).__name__, 'action':
            'Check the NVIDIA driver and selected GPU with nvidia-smi in this same environment.'})
    checks['gpu_devices_accessible'] = all(os.access(name, os.R_OK | os.W_OK)
        for name in ('/dev/nvidiactl', f'/dev/nvidia{gpu}'))
    if not checks['gpu_devices_accessible']:
        issues.append({'code': 'gpu_device_access', 'action':
            'Expose the selected NVIDIA device and /dev/nvidiactl to this user/container.'})
    try:
        checks['disk_free_bytes'] = free = disk_memory(out_dir)
        if free < 10 * GIB:
            waits.append({'resource': 'disk_free_bytes', 'available_bytes': free,
                'minimum_bytes': 10 * GIB, 'action': 'Free space on the output filesystem.'})
    except OSError as error:
        issues.append({'code': 'output_filesystem', 'error_type': type(error).__name__})
    if cameras:
        checks['glu_library_visible'] = bool(ctypes.util.find_library('GLU'))
        if not checks['glu_library_visible']:
            issues.append({'code': 'camera_glu_dependency', 'action':
                'Check the renderer GLU dependency in the Isaac launch environment; then validate a nonempty frame.'})
    return {'schema': 'persona_robot_bench.runtime_doctor/1',
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'status': 'needs_setup' if issues else 'waiting_resources' if waits else 'ready',
        'checks': checks, 'setup_issues': issues, 'resource_waits': waits,
        'model_calls': 0, 'physics_started': False, 'sdk_imported': False,
        'scope': 'Static supervisor/driver/device/resource checks; native task and camera validation are separate.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isaac-python', default=os.environ.get('ISAACSIM_PYTHON'))
    parser.add_argument('--out-dir', type=Path, default=Path('runs'))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cameras', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error('--gpu must be nonnegative')
    value = inspect_runtime(isaac_python=args.isaac_python, out_dir=args.out_dir,
                            gpu=args.gpu, cameras=args.cameras)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload)
    print(payload, end='')
    return {'ready': 0, 'needs_setup': 2, 'waiting_resources': 3}[value['status']]


if __name__ == '__main__':
    raise SystemExit(main())
