"""Opt-in bounded-native observation around a SHA-pinned policy driver.

The driver, source inputs, policy actions, control and frozen checker are
unchanged. This entrypoint adds native configuration/explicit-input journaling
from the first recorded initialization frame through the terminal hold. It is
not an isolated motor-torque measurement or a physical PASS by itself.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import runpy
import sys

import v2d_laptop_episode as core


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def main():
    p = argparse.ArgumentParser(add_help=False)
    for name in ('native-limit-certificate', 'native-observer', 'native-state-primer', 'episode-driver'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('expected-native-observer-sha256', 'expected-native-state-primer-sha256', 'expected-driver-sha256', 'native-expected-core-sha256'):
        p.add_argument('--'+name, required=True)
    a, remaining = p.parse_known_args()
    if (sha(a.native_observer) != a.expected_native_observer_sha256
            or sha(a.native_state_primer) != a.expected_native_state_primer_sha256
            or sha(a.episode_driver) != a.expected_driver_sha256
            or sha(core.__file__) != a.native_expected_core_sha256):
        raise ValueError('Explicit native observer/driver/core fingerprint differs')
    if '--gpu' not in remaining or int(remaining[remaining.index('--gpu')+1]) not in (0,1,6,7):
        raise ValueError('Explicit authorized GPU required; the original driver owns the shared lock')
    observer = module(a.native_observer, 'b07_pinned_native_observer')
    primer = module(a.native_state_primer, 'b07_pinned_native_state_primer')
    original_advance, original_terminate = core.advance, core.terminate

    def advance(c, seconds, target):
        if not c.get('_native_observer_installed'):
            if c['trace'] or c.get('finish_controller_adapter'):
                raise RuntimeError('Unsupported delayed or preexisting controller adapter')
            primer.install_primed_native_observer(core, c, a.native_limit_certificate, __file__,
                install_fn=observer.install_native_observer)
            c['_native_observer_installed'] = True
        return original_advance(c, seconds, target)

    def terminate(c):
        original_terminate(c)
        report = c['finish_controller_adapter']()
        if report['physics_steps'] != len(c['trace']):
            raise RuntimeError('Native journal must cover every initialization/action/terminal frame')

    core.advance, core.terminate = advance, terminate
    sys.argv = [str(a.episode_driver), *remaining]
    try:
        runpy.run_path(str(a.episode_driver), run_name='__main__')
        result = 0
    except SystemExit as outcome:
        result = outcome.code or 0
        if not isinstance(result, int):
            raise RuntimeError('Driver exited with a nonnumeric error: '+str(result))
    if result == 0 and '--prepare-only' not in remaining:
        output = Path(remaining[remaining.index('--output')+1])
        if not (output/'bounded_native_actuation.json').is_file():
            raise RuntimeError('Driver exited without a completed bounded-native journal')
    return result


if __name__ == '__main__':
    raise SystemExit(main())
