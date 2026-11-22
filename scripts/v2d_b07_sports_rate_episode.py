"""Actual sports policy execution using a hash-pinned runtime and explicit480Hz.

Uses normal ExternalPolicy inference. No historical model action is loaded or
replayed. The retained episode supplies code fingerprints, not policy actions.
"""
import argparse
import ast
import importlib.util
import inspect
from pathlib import Path
import sys

from audit_b07_astra_evidence import read, sha


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--retained-runtime-episode', type=Path, required=True)
    p.add_argument('--expected-runtime-episode-sha256', required=True)
    p.add_argument('--physics-hz', type=int, choices=(480,), required=True)
    args, rest = p.parse_known_args()
    episode = args.retained_runtime_episode.resolve(strict=True)
    if sha(episode) != args.expected_runtime_episode_sha256:
        raise ValueError('Retained runtime fingerprint manifest differs')
    e, folder = read(episode), episode.parent
    if e['id'] not in (605, 606, 607):
        raise ValueError('Sports runtime required')
    if '--id' not in rest or int(rest[rest.index('--id')+1]) != e['id']:
        raise ValueError('Explicit task ID must match the retained runtime manifest')
    core_file = folder/'dependency_v2d_laptop_episode.py'
    if sha(core_file) != e['dependency_sha256']['v2d_laptop_episode']:
        raise ValueError('Retained core differs')
    core = load('v2d_laptop_episode', core_file)
    for name in ('sports_object_scoring', 'v2d_sports_policy_checker'):
        file = folder/('dependency_'+name+'.py')
        if sha(file) != e['dependency_sha256'][name]:
            raise ValueError('Retained scorer differs')
        load(name, file)
    driver = folder/'driver_snapshot.py'
    if sha(driver) != e['driver_sha256']:
        raise ValueError('Retained sports driver differs')
    sports = load('b07_actual_sports_rate_driver', driver)
    for name, expected in e['dependency_sha256'].items():
        if name not in sys.modules or sha(Path(sys.modules[name].__file__)) != expected:
            raise ValueError('Runtime dependency differs: '+name)
    transforms = []
    for function, replacements in [
            (sports.reset, [('World(physics_dt=1/240', 'World(physics_dt=1/480'),
                            ('physics_dt=1/240,record_fn', 'physics_dt=1/480,record_fn')]),
            (sports.initial_placement_gate,
             [("rows=c['trace'][-120:]", "rows=c['trace'][-240:]"),
              ('if len(rows)!=120:', 'if len(rows)!=240:')])]:
        text = inspect.getsource(function)
        for before, after in replacements:
            if text.count(before) != 1:
                raise ValueError('Unexpected retained runtime function')
            text = text.replace(before, after)
        exec(compile(ast.parse(text), str(Path(__file__)), 'exec'), sports.__dict__)
        transforms.append(dict(function=function.__name__, substitutions=replacements))
    original_reset = sports.reset
    def reset(c):
        original_reset(c)
        c['provenance'].update(physics_hz=args.physics_hz, physics_dt_s=c['physics_dt'],
            retained_runtime_episode_sha256=sha(episode), retained_driver_sha256=sha(driver),
            retained_core_sha256=sha(core_file), exact_source_transforms=transforms,
            stationary_unmeasured_kinematic_support_note='Basketball goal has no runtime transform writer;authored transform unanimated;independent audit records stationary assumption.')
    sys.argv[1:] = rest
    return core.main(setup_fn=sports.setup, score_fn=sports.score, reset_fn=reset,
        initial_gate_fn=sports.initial_placement_gate, allowed_ids=(605, 606, 607),
        entrypoint_path=__file__, dependency_modules=('v2d_laptop_episode',
            'v2d_sports_policy_checker', 'sports_object_scoring'), description=__doc__)


if __name__ == '__main__':
    raise SystemExit(main())
