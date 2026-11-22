"""Prepare unexecuted B07 interfaces with frozen native observation on GPU7.

CPU preparation is not dynamic qualification or permission to dispatch. Source
handoffs, criteria, scenes, policy budgets and physical thresholds are retained.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--qualification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-python', required=True)
    parser.add_argument('--variant-revision', choices=[f'{i:02d}' for i in range(1,100)], default='01')
    parser.add_argument('--ids', type=int, nargs='+', default=list(range(477,501)))
    parser.add_argument('--allow-existing-original-ne', action='store_true',
        help='Explicit engineering repair only for original464/472 with missing native journals')
    args = parser.parse_args()
    root, qualification, output = (p.resolve() for p in (args.root, args.qualification, args.output))
    if output.exists():
        raise ValueError('Existing preparation must be inspected, never overwritten')
    if len(set(args.ids)) != len(args.ids) or any(i not in set(range(454,501)) | {605,606,607} for i in args.ids):
        raise ValueError('Distinct authorized B07 IDs required')
    plans = []
    for number in args.ids:
        parent = root/f'outputs/v2d_tasks/clip_{number}/interface_native_family_candidate_20261109_01/task_interface.json'
        spec = json.loads(parent.read_text())
        command = spec['commands']['execute']
        driver = next(Path(value) for value in command if value.endswith('.py'))
        scene = Path(command[command.index('--scene')+1])
        old_output = Path(command[command.index('--output')+1])
        new_dir = parent.parent.with_name('interface_native_observed_candidate_20261109_'+args.variant_revision)
        new_output = old_output.with_name('review_native_observed_candidate_20261109_'+args.variant_revision+'_execute')
        if old_output.exists():
            if not args.allow_existing_original_ne or number not in (464,472):
                raise ValueError('Existing actual attempt is not authorized for this preparation')
            old = json.loads((old_output/'episode.json').read_text())
            if (old.get('status') != 'MEASURED_POLICY_EPISODE' or old.get('physical_quality') != 'NOT_EVALUATED'
                    or old.get('completed_model_turns') != 12 or (old_output/'bounded_native_actuation.json').exists()):
                raise ValueError('Only the original incomplete native-measurement attempt may receive one repair revision')
        if (new_output.exists() or new_dir.exists()
                or sha(driver) != spec['candidate_variant']['driver_sha256']
                or sha(scene) != spec['candidate_variant']['scene_sha256']):
            raise ValueError('Changed or already executed candidate: '+str(number))
        plans.append((number, parent, spec, driver, new_dir, new_output))
    manifest = json.loads((qualification/'runtime_manifest.private.json').read_text())
    for relative, digest in manifest.items():
        if sha(qualification/'runtime'/relative) != digest:
            raise ValueError('Qualified frozen runtime changed: '+relative)
    runtime = output/'runtime'
    shutil.copytree(qualification/'runtime', runtime)
    # Add only the original generic driver dependencies and the opt-in observer
    # wrapper. Python starts in this frozen scripts directory, not live ROOT/scripts.
    additions = [root/'scripts/run_b07_native_observed_episode.py',
                 root/'scripts/v2d_b07_laptop_rate_episode.py']
    additions += [root/'.runtime/b07-current/scripts'/name for name in
                  ('v2d_arctic_policy_episode.py', 'v2d_arctic_policy_checker.py',
                   'v2d_arctic_policy_reference.py')]
    for source in additions:
        target = runtime/'scripts'/source.name
        if target.exists() and sha(target) != sha(source):
            raise ValueError('Conflicting frozen runtime module: '+source.name)
        shutil.copy2(source, target)
    certificate = root/'handoff/b07_20261108/reports/native456_03/calibration64'
    (output/'calibration').mkdir()
    for name in ('report.json', 'calibration_snapshot.py'):
        shutil.copy2(certificate/name, output/'calibration'/name)
    wrapper, observer = [runtime/'scripts'/name for name in
                         ('run_b07_native_observed_episode.py', 'native_actuation_audit.py')]
    primer = runtime/'scripts/b07_native_observer_priming.py'
    if not primer.is_file():
        raise ValueError('The explicitly reviewed primed runtime is required; unprimed runtime is inadmissible')
    frozen_core = runtime/'scripts/v2d_laptop_episode.py'
    rows = []
    for number, parent, original, driver, directory, episode in plans:
        frozen_driver = runtime/'scripts'/driver.name
        if sha(frozen_driver) != sha(driver):
            raise ValueError('Original driver differs from frozen module: '+str(number))
        spec = copy.deepcopy(original)
        command = list(spec['commands']['execute'])
        index = command.index(str(driver))
        command[index:index+1] = [str(wrapper), '--native-limit-certificate', str(output/'calibration/report.json'),
            '--native-observer', str(observer), '--episode-driver', str(frozen_driver),
            '--native-state-primer', str(primer), '--expected-native-state-primer-sha256', sha(primer),
            '--expected-native-observer-sha256', sha(observer), '--expected-driver-sha256', sha(frozen_driver),
            '--native-expected-core-sha256', sha(frozen_core)]
        for i, value in enumerate(command):
            if value.startswith('PYTHONPATH='):
                command[i] = 'PYTHONPATH='+str(runtime)+':'+str(root)
            elif value.startswith('ISAAC_GPU_INDEX='):
                command[i] = 'ISAAC_GPU_INDEX=7'
        command[command.index('--gpu')+1] = '7'
        command[command.index('--output')+1] = str(episode)
        spec['commands']['execute'] = command
        for kind in ('score', 'replay'):
            argv = spec['commands'][kind]
            input_flag = '--measurement-dir' if kind == 'score' else '--input'
            argv[argv.index(input_flag)+1] = str(episode)
            if kind == 'replay':
                argv[argv.index('--output')+1] = str(episode.with_name(episode.name.replace('_execute','_replay')))
            else:
                argv[argv.index('--output')+1] = str(episode/'independent_score.json')
        spec['candidate_variant'].update(driver_sha256=sha(frozen_driver),
            execution_entrypoint_sha256=sha(wrapper),
            physics_driver_sha256=sha(frozen_driver), original_interface_sha256=sha(parent),
            native_observation=dict(runtime=str(runtime), observer_sha256=sha(observer),
                state_primer_sha256=sha(primer),
                certificate_sha256=sha(output/'calibration/report.json'), gpu=7,
                scope='Read-only native caps/explicit-input journal;not isolated motor torque or physical acceptance'))
        spec.update(attempt_directory=str(episode),
            interface_status='NATIVE_OBSERVED_CPU_PREPARED_DYNAMIC_QUALIFICATION_AND_DISPATCH_REVIEW_PENDING',
            astra_status='NOT_EXECUTED', task_success=None, source_persona_success=None,
            scope=__doc__)
        prepare = list(command)
        prepare[prepare.index('/home/myid/zl00705/envs/sonic-isaac/bin/python')] = args.cpu_python
        prepare[prepare.index('--output')+1] = str(output/f'prepare_{number}')
        prepare.append('--prepare-only')
        with (output/f'prepare_{number}.log').open('x') as stream:
            subprocess.run(prepare, stdout=stream, stderr=subprocess.STDOUT, check=True)
        metadata = json.loads((output/f'prepare_{number}/episode.json').read_text())
        handoff = json.loads(Path(command[command.index('--handoff')+1]).read_text())
        handoff_digest = hashlib.sha256(json.dumps(handoff, sort_keys=True, ensure_ascii=False,
            allow_nan=False, separators=(',', ':')).encode()).hexdigest()
        if (metadata['model_calls'] != 0 or metadata['source_scene_sha256'] != original['candidate_variant']['scene_sha256']
                or metadata['source_handoff_sha256'] != handoff_digest):
            raise ValueError('CPU preparation changed input binding: '+str(number))
        directory.mkdir()
        interface = directory/'task_interface.json'
        interface.write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n')
        rows.append(dict(id=number, interface=str(interface), interface_sha256=sha(interface),
            parent_interface=str(parent), parent_interface_sha256=sha(parent),
            episode=str(episode), cpu_prepare_returncode=0, new_model_calls=0, new_physics_steps=0))
    frozen = {str(f.relative_to(runtime)): sha(f) for f in sorted(runtime.rglob('*'))
              if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.pyc'}
    (output/'runtime_manifest.private.json').write_text(json.dumps(frozen, indent=2)+'\n')
    (output/'interfaces.private.json').write_text(json.dumps(dict(
        status='CPU_PREPARED_NOT_RELEASED_FOR_ACTUAL_INFERENCE', ids=args.ids,
        original_ne_engineering_repair=args.allow_existing_original_ne,
        variant_revision=args.variant_revision,
        rows=rows, runtime=str(runtime), runtime_file_count=len(frozen), gpu=7,
        shared_gpu_lock_unchanged=True, no_existing_interfaces_or_episodes_overwritten=True,
        new_model_calls=0, new_physics_steps=0), indent=2)+'\n')
    print(json.dumps(dict(prepared=len(rows), gpu=7, dispatch_released=False)))


if __name__ == '__main__':
    main()
