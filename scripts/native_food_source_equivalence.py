"""Explicit source-bound cucumber siblings of the qualified121 mounted tool.

Admission reuses only engineering controls after rebuilding identical mechanics.
Every target still needs its own actual model execution and output scoring.
"""
from pathlib import Path
import shutil
import subprocess

import native_food121_qualification as anchor

SIBLINGS = (126, 131, 161, 171, 181)
SOURCE_IDS = {126: ('S02_split2_label004', 'S02'), 131: ('S02_split2_label006', 'S02'),
              161: ('S04_split1_label002', 'S04'), 171: ('S04_split1_label006', 'S04'),
              181: ('S05_split2_label002', 'S05')}


def validate_target(value, source):
    clip = source.get('number')
    if clip not in SIBLINGS:
        raise ValueError('Not an explicitly reviewed cucumber sibling')
    sample, user = SOURCE_IDS[clip]
    expected = dict(number=clip, dataset='actionsense', sample_id=sample,
        key='actionsense/' + sample, action='Peel a cucumber', user_id=user, playback=None)
    if source != expected:
        raise ValueError('Target cucumber source identity differs')
    producer = anchor.producer_root(value)
    row = next(r for r in anchor.read(producer / 'motion_player/index.json')['samples'] if r['number'] == clip)
    if row != source:
        raise ValueError('Target differs from frozen producer ledger')
    relative = 'success_check/configs/task_configs/actionsense/' + sample + '.json'
    target = anchor.read(producer / relative)
    original = anchor.read(producer / anchor.INPUT_FILES[0])
    if (target.get('sample') != dict(dataset='actionsense', sample_id=sample)
            or {k: v for k, v in target.items() if k != 'sample'}
            != {k: v for k, v in original.items() if k != 'sample'}):
        raise ValueError('Cucumber target criteria differ from the qualified anchor')
    if subprocess.check_output(['git', 'ls-files', '--', relative], cwd=producer, text=True).strip() != relative:
        raise ValueError('Target criterion is not pinned in the immutable producer')
    return relative


def prepare_qualified(path, destination, runtime, source, persona='A'):
    value = anchor.validate_manifest(path, runtime=runtime)
    validate_target(value, source)
    prepared, value = anchor.prepare_qualified(path, destination, runtime, persona,
                                               source=source)
    job = Path(destination).resolve()
    probe = job / 'scripts/native_food_equivalence_probe.py'
    shutil.copyfile(Path(__file__).with_name(probe.name), probe)
    prepared['source_files'][str(probe.relative_to(job))] = anchor.sha(probe)
    output = job / 'native_food_source_equivalence.json'
    command = [str(runtime.python), str(probe), '--job', str(job), '--clip', str(source['number']), '--out', str(output)]
    with (job / 'native_food_source_equivalence.log').open('x') as log:
        subprocess.run(command, cwd=job, env=runtime.environment(job), stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    proof = anchor.read(output)
    if proof['source'] != source or proof['status'] != 'CPU_MECHANICS_EQUAL_NOT_TARGET_SUCCESS':
        raise ValueError('CPU native food source proof differs')
    anchor.verify_files(job, prepared['source_files'])
    prepared['source_files'][output.name] = anchor.sha(output)
    prepared['component_implementation'] = 'native_cucumber_source_equivalence_v1'
    prepared['native_food_qualification'].update(anchor_clip_id=121,
        target_clip_id=source['number'], target_success_inherited=False,
        source_persona_success_inherited=False, mechanical_equivalence_sha256=anchor.sha(output))
    (job / 'prepared.json').write_text(__import__('json').dumps(prepared, indent=2) + '\n')
    return prepared, value
