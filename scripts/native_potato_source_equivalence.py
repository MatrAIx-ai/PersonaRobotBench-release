"""Five explicit source-bound siblings of123's own qualified native peeler."""
import json
from pathlib import Path
import shutil
import subprocess

import native_food123_qualification as anchor

SOURCE_IDS = {128: ('S02_split2_label022', 'S02'), 133: ('S02_split2_label024', 'S02'),
              168: ('S04_split1_label022', 'S04'), 173: ('S04_split1_label024', 'S04'),
              183: ('S05_split2_label020', 'S05')}
SIBLINGS = tuple(SOURCE_IDS)
ADMISSION_SOURCES = ('native_potato_source_equivalence.py', 'native_food123_qualification.py',
                     'native_food121_qualification.py', 'native_food_equivalence_probe.py')


def source_for(number):
    if number not in SIBLINGS:
        raise ValueError('Not an explicitly reviewed potato sibling')
    sample, user = SOURCE_IDS[number]
    return dict(number=number, dataset='actionsense', sample_id=sample,
        key='actionsense/'+sample, action='Peel a potato', user_id=user, playback=None)


def validate_target(value, source):
    if value.get('schema') != anchor.SCHEMA or value.get('source_sample') != anchor.SOURCE:
        raise ValueError('Potato equivalence requires its own123 qualification')
    if source != source_for(source.get('number')):
        raise ValueError('Target potato source identity differs')
    producer = anchor.producer_root(value)
    row = next(r for r in anchor.read(producer/'motion_player/index.json')['samples'] if r['number'] == source['number'])
    if row != source:
        raise ValueError('Target differs from frozen potato producer ledger')
    relative = 'success_check/configs/task_configs/actionsense/'+source['sample_id']+'.json'
    target = anchor.read(producer/relative); original = anchor.read(producer/anchor.INPUT_FILES[0])
    if (target.get('sample') != {k: source[k] for k in ('dataset', 'sample_id')}
            or {k: v for k, v in target.items() if k != 'sample'}
            != {k: v for k, v in original.items() if k != 'sample'}):
        raise ValueError('Potato target criteria differ from the qualified anchor')
    if subprocess.check_output(['git', 'ls-files', '--', relative], cwd=producer, text=True).strip() != relative:
        raise ValueError('Potato target criterion is not pinned in the immutable producer')
    return relative


def verify_job(job, *, runtime=None, number=None):
    from native_food_equivalence_probe import validate_rows
    job = Path(job); value = anchor.validate_manifest(job/'native_food_qualification.json', runtime=runtime)
    prepared = anchor.read(job/'prepared.json'); source = prepared['source_sample']
    relative = validate_target(value, source)
    if number is not None and source['number'] != number:
        raise ValueError('Potato equivalence job belongs to another source')
    command = prepared['simulation_command']
    context = anchor.read(job/'source_user.json')
    if (prepared.get('clip_id') != source['number']
            or prepared.get('task_key') != f"v2d_clip{source['number']}_food_components"
            or context.get('clip_id') != source['number']
            or command[1] != 'scripts/components_food_g1.py'
            or command[command.index('--clip')+1] != str(source['number'])
            or command[command.index('--mode')+1] != 'astra'
            or command[-len(anchor.NATIVE_ARGS):] != anchor.NATIVE_ARGS
            or any(item.startswith('--g1-control-') for item in command)):
        raise ValueError('Prepared potato source/controller dispatch changed')
    anchor.verify_files(job, prepared['source_files'])
    anchor.verify_files(job, value['producer']['files'] | value['producer']['input_files'])
    if anchor.sha(job/relative) != anchor.sha(anchor.producer_root(value)/relative):
        raise ValueError('Prepared target potato criteria changed')
    proof = anchor.read(job/'native_food_source_equivalence.json')
    if (proof.get('schema') != 'native_food_source_mechanical_equivalence.v1'
            or proof.get('status') != 'CPU_MECHANICS_EQUAL_NOT_TARGET_SUCCESS'
            or proof.get('anchor_clip_id') != 123 or proof.get('clip_id') != source['number']
            or proof.get('source') != source or proof.get('new_model_calls') != 0
            or proof.get('new_physics_trials') != 0):
        raise ValueError('CPU potato source proof differs')
    validate_rows(proof['rows'], 123)
    if proof['rows'][0]['source'] != anchor.SOURCE or proof['rows'][1]['source'] != source:
        raise ValueError('CPU potato source identity differs')
    metadata = prepared['native_food_qualification']
    if (metadata.get('anchor_clip_id') != 123 or metadata.get('target_clip_id') != source['number']
            or metadata.get('target_success_inherited') is not False
            or metadata.get('source_persona_success_inherited') is not False
            or metadata.get('manifest_sha256') != anchor.sha(job/'native_food_qualification.json')
            or metadata.get('mechanical_equivalence_sha256') != anchor.sha(job/'native_food_source_equivalence.json')):
        raise ValueError('Potato source qualification binding changed')
    return prepared, value


def prepare_qualified(path, destination, runtime, source, persona='A'):
    value = anchor.validate_manifest(path, runtime=runtime); validate_target(value, source)
    prepared, value = anchor.prepare_qualified(path, destination, runtime, persona, source=source)
    job = Path(destination).resolve(); probe = job/'scripts/native_food_equivalence_probe.py'
    for name in ADMISSION_SOURCES:
        relative = 'scripts/'+name
        if relative in value['producer']['files']:
            raise ValueError('Admission helper would replace a qualified producer file')
        shutil.copyfile(Path(__file__).with_name(name), job/relative)
        prepared['source_files'][relative] = anchor.sha(job/relative)
    output = job/'native_food_source_equivalence.json'
    command = [str(runtime.python), str(probe), '--job', str(job), '--anchor-clip', '123',
               '--clip', str(source['number']), '--out', str(output)]
    with (job/'native_food_source_equivalence.log').open('x') as log:
        subprocess.run(command, cwd=job, env=runtime.environment(job), stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    prepared['source_files'][output.name] = anchor.sha(output)
    prepared['component_implementation'] = 'native_potato_source_equivalence_v1'
    prepared['native_food_qualification'].update(anchor_clip_id=123, target_clip_id=source['number'],
        target_success_inherited=False, source_persona_success_inherited=False,
        mechanical_equivalence_sha256=anchor.sha(output))
    (job/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
    return verify_job(job, runtime=runtime, number=source['number'])
