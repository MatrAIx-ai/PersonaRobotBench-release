"""Explicit source bindings to121's hash-qualified native cucumber mechanics.

The six separately selected sources retain their own source and checker
identity. They reuse the authored mechanics only; no target outcome is inherited.
"""
import gzip
import json
from pathlib import Path
import shutil
import subprocess

import native_food121_qualification as anchor

SOURCE_IDS={101:('S00_split2_label002','S00'),106:('S00_split2_label004','S00'),
            111:('S00_split2_label006','S00'),166:('S04_split1_label004','S04'),
            186:('S05_split2_label004','S05'),191:('S05_split2_label006','S05')}
TARGETS=tuple(SOURCE_IDS)
SCHEMA='native_cucumber_explicit_template_equivalence.v1'
HELPERS=('native_cucumber_template_equivalence.py','components_cucumber_template_g1.py','native_cucumber_template_probe.py',
    'native_food121_qualification.py','native_food_equivalence_probe.py')


def source_for(number):
    if type(number) is not int or number not in TARGETS:raise ValueError('Unreviewed explicit cucumber template source')
    sample,user=SOURCE_IDS[number]
    playback=(dict(bundle='actionsense_robust_cohort42',metadata=f'samples/{sample}/sample.json',
        status='PARTIAL_NATIVE_SENSOR_AND_ROBOT_MORPHOLOGY_FIDELITY') if number in (101,106,111,166,191) else None)
    return dict(number=number,dataset='actionsense',sample_id=sample,key='actionsense/'+sample,action='Peel a cucumber',user_id=user,playback=playback)


def validate_catalog(source,root):
    if source!=source_for(source.get('number')):raise ValueError('Cucumber template source differs')
    rows=anchor.read(Path(root)/'motion_player/index.json')['samples']
    if next(r for r in rows if r['number']==source['number'])!=source:raise ValueError('Cucumber target differs from frozen catalog')
    relative='success_check/configs/task_configs/actionsense/'+source['sample_id']+'.json'
    target=anchor.read(Path(root)/relative);original=anchor.read(Path(root)/anchor.INPUT_FILES[0])
    if target.get('sample')!={k:source[k] for k in ('dataset','sample_id')} or {k:v for k,v in target.items() if k!='sample'}!={k:v for k,v in original.items() if k!='sample'}:
        raise ValueError('Cucumber target original criteria differ from template121')
    return relative


def validate_target(value,source):
    if value.get('schema')!=anchor.SCHEMA or value.get('source_sample')!=anchor.SOURCE:
        raise ValueError('Cucumber template requires its own121 qualification')
    root=anchor.producer_root(value);relative=validate_catalog(source,root)
    if subprocess.check_output(['git','ls-files','--',relative],cwd=root,text=True).strip()!=relative:
        raise ValueError('Cucumber target criterion is not pinned in the immutable producer')
    return relative


def validate_proof(proof,source):
    if (proof.get('schema')!=SCHEMA or proof.get('status')!='CPU_EXPLICIT_TEMPLATE_EQUAL_NOT_TARGET_SUCCESS'
            or proof.get('source')!=source or proof.get('source_clip_id')!=source['number']
            or proof.get('mechanics_template_clip_id')!=121 or proof.get('new_model_calls')!=0 or proof.get('new_physics_trials')!=0
            or any(proof.get(k) is not None for k in ('target_task_success','target_physical_success','source_persona_success'))):
        raise ValueError('Explicit cucumber template proof binding differs')
    rows=proof['rows']
    if len(rows)!=2 or rows[0]['source']!=anchor.SOURCE or rows[0]['clip_id']!=121 or rows[1]['source']!=source or rows[1]['clip_id']!=source['number']:
        raise ValueError('Template CPU source identity differs')
    for key in ('scene_hash','mechanics','geometry','path','original_criteria','response_schema','model_budget','termination_contract'):
        if rows[0][key]!=rows[1][key]:raise ValueError('Template scene/reset/controller/contract differs: '+key)
    if rows[0]['model_budget']!=dict(max_requests=15,max_actions=65,max_sim_seconds=300) or rows[0]['termination_contract']!='measured_task_and_designed_persona_v1':
        raise ValueError('Template native execution contract differs')
    if proof.get('qualified_physics_globals_unchanged') is not True:raise ValueError('Qualified module globals changed')
    public=rows[1]['public_contract_example'];number=source['number']
    for payload in (public['task'],public['observation']):
        if not payload.get('clip_id')==payload.get('source_clip_id')==number or payload.get('source_sample')!=source or payload.get('mechanics_template_clip_id')!=121:
            raise ValueError('CPU public source/template identity differs')
    from food_fullrate_trace import native_header
    if (public['fullrate_header']!=native_header(number,public['fullrate_header'].get('joint_names'))
        or public['checker_sample']!={k:source[k] for k in ('dataset','sample_id')}
        or public['checker_provenance_run_id']!=f'interaction-{number}'):
        raise ValueError('CPU full-rate/checker source identity differs')


def verify_job(job,*,runtime=None,number=None):
    job=Path(job);value=anchor.validate_manifest(job/'native_food_qualification.json',runtime=runtime)
    prepared=anchor.read(job/'prepared.json');source=prepared['source_sample'];relative=validate_target(value,source)
    if number is not None and source['number']!=number:raise ValueError('Cucumber template job belongs to another source')
    command=prepared['simulation_command'];broker=prepared['broker_command'];context=anchor.read(job/'source_user.json')
    if (prepared.get('clip_id')!=source['number'] or prepared.get('task_key')!=f"v2d_clip{source['number']}_food_components"
        or prepared.get('component_implementation')!='native_cucumber_explicit_template_v1'
        or prepared.get('mechanics_template_clip_id')!=121 or context.get('clip_id')!=source['number']
        or command[1]!='scripts/components_cucumber_template_g1.py' or command[command.index('--clip')+1]!=str(source['number'])
        or command[command.index('--mode')+1]!='astra' or command[-len(anchor.NATIVE_ARGS):]!=anchor.NATIVE_ARGS
        or any(item.startswith('--g1-control-') for item in command)
        or broker[broker.index('--task-filter')+1]!=prepared['task_key'] or broker[broker.index('--max-requests')+1]!='15'):
        raise ValueError('Prepared explicit cucumber source/controller dispatch changed')
    anchor.verify_files(job,prepared['source_files']);anchor.verify_files(job,value['producer']['files']|value['producer']['input_files'])
    if anchor.read(job/'source_sample.json')!=source or anchor.read(job/'task_config.json')!=anchor.read(job/relative):
        raise ValueError('Prepared target source/config differs')
    if anchor.sha(job/relative)!=anchor.sha(anchor.producer_root(value)/relative):raise ValueError('Prepared target criterion changed')
    saved=anchor.read(job/'anchor_inputs/prepared.json')
    if saved['source_sample']!=anchor.SOURCE or saved['clip_id']!=121 or anchor.sha(job/'anchor_inputs/source_user.json')!=saved['source_files']['source_user.json']:
        raise ValueError('Preserved anchor metadata changed')
    positive=next(r for r in value['controls'] if r['role']=='positive')
    if anchor.sha(job/'anchor_inputs/source_user.json')!=positive['generated_source_user_sha256']:
        raise ValueError('Preserved anchor source metadata differs from qualified control')
    proof=anchor.read(job/'native_cucumber_template_equivalence.json');validate_proof(proof,source)
    metadata=prepared['native_food_qualification']
    if (metadata.get('anchor_clip_id')!=121 or metadata.get('target_clip_id')!=source['number']
        or metadata.get('target_success_inherited') is not False or metadata.get('source_persona_success_inherited') is not False
        or metadata.get('manifest_sha256')!=anchor.sha(job/'native_food_qualification.json')
        or metadata.get('mechanical_equivalence_sha256')!=anchor.sha(job/'native_cucumber_template_equivalence.json')):
        raise ValueError('Cucumber template qualification binding changed')
    from component_source_context import load_context
    load_context(job,source['number'])
    return prepared,value


def prepare_qualified(path,destination,runtime,source,persona='A'):
    value=anchor.validate_manifest(path,runtime=runtime);relative=validate_target(value,source)
    prepared,value=anchor.prepare_qualified(path,destination,runtime,persona)
    job=Path(destination).resolve();producer=anchor.producer_root(value);preserved=job/'anchor_inputs';preserved.mkdir()
    for name in ('prepared.json','source_user.json'):
        shutil.copyfile(job/name,preserved/name);prepared['source_files']['anchor_inputs/'+name]=anchor.sha(preserved/name)
    from component_source_context import prepare_context
    context=prepare_context(producer,source['number'])
    (job/'source_user.json').write_text(json.dumps(context,indent=2)+'\n')
    (job/'source_sample.json').write_text(json.dumps(source,indent=2)+'\n')
    shutil.copyfile(producer/relative,job/'task_config.json')
    for name in ('source_user.json','source_sample.json','task_config.json',relative):prepared['source_files'][name]=anchor.sha(job/name)
    prepared['source_files'].update(context['input_sha256'])
    for name in HELPERS:
        rel='scripts/'+name
        if rel in value['producer']['files']:raise ValueError('Template helper would replace a qualified producer file')
        shutil.copyfile(Path(__file__).with_name(name),job/rel);prepared['source_files'][rel]=anchor.sha(job/rel)
    prepared.update(clip_id=source['number'],source_sample=source,task_key=f"v2d_clip{source['number']}_food_components",
        component_implementation='native_cucumber_explicit_template_v1',mechanics_template_clip_id=121,
        source_context=dict(version=context['schema_version'],sha256=anchor.sha(job/'source_user.json'),source_persona_evaluation='N/A'))
    command=prepared['simulation_command'];command[1]='scripts/components_cucumber_template_g1.py';command[command.index('--clip')+1]=str(source['number'])
    broker=prepared['broker_command'];broker[broker.index('--task-filter')+1]=prepared['task_key']
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    proof=job/'native_cucumber_template_equivalence.json'
    with (job/'native_cucumber_template_equivalence.log').open('x') as log:
        subprocess.run([str(runtime.python),str(job/'scripts/native_cucumber_template_probe.py'),'--job',str(job),
            '--clip',str(source['number']),'--out',str(proof)],cwd=job,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    prepared['source_files'][proof.name]=anchor.sha(proof)
    prepared['native_food_qualification'].update(anchor_clip_id=121,target_clip_id=source['number'],target_success_inherited=False,
        source_persona_success_inherited=False,mechanical_equivalence_sha256=anchor.sha(proof))
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    return verify_job(job,runtime=runtime,number=source['number'])


def verify_actual_identity(job,result,requests):
    """Own source is required in every public channel, independently of scoring."""
    job=Path(job);prepared,_=verify_job(job);source=prepared['source_sample'];number=source['number'];e=job/'evidence'
    if (result.get('clip_id')!=number or result.get('source_clip_id')!=number or result.get('mechanics_template_clip_id')!=121
        or result.get('source_sample')!=source or result.get('parameters',{}).get('clip')!=number
        or result.get('parameters',{}).get('mode')!='astra' or result.get('source_persona_evaluation')!='N/A'
        or result.get('reference_actions_supplied') is not False):raise ValueError('Actual cucumber template report identity differs')
    scene=anchor.read(e/'scene.json');bound=anchor.read(e/'checker_config.json');data=anchor.read(e/'checker_input.json')
    if scene.get('number')!=number or scene.get('source_clip_id')!=number or scene.get('source_sample')!=source or scene.get('mechanics_template_clip_id')!=121:
        raise ValueError('Actual cucumber template scene identity differs')
    sample={k:source[k] for k in ('dataset','sample_id')}
    if bound.get('sample')!=sample or data.get('sample')!=sample or data.get('provenance',{}).get('run_id')!=f'interaction-{number}':
        raise ValueError('Actual cucumber template checker identity differs')
    with gzip.open(e/'fullrate_observation.jsonl.gz','rt') as stream:
        if json.loads(next(stream)).get('clip_id')!=number:raise ValueError('Actual cucumber full-rate header belongs to another source')
    if not requests:raise ValueError('Actual cucumber template has no model requests')
    for path in requests:
        request=anchor.read(path)
        for payload in (request['task'],request['observation']):
            if payload.get('clip_id')!=number or payload.get('source_clip_id')!=number or payload.get('mechanics_template_clip_id')!=121 or payload.get('source_sample')!=source:
                raise ValueError('Actual cucumber public source/template identity differs')
        if request['task'].get('key')!=prepared['task_key'] or request['observation'].get('episode_sim_budget_s')!=300:
            raise ValueError('Actual cucumber public execution contract differs')
    return dict(source=source,mechanics_template_clip_id=121,public_channels_verified=True,checker_provenance_verified=True,fullrate_source_verified=True)
