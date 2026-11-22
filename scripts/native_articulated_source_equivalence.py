"""Explicit source-bound reuse of505 mechanics; no target outcomes transfer."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import native_articulated505_qualification as anchor

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='native_articulated_source_equivalence.v1'
SIBLINGS={506:('P03_24_3','P03'),517:('P01_15_19','P01'),525:('P01_14_28','P01'),532:('P03_24_12','P03'),
    549:('P18_10_14','P18'),550:('P18_01_17','P18'),569:('P22_01_14','P22'),570:('P22_04_22','P22'),
    579:('P22_01_18','P22'),589:('P30_07_67','P30'),590:('P30_08_210','P30')}
METADATA=('source_sample.json','task_config.json','source_user.json')
EXTRAS=('native_articulated_source_equivalence.py','native_articulated_equivalence_probe.py','components_articulated_source_astra.py')
CPU_PRODUCERS=('components_articulated.py','components_articulated_g1.py','components_g1_mounted_tool.py',
    'components_articulated_g1_astra.py',*EXTRAS)
SCOPE='Source-bound authored drawer with qualified505 fixed-base43DOF G1 mounted-probe mechanics; source-persona N/A; no source-room/grasp reconstruction'


def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def source_for(number):
    if number not in SIBLINGS:raise ValueError('Source is outside the explicit native drawer equivalence allowlist')
    sample,user=SIBLINGS[number]
    return dict(number=number,dataset='epic_kitchens',sample_id=sample,key='epic_kitchens/'+sample,action='open drawer',user_id=user,playback=None)
def checker_signature(config):
    value=copy.deepcopy(config);value.pop('sample')
    return signature(value)


def validate_target(proof,source,root=ROOT):
    root=Path(root)
    if source!=source_for(source.get('number')):raise ValueError('Native drawer target source/catalog identity differs')
    row=next((r for r in anchor.read(root/'motion_player/index.json')['samples'] if r['number']==source['number']),None)
    if row!=source:raise ValueError('Numbered native drawer source differs from catalog')
    query=next((r for r in anchor.read(root/'manifests/epic_kitchens.json')['samples'] if r['sample_id']==source['sample_id']),None)
    if not query or query['user_id']!=source['user_id'] or query['action']!=source['action']:raise ValueError('Native drawer source record differs')
    name='success_check/configs/task_configs/epic_kitchens/'+source['sample_id']+'.json'
    original=anchor.read(root/name);template=anchor.read(Path(proof['producer']['root'])/'task_config.json')
    if (original['sample']!={k:source[k] for k in ('dataset','sample_id')}
            or checker_signature(original)!=checker_signature(template)
            or proof['producer']['source_files'].get(name)!=anchor.sha(root/name)):
        raise ValueError('Target original task rules differ from frozen drawer mechanics')
    for name2 in ('motion_player/index.json','manifests/epic_kitchens.json'):
        if anchor.sha(root/name2)!=proof['producer']['source_files'][name2]:raise ValueError('Frozen source catalog changed')
    return dict(source_clip_id=source['number'],mechanics_template_clip_id=505,source_sample=source,
        original_task_config_path=name,original_task_config_sha256=anchor.sha(root/name),source_record_sha256=signature(query),
        checker_signature_sha256=checker_signature(original),scope=SCOPE,target_task_success=None,target_physical_success=None,source_persona_success=None)


def anchor_spec(proof):
    value=anchor.read(Path(proof['controls']['positive']['folder'])/'job/evidence/scene.json')
    value['scope']=value.pop('fixture_scope');value.pop('native_g1')
    return value


def controller_spec(proof,source,config):
    """Only this internal mechanics ID aliases505; source/config stay authoritative."""
    if source!=source_for(source.get('number')):raise ValueError('Unexpected native drawer source')
    value=anchor_spec(proof)
    if (config['sample']!={k:source[k] for k in ('dataset','sample_id')}
            or checker_signature(config)!=checker_signature(value['config'])):raise ValueError('Unexpected target checker difference')
    value['source_sample']=copy.deepcopy(source);value['config']=copy.deepcopy(config)
    return value


def verify_job(job,*,runtime=None,number=None):
    job=Path(job);proof=anchor.validate_manifest(job/'native_articulated_qualification.json',runtime=runtime)
    prepared=anchor.read(job/'prepared.json');value=anchor.read(job/'native_articulated_source_equivalence.json')
    source=prepared['source_sample'];expected=validate_target(proof,source,job)
    if number is not None and source['number']!=number:raise ValueError('Native drawer job belongs to another source')
    if value.get('schema')!=SCHEMA or value.get('target')!=expected:raise ValueError('Native drawer equivalence metadata changed')
    if (prepared.get('clip_id')!=source['number'] or prepared.get('source_clip_id')!=source['number']
            or prepared.get('mechanics_template_clip_id')!=505 or anchor.read(job/'source_sample.json')!=source
            or anchor.sha(job/'task_config.json')!=expected['original_task_config_sha256']):raise ValueError('Native drawer public source/checker binding changed')
    files=proof['producer']['source_files']
    anchor.verify_files(job,{k:v for k,v in files.items() if k not in METADATA})
    anchor.verify_files(job/'anchor_inputs',{k:files[k] for k in METADATA})
    anchor.verify_files(job,prepared['source_files'])
    if value['anchor_qualification_sha256']!=anchor.sha(job/'native_articulated_qualification.json'):raise ValueError('Anchor qualification changed')
    cpu=anchor.read(job/'native_articulated_source_cpu.json')
    if (anchor.sha(job/'native_articulated_source_cpu.json')!=value['cpu_proof_sha256']
            or cpu.get('status')!='CPU_MECHANICS_EQUAL_NOT_TARGET_SUCCESS'
            or cpu.get('source_sample')!=source or cpu.get('mechanics_template_clip_id')!=505
            or set(cpu.get('producer_sha256',{}))!=set(CPU_PRODUCERS)
            or set(cpu.get('checks',{}))!={'scene_equal','reset_controller_equal','original_criteria_equal','public_target_identity'}
            or not all(v is True for v in cpu['checks'].values())):raise ValueError('Fresh target CPU mechanics proof missing or changed')
    for name,digest in cpu['producer_sha256'].items():
        if anchor.sha(job/'scripts'/name)!=digest:raise ValueError('CPU-compared producer changed: '+name)
    return proof,value


def prepare_qualified(manifest,destination,runtime,source):
    proof=anchor.validate_manifest(manifest,runtime=runtime);target=validate_target(proof,source,ROOT)
    job=Path(destination);prepared,_=anchor.prepare_qualified(manifest,job,runtime)
    (job/'anchor_inputs').mkdir()
    for name in METADATA:
        shutil.copy2(job/name,job/'anchor_inputs'/name)
        prepared['source_files']['anchor_inputs/'+name]=anchor.sha(job/'anchor_inputs'/name)
    for name in EXTRAS:
        shutil.copy2(ROOT/'scripts'/name,job/'scripts'/name);prepared['source_files']['scripts/'+name]=anchor.sha(job/'scripts'/name)
    original=job/target['original_task_config_path'];shutil.copy2(original,job/'task_config.json')
    (job/'source_sample.json').write_text(json.dumps(source,indent=2)+'\n')
    from component_source_context import prepare_context,VERSION
    context=prepare_context(job,source['number'])
    (job/'source_user.json').write_text(json.dumps(context,indent=2)+'\n')
    for name in METADATA:prepared['source_files'][name]=anchor.sha(job/name)
    prepared.update(clip_id=source['number'],source_clip_id=source['number'],mechanics_template_clip_id=505,source_sample=source,
        task_key=f"v2d_clip{source['number']}_articulated_components",scope=SCOPE,component_implementation='native_drawer_source_equivalent_v1',
        source_context=dict(version=VERSION,sha256=anchor.sha(job/'source_user.json'),source_persona_evaluation='N/A'),
        simulation_command=['python','scripts/components_articulated_source_astra.py','--clip',str(source['number']),'--mode','astra','--out','evidence',
            '--planner-spool','spool','--qualification','native_articulated_qualification.json','--max-decisions','12'])
    command=prepared['broker_command'];command[command.index('--task-filter')+1]=prepared['task_key']
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    completed=subprocess.run(runtime.command(['scripts/native_articulated_equivalence_probe.py','--job',str(job.resolve()),'--out','native_articulated_source_cpu.json']),
        cwd=job,env=runtime.environment(job),capture_output=True,text=True,timeout=180)
    (job/'native_articulated_source_cpu.log').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise ValueError('Fresh native drawer CPU scene comparison failed: '+completed.stderr[-1000:])
    value=dict(schema=SCHEMA,target=target,anchor_qualification_sha256=anchor.sha(job/'native_articulated_qualification.json'),
        cpu_proof_sha256=anchor.sha(job/'native_articulated_source_cpu.json'),mechanics_template_clip_id=505,
        identity_boundary='Internal numerical mechanics ID505 only; authoritative source/config/observations/checker/results retain target ID',
        transferred_task_outcomes=False,transferred_physical_outcomes=False,source_persona='N/A')
    anchor.write_new(job/'native_articulated_source_equivalence.json',value)
    for name in ('native_articulated_source_cpu.json','native_articulated_source_equivalence.json'):
        prepared['source_files'][name]=anchor.sha(job/name)
    prepared['native_articulated_qualification'].update(scope=SCOPE,source_clip_id=source['number'],mechanics_template_clip_id=505,
        equivalence_manifest_sha256=anchor.sha(job/'native_articulated_source_equivalence.json'),target_outcome_transferred=False)
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    verify_job(job,runtime=runtime,number=source['number'])
    return prepared,{**proof,'scope':SCOPE,'target':target}
