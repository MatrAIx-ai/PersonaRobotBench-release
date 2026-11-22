"""Explicit own-source closing templates over immutable qualified512 mechanics."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import native_fridge512_qualification as anchor

SOURCE_IDS={513:('P01_14_67','P01'),527:('P03_26_3','P03'),528:('P03_25_5','P03'),540:('P03_21_11','P03'),543:('P18_11_24','P18'),544:('P18_03_29','P18'),563:('P22_01_98','P22'),564:('P22_04_91','P22'),583:('P30_09_33','P30'),584:('P30_08_30','P30')}
TARGETS=tuple(SOURCE_IDS)
FAMILY='native_fridge_close_explicit_template'
SCHEMA='native_fridge_close_source_equivalence.v1'
SCOPE='Own-source authored fixed-base43DOF G1 with explicit qualified512 passive-fridge mechanics; no target outcome or source-persona inheritance'
HELPERS=('native_fridge_close_source_equivalence.py','components_fridge_close_template_g1.py','native_fridge_close_source_probe.py','audit_native_fridge_close_source.py')
PHYSICAL=('components_articulated','components_articulated_g1','components_fridge_g1','components_fridge_close_g1','components_g1_mounted_tool','interaction_geometry')
ACTUAL_REPORT='reports/v2d_native_fridge_close_repair_20261113/astra512_01_independent_review.json'
RAW_REPORT='reports/v2d_native_fridge_close_repair_20261113/astra512_01_independent_mechanism_audit.json'
# No sibling is admitted until the separately measured own512 actual closes.
ACTUAL_SHA='48f8ec16de48c41bf4b74a8c1e175c59848196d4317d72a5000efb0a54ab57ac'
RAW_SHA='e7d2e328e8d49b1d2f8a8d919d45d426f0b1d5dc7b526e3a714f82cdbe3142ff'


def verify_anchor_actual(root):
    root=Path(root)
    if ACTUAL_SHA is None or RAW_SHA is None:raise ValueError('Own512 measured actual gate is not available')
    if anchor.sha(root/ACTUAL_REPORT)!=ACTUAL_SHA or anchor.sha(root/RAW_REPORT)!=RAW_SHA:
        raise ValueError('Own512 actual review changed')
    review=anchor.read(root/ACTUAL_REPORT);raw=anchor.read(root/RAW_REPORT);trial=Path(review['actual_trial'])
    if (review.get('source')!=anchor.SOURCE or review.get('task_success')is not True
            or review.get('physical_quality')is not True or review.get('source_persona_success')is not None
            or review.get('source_persona')!='N/A' or review.get('independent_audit_sha256')!=RAW_SHA
            or raw.get('source_sample')!=anchor.SOURCE or raw.get('status')!='PASS'
            or set(raw.get('checks',{}))!=anchor.CHECKS or not all(v is True for v in raw['checks'].values())):
        raise ValueError('Own512 actual gate is not qualified')
    anchor.verify_files(trial,review['evidence_sha256']);anchor.verify_files(trial/'job/evidence',raw['input_sha256'])
    return dict(review_sha256=ACTUAL_SHA,raw_audit_sha256=RAW_SHA,source=anchor.SOURCE,
        original_actual_trial=str(trial),target_outcome_inherited=False)


def source_for(number):
    if type(number)is not int or number not in TARGETS:raise ValueError('Unreviewed native fridge source')
    sample,user=SOURCE_IDS[number]
    return dict(number=number,dataset='epic_kitchens',sample_id=sample,key='epic_kitchens/'+sample,action='close fridge',user_id=user,playback=None)


def validate_catalog(source,root):
    root=Path(root)
    if source!=source_for(source.get('number')):raise ValueError('Fridge source identity differs')
    if [r for r in anchor.read(root/'motion_player/index.json')['samples']if r['number']==source['number']]!=[source]:
        raise ValueError('Fridge source catalog differs')
    relative='success_check/configs/task_configs/epic_kitchens/'+source['sample_id']+'.json'
    config=anchor.read(root/relative);original=anchor.read(root/'success_check/configs/task_configs/epic_kitchens/P01_12_48.json')
    if (config.get('sample')!={k:source[k]for k in ('dataset','sample_id')}
            or {k:v for k,v in config.items()if k!='sample'}!={k:v for k,v in original.items()if k!='sample'}):
        raise ValueError('Fridge target original checker differs from512')
    return relative,config


def bind_spec(original,source,root):
    relative,config=validate_catalog(source,root)
    if original.get('number')!=512 or original.get('source_sample')!=anchor.SOURCE or original.get('task_group')!='close_fridge':
        raise ValueError('Unexpected physical fridge template')
    if {k:v for k,v in original['config'].items()if k!='sample'}!={k:v for k,v in config.items()if k!='sample'}:
        raise ValueError('Built native checker differs')
    value=copy.deepcopy(original)
    value.update(number=source['number'],source_clip_id=source['number'],source_sample=source,config=config,scope=SCOPE,
        mechanics_template_clip_id=512,native_family=FAMILY,criteria_origin=str(Path(root)/relative))
    return value


def bind_public(value,source):
    return {**value,'clip_id':source['number'],'source_clip_id':source['number'],'source_sample':source,
        'native_family':FAMILY,'mechanics_template_clip_id':512,'scope':SCOPE}


def environment_class(base,public_spec):
    class OwnSourceEnvironment(base):
        def check(self):
            from interaction_scoring import score
            return score(public_spec,public_spec['config'],self.initial,self.frames)
        def observe(self):
            return bind_public(super().observe(),public_spec['source_sample'])
    return OwnSourceEnvironment


def install_private_imports(job):
    """Choose an immutable module input root before importing any native module."""
    view=Path(job)/'mechanics512'
    for name in (*PHYSICAL,'components_fridge_close_g1_astra'):
        module=sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve().parent!=view/'scripts':
            raise ValueError('Physical fridge module imported outside private512 view: '+name)
    sys.path.insert(0,str(view/'scripts'))


def simulation_command(number):
    source_for(number);command=anchor.simulation_command();command[1]='scripts/components_fridge_close_template_g1.py'
    command[command.index('--clip')+1]=str(number);return command


def implementation_hashes(job):
    return {name:anchor.sha(Path(job)/'scripts'/name)for name in HELPERS}


def prepare_qualified(path,destination,runtime,source):
    verify_anchor_actual(anchor.ROOT)
    value=anchor.validate_manifest(path,runtime=runtime);producer=Path(value['producer']['root'])
    relative,config=validate_catalog(source,producer)
    prepared,value=anchor.prepare_qualified(path,destination,runtime);job=Path(destination);view=job/'mechanics512';view.mkdir()
    original=copy.deepcopy(prepared)
    for name in (*original['source_files'],'prepared.json'):
        target=view/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(job/name,target)
        prepared['source_files']['mechanics512/'+name]=anchor.sha(target)
    from component_source_context import prepare_context
    context=prepare_context(producer,source['number'])
    for name,data in [('source_sample.json',source),('source_user.json',context),('task_config.json',config)]:
        (job/name).write_text(json.dumps(data,indent=2)+'\n');prepared['source_files'][name]=anchor.sha(job/name)
    shutil.copy2(producer/relative,job/relative);prepared['source_files'][relative]=anchor.sha(job/relative)
    prepared['source_files'].update(context['input_sha256'])
    for name in HELPERS:
        shutil.copy2(Path(__file__).with_name(name),job/'scripts'/name);prepared['source_files']['scripts/'+name]=anchor.sha(job/'scripts'/name)
    for name in (ACTUAL_REPORT,RAW_REPORT):
        target=job/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(anchor.ROOT/name,target)
        prepared['source_files'][name]=anchor.sha(target)
    prepared.update(clip_id=source['number'],source_sample=source,native_family=FAMILY,scope=SCOPE,mechanics_template_clip_id=512,
        component_implementation='native_fridge_close_explicit_template_v1',simulation_command=simulation_command(source['number']),
        task_key=f"v2d_clip{source['number']}_articulated_components",
        source_context=dict(version=context['schema_version'],sha256=anchor.sha(job/'source_user.json'),source_persona_evaluation='N/A'))
    prepared['broker_command'][prepared['broker_command'].index('--task-filter')+1]=prepared['task_key']
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    with(job/'native_fridge_close_source_probe.log').open('x')as log:
        subprocess.run([str(runtime.python),str(job/'scripts/native_fridge_close_source_probe.py'),'--job',str(job),
            '--out',str(job/'native_fridge_close_source_equivalence.json')],cwd=job,env=runtime.environment(job),
            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    prepared['source_files']['native_fridge_close_source_equivalence.json']=anchor.sha(job/'native_fridge_close_source_equivalence.json')
    prepared['native_fridge512_qualification'].update(anchor_clip_id=512,target_clip_id=source['number'],
        target_success_inherited=False,source_persona_success_inherited=False,
        source_equivalence_sha256=anchor.sha(job/'native_fridge_close_source_equivalence.json'))
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    return verify_job(job,runtime=runtime)


def verify_job(job,*,runtime=None,number=None):
    job=Path(job);prepared=anchor.read(job/'prepared.json');source=prepared['source_sample'];_,config=validate_catalog(source,job)
    actual_gate=verify_anchor_actual(job)
    original,value=anchor.verify_job(job/'mechanics512',runtime=runtime)
    if number is not None and number!=source['number']:raise ValueError('Fridge job belongs to another target')
    if (prepared.get('clip_id')!=source['number']or prepared.get('native_family')!=FAMILY or prepared.get('scope')!=SCOPE
            or prepared.get('component_implementation')!='native_fridge_close_explicit_template_v1'
            or prepared.get('mechanics_template_clip_id')!=512 or prepared.get('simulation_command')!=simulation_command(source['number'])
            or prepared.get('model_admitted')is not True or prepared.get('persona')is not None
            or prepared.get('model_budget')!=anchor.BUDGET or prepared.get('termination_contract')!=anchor.TERMINATION):
        raise ValueError('Fridge target dispatch/source/budget differs')
    broker=anchor.broker_command();broker[broker.index('--task-filter')+1]=f"v2d_clip{source['number']}_articulated_components"
    if prepared['broker_command']!=broker:raise ValueError('Fridge source broker differs')
    anchor.verify_files(job,prepared['source_files'])
    # The authoritative view changes three generated identity inputs only.
    anchor.verify_files(job,{k:v for k,v in value['producer']['source_files'].items()
                            if k not in ('source_sample.json','source_user.json','task_config.json')})
    for name in (*anchor.EXTRAS,'native_fridge512_cpu_proof.json'):
        relative='scripts/'+name if name.endswith('.py')else name
        if anchor.sha(job/relative)!=anchor.sha(job/'mechanics512'/relative):raise ValueError('Shared512 wrapper/proof changed')
    if anchor.sha(job/'native_fridge512_qualification.json')!=anchor.sha(job/'mechanics512/native_fridge512_qualification.json'):
        raise ValueError('Original512 qualification differs')
    if anchor.read(job/'source_sample.json')!=source or anchor.read(job/'task_config.json')!=config:raise ValueError('Target source/checker differs')
    binding=prepared['native_fridge512_qualification'];proof=anchor.read(job/'native_fridge_close_source_equivalence.json')
    if (binding.get('anchor_clip_id')!=512 or binding.get('target_clip_id')!=source['number']
            or binding.get('target_success_inherited')is not False or binding.get('source_persona_success_inherited')is not False
            or binding.get('manifest_sha256')!=anchor.sha(job/'native_fridge512_qualification.json')
            or binding.get('source_equivalence_sha256')!=anchor.sha(job/'native_fridge_close_source_equivalence.json')):
        raise ValueError('Fridge qualification source binding differs')
    if (proof.get('schema')!=SCHEMA or proof.get('status')!='OWN_SOURCE_SCENE_RESET_CHECKER_CPU_EQUAL_NOT_TARGET_SUCCESS'
            or proof.get('source')!=source or proof.get('mechanics_template_clip_id')!=512
            or proof.get('model_calls')!=0 or proof.get('simulator_calls')!=0
            or any(proof.get(k)is not None for k in ('target_task_success','target_physical_quality','source_persona_success'))
            or proof.get('qualification_sha256')!=anchor.sha(job/'native_fridge512_qualification.json')
            or proof.get('model_budget')!=anchor.BUDGET or proof.get('termination_contract')!=anchor.TERMINATION
            or proof.get('implementation_sha256')!=implementation_hashes(job)
            or proof.get('private512_proof_sha256')!=anchor.sha(job/'mechanics512/native_fridge512_cpu_proof.json')):
        raise ValueError('Fridge target CPU proof differs')
    for key in ('fresh_native_scene_equal','native_reset_equal','fixture_geometry_equal','physical_spec_equal','own_checker_equal'):
        if proof.get(key)is not True:raise ValueError('Missing fridge mechanical equivalence: '+key)
    if proof.get('anchor_actual_gate')!=actual_gate:raise ValueError('Own512 actual gate binding differs')
    proof512=anchor.read(job/'mechanics512/native_fridge512_cpu_proof.json')
    if (proof.get('native_joint_count')!=43
            or proof.get('composed_native_scene_sha256')!=proof512['composed_scene_sha256']
            or proof.get('initial_native_joints_rad')!=proof512['initial_joint_positions_rad']
            or proof.get('response_schema')!=proof512['response_schema']
            or proof.get('original_control_initial_usd_sha256')!=value['controls'][0]['evidence_sha256']['initial.usda']
            or proof.get('source_context_sha256')!=anchor.sha(job/'source_user.json')):
        raise ValueError('Fridge proven scene/reset/schema/source differs from exact inputs')
    for item in (proof['public_task'],proof['public_observation']):
        if item.get('clip_id')!=source['number']or item.get('source_clip_id')!=source['number']or item.get('source_sample')!=source or item.get('mechanics_template_clip_id')!=512 or item.get('native_family')!=FAMILY:
            raise ValueError('Fridge public identity differs')
    if (proof['public_task']['success_criteria']!=config
            or proof['public_task'].get('key')!=f"v2d_clip{source['number']}_articulated_components"
            or proof['public_task'].get('instruction')!=source['action']
            or proof['public_task'].get('model_budget')!=anchor.BUDGET
            or proof['public_task'].get('termination_contract')!=anchor.TERMINATION):raise ValueError('Public original checker/task differs')
    from component_source_context import load_context
    load_context(job,source['number'])
    return prepared,value


def audit_actual(job,output,runtime):
    job=Path(job);prepared,_=verify_job(job,runtime=runtime);report=anchor.read(job/'evidence/verification.json')
    outcome=report.get('task_checker',{}).get('outcome')
    if outcome not in ('PASS','FAIL')or report.get('native_family')!=FAMILY:raise ValueError('No evaluable target fridge episode')
    subprocess.run([str(runtime.python),str(job/'scripts/audit_native_fridge_close_source.py'),'--evidence',str(job/'evidence'),
        '--out',str(output),'--clip',str(prepared['clip_id']),'--expected-task',outcome],cwd=job,
        env=runtime.environment(job),capture_output=True,text=True,check=True,timeout=240)
    audit=anchor.read(output)
    if set(audit['checks'])!=anchor.CHECKS:raise ValueError('Missing original18 mechanical checks')
    audit['raw_diagnostic_status']=audit['status'];audit['status']='PASS'if all(audit['checks'].values())else'FAIL'
    audit['original_checker_recomputed']=anchor.original_score(job,runtime.python,runtime.environment(job))
    audit['physical_quality_scope']='Original18 native/contact/body checks; measured tracking retained without a new threshold'
    Path(output).write_text(json.dumps(audit,indent=2)+'\n');return audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify-job',type=Path,required=True);p.add_argument('--clip',type=int,choices=TARGETS,required=True)
    a=p.parse_args();prepared,value=verify_job(a.verify_job,number=a.clip);print(json.dumps(dict(prepared=prepared,qualification=value)))


if __name__=='__main__':main()
