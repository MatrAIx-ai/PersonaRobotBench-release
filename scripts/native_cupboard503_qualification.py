"""Exact503 admission from its own matched native controls; no opening or drawer outcome transfer."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from native_articulated505_qualification import read,sha,write_new,relative,verify_files,normalized_scene,AUDIT_CHECKS

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='native_cupboard503_qualification.v1'
FAMILY='native_cupboard503'
PRODUCER_COMMIT='01146e6b3d9b99db7d06e2f34a86e662fe068b02'
SOURCE=dict(number=503,dataset='epic_kitchens',sample_id='P01_13_6',key='epic_kitchens/P01_13_6',action='close cupboard',user_id='P01',playback=None)
ROLES={'positive':'reference','no_action':'no-action','wrong_action':'wrong-action'}
CHECKS=AUDIT_CHECKS|{'complete_480hz_native_body_stream','finite_native_body_stream','unit_native_body_quaternions','independent_mount_closure_equal'}
SCOPE='Exact503 authored fixed-base43DOF G1 with rigid pitched probe and passive cupboard; no grasp, source-room/motion reconstruction or source-persona claim'
BUDGET=dict(max_requests=4,max_actions=16,physics_hz=480,absolute_horizon_s=100.,action_deadline_step=47516,completion_hold_s=1.,closing_admission_reserve_s=30.)
TERMINATION='native503_measured_task_or_model_done_or_budget_with_completion_hold_v1'
EXTRAS=('native_cupboard503_qualification.py','components_cupboard_close_g1_astra.py','native_cupboard503_portable_probe.py','audit_native_cupboard_close_actual.py')


def simulation_command():
    return ['python','scripts/components_cupboard_close_g1_astra.py','--clip','503','--mode','astra','--out','evidence',
        '--planner-spool','spool','--qualification','native_cupboard503_qualification.json','--max-decisions','4']


def broker_command():
    return ['python','scripts/astra_broker.py','--host','local','--remote-spool','spool','--work','inference',
        '--reasoning-effort','medium','--workers','1','--task-filter','v2d_clip503_articulated_components',
        '--prompt-policy','v1','--max-requests','4','--drain-file','broker.drain']


def original_score(job,python=sys.executable,environment=None):
    """Recompute the original source-bound task using this job's frozen checker."""
    code="""import json,sys
from pathlib import Path
job=Path.cwd();sys.path.insert(0,str(job/'scripts'))
from interaction_scoring import score
e=job/'evidence';read=lambda n:json.loads((e/n).read_text())
scene=read('scene.json');frames=read('measurements.json');initial=[r for r in frames if r['t']<=1.+1e-8][-1]
task,bound,data=score(scene,scene['config'],initial,frames)
assert task==read('verification.json')['task_checker'] and bound==read('checker_config.json') and data==read('checker_input.json')
print(json.dumps(dict(original_task_equal=True,original_config_equal=True,original_checker_input_equal=True,initial_t=initial['t'],source_sample=scene['source_sample'])))
"""
    checked=subprocess.run([str(python),'-c',code],cwd=job,env=environment,capture_output=True,text=True,check=True,timeout=60)
    return json.loads(checked.stdout)


def control_record(folder,role,audit_path,producer,runtime,*,recompute=False):
    folder=Path(folder);ev=folder/'job/evidence';report=read(ev/'verification.json');prepared=read(folder/'job/prepared.json')
    execution=read(folder/'execution.json');plan_path=folder/'plan.json'if role=='positive'else folder.parent/'plan.json';plan=read(plan_path)
    expected='PASS'if role=='positive'else'FAIL';contact='required'if role=='positive'else'absent'
    command=['python','scripts/components_cupboard_close_g1.py','--clip','503','--mode',ROLES[role],'--out','evidence']
    command+=['--control-horizon-s',str(plan['control_horizon_s'])]
    if (plan['runtime']!=runtime or prepared['base_commit']!=PRODUCER_COMMIT or prepared['source_sample']!=SOURCE
            or prepared['source_files']!=producer['source_files'] or prepared['simulation_command']!=command
            or execution.get('returncode')!=0 or execution.get('error')
            or list((folder/'job').glob('spool/*/requests/*.json'))):raise ValueError('503 control producer/runtime/command differs: '+role)
    if (report.get('status')!='EXECUTED' or report.get('error') or report.get('source_sample')!=SOURCE
            or report.get('clip_id')!=503 or report.get('source_clip_id')!=503
            or report.get('parameters',{}).get('mode')!=ROLES[role] or report.get('model_calls')!=0
            or report.get('model_admitted')is not False or report.get('task_checker',{}).get('outcome')!=expected
            or report.get('native_joint_count')!=43 or report.get('physics_validation')!='PASS'
            or report.get('mount_break')is not None or report.get('contact_report_error')is not None):
        raise ValueError('503 control is incomplete or has the wrong outcome: '+role)
    for key in ('target_joint_commands_after_reset','object_pose_updates_after_reset','external_object_forces','robot_object_constraints'):
        if report.get(key)!=0:raise ValueError('503 furniture was externally commanded')
    verify_files(folder/'job',producer['source_files']);audit=read(audit_path)
    if (set(audit.get('checks',{}))!=CHECKS or not all(v is True for v in audit['checks'].values())
            or audit.get('analyzer_sha256')!=producer['source_files']['scripts/audit_native_articulated.py']
            or audit.get('body_analyzer_sha256')!=producer['source_files']['scripts/audit_native_cupboard_close.py']
            or audit.get('source_sample')!=SOURCE or audit.get('expected_task_outcome')!=expected
            or audit.get('expected_sphere_contact')!=contact or audit.get('original_task')!=report['task_checker']
            or audit.get('full_rate_samples')!=36000 or report.get('full_rate_body_samples')!=36000
            or abs(report.get('final_sim_seconds',0)-36000/480)>1e-7):raise ValueError('503 full-rate control audit differs: '+role)
    verify_files(ev,audit['input_sha256'])
    score_proof=original_score(folder/'job')
    if score_proof['source_sample']!=SOURCE:raise ValueError('Recomputed503 checker source differs')
    pairs=report['raw_contact_pairs'];has_contact=any(p['category']=='sphere_handle'and p['impulse_sum_Ns']>0 for p in pairs)
    if has_contact!=(role=='positive') or any(p['category']=='unintended'and p['impulse_sum_Ns']>0 for p in pairs):
        raise ValueError('503 contact mechanism differs: '+role)
    for name,digest in report['implementation_sha256'].items():
        if producer['source_files'].get('scripts/'+name)!=digest:raise ValueError('503 physical implementation differs')
    if recompute:
        with tempfile.TemporaryDirectory(prefix='native503_control_recheck_')as temporary:
            out=Path(temporary)/'audit.json'
            subprocess.run([sys.executable,str(folder/'job/scripts/audit_native_cupboard_close.py'),'--evidence',str(ev),
                '--out',str(out),'--expected-task',expected,'--expected-contact',contact],cwd=folder/'job',
                capture_output=True,text=True,check=True,timeout=180)
            if read(out)!=audit:raise ValueError('503 recomputed raw audit differs: '+role)
    return dict(role=role,folder=str(folder.resolve()),task_outcome=expected,audit=str(Path(audit_path).resolve()),audit_sha256=sha(audit_path),
        prepared_sha256=sha(folder/'job/prepared.json'),execution_sha256=sha(folder/'execution.json'),plan_sha256=sha(plan_path),
        evidence_sha256={name:sha(ev/name)for name in (*audit['input_sha256'],'measurements.json','execution_events.json','checker_config.json','checker_input.json')},
        original_checker_recomputed=score_proof,native_steps=36000,physics_seconds=report['final_sim_seconds'],maximum_tool_deviation_m=max(p['max_tool_position_error_m']for p in audit['per_phase_tracking']))


def build_manifest(positive,no_action,wrong_action,audits,*,recompute=True):
    positive=Path(positive);prepared=read(positive/'job/prepared.json');plan=read(positive/'plan.json')
    if prepared.get('base_commit')!=PRODUCER_COMMIT or prepared.get('source_sample')!=SOURCE:raise ValueError('Exact503 producer required')
    producer=dict(root=str((positive/'job').resolve()),source_commit=PRODUCER_COMMIT,source_files=prepared['source_files'],
        prepared_file=str((positive/'job/prepared.json').resolve()),prepared_sha256=sha(positive/'job/prepared.json'))
    controls=[control_record(folder,role,audits[role],producer,plan['runtime'],recompute=recompute)
        for role,folder in zip(ROLES,(positive,no_action,wrong_action))]
    scenes=[normalized_scene(read(Path(row['folder'])/'job/evidence/scene.json'))for row in controls]
    if any(scene!=scenes[0]for scene in scenes[1:]) or scenes[0]['config']!=read(positive/'job/task_config.json'):
        raise ValueError('503 matched scene/reset/criteria differ')
    return dict(schema=SCHEMA,status='OWN_THREE_PHYSICAL_CONTROLS_QUALIFIED',source_sample=SOURCE,native_family=FAMILY,scope=SCOPE,
        producer=producer,runtime=plan['runtime'],controls=controls,original_config=scenes[0]['config'],
        normalized_scene_sha256=hashlib.sha256(json.dumps(scenes[0],sort_keys=True).encode()).hexdigest(),
        model_budget=BUDGET,termination_contract=TERMINATION,model_calls=0,source_persona='N/A',
        physical_quality_scope='Original18 native/contact/body checks. All measured tracking and limit excursions retained; no new tracking threshold or self-collision/balance certificate.')


def validate_manifest(path,*,runtime=None,source=None):
    value=read(path)
    if value.get('schema')!=SCHEMA or value.get('status')!='OWN_THREE_PHYSICAL_CONTROLS_QUALIFIED' or value.get('source_sample')!=SOURCE:
        raise ValueError('Unknown or unqualified native503 manifest')
    if source is not None and source!=SOURCE:raise ValueError('Native503 source differs')
    if runtime is not None and runtime.record()!=value['runtime']:raise ValueError('Native503 runtime differs')
    controls=value['controls']
    if [row['role']for row in controls]!=list(ROLES):raise ValueError('All own503 controls required')
    rebuilt=build_manifest(*(r['folder']for r in controls),{r['role']:r['audit']for r in controls},recompute=False)
    if rebuilt!=value:raise ValueError('Native503 qualification evidence changed')
    return value


def prepare_qualified(manifest,destination,runtime):
    value=validate_manifest(manifest,runtime=runtime);destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    producer=value['producer'];prepared=copy.deepcopy(read(producer['prepared_file']))
    for name in producer['source_files']:
        target=relative(destination,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(relative(producer['root'],name),target)
    for name in EXTRAS:shutil.copy2(ROOT/'scripts'/name,destination/'scripts'/name)
    catalog='motion_player/success_criteria.json'
    data=subprocess.check_output(['git','show',PRODUCER_COMMIT+':'+catalog],cwd=ROOT)
    if (ROOT/catalog).read_bytes()!=data:raise ValueError('Original criteria catalog changed')
    (destination/catalog).write_bytes(data)
    write_new(destination/'native_cupboard503_qualification.json',value)
    prepared.update(component_implementation='native_cupboard503_qualified_v1',scope=SCOPE,model_admitted=True,
        model='gpt-6-astra',reasoning_effort='medium',simulation_command=simulation_command(),broker_command=broker_command(),
        model_budget=BUDGET,termination_contract=TERMINATION,native_family=FAMILY,
        native_cupboard503_qualification=dict(schema=SCHEMA,manifest_sha256=sha(destination/'native_cupboard503_qualification.json'),producer_commit=PRODUCER_COMMIT,scope=SCOPE),
        supplemental_archive_files={catalog:dict(sha256=sha(destination/catalog),source_commit=PRODUCER_COMMIT)})
    for name in [*['scripts/'+n for n in EXTRAS],catalog,'native_cupboard503_qualification.json']:
        prepared['source_files'][name]=sha(destination/name)
    write_new(destination/'prepared.json',prepared)
    with(destination/'portable_cpu_probe.log').open('x')as log:
        subprocess.run([str(runtime.python),str(destination/'scripts/native_cupboard503_portable_probe.py'),'--job',str(destination),
            '--out',str(destination/'native_cupboard503_cpu_proof.json')],cwd=destination,env=runtime.environment(destination),
            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    prepared['source_files']['native_cupboard503_cpu_proof.json']=sha(destination/'native_cupboard503_cpu_proof.json')
    (destination/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n');verify_job(destination,runtime=runtime)
    return prepared,value


def verify_job(job,*,runtime=None):
    job=Path(job);prepared=read(job/'prepared.json');value=validate_manifest(job/'native_cupboard503_qualification.json',runtime=runtime)
    if (prepared.get('source_sample')!=SOURCE or prepared.get('clip_id')!=503 or prepared.get('persona')is not None
            or prepared.get('component_implementation')!='native_cupboard503_qualified_v1' or prepared.get('model_admitted')is not True
            or prepared.get('native_family')!=FAMILY or prepared.get('simulation_command')!=simulation_command()
            or prepared.get('broker_command')!=broker_command() or prepared.get('model_budget')!=BUDGET
            or prepared.get('termination_contract')!=TERMINATION
            or prepared['native_cupboard503_qualification']['manifest_sha256']!=sha(job/'native_cupboard503_qualification.json')):
        raise ValueError('Prepared503 source/dispatch/budget differs')
    verify_files(job,prepared['source_files']);verify_files(job,value['producer']['source_files'])
    proof=read(job/'native_cupboard503_cpu_proof.json')
    if (proof.get('schema')!='native_cupboard503_portable_cpu.v1' or proof.get('status')!='FRESH_SCENE_RESET_AND_FROZEN_POLICY_CPU_VERIFIED'
            or proof.get('source_sample')!=SOURCE or proof.get('qualification_sha256')!=sha(job/'native_cupboard503_qualification.json')
            or proof.get('model_calls')!=0 or proof.get('simulator_calls')!=0 or proof.get('native_joint_count')!=43
            or proof.get('model_budget')!=BUDGET or proof.get('termination_contract')!=TERMINATION
            or proof.get('real_frozen_policy_budget_result',{}).get('status')!='decision_budget_exhausted'
            or proof.get('original_control_initial_usd_sha256')!=value['controls'][0]['evidence_sha256']['initial.usda']):
        raise ValueError('Native503 fresh scene/reset/policy proof differs')
    verify_files(job,proof['implementation_sha256'])
    if read(job/'source_sample.json')!=SOURCE or read(job/'task_config.json')!=value['original_config']:raise ValueError('503 original source/checker differs')
    from component_source_context import load_context
    load_context(job,503)
    return prepared,value


def audit_actual(job,output,runtime):
    job=Path(job);report=read(job/'evidence/verification.json');outcome=report.get('task_checker',{}).get('outcome')
    if outcome not in ('PASS','FAIL') or report.get('native_family')!=FAMILY:raise ValueError('No evaluable native503 actual')
    subprocess.run([str(runtime.python),str(job/'scripts/audit_native_cupboard_close_actual.py'),'--evidence',str(job/'evidence'),'--out',str(output),
        '--expected-task',outcome,'--expected-contact','required'if outcome=='PASS'else'either'],cwd=job,
        env=runtime.environment(job),capture_output=True,text=True,check=True,timeout=240)
    audit=read(output)
    if set(audit['checks'])!=CHECKS:raise ValueError('Missing503 mechanical checks')
    audit['raw_diagnostic_status']=audit['status'];audit['status']='PASS'if all(audit['checks'].values())else'FAIL'
    audit['original_checker_recomputed']=original_score(job,runtime.python,runtime.environment(job))
    audit['physical_quality_scope']='Original18 native/contact/body checks; measured tracking retained without a new threshold'
    Path(output).write_text(json.dumps(audit,indent=2)+'\n');return audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify-job',type=Path);p.add_argument('--out',type=Path)
    for role in ROLES:p.add_argument('--'+role.replace('_','-'),type=Path);p.add_argument('--'+role.replace('_','-')+'-audit',type=Path)
    a=p.parse_args()
    if a.verify_job:
        prepared,value=verify_job(a.verify_job);print(json.dumps(dict(prepared=prepared,qualification=value)));return
    if a.out is None or any(getattr(a,r)is None or getattr(a,r+'_audit')is None for r in ROLES):p.error('All own controls/audits and --out required')
    value=build_manifest(a.positive,a.no_action,a.wrong_action,{r:getattr(a,r+'_audit')for r in ROLES});write_new(a.out,value)
    print(json.dumps(dict(status=value['status'],sha256=sha(a.out),model_calls=0)))


if __name__=='__main__':main()
