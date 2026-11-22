"""Exact-source physical-control admission for the505 native mounted probe."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='native_articulated505_qualification.v1'
PRODUCER_COMMIT='28a16fcc320216c4fb7c5c37409f9af33e44afb2'
SOURCE=dict(number=505,dataset='epic_kitchens',sample_id='P01_12_1',key='epic_kitchens/P01_12_1',action='open drawer',user_id='P01',playback=None)
ROLES={'positive':'reference','no_action':'no-action','wrong_action':'wrong-action'}
SCOPE='Exact505 authored fixed-base43DOF G1 mounted probe; passive drawer, no grasp acquisition or source-room/persona reconstruction'
EXTRAS=('components_articulated_g1_astra.py','native_articulated505_qualification.py','audit_native_articulated.py')
AUDIT_CHECKS={'original_task_expected','completed','expected_sphere_handle_contact','no_reported_unintended_impulse',
    'finite_native_state','all_native_targets_read_back','complete_480hz_native_trace','complete_native_body_poses',
    'unit_tool_quaternions','native_target_rate_bound','native_velocity_target_bound','no_mount_break',
    'no_contact_report_error','no_furniture_commands_or_pose_writes'}


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_new(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def relative(root,name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('Invalid frozen relative path')
    return Path(root)/name
def verify_files(root,files):
    if not files:raise ValueError('Missing frozen producer inventory')
    for name,digest in files.items():
        if sha(relative(root,name))!=digest:raise ValueError('Frozen producer changed: '+name)


def pinned_criteria_catalog(root):
    """Archive the tracked catalog only when identical to the control commit."""
    name='motion_player/success_criteria.json';root=Path(root)
    if subprocess.check_output(['git','status','--porcelain','--',name],cwd=root,text=True).strip():
        raise ValueError('Supplemental criteria catalog is not clean')
    frozen=subprocess.check_output(['git','show',PRODUCER_COMMIT+':'+name],cwd=root)
    head=subprocess.check_output(['git','show','HEAD:'+name],cwd=root)
    if frozen!=head or (root/name).read_bytes()!=frozen:raise ValueError('Supplemental criteria catalog differs from qualified producer')
    return name,frozen


def normalized_scene(scene):
    scene=copy.deepcopy(scene)
    source=scene['native_g1']['robot_source']
    if not source.endswith('/motion_player/task_models/shared/environment.usda'):raise ValueError('Unknown robot reference')
    scene['native_g1']['robot_source']='FROZEN_PRODUCER/motion_player/task_models/shared/environment.usda'
    return scene


def validate_control(folder,role,audit_path,producer,runtime):
    folder=Path(folder);ev=folder/'job/evidence';report=read(ev/'verification.json');audit=read(audit_path)
    prepared=read(folder/'job/prepared.json');execution=read(folder/'execution.json')
    runtime_plan=folder/'plan.json' if role=='positive' else folder.parent/'plan.json'
    if read(runtime_plan).get('runtime')!=runtime:raise ValueError('Control runtime differs: '+role)
    command=['python','scripts/components_articulated_g1.py','--clip','505','--mode',ROLES[role],'--out','evidence']
    if role!='positive':command+=['--control-horizon-s',str(report['final_sim_seconds'])]
    if (prepared.get('base_commit')!=PRODUCER_COMMIT or prepared.get('source_sample')!=SOURCE
            or prepared.get('source_files')!=producer['source_files'] or prepared.get('simulation_command')!=command
            or execution.get('returncode')!=0 or execution.get('error') or list((folder/'job/spool').glob('*/requests/*.json'))):
        raise ValueError('Control producer, command, completion or model provenance differs: '+role)
    expected='PASS' if role=='positive' else 'FAIL'
    if (report.get('status')!='EXECUTED' or report.get('error') or report.get('source_sample')!=SOURCE
            or report.get('clip_id')!=505 or report.get('parameters',{}).get('mode')!=ROLES[role]
            or report.get('task_checker',{}).get('outcome')!=expected or report.get('native_joint_count')!=43
            or report.get('model_calls')!=0 or report.get('model_admitted') is not False
            or report.get('physics_validation')!='PASS' or report.get('mount_break') is not None or report.get('contact_report_error') is not None):
        raise ValueError('Invalid native505 physical control: '+role)
    if any(report.get(k)!=0 for k in ('target_joint_commands_after_reset','object_pose_updates_after_reset','external_object_forces','robot_object_constraints')):
        raise ValueError('Furniture was commanded or teleported')
    if (set(audit.get('checks',{}))!=AUDIT_CHECKS or not all(v is True for v in audit['checks'].values())
            or audit.get('analyzer_sha256')!=sha(ROOT/'scripts/audit_native_articulated.py')
            or audit.get('expected_task_outcome')!=expected
            or audit.get('expected_sphere_contact')!=('required' if role=='positive' else 'absent')
            or audit.get('original_task')!=report['task_checker']):raise ValueError('Native mechanical audit failed or changed: '+role)
    for name,digest in audit['input_sha256'].items():
        if sha(ev/name)!=digest:raise ValueError('Audited native evidence changed: '+name)
    if audit.get('full_rate_samples')!=round(report['final_sim_seconds']*480):raise ValueError('Incomplete full-rate native audit')
    pairs=report.get('raw_contact_pairs',[])
    if any(p['category']=='unintended' and p['impulse_sum_Ns']>0 for p in pairs):raise ValueError('Unintended native collision')
    contact=any(p['category']=='sphere_handle' and p['impulse_sum_Ns']>0 for p in pairs)
    if contact!=(role=='positive'):raise ValueError('Control contact mechanism does not match its role')
    for name,digest in report['implementation_sha256'].items():
        if producer['source_files'].get('scripts/'+name)!=digest:raise ValueError('Control physics producer mismatch: '+name)
    verify_files(folder/'job',producer['source_files'])
    return dict(folder=str(folder.resolve()),audit=str(Path(audit_path).resolve()),audit_sha256=sha(audit_path),
        prepared_sha256=sha(folder/'job/prepared.json'),execution_sha256=sha(folder/'execution.json'),
        runtime_plan_sha256=sha(runtime_plan),
        evidence_sha256={name:sha(ev/name) for name in ('verification.json','scene.json','initial.usda','native_paths.json','trace.json','native_steps.jsonl.gz','execution_events.json','checker_config.json','checker_input.json')},
        original_task_outcome=expected,physics_seconds=report['final_sim_seconds'],
        maximum_measured_tool_deviation_m=max(p['max_tool_position_error_m'] for p in audit['per_phase_tracking']))


def build_manifest(positive,no_action,wrong_action,audits):
    positive=Path(positive);prepared=read(positive/'job/prepared.json');plan=read(positive/'plan.json')
    if prepared['source_sample']!=SOURCE or prepared['base_commit']!=PRODUCER_COMMIT:raise ValueError('Only exact505 frozen producer is qualified here')
    producer=dict(root=str((positive/'job').resolve()),source_commit=prepared['base_commit'],source_files=prepared['source_files'],
        prepared_file=str((positive/'job/prepared.json').resolve()),prepared_sha256=sha(positive/'job/prepared.json'))
    controls={}
    for role,folder in zip(ROLES,(positive,no_action,wrong_action)):
        controls[role]=validate_control(folder,role,audits[role],producer,plan['runtime'])
    horizon=controls['positive']['physics_seconds']
    if any(abs(row['physics_seconds']-horizon)>1/480+1e-8 for row in controls.values()):raise ValueError('Negative duration differs from positive')
    scenes=[normalized_scene(read(Path(row['folder'])/'job/evidence/scene.json')) for row in controls.values()]
    if any(scene!=scenes[0] for scene in scenes[1:]):raise ValueError('Controls have different native scenes or criteria')
    if scenes[0]['config']!=read(positive/'job/task_config.json'):raise ValueError('Original task config differs')
    proof=dict(schema=SCHEMA,status='PHYSICAL_CONTROL_GATE_PASSED',scope=SCOPE,source_sample=SOURCE,
        producer=producer,runtime=plan['runtime'],controls=controls,control_horizon_s=horizon,
        scene_signature_sha256=hashlib.sha256(json.dumps(scenes[0],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        original_task_config_sha256=sha(positive/'job/task_config.json'),model_calls=0,
        model_wrapper_scope='Model-returned shared actions only; read-only whole-action IK/time guard before exact qualified controller. No reference fallback.',
        physical_quality_scope='Finite native drive/pose evidence, unchanged passive furniture and no reported unintended rigid contact; measured tracking retained, no grasp/balance/self-collision or room reconstruction certificate')
    return proof


def validate_manifest(path,*,runtime=None,source=None):
    value=read(path)
    if value.get('schema')!=SCHEMA or value.get('status')!='PHYSICAL_CONTROL_GATE_PASSED' or value.get('source_sample')!=SOURCE:
        raise ValueError('Unknown or unqualified native505 manifest')
    if source is not None and source!=SOURCE:raise ValueError('Native505 source identity mismatch')
    if runtime is not None and runtime.record()!=value['runtime']:raise ValueError('Native505 runtime differs from controls')
    producer=value['producer']
    if producer['source_commit']!=PRODUCER_COMMIT:raise ValueError('Native505 producer commit differs')
    if sha(producer['prepared_file'])!=producer['prepared_sha256']:raise ValueError('Native producer manifest changed')
    verify_files(producer['root'],producer['source_files'])
    if set(value['controls'])!=set(ROLES):raise ValueError('All three native control roles are required')
    for role,control in value['controls'].items():
        if sha(control['audit'])!=control['audit_sha256']:raise ValueError('Native control audit changed')
        for name,digest in control['evidence_sha256'].items():
            if sha(Path(control['folder'])/'job/evidence'/name)!=digest:raise ValueError('Native control evidence changed')
        validated=validate_control(control['folder'],role,control['audit'],producer,value['runtime'])
        if validated!=control:raise ValueError('Native control metadata changed')
    scenes=[normalized_scene(read(Path(row['folder'])/'job/evidence/scene.json')) for row in value['controls'].values()]
    signature=hashlib.sha256(json.dumps(scenes[0],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if any(scene!=scenes[0] for scene in scenes[1:]) or signature!=value['scene_signature_sha256']:raise ValueError('Native initial scene equivalence changed')
    if sha(Path(producer['root'])/'task_config.json')!=value['original_task_config_sha256']:raise ValueError('Original task config changed')
    horizon=value['control_horizon_s']
    if not math.isfinite(horizon) or not 0<horizon<=100 or any(abs(v['physics_seconds']-horizon)>1/480+1e-8 for v in value['controls'].values()):
        raise ValueError('Invalid matched native horizon')
    return value


def prepare_qualified(manifest,destination,runtime):
    value=validate_manifest(manifest,runtime=runtime);catalog_name,catalog_bytes=pinned_criteria_catalog(ROOT)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    producer=value['producer'];prepared=read(producer['prepared_file'])
    for name in producer['source_files']:
        target=relative(destination,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(relative(producer['root'],name),target)
    for name in EXTRAS:shutil.copy2(ROOT/'scripts'/name,destination/'scripts'/name)
    catalog=destination/catalog_name;catalog.parent.mkdir(parents=True,exist_ok=True);catalog.write_bytes(catalog_bytes)
    prepared['source_files'][catalog_name]=sha(catalog)
    prepared['supplemental_archive_files']={catalog_name:dict(sha256=sha(catalog),source_commit=PRODUCER_COMMIT,
        scope='Tracked criteria catalog identical to control commit; archival metadata, original per-task scorer unchanged')}
    write_new(destination/'native_articulated_qualification.json',value)
    prepared.update(scope=SCOPE,embodiment='native_43dof_fixed_base_G1',component_implementation='native_articulated505_qualified_v1',model_admitted=True,
        simulation_command=['python','scripts/components_articulated_g1_astra.py','--clip','505','--mode','astra','--out','evidence','--planner-spool','spool',
            '--qualification','native_articulated_qualification.json','--max-decisions','12'],
        native_articulated_qualification=dict(schema=SCHEMA,manifest_sha256=sha(destination/'native_articulated_qualification.json'),producer_commit=producer['source_commit'],scope=SCOPE))
    for name in [*['scripts/'+n for n in EXTRAS],'native_articulated_qualification.json']:
        prepared['source_files'][name]=sha(destination/name)
    write_new(destination/'prepared.json',prepared)
    return prepared,value


def audit_actual(job,output,runtime):
    job=Path(job);result=read(job/'evidence/verification.json');outcome=result.get('task_checker',{}).get('outcome')
    if outcome not in ('PASS','FAIL'):raise ValueError('Actual native505 task is not evaluable')
    command=runtime.command(['scripts/audit_native_articulated.py','--evidence','evidence','--out',str(Path(output).resolve()),
        '--expected-task',outcome,'--expected-contact','required' if outcome=='PASS' else 'either'])
    completed=subprocess.run(command,cwd=job,env=runtime.environment(job),capture_output=True,text=True,timeout=180)
    if completed.returncode:raise RuntimeError('Native505 actual mechanical audit failed: '+completed.stderr[-2000:])
    audit=read(output)
    audit['status']='PASS' if audit.get('checks') and all(audit['checks'].values()) else 'FAIL'
    audit['physical_quality_scope']='Finite native control and no reported unintended rigid contact; full measured tracking retained for review'
    Path(output).write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument('--'+role.replace('_','-'),type=Path,required=True)
        parser.add_argument('--'+role.replace('_','-')+'-audit',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    audits={role:getattr(args,role+'_audit') for role in ROLES}
    proof=build_manifest(args.positive,args.no_action,args.wrong_action,audits)
    write_new(args.out,proof);print(json.dumps(dict(status=proof['status'],source=proof['source_sample'],sha256=sha(args.out),model_calls=0)))


if __name__=='__main__':main()
