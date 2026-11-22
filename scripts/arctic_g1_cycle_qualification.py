"""Require three completed, byte-bound authored402 controls before model admission.

A failed/incomplete baseline is never converted into a task FAIL or a qualified
route. This collector runs only pinned CPU auditors after all roles are complete.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

SCHEMA='arctic.full_g1_authored402_control_qualification/1'
ROLES=('positive','no_action','wrong_action')


def read(path):return json.loads(Path(path).read_text())
def artifact(path):
 path=Path(path).resolve(strict=True);raw=path.read_bytes()
 return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def checked(record):
 if artifact(record['path'])!=record:raise ValueError('Qualified input changed: '+record['path'])
 return record


def check_records(rows):
 """Pure consistency boundary; each row must first be read from pinned evidence."""
 if len(rows)!=3 or {r['role']for r in rows}!=set(ROLES):raise ValueError('Require exactly three distinct matched roles')
 anchor=next(r for r in rows if r['role']=='positive')
 for row in rows:
  expected='PASS'if row['role']=='positive'else'FAIL'
  if row['number']!=402 or row['task']!=expected or row['valid_executions']!=1 or row['raw_audit_status']!='RAW_NATIVE_CONTROL_RECHECK_PASS' or not row['raw_checks']or not all(v is True for v in row['raw_checks'].values()):raise ValueError('Incomplete or unexpected matched control result: '+row['role'])
  if row['model_calls']!=0 or row['source_use_outcome']!='NOT_VALIDATED'or row['source_persona_outcome']!='NOT_VALIDATED':raise ValueError('Auxiliary control scope changed')
  if row['condition']!=anchor['condition']:raise ValueError('Control source/scene/reset/criteria/native/runtime conditions differ')
  if row['frames']!=10536 or abs(row['simulation_time_s']-43.9)>2e-5:raise ValueError('Matched observation horizon or callback count differs')
  guard=row['guard_state']
  if guard['status']!='exited'or guard['child_exit_code']!=0 or guard['stop_reason']is not None or guard['cleanup_errors']or guard.get('remaining'):raise ValueError('Control guard did not finish cleanly')
 return True


def read_control(reference):
 if set(reference)!={'role','handoff'}or reference['role']not in ROLES:raise ValueError('Exact role and frozen handoff required')
 role=reference['role'];checked(reference['handoff']);handoff=read(reference['handoff']['path']);p=Path(handoff['package']);out=Path(handoff['out'])
 if role!='positive'and handoff.get('role')!=role:raise ValueError('Wrong negative handoff role')
 for record in handoff['input_files']:checked(record)
 manifest_path=p/'producer_manifest.json'
 if artifact(manifest_path)['sha256']!=handoff['manifest_sha256']:raise ValueError('Native manifest differs')
 manifest=read(manifest_path);job_path=Path(handoff['job'])/'job.json'
 if artifact(job_path)['sha256']!=handoff['job_sha256']:raise ValueError('Native job differs')
 job=read(job_path);dispatch=read(out/'dispatch.json')
 expected_status='COMPLETED_NATIVE_'+('POSITIVE'if role=='positive'else'NEGATIVE')+'_RAW_AUDIT_PASS'
 if dispatch.get('status')!=expected_status or dispatch.get('valid_executions')!=1:raise ValueError('Control lacks completed valid raw audit: '+role)
 verification=read(out/'episode/verification.json');raw=read(out/'raw_audit.json');guard=read(out/'guard01/guard.json');cleanup=read(out/'episode/cleanup.json')
 if job['mode']!=role or raw['mode']!=role or verification['mode']!=role or job['model_calls_allowed']!=0:raise ValueError('Control role or zero-model restriction differs')
 if verification['status']!='PHYSICAL_CONTROL_COMPLETED'or verification['job']!=artifact(job_path)or verification['trace']!=artifact(out/'episode/trace.jsonl.gz'):raise ValueError('Completed original native evidence changed')
 if raw['trace']!=verification['trace']or raw['verification']!=artifact(out/'episode/verification.json')or dispatch['raw_audit']!=artifact(out/'raw_audit.json'):raise ValueError('Raw audit or dispatch binds another episode')
 if cleanup.get('status')!='official_sdk_fast_worker_exit_requested'or cleanup.get('worker_exit_code_requested')!=0 or cleanup.get('timeline_stopped')is not True:raise ValueError('Native lifecycle did not finish')
 for name in('cleanup_error.json','candidate_callback_cleanup_error.json'):
  if(out/'episode'/name).exists():raise ValueError('Retained native cleanup error')
 if manifest['feedback_adapter']['nominal_job']!=artifact(job_path):raise ValueError('Motor adapter binds another native job')
 command=guard['command']
 expected_command=handoff['guard_command'][handoff['guard_command'].index('--')+1:]
 if command!=expected_command or guard.get('cwd')!=manifest['producer_root']or guard.get('lock')!=manifest['runtime']['lock_path']:raise ValueError('Actual guarded runtime command differs from frozen handoff')
 if Path(command[command.index('--job')+1]).resolve()!=job_path.parent.resolve()or Path(command[command.index('--out')+1]).resolve()!= (out/'episode').resolve():raise ValueError('Guard command differs from actual job/episode')
 for key in('candidate_spec','contract','complete_geometry_audit'):checked(job[key])
 for record in job['worker_sources']+job['worker_source_snapshots']:checked(record)
 if job['motor_plan_file']:checked(job['motor_plan_file'])
 frozen=read(job['contract']['path']);diagnostic=manifest['material_diagnostic']
 condition=dict(candidate_spec=job['candidate_spec'],candidate_directory=job['candidate_directory'],sensors=job['sensors'],reset_state=job['reset_state'],
  original_contract_sha256=job['contract']['sha256'],initial_geometry_sha256=job['complete_geometry_audit']['sha256'],initial_settle_s=job['initial_settle_s'],initial_penetration_limit_m=job['initial_penetration_limit_m'],
  native_files=manifest['files'],runtime=manifest['runtime'],runtime_files=manifest['runtime_files'],material_observer_sha256=diagnostic['observer']['sha256'],material_api=diagnostic['api_source'],cooked_geometry=diagnostic['cooked_geometry'])
 return dict(role=role,number=job['number'],task=raw['task'],valid_executions=dispatch['valid_executions'],raw_audit_status=raw['status'],raw_checks=raw['checks'],
  model_calls=verification['model_calls'],source_use_outcome=verification['source_use_outcome'],source_persona_outcome=verification['source_persona_outcome'],
  frames=verification['frames'],simulation_time_s=verification['simulation_time_s'],condition=condition,
  guard_state={**{k:guard.get(k)for k in('status','child_exit_code','stop_reason','cleanup_errors')},'remaining':(guard.get('cleanup')or{}).get('remaining')},
  handoff=reference['handoff'],manifest=artifact(manifest_path),job=artifact(job_path),dispatch=artifact(out/'dispatch.json'),verification=artifact(out/'episode/verification.json'),
  trace=artifact(out/'episode/trace.jsonl.gz'),raw_audit=artifact(out/'raw_audit.json'),guard=artifact(out/'guard01/guard.json'),cleanup=artifact(out/'episode/cleanup.json'),
  original_contract=frozen,command=handoff['audit_command'],environment_overrides=handoff['environment_overrides'])


def qualify(references,output):
 rows=[read_control(r)for r in references];check_records(rows) # Fail before any output/CPU rerun if incomplete.
 output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
 fresh=[]
 for row in rows:
  folder=output/row['role'];folder.mkdir();command=list(row['command']);command[command.index('--out')+1]=str(folder/'raw_audit.json')
  manifest=read(row['manifest']['path']);root=Path(manifest['producer_root']);helper_path=root/'scripts/arctic_frozen_control_launcher.py'
  if artifact(helper_path)!=manifest['files']['scripts/arctic_frozen_control_launcher.py']:raise ValueError('Native closure verifier changed')
  helper=types.ModuleType('_qualified_cycle_native_verifier');helper.__file__=str(helper_path)
  exec(compile(helper_path.read_bytes(),str(helper_path),'exec',dont_inherit=True),helper.__dict__)
  helper.read_manifest(row['manifest']['path'],row['manifest']['sha256'])
  runtime=manifest['runtime'];runtime_path=root/'scripts/components_runtime.py'
  if artifact(runtime_path)!=manifest['files']['scripts/components_runtime.py']:raise ValueError('Frozen runtime environment producer changed')
  runtime_module=types.ModuleType('_qualified_cycle_runtime');runtime_module.__file__=str(runtime_path);sys.modules[runtime_module.__name__]=runtime_module
  exec(compile(runtime_path.read_bytes(),str(runtime_path),'exec',dont_inherit=True),runtime_module.__dict__)
  runtime_object=runtime_module.Runtime(**{k:(Path(v)if v is not None and k in('root','python','wrapper','deps','lock_path')else v)for k,v in runtime.items()if k!='process_thread_limits'})
  if runtime_object.record()!=runtime:raise ValueError('Frozen runtime settings differ')
  environment=runtime_object.environment(root);environment.update(row['environment_overrides'])
  # Same explicit interpreter invokes the same frozen auditor, with no simulator.
  if command[0]!=runtime['python']:raise ValueError('CPU audit interpreter differs from qualified runtime')
  with(folder/'audit.log').open('x')as log:result=subprocess.run(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=180)
  actual=read(folder/'raw_audit.json')
  if result.returncode or actual['status']!='RAW_NATIVE_CONTROL_RECHECK_PASS'or actual['raw_score']!=read(row['raw_audit']['path'])['raw_score']or actual['task']!=row['task']or not all(actual['checks'].values()):raise ValueError('Fresh original raw recomputation failed: '+row['role'])
  fresh.append(dict(role=row['role'],audit=artifact(folder/'raw_audit.json')))
 # Rehash all original mutable results after the independent CPU processes.
 for row in rows:
  for key in('handoff','manifest','job','dispatch','verification','trace','raw_audit','guard','cleanup'):checked(row[key])
 result=dict(schema_version=SCHEMA,status='QUALIFIED_AUTHORED402_CYCLE_CONTROLS',number=402,roles={r['role']:r['task']for r in rows},
  controls=[{k:v for k,v in r.items()if k not in('condition','command','environment_overrides')}for r in rows],condition=rows[0]['condition'],fresh_raw_audits=fresh,
  producer=artifact(__file__),model_calls=0,new_simulations=0,source_use_outcome='NOT_VALIDATED',source_persona_outcome='NOT_VALIDATED',model_route_implemented=False,
  scope='Exact source-bound authored auxiliary hinge cycle only. No original source-use/persona success, no inherited model success, and no grasp-route admission.')
 (output/'qualification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 value=qualify(read(args.references),args.out);print(json.dumps(dict(status=value['status'],roles=value['roles'],model_calls=0,new_simulations=0)))


if __name__=='__main__':main()
