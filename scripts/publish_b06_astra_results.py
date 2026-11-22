"""Deliver verified completed 425/411/414/439 policy trials on CPU.

Default mode inspects readiness. --publish-ready writes measured replays,
credential-checked evidence archives, compact reports and only the four owned
CSV/report entries. --watch repeats until all four are delivered or the model
queue halts. No simulator or model is started by this postprocessor.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import fcntl
import io
import json
import math
import os
from pathlib import Path
import resource
import shlex
import shutil
import subprocess
import time
import uuid

import b06_evidence_archive as bundle
from run_v2d_guarded import OwnedProcesses,atomic_report,available
import run_b06_qualified_astra as serial

IDS={425,411,414,439}
FIELDS=('clip_id','dataset','owner','task_package','interface_status','environment_status','task_success',
        'source_persona_success','physical_quality','astra_status','criteria_path','evidence_path','replay_path','remaining_issue')


def read(path):return json.loads(Path(path).read_text())


def require(value,message):
 if not value:raise ValueError(message)


def relative(root,path):return Path(path).absolute().relative_to(Path(root).absolute()).as_posix()


def public_artifact(root,path):
 data=bundle.artifact(path);data['path']=relative(root,path);return data


def verify_record(record):
 require(bundle.artifact(record['path'])==record,'Frozen artifact changed: '+record['path'])


def csv_records(data):
 """Split CSV records without changing quoted embedded newlines or CRLF."""
 records=[];start=0;quoted=False;index=0
 while index<len(data):
  char=data[index]
  if char==34:
   if quoted and index+1<len(data)and data[index+1]==34:index+=2;continue
   quoted=not quoted
  elif char==10 and not quoted:
   records.append(data[start:index+1]);start=index+1
  index+=1
 require(not quoted,'Unterminated CSV quoting')
 if start<len(data):records.append(data[start:])
 return records


def csv_rows(data):
 records=csv_records(data);rows=[]
 for raw in records:
  parsed=list(csv.reader(io.StringIO(raw.decode('utf-8'),newline='')))
  require(len(parsed)==1 and len(parsed[0])==14,'Expected exactly14columns per CSV record')
  rows.append(parsed[0])
 require(tuple(rows[0])==FIELDS,'CSV header differs from the handoff14columns')
 return records,rows


def replace_csv(data,updates):
 require(set(updates)<=IDS,'Only the four assigned policy-result rows may change')
 records,rows=csv_rows(data);seen=set();output=[records[0]]
 for raw,row in zip(records[1:],rows[1:]):
  number=int(row[0]);require(number not in seen,'Duplicate sourceclip ID');seen.add(number)
  if number not in updates:output.append(raw);continue
  values=dict(zip(FIELDS,row));values.update(updates[number]);require(set(values)==set(FIELDS),'Unknown CSV result column')
  require(str(values['clip_id'])==str(number),'Sourceclip ID cannot change')
  stream=io.StringIO(newline='');writer=csv.writer(stream,lineterminator='\r\n'if raw.endswith(b'\r\n')else'\n')
  writer.writerow([values[key]for key in FIELDS]);output.append(stream.getvalue().encode())
 require(set(updates)<=seen,'Target result row is absent')
 return b''.join(output)


def unchanged_other_rows(before,after):
 a,ar=csv_rows(before);b,br=csv_rows(after)
 require(a[0]==b[0]and len(ar)==len(br),'CSV structure/header changed')
 aa={int(row[0]):raw for raw,row in zip(a[1:],ar[1:])};bb={int(row[0]):raw for raw,row in zip(b[1:],br[1:])}
 require(set(aa)==set(bb),'CSV cohort changed')
 require(all(aa[i]==bb[i]for i in aa if i not in IDS),'A non-target CSV row changed')
 return sum(i not in IDS for i in aa)


def check_complete(entry,guard,verification,audit,score,result,contract):
 require(contract.get('schema_version')=='arctic.full_g1_astra_job/1'and verification.get('schema_version')=='arctic.full_g1_astra_execution/1'and score.get('schema_version')=='arctic.full_g1_cpu_score/1','Unknown completed-result schema')
 require(contract.get('number')==entry['number']and verification.get('number')==entry['number'],'Result binds another sourceclip')
 require(type(verification.get('model_calls'))is int and 1<=verification['model_calls']<=contract['budget']['max_decisions']<=20,'Completed model-call count is outside the frozen budget')
 require(serial.healthy_guard(guard),'Policy guard/cleanup is unhealthy')
 require(guard['command']==entry['worker_argv'],'Guard binds another worker/job/output')
 require(verification.get('model')==contract['model']and verification.get('reasoning_effort')==contract['reasoning_effort'],'Recorded model route differs')
 require(audit.get('frozen_contract_sha256')==entry['contract']['sha256'],'Independent audit binds another contract')
 require(audit.get('number')==entry['number']and score.get('number')==entry['number'],'Independent output binds another sourceclip')
 require(result.get('number')==entry['number']and result.get('episode')==entry['episode']and result.get('valid_completed_trial')is True,'Queue result is incomplete or rebound')
 require(score.get('original_task_outcome')in('PASS','FAIL')and score.get('physical_quality',{}).get('status')in('PASS','FAIL'),'Task/quality scoring is incomplete')
 expected=serial.completion_result(verification,audit,score)
 require(all(result.get(key)==value for key,value in expected.items()),'Queue result differs from independently scored outcomes')
 require(verification.get('object_pose_commands_after_reset')==0 and verification.get('root_pose_commands_after_reset')==0,'Unexpected post-reset state commands')
 return expected


def strict_job(job,number):
 from arctic_g1_astra_run import load_job
 contract,_,_=load_job(job)
 require(contract['number']==number,'Strict model job preflight binds another sourceclip')
 return contract


def quality_deficits(quality):
 return [{'name':name,**check}for name,check in quality.get('checks',{}).items()if check.get('passed')is not True]


def ready(root,runtime,entry):
 require(entry['number']in IDS,'Unsupported result sourceclip')
 finished=serial.completed_guard(entry)
 if finished is None:return None
 guard_path,guard=finished
 if not serial.healthy_guard(guard):raise ValueError(f"Clip{entry['number']} has a terminal unhealthy guard")
 independent=Path(runtime)/f"clip_{entry['number']}_independent";episode=Path(entry['episode']);job=Path(entry['job'])
 paths={'verification':episode/'verification.json','audit':independent/'inference_action_audit.json',
        'score':independent/'cpu_score/score.json','result':independent/'result.json'}
 if not all(path.is_file()for path in paths.values()):return None
 state=read(Path(runtime)/'status.json')
 if not any(row.get('number')==entry['number']and row.get('valid_completed_trial')is True for row in state.get('completed',[])):return None
 verify_record(entry['contract']);contract=strict_job(job,entry['number'])
 for record in contract['worker_source_snapshots']:verify_record(record)
 data={key:read(path)for key,path in paths.items()}
 evidence=data['audit'].get('evidence',[]);require(evidence,'Missing original inference evidence records')
 for record in evidence:verify_record(record)
 expected=check_complete(entry,guard,data['verification'],data['audit'],data['score'],data['result'],contract)
 trace=episode/'trace.jsonl.gz';v=data['verification'];require(v.get('trace_file')==trace.name and v.get('trace_sha256')==bundle.sha(trace),'Measured trace hash differs')
 require(v.get('contract')==bundle.artifact(job/'contract.json'),'Verification binds another frozen model contract')
 for key,path in [('job',job/'contract.json'),('verification',paths['verification']),('trace',trace)]:
  require(data['score']['provenance'][key]==bundle.artifact(path),'CPU score provenance differs: '+key)
 cleanup=read(episode/'cleanup.json');require(cleanup.get('status')=='official_sdk_fast_worker_exit_requested'and cleanup.get('worker_exit_code_requested')==0 and cleanup.get('timeline_stopped')is True,'SDK lifecycle lacks healthy completion')
 records={key:bundle.artifact(path)for key,path in paths.items()};records['guard']=bundle.artifact(guard_path);records['trace']=bundle.artifact(trace)
 records.update({f'inference_artifact_{index:03d}':record for index,record in enumerate(evidence)})
 return{'entry':entry,'guard_path':str(guard_path),'guard':guard,'contract':contract,'independent':str(independent),
        'data':data,'outcome':expected,'frozen_completed_records':records}


def cpu_admission(value):
 try:value=float(value)
 except (TypeError,ValueError):raise argparse.ArgumentTypeError('CPU admission must be a finite GiB value >=4')
 if not math.isfinite(value)or value<4:raise argparse.ArgumentTypeError('CPU admission must be a finite GiB value >=4')
 return value


def bounded_cpu(command,root,folder,*,timeout=240.,cpu_admit_gib=5.):
 cpu_admit_gib=cpu_admission(cpu_admit_gib)
 require(available()>=cpu_admit_gib*1024**3,'WAITING_CPU_RENDER_RAM')
 folder=Path(folder);folder.mkdir();tracker=OwnedProcesses();tracker.enable_subreaper();start=time.monotonic();code=None;reason=None
 env=dict(os.environ)
 for key in('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CONDA_PREFIX'):env.pop(key,None)
 env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
 try:
  with(folder/'stdout.log').open('x')as log:
   child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                          preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CORE,(0,0)))
   tracker.register(child);peak=0
   while child.poll()is None:
    rss=tracker.rss();peak=max(peak,rss)
    reason='rss_cap'if rss>int(1.5*1024**3)else'host_ram_floor'if available()<2*1024**3 else'wall_timeout'if time.monotonic()-start>timeout else None
    if reason:break
    time.sleep(.25)
   code=child.poll()
 finally:
  cleanup=tracker.cleanup();tracker.restore_subreaper()
  atomic_report(folder/'cpu_guard.json',{'command':command,'exit_code_before_cleanup':code,'stop_reason':reason,
      'peak_owned_rss_bytes':locals().get('peak',0),'cleanup':cleanup,'new_simulations':0,'new_model_calls':0,
      'cpu_admission_gib':cpu_admit_gib,'owned_child_rss_cap_gib':1.5,'host_available_floor_gib':2.})
 require(code==0 and reason is None and not cleanup['remaining'],'CPU replay failed or hit a resource bound')


def write_fresh(path,value):
 with Path(path).open('x')as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def copy_exclusive(source,destination):
 source,destination=Path(source),Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
 if destination.exists():require(bundle.sha(source)==bundle.sha(destination),'Published artifact differs; preserve it for review');return
 temporary=destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with source.open('rb')as inp,temporary.open('xb')as out:shutil.copyfileobj(inp,out,1024**2);out.flush();os.fsync(out.fileno())
  os.link(temporary,destination)
 finally:temporary.unlink(missing_ok=True)


def stage_case(root,runtime,case,stage,renderer_prefix,*,cpu_admit_gib=5.):
 cpu_admit_gib=cpu_admission(cpu_admit_gib)
 require(available()>=cpu_admit_gib*1024**3,'WAITING_CPU_RENDER_RAM')
 for record in case['frozen_completed_records'].values():verify_record(record)
 stage=Path(stage);stage.mkdir(parents=True,exist_ok=False);entry=case['entry'];number=entry['number'];job=Path(entry['job']);episode=Path(entry['episode']);contract=case['contract'];score=case['data']['score'];verification=case['data']['verification'];outcome=case['outcome']
 candidate=Path(contract['candidate_directory']);replay=stage/'measured_replay'
 reviewed=[job,episode,Path(case['guard_path']).parent,Path(case['independent']),candidate]
 for control in contract['controls']:reviewed.extend([Path(control['job']),Path(control['episode']),Path(control['guard']).parent])
 reviewed_members,_=bundle.collect(root,reviewed)
 review_records={f'reviewed_input_{index:04d}':bundle.artifact(path)for index,path in enumerate(sorted(set(reviewed_members.values())))}
 fresh=stage/'fresh_inference_action_audit.json'
 audit_command=[str(root/'.venv-b06-control/bin/python'),str(root/'scripts/audit_arctic_g1_astra.py'),'--job',str(job),'--episode',str(episode),'--out',str(fresh)]
 bounded_cpu(audit_command,root,stage/'fresh_audit_cpu_guard',cpu_admit_gib=cpu_admit_gib)
 require(read(fresh)==case['data']['audit'],'Fresh inference audit differs from the completed serial audit')
 for record in review_records.values():verify_record(record)
 command=[*renderer_prefix,str(root/'scripts/render_arctic_g1_measured_replay.py'),'--kind','astra_policy','--candidate',str(candidate),
          '--trace',str(episode/'trace.jsonl.gz'),'--audit',str(Path(case['independent'])/'inference_action_audit.json'),
          '--model',contract['model'],'--effort',contract['reasoning_effort'],'--frames','20','--max-faces','180','--fps','6','--out',str(replay)]
 bounded_cpu(command,root,stage/'render_cpu_guard',cpu_admit_gib=cpu_admit_gib)
 require((replay/'measured_replay.mp4').is_file(),'Measured MP4 replay was not produced')
 name='astra_medium_complete_geometry_v1';public=Path('reports/v2d_tasks/evidence')/f'clip_{number}'
 compact_path=Path('reports/v2d_tasks')/f'clip_{number}_astra_medium_complete_geometry_20261105.json'
 iface=read(root/f'reports/v2d_tasks/interface_snapshots/20261105_capsule_controls/clip_{number}/task_interface.json')
 status='PASSED_POLICY'if outcome['status']=='COMPLETED_POLICY_PASS'else'FAILED_POLICY'
 iface.update(task_success=verification['strict_task_outcome'],physical_quality=score['physical_quality']['status'],source_persona_success='NOT_EVALUATED',
     astra_status=status,task_package_status=status,interface_status='EXECUTABLE_FULL_G1_SOURCE_PERSONA_PENDING',
     actual_model_requests=verification['model_calls'],runtime_health='HEALTHY_WORKER_EXIT_0',termination=verification.get('termination'),
     compact_report=str(compact_path),replay_path=str(public/(name+'_replay.mp4')),
     historical_qualified_snapshot_scope='PRE_POLICY_PHYSICAL_CONTROL_QUALIFICATION',
     historical_qualified_interface=f'reports/v2d_tasks/interface_snapshots/20261105_capsule_controls/clip_{number}/task_interface.json')
 interface=stage/'executed_task_interface.json';write_fresh(interface,iface)
 directories=[job,episode,Path(case['guard_path']).parent,Path(case['independent']),candidate,replay,stage/'render_cpu_guard',stage/'fresh_audit_cpu_guard']
 for control in contract['controls']:
  directories.extend([Path(control['job']),Path(control['episode']),Path(control['guard']).parent])
 guardbase=Path(entry['guard_base'])
 directories.extend(p for p in [guardbase,*guardbase.parent.glob(guardbase.name+'_attempt*')]if p.is_dir())
 directories.extend(p for p in Path(runtime).glob(f'clip_{number}_attempt*')if p.is_dir())
 files,excluded=bundle.collect(root,directories,[root/'scripts/publish_b06_astra_results.py',root/'scripts/b06_evidence_archive.py',fresh])
 interface_public=public/(name+'_task_interface.json');files[str(interface_public)]=interface
 require(available()>=cpu_admit_gib*1024**3,'WAITING_CPU_ARCHIVE_RAM')
 built=bundle.build(stage/'bundle',name+'.tar.gz',files)
 publications=[];archive=built['archive'].copy();archive['path']=str(public/(name+'.tar.gz'));parts=[]
 archive['storage']='SPLIT_PARTS_REASSEMBLE'if built['parts']else'SINGLE_FILE'
 if built['parts']:
  for part in built['parts']:
   target=public/Path(part['path']).name;publications.append({'source':part['path'],'destination':str(target)});parts.append({**part,'path':str(target)})
 else:publications.append({'source':built['archive']['path'],'destination':archive['path']})
 manifest={**built,'schema_version':'prb.full_g1_completed_astra_evidence_manifest/1','clip_id':number,'model':contract['model'],
           'reasoning_effort':contract['reasoning_effort'],'archive':archive,'parts':parts,'source_persona_outcome':'NOT_EVALUATED',
           'original_task_outcome':verification['strict_task_outcome'],'physical_quality_outcome':score['physical_quality']['status'],
           'excluded_paths':excluded,'historical_qualified_snapshot_scope':'PRE_POLICY','archive_single_file_limit_bytes':90*bundle.MIB,'part_size_bytes':32*bundle.MIB}
 manifest['cpu_delivery_resources']={'admission_gib':cpu_admit_gib,'owned_child_rss_cap_gib':1.5,'host_available_floor_gib':2.,'archive_method':'bounded-memory streaming, one process'}
 if parts:manifest['reassembly_argv']=bundle.reassembly_argv(name+'.tar.gz',parts,archive['sha256'])
 manifest_path=stage/'evidence_manifest.json';write_fresh(manifest_path,manifest);publications.append({'source':str(manifest_path),'destination':str(public/(name+'.manifest.json'))})
 for source,target in [(interface,interface_public),(replay/'keyframe.png',public/(name+'_keyframe.png')),
      (replay/'measured_replay.gif',public/(name+'_replay.gif')),(replay/'measured_replay.mp4',public/(name+'_replay.mp4'))]:
  publications.append({'source':str(source),'destination':str(target)})
 summary={'schema_version':'prb.completed_full_g1_astra_result/1','created_at_utc':datetime.now(timezone.utc).isoformat(),
     'clip_id':number,'owner':'Haodi Hu','status':status,'model':contract['model'],'reasoning_effort':contract['reasoning_effort'],
     'prompt_policy':contract['prompt_policy'],'hints':contract['hints'],'outcomes':{'original_task':verification['strict_task_outcome'],
     'additional_physical_quality':score['physical_quality']['status'],'source_persona':'NOT_EVALUATED','runtime':'HEALTHY_WORKER_EXIT_0',
     'inference_provenance':case['data']['audit']['status']},'termination':verification.get('termination'),'model_decision_calls':verification['model_calls'],
     'executed_actions':case['data']['audit']['executed_actions'],'measured_observations_authenticated':case['data']['audit']['measured_observations_authenticated'],
     'underlying_API_attempts':verification.get('underlying_API_attempts','unverified CLI internal retries'),
     'frozen_budget':contract['budget'],'measured_trace':public_artifact(root,episode/'trace.jsonl.gz'),
     'physical_quality':score['physical_quality'],'physical_quality_deficits':quality_deficits(score['physical_quality']),
     'overall_acceptance':'QUALITY_REJECTED'if verification['strict_task_outcome']=='PASS'and score['physical_quality']['status']=='FAIL'else status,
     'simulation_time_s':verification.get('simulation_time_s'),
     'independent_evidence':{key:public_artifact(root,item['path'])for key,item in case['frozen_completed_records'].items()},
     'candidate':public_artifact(root,candidate/'g1_candidate.json'),'frozen_contract':public_artifact(root,job/'contract.json'),
     'profile_handoff_sha256':contract['profile']['sha256'],'initial_geometry':'91 enabled colliders; complete initial input geometry clear',
     'source_persona_scope':'Independent source-user criteria and transfer calibration remain pending',
     'historical_qualified_interface':iface['historical_qualified_interface'],'historical_qualified_snapshot_scope':'PRE_POLICY',
     'cpu_delivery_resources':manifest['cpu_delivery_resources'],
     'executed_interface':str(interface_public),'published_evidence_bundle':{'archive':archive,'parts':parts,'manifest':str(public/(name+'.manifest.json')),
     'file_count':built['file_count'],'all_members_verified':True,'credential_scan':'PASS'},'replay':{'mp4':str(public/(name+'_replay.mp4')),
     'gif':str(public/(name+'_replay.gif')),'keyframe':str(public/(name+'_keyframe.png')),'provenance':read(replay/'render_provenance.json')},
     'retained_previous_attempts':'Earlier invalid geometry/control conditions and resource-only guards remain preserved; the original clip412 archive is unchanged.'}
 compact=stage/'compact_result.json';write_fresh(compact,summary);publications.append({'source':str(compact),'destination':str(compact_path)})
 deficits=quality_deficits(score['physical_quality'])
 explanation=' '.join(f"`{row['name']}`: observed {row['observed'] if row['observed']is not None else 'undefined'}, required {row['relation']} {row['threshold']}."for row in deficits)
 if verification['strict_task_outcome']=='PASS'and deficits:explanation='The original task passes; overall acceptance is rejected by the additional physical-quality contract. '+explanation
 md=f"# B06 clip {number}: original task {verification['strict_task_outcome']}, physical quality {score['physical_quality']['status']}\n\nA real full-G1 trial completed with healthy worker exit0 and authenticated source-profile-conditioned inference. Original task: **{verification['strict_task_outcome']}**; additional physical quality: **{score['physical_quality']['status']}**; source-persona outcome: **NOT_EVALUATED**.\n\n{explanation}\n\nThe existing CLI used **{verification['model_calls']} Medium decisions**, {case['data']['audit']['executed_actions']} executed actions and {case['data']['audit']['measured_observations_authenticated']} authenticated measured observations. Underlying CLI API retries remain unverified. Independent CPU scoring reproduces the recorded task and quality metrics.\n\n[Compact result]({compact_path.name}) · [Executed task interface](evidence/clip_{number}/{name}_task_interface.json) · [Measured replay](evidence/clip_{number}/{name}_replay.mp4) · [Keyframe](evidence/clip_{number}/{name}_keyframe.png) · [Evidence manifest](evidence/clip_{number}/{name}.manifest.json)\n\nThe evidence archive contains the actual model exchanges/receipts, measured model and matching engineering-control traces, frozen source snapshots and CPU replay. Archive SHA256: `{archive['sha256']}`. {'It is split into32MiB parts; the manifest gives the exact reassembly argv and full/part hashes.'if parts else f'[Full evidence archive](evidence/clip_{number}/{name}.tar.gz).'}\n\n[Historical qualified interface](interface_snapshots/20261105_capsule_controls/clip_{number}/task_interface.json) is the preserved **pre-policy** control-qualification snapshot. [Anonymous source context](interface_snapshots/20261105_verified46/clip_{number}/policy_input.json) · [Evaluator source-persona gap](interface_snapshots/20261105_verified46/clip_{number}/source_persona_criteria.json) · [Batch status](../../docs/claims/B06_current.md).\n\nRemaining work: independently measured source-user persona criteria, calibrated transfer and violating controls. All earlier failed attempts remain retained.\n"
 report=stage/'per_id_report.md';report.write_text(md)
 update={'task_package':'scripts/arctic_g1_astra_run.py','interface_status':'EXECUTABLE_FULL_G1_SOURCE_PERSONA_PENDING',
     'environment_status':'PASS_COMPLETE_INITIAL_GEOMETRY_AND_PHYSICAL_CONTROLS','task_success':verification['strict_task_outcome'],
     'source_persona_success':'NOT_EVALUATED','physical_quality':score['physical_quality']['status'],'astra_status':status,
     'criteria_path':f'reports/v2d_tasks/interface_snapshots/20261105_verified46/clip_{number}/source_persona_criteria.json',
     'evidence_path':str(compact_path),'replay_path':str(public/(name+'_replay.mp4')),
     'remaining_issue':('Additional physical-quality rejection: '+', '.join(row['name']for row in deficits)+' | 'if deficits else'')+'Independently measured source-user persona criteria, calibrated transfer and violating controls'}
 for item in publications:item['source_record']=bundle.artifact(item['source'])
 plan={'number':number,'frozen_completed_records':{**case['frozen_completed_records'],**review_records},'publications':publications,'per_id_report':str(report),
       'per_id_report_record':bundle.artifact(report),'job':entry['job'],'csv_update':update,'compact_report':str(compact_path),'manifest':str(public/(name+'.manifest.json'))}
 write_fresh(stage/'publication_plan.json',plan);return plan


def publish_plan(root,work,plan):
 require(plan['number']in IDS,'Publication may only change the four assigned cases')
 strict_job(plan['job'],plan['number'])
 for record in plan['frozen_completed_records'].values():verify_record(record)
 allowed=Path('reports/v2d_tasks/evidence')/f"clip_{plan['number']}"
 require(Path(plan['compact_report'])==Path('reports/v2d_tasks')/f"clip_{plan['number']}_astra_medium_complete_geometry_20261105.json",'Unexpected compact result destination')
 for item in plan['publications']:
  destination=Path(item['destination']);require(not destination.is_absolute()and'..'not in destination.parts,'Unsafe publication destination')
  require(destination==Path(plan['compact_report'])or destination.is_relative_to(allowed),'Publication destination is outside this case')
  verify_record(item['source_record'])
 verify_record(plan['per_id_report_record'])
 bundle.scan(Path(plan['per_id_report']))
 for item in plan['publications']:
  if Path(item['source']).suffix in('.json','.md','.txt'):bundle.scan(Path(item['source']))
  copy_exclusive(item['source'],root/item['destination'])
 number=plan['number'];report=root/f'reports/v2d_tasks/clip_{number}.md'
 original=work/f'clip_{number}.md.before_publication'
 if not original.exists():copy_exclusive(report,original)
 replacement=Path(plan['per_id_report']).read_bytes()
 require(report.read_bytes()in(original.read_bytes(),replacement),'Per-ID report changed outside this publisher')
 temporary=report.with_name('.'+report.name+'.publisher.tmp');temporary.write_bytes(replacement);os.replace(temporary,report)
 csv_path=root/'reports/v2d_tasks/results_20261105.csv';baseline=work/'results_before_publication.csv'
 if not baseline.exists():copy_exclusive(csv_path,baseline)
 current=csv_path.read_bytes();unchanged_other_rows(baseline.read_bytes(),current)
 updated=replace_csv(current,{number:plan['csv_update']});require(unchanged_other_rows(current,updated)==46,'Expected46 untouched other rows')
 temporary=csv_path.with_name('.'+csv_path.name+'.publisher.tmp');temporary.write_bytes(updated);os.replace(temporary,csv_path)
 receipt={'number':number,'status':'PUBLISHED_VERIFIED_RESULT','compact_report':public_artifact(root,root/plan['compact_report']),
          'evidence_manifest':public_artifact(root,root/plan['manifest']),'other46_csv_rows_byte_identical':True,'csv_sha256':bundle.sha(csv_path),
          'original412_outputs_untouched':True,'new_simulations':0,'new_model_calls':0,
          'published_artifacts':[public_artifact(root,root/item['destination'])for item in plan['publications']],
          'expected_csv_update':plan['csv_update']}
 write_fresh(work/f'clip_{number}_publication_receipt.json',receipt);return receipt


@contextmanager
def publication_lock(root):
 path=Path(root)/'outputs/v2d_tasks/.b06_result_publication.lock';path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a+b')as stream:
  try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise RuntimeError('Another B06 result publisher owns the CSV/report transaction')
  try:yield
  finally:fcntl.flock(stream,fcntl.LOCK_UN)


def verify_resume_binding(record,entry,*,plan=False):
 require(record.get('number')==entry['number'],'Saved publication binds another sourceclip')
 if plan:require(Path(record['job']).resolve()==Path(entry['job']).resolve(),'Saved publication plan binds another model job')


def verify_published(root,receipt,entry):
 verify_resume_binding(receipt,entry)
 require(receipt.get('number')in IDS and receipt.get('status')=='PUBLISHED_VERIFIED_RESULT','Unknown publication receipt')
 for item in receipt['published_artifacts']:
  path=root/item['path'];require(path.stat().st_size==item['bytes']and bundle.sha(path)==item['sha256'],'Published artifact changed or is missing')
 records,rows=csv_rows((root/'reports/v2d_tasks/results_20261105.csv').read_bytes())
 target=next(dict(zip(FIELDS,row))for row in rows[1:]if int(row[0])==receipt['number'])
 require(all(target[key]==str(value)for key,value in receipt['expected_csv_update'].items()),'Published CSV row differs from the verified receipt')


def process(args):
 for field in('root','manifest','runtime','work'):setattr(args,field,getattr(args,field).resolve())
 root=args.root;manifest=read(args.manifest);require({r['number']for r in manifest['jobs']}==IDS,'Wrong result cohort')
 require(not args.watch or args.publish_ready,'Watch publication requires --publish-ready')
 if args.publish_ready:args.work.mkdir(parents=True,exist_ok=True)
 renderer=['uv','run','--offline','--no-project','--python','3.12',*[token for package in('numpy','scipy','usd-core','pyarrow','matplotlib','pillow','fast-simplification','imageio-ffmpeg')for token in('--with',package)],'python']
 checked=set();case_cache={}
 while True:
  states=[]
  for item in manifest['jobs']:
   number=item['number'];receipt=args.work/f'clip_{number}_publication_receipt.json'
   if receipt.exists():
    if number not in checked:verify_published(root,read(receipt),item);checked.add(number)
    states.append({'number':number,'status':'ALREADY_PUBLISHED'});continue
   try:
    case=case_cache.get(number)or ready(root,args.runtime,item)
    if case is not None:case_cache[number]=case
   except Exception as exc:states.append({'number':number,'status':'BLOCKED_VERIFICATION','error':type(exc).__name__+': '+str(exc)});continue
   if case is None:states.append({'number':number,'status':'WAITING_COMPLETED_GUARD_AUDIT_SCORE'});continue
   if not args.publish_ready:states.append({'number':number,'status':'READY_FOR_CPU_DELIVERY'});continue
   try:
    plans=sorted(args.work.glob(f'clip_{number}_attempt*/publication_plan.json'))
    if plans:plan=read(plans[-1]);verify_resume_binding(plan,item,plan=True)
    else:
     index=1
     while(args.work/f'clip_{number}_attempt{index:02d}').exists():index+=1
     plan=stage_case(root,args.runtime,case,args.work/f'clip_{number}_attempt{index:02d}',renderer,cpu_admit_gib=args.cpu_admit_gib)
    receipt=publish_plan(root,args.work,plan);states.append({'number':number,'status':receipt['status']})
   except Exception as exc:states.append({'number':number,'status':'WAITING_DELIVERY_RESOURCES'if str(exc).startswith('WAITING_CPU_')else'DELIVERY_BLOCKED','error':type(exc).__name__+': '+str(exc)})
  print(json.dumps({'cases':states,'new_model_calls':0,'new_simulations':0,'cpu_admission_gib':args.cpu_admit_gib}),flush=True)
  if args.publish_ready:atomic_report(args.work/'status.json',{'cases':states,'new_model_calls':0,'new_simulations':0,'cpu_admission_gib':args.cpu_admit_gib})
  if not args.watch or all(s['status']in('ALREADY_PUBLISHED','PUBLISHED_VERIFIED_RESULT')for s in states):break
  if any(s['status']in('BLOCKED_VERIFICATION','DELIVERY_BLOCKED')for s in states):raise RuntimeError('Result delivery halted for review; no partial scores were published')
  queue=read(args.runtime/'status.json')
  if queue.get('phase','').startswith('HALTED'):raise RuntimeError('Model queue halted; pending cases remain unreported')
  time.sleep(30.)


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--manifest',type=Path,required=True)
 parser.add_argument('--runtime',type=Path,required=True);parser.add_argument('--work',type=Path,required=True)
 parser.add_argument('--publish-ready',action='store_true');parser.add_argument('--watch',action='store_true')
 parser.add_argument('--cpu-admit-gib',type=cpu_admission,default=5.,help='CPU-only delivery admission in GiB (finite, minimum4; default5)')
 args=parser.parse_args()
 if args.publish_ready:
  with publication_lock(args.root):process(args)
 else:process(args)


if __name__=='__main__':main()
