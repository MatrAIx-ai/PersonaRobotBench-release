#!/usr/bin/env python3
"""One explicit WLASL314 source-persona pilot; existing native task plus frozen development criterion.

prepare is CPU-only. execute allows exactly one included-plan Codex medium attempt,
using the original shared-lock native runner. score is offline and preserves all old
results. Public history is descriptive; private thresholds never enter the actor.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
FROZEN=Path('/home/haichao/code/PersonaRobotBench-heavy6-astra-validation-20261113')
COMMIT='79a51979912287f4d30ce2cd5276bce867962c1d'
PYTHON=Path('/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python')
RUNTIME=Path('/home/haichao/code/PersonaRobotBench')
STAGING=Path('/home/haichao/code/persona_pilot_staging')
QUAL=STAGING/'validation_runs/computer314_full10_qualification_20261113_run01/qualification.json'
QUAL_SHA='1074fe92ce5da316c6e0762e110440ea7bfa2baa3dba8f43a1b36e88bee5effc'
CONTRACT='configs/tasks/development/wlasl_computer_forearm_humanoid_v1_clip314.json'
FUTURE=ROOT/'reports/v2d_criteria_prompt_completion_20261114/history/run06/clip314'
OLD=ROOT/'reports/v2d_offline_persona_20261114/sign/run03/versioned_native_adapter'
CRITERIA=OLD/'criteria/clip_314.json'
CRITERIA_SHA='49664d0b7cd57b9fea00721ffc19c5a21e55f2c7d3ebcdafc90f6c5aead8e263'
CALIBRATION=OLD/'calibration/computer.json'
CALIBRATION_SHA='7bbadad4a5fb758dd9a1c386d94a15fff2c5af5f1674698d73c550f5901f8dc6'
SCORE_MODULES=('v2d_source_motion_features','v2d_robot_motion_features','v2d_persona_validity','v2d_persona_contract','rescore_saved_sign_persona')
NAME='clip314_descriptive_history_persona'
TRIAL='001_'+NAME
SCOPE=('PROSPECTIVE_SOURCE_CONDITIONED_DEVELOPMENT_PILOT: source314/user4 fixed before this attempt; '
       'same previously versioned native-window criterion, intervals and reference unchanged. '
       'Original checker-ready persona criterion remains blocked. Not held-out evaluation, identity proof or full ASL recognition.')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def artifact(path): return dict(path=str(Path(path).resolve()),sha256=sha(path))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x')as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def verify_artifact(record):require(sha(record['path'])==record['sha256'],'Changed artifact: '+record['path'])
def command(cases,out,prepare=False):
    cmd=[str(PYTHON),'-B','scripts/persona_run/batch.py','--cases',str(cases),'--output-root',str(out),
         '--api-id','codex','--backend','codex','--model','gpt-6-astra','--reasoning-effort','medium',
         '--staging-root',str(STAGING),'--runtime-root',str(RUNTIME),'--no-render','--timeout','1900',
         '--archive-root',str(out.parent/'archives'),'--archive-max-file-mib','512','--archive-max-decoded-mib','512']
    if prepare:cmd.append('--prepare-only')
    return cmd

def environment():
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    return env

def run_logged(cmd,log,cwd=FROZEN,timeout=300):
    with Path(log).open('x')as f:
        result=subprocess.run(cmd,cwd=cwd,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    require(result.returncode==0,'Command failed; retained log '+str(log))

def validate_public(public):
    require(public['binding']['query_id']=='12318' and public['binding']['user_id']=='4' and public['semantic_action']=='computer','Foreign pilot source')
    memories=public['user_evidence']['memories']
    observed=[m for m in memories if m['evidence_id'].startswith('observed-history-')]
    require({m['evidence_id']for m in observed}=={'observed-history-lateral_range','observed-history-frontal_path'},'Missing descriptive historical features')
    forbidden={'minimum','maximum','neutral_value','target','radius','criteria_path'}
    def walk(v):
        if isinstance(v,dict):
            require(not forbidden.intersection(v),'Private criterion exposed to actor')
            for a in v.values():walk(a)
        elif isinstance(v,list):
            for a in v:walk(a)
    walk(public)
    require('match the target' not in json.dumps(public).lower(),'Imperative numeric target')
    return observed

def load_checked(path,name,expected=None):
    raw=Path(path).read_bytes()
    if expected:require(hashlib.sha256(raw).hexdigest()==expected,'Executed helper changed')
    mod=types.ModuleType(name);mod.__file__=str(path);sys.modules[name]=mod
    exec(compile(raw,str(path),'exec'),mod.__dict__)
    return mod

def load_score(plan):
    for name in SCORE_MODULES:
        rec=plan['score_modules'][name];load_checked(rec['path'],name,rec['sha256'])
    return sys.modules['rescore_saved_sign_persona']

def check_plan(plan):
    for rec in plan['inputs']:verify_artifact(rec)
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=FROZEN,text=True).strip()==COMMIT,'Frozen producer commit changed')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=FROZEN,text=True),'Frozen producer is dirty')
    readiness=read(plan['readiness']['path']);verify_artifact(plan['readiness'])
    for path,value in readiness['input_hashes_before_and_after'].items():require(sha(path)==value,'Prepared/qualified input changed: '+path)
    require(plan['max_model_calls']==6 and plan['identity_retries']==0 and plan['backend']=='codex','Budget/backend changed')

def prepare(out):
    out=Path(out).resolve();require(not out.exists(),'Fresh package required');out.mkdir()
    require(sha(QUAL)==QUAL_SHA and sha(CRITERIA)==CRITERIA_SHA and sha(CALIBRATION)==CALIBRATION_SHA,'Prior frozen criterion or qualification changed')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=FROZEN,text=True).strip()==COMMIT,'Wrong native producer')
    for name in ['policy_input.json','history_observations.json','persona_prompt.txt']:
        shutil.copyfile(FUTURE/name,out/name)
    for src,name in [(CRITERIA,'criteria.private.json'),(CALIBRATION,'calibration.private.json')]:shutil.copyfile(src,out/name)
    public=read(out/'policy_input.json');validate_public(public)
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    from v2d_profile_handoff import load_public_handoff
    validate_user_evidence(public['user_evidence']);normalize_profile(public['profile']);load_public_handoff(out/'policy_input.json',314,ROOT)
    modules={}
    for name in SCORE_MODULES:
        dest=out/'score_modules'/f'{name}.py';dest.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/'scripts'/f'{name}.py',dest);modules[name]=artifact(dest)
    helper=out/'verify_prepare.py';shutil.copyfile(ROOT/'reports/v2d_sign_development_20261113/verify_computer314_frozen_prepare.py',helper)
    auditor=out/'raw_auditor.py';shutil.copyfile(ROOT/'reports/v2d_sign_development_20261113/audit_qualified_sign_anchor_actual.py',auditor)
    cases=out/'cases.json';write(cases,dict(cases=[dict(clip_id=314,name=NAME,authored_persona='A',embodiment='g1',
        contract=CONTRACT,profile_handoff=str(out/'policy_input.json'),backend='codex',model='gpt-6-astra',reasoning_effort='medium')]))
    run_logged(command(cases,out/'prepare',True),out/'prepare.log')
    trial=out/'prepare'/TRIAL
    run_logged([str(PYTHON),'-B',str(helper),'--root',str(FROZEN),'--trial',str(trial),'--cases',str(cases),
                '--out',str(out/'cpu_proof'),'--actual',str(out/'actual')],out/'cpu_proof.log',timeout=360)
    ready=out/'cpu_proof/readiness.json';proof=read(ready)
    # Exercise the actual frozen request builder before any model call.
    job=trial/'sign/job';protocol=read(trial/'sign/protocol.json');sys.path[:0]=[str(job/'scripts'),str(job)]
    probe=load_checked(job/'scripts/sign_cry_equivalence_probe.py','_wlasl_pilot_probe',protocol['frozen_source_hashes']['scripts/sign_cry_equivalence_probe.py'])
    native=probe.load_native(job,read(QUAL)['native_signature']['modules'])
    contract=read(FROZEN/CONTRACT);mechanics=read(out/'cpu_proof/mechanics.json')
    request=native.task_request(types.SimpleNamespace(instruction_mode='described',number=314),contract,native.SKILLS,spec=mechanics['scene'],profile=public)
    require(request['profile_memory_context']==public and request['source_conditioning_instruction']==public['personalized_instruction'],'Native request builder discarded/replaced new profile')
    write(out/'cpu_actor_request.json',request)
    plan=dict(schema='wlasl314_persona_pilot.v1',clip_id=314,status='FROZEN_READY',selection_basis='Sole WLASL original-criterion source with complete qualified native task; fixed314, no selection by observed success',
        source_condition=contract['source_condition'],producer=str(FROZEN),producer_commit=COMMIT,
        backend='codex',model='gpt-6-astra',reasoning_effort='medium',max_model_calls=6,identity_retries=0,
        private_criteria=artifact(out/'criteria.private.json'),calibration=artifact(out/'calibration.private.json'),
        qualification=artifact(QUAL),public_input=artifact(out/'policy_input.json'),readiness=artifact(ready),raw_auditor=artifact(auditor),
        score_modules=modules,actual_command=command(cases,out/'actual'),actual_cwd=str(FROZEN),actual_directory=str(out/'actual'/TRIAL),
        shared_lock=proof['shared_lock'],active_timeout_s=1900,scope=SCOPE,
        old_task_persona_result_preserved=dict(task=True,persona=False,source=str(OLD/'summary.json')),
        prospective_task_success=None,prospective_persona_constraints_pass=None,
        new_model_calls=0,new_simulations=0,inputs=[])
    plan['inputs']=[artifact(p)for p in [Path(__file__),CRITERIA,CALIBRATION,QUAL,FUTURE/'policy_input.json',FUTURE/'history_observations.json',
        out/'policy_input.json',out/'history_observations.json',out/'criteria.private.json',out/'calibration.private.json',cases,helper,auditor,ready,out/'cpu_actor_request.json']]+list(modules.values())
    check_plan(plan);write(out/'plan.json',plan)
    return dict(status=plan['status'],plan=artifact(out/'plan.json'),command=plan['actual_command'])

def execute(path):
    path=Path(path).resolve();plan=read(path);check_plan(plan);out=path.parent
    require(not(out/'actual').exists() and not(out/'launch.json').exists(),'Exactly one fresh attempt; no retries')
    log=out/'actual_batch.log'
    with log.open('x')as stream:
        proc=subprocess.Popen(plan['actual_command'],cwd=plan['actual_cwd'],env=environment(),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(status='LAUNCHED_ONCE',pid=proc.pid,launched_at=datetime.now(timezone.utc).isoformat(),plan=artifact(path),command=plan['actual_command'],cwd=plan['actual_cwd'],log=str(log),max_calls=6,identity_retries=0,shared_lock=plan['shared_lock'],scope=SCOPE)
    write(out/'launch.json',receipt);return receipt

def check_requests(folder,public):
    paths=sorted(Path(folder).glob('spool/*/requests/*.json'));require(1<=len(paths)<=6,'Bad actual request count')
    refs=[]
    for p in paths:
        r=read(p);require(r['expected_model']=='gpt-6-astra' and r['expected_reasoning_effort']=='medium','Actual provider differs')
        require(r['task']['profile_memory_context']==public,'Actual request did not consume exact new history profile')
        require(r['task']['source_conditioning_instruction']==public['personalized_instruction'],'Actual source instruction differs')
        refs.append(artifact(p))
    return refs

def persona_verdict(checks,task_success):
    require(checks and all(c['status']in('PASS','FAIL')for c in checks),'Unmeasurable persona feature')
    persona=all(c['status']=='PASS'for c in checks)
    return persona,bool(task_success and persona)

def score(path):
    path=Path(path).resolve();plan=read(path);check_plan(plan);out=path.parent/'score';require(not out.exists(),'Fresh versioned score required');out.mkdir()
    trial=Path(plan['actual_directory']);run=read(trial/'run.json');require(run['status']=='COMPLETED' and run['valid_executions']==1,'Only completed valid trial can be scored')
    run_logged([str(PYTHON),'-B',plan['raw_auditor']['path'],'--run',str(trial),'--out',str(out/'raw_recheck'),
                '--qualification',str(QUAL),'--qualification-sha256',QUAL_SHA],out/'raw_recheck.log',timeout=300)
    audit=read(out/'raw_recheck/audit.json');require(audit['status']=='RAW_RECHECK_PASS' and all(audit['checks'].values()),'Independent raw task audit failed')
    folder=trial/'sign';public=read(plan['public_input']['path']);requests=check_requests(folder,public)
    m=load_score(plan);inputs=m.Inputs()
    inputs.bind(trial/'run.json',audit['run_sha256'])
    for rel,value in audit['metadata_sha256'].items():inputs.bind(folder/rel,value)
    for p,value in audit['inference_evidence_sha256'].items():inputs.bind(p,value)
    criteria=inputs.read(plan['private_criteria']['path'],plan['private_criteria']['sha256'])
    cal=inputs.read(plan['calibration']['path'],plan['calibration']['sha256'])
    for p,value in cal['input_hashes'].items():inputs.bind(p,value)
    protocol=inputs.read(folder/'protocol.json');sig,_=m.signature(protocol,inputs,folder/'job')
    require(sig==cal['native_signature'],'Persona reference/actual native signature differs')
    scene=inputs.read(folder/'episode/scene.json');require(m.digest(m.canonical_scene(scene))==cal['scene_sha256'],'Persona measured scene differs')
    trace=inputs.read(folder/'episode/trace.json');events=inputs.read(folder/'episode/autonomous_events.json')
    window=m.native_window(trace,events);features=m.measured_features(folder/'episode',trace,window)
    result=m.original.score(criteria,folder/'episode',{'metrics':{'ready_s':window['start_s']}},run['task_success'])
    require(all(abs(c['measured']-features['right'][c['feature']])<1e-12 for c in result['checks']),'Frozen feature/scorer discrepancy')
    persona,joint=persona_verdict(result['checks'],run['task_success']);inputs.verify();check_plan(plan)
    archive=read(trial/'archive.json')
    report=dict(schema='wlasl314_source_persona_pilot_result.v1',status='SCORED',clip_id=314,source_condition=plan['source_condition'],
        criteria_mode='PROSPECTIVE_USE_OF_FROZEN_DEVELOPMENT_ADAPTER',task_success=run['task_success'],
        persona_constraints_pass=persona,joint_task_persona_success=joint,physical_quality=audit['physical_quality'],
        persona_checks=result['checks'],raw_persona_score=result,window=window,measured_features=features,
        model_calls=audit['model_calls'],accepted_model_decisions=audit['accepted_model_decisions'],action_count=len(events),
        raw_frames=len(trace),actual_model='gpt-6-astra',actual_reasoning_effort='medium',public_input=plan['public_input'],
        actual_request_context_exact=True,request_artifacts=requests,source_run=artifact(trial/'run.json'),
        original_persona_criterion_status='BLOCKED_UNCHANGED',old_results_modified=False,
        plan=artifact(path),private_criteria=plan['private_criteria'],calibration=plan['calibration'],task_raw_audit=artifact(out/'raw_recheck/audit.json'),
        original_archive_receipt=artifact(trial/'archive.json'),archive_status=archive.get('status'),input_hashes=inputs.hashes,
        replays=0,extra_model_calls_by_scoring=0,scope=SCOPE)
    write(out/'result.json',report);return {k:report[k]for k in ('status','task_success','persona_constraints_pass','joint_task_persona_success','physical_quality','model_calls','action_count')}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','execute','score']);p.add_argument('--out',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.stage=='prepare':require(a.out is not None,'--out required');r=prepare(a.out)
    else:require(a.plan is not None,'--plan required');r=execute(a.plan)if a.stage=='execute'else score(a.plan)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
