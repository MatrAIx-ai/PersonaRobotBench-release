#!/usr/bin/env python3
"""Prospective ActionSense20 source-history experiment, with immutable native runs.

prepare freezes all source-only rules; preflight exercises the qualified native
producer; execute makes one real Codex Astra-medium episode; score reads measured
actions only. Native task/physical criteria and all historical runs stay intact.
"""
from __future__ import annotations
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from actionsense_persona_pilot import low_motion_fraction, bounds, judge
from v2d_profile_handoff import load_public_handoff
from persona_bridge.memory import validate_user_evidence
from persona_bridge.profiles import normalize_profile

STAGING = Path('/home/haichao/code/persona_pilot_staging')
RUNTIME = Path('/home/haichao/code/PersonaRobotBench')
PYTHON = RUNTIME/'.venv-isaac6-v2d/bin/python'
SNAPSHOT = ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv'
IDS = (101,103,106,108,111,121,123,126,128,131,133,161,163,166,168,171,173,181,183,186)
ALPHAS = (.05,.1,.2)
SCOPE = 'PROSPECTIVE_DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY'

def require(ok, message):
    if not ok: raise ValueError(message)

def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def artifact(path): return dict(path=str(Path(path).resolve()),sha256=sha(path))
def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def environment():
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    return env

def worktrees():
    raw=subprocess.check_output(['git','worktree','list','--porcelain'],cwd=ROOT,text=True)
    result={}
    for block in raw.strip().split('\n\n'):
        lines=block.splitlines();p=lines[0].removeprefix('worktree ')
        h=next(s.removeprefix('HEAD ') for s in lines if s.startswith('HEAD '));result[h]=p
    return result

def verify(plan):
    for item in plan['inputs']:
        require(sha(item['path'])==item['sha256'],'Frozen input changed: '+item['path'])
    producer=Path(plan['producer'])
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=producer,text=True).strip()==plan['producer_commit'],'Native producer commit changed')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=producer,text=True),'Native producer dirty')

def prepare(out, review):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    ledger={x['sample_id']:x['number'] for x in read(ROOT/'motion_player/index.json')['samples'] if x['dataset']=='actionsense'}
    rows={int(r['clip_id']):r for r in csv.DictReader(SNAPSHOT.open())}
    source={ledger[x['sample_id']]:x for x in read(ROOT/'manifests/actionsense.json')['samples']}
    eligible=sorted(n for n,s in source.items() if s['action'].startswith('Peel ') and rows[n]['valid']=='True' and rows[n]['physical']=='True')
    require(tuple(eligible[:20])==IDS,'Declared deterministic cohort changed')
    protocol=dict(schema='actionsense.persona20.protocol/1',scope=SCOPE,clip_ids=list(IDS),
        selection='First20 source IDs among qualified valid+physical-PASS peeling executions in the frozen prior snapshot; earlier outcomes known, no selection on current persona/model results.',
        qualified_remaining_ids=eligible[20:],query_motion_used=False,
        source_support='All three same-user other-vegetable peeling clips; query action excluded, four users; not chronological history.',
        primary_alpha=.1,diagnostic_alphas=list(ALPHAS),detector='speed < alpha * own-window p95 speed; 30Hz derived sampling, three-point smoothing',
        source_window='Entire released middle-eight-second crop, right hand (Xsens10) minus pelvis (Xsens0).',
        source_role='Assistant visual review at2s and5s for all24 source clips: right hand operates red peeler, left supports vegetable; not an inferred demographic attribute or dataset annotation.',
        robot_role='Measured physically mounted left-palm peeler origin; operating-tool role mapping, not anatomical handedness matching.',
        robot_window='First executed peel_strip start through last peel_strip end; includes complete align/contact/retract and all interior holds/observations; no successful-prefix selection.',
        interval='Exact min/max of three other-action source support values; no fit to model outcomes.',
        model='gpt-6-astra',reasoning_effort='medium',backend='codex',new_episodes_per_clip=1,max_calls_per_episode=15,
        controls='Qualified native food geometry, primitives and original task/physical checkers unchanged; authored A condition reported separately.',
        limitations=['Three same-session support clips do not establish a stable personal preference.',
          'Cucumber/potato shape, crop timing and task context can alter pacing.',
          'Human hand and fixed-base mounted robot tool are approximate role-mapped landmarks.',
          'Native primitive settling/retraction can dominate pacing; holds and speed_scale are policy controls but cannot guarantee every source envelope is attainable.',
          'Development history-consistency score, not human-validated preference recognition or causal personalization evidence.',
          'Twenty queries reuse eight user/action support sets; do not treat them as twenty independent people.'],
        original_actions_changed=False,original_task_criteria_changed=False)
    write(out/'protocol.json',protocol)
    review=Path(review)
    for u in ('S00','S02','S04','S05'):
        shutil.copyfile(review/(u+'.jpg'),out/(u+'_source_role_review.jpg'))
    trees=worktrees();index=[]
    for n in IDS:
        folder=out/f'clip{n}';folder.mkdir();query=source[n]
        supports=[(k,s) for k,s in source.items() if s['user_id']==query['user_id'] and s['action'].startswith('Peel ') and s['action']!=query['action']]
        require(len(supports)==3 and n not in [k for k,s in supports],'Bad independent support')
        features=[];inputs=[artifact(__file__),artifact(ROOT/'scripts/actionsense_persona_pilot.py'),artifact(out/'protocol.json'),artifact(SNAPSHOT),artifact(ROOT/'manifests/actionsense.json'),artifact(ROOT/'motion_player/index.json'),artifact(out/(query['user_id']+'_source_role_review.jpg'))]
        for k,s in supports:
            motion=STAGING/s['files']['motion'];video=STAGING/s['files']['video']
            require(sha(motion)==s['provenance']['xsens']['sha256'] and sha(video)==s['provenance']['sha256'],'Human source changed')
            with np.load(motion,allow_pickle=False) as z:
                t,j=z['timestamps'],z['joints'];require(j.shape==(len(t),23,3),'Bad Xsens topology')
                require(s['provenance']['xsens']['right_hand_index']==10,'Wrong right-hand mapping')
                measured={str(a):low_motion_fraction(t,j[:,10]-j[:,0],a) for a in ALPHAS}
            features.append(dict(clip_id=k,sample_id=s['sample_id'],user_id=s['user_id'],action=s['action'],measurements=measured,motion=artifact(motion),video=artifact(video)))
            inputs.extend((artifact(motion),artifact(video)))
        template=ROOT/f'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip{n}/public_input.json'
        public=copy.deepcopy(read(template));inputs.append(artifact(template))
        require(len(public['user_evidence']['profile'])==37,'Expected released per-subject survey/body evidence')
        descriptions=[dict(source_id=f['sample_id'],semantic_action=f['action'],low_motion_fraction=f['measurements']['0.1']['value'],
          definition='Time share below 10% of this crop\'s own95th-percentile right-hand-relative-pelvis speed,30Hz measurement') for f in features]
        public['personalized_instruction']+='\nIndependent measured peeling history for this user: '+json.dumps(descriptions)+'. These descriptive observations summarize pauses within the supplied human work crops; they are not a command to copy a trajectory or a statement of stable preference. Consider this history when choosing assistance pacing, with the different vegetable/tool/body and controller constraints in mind.'
        public['unknowns']=list(dict.fromkeys(public.get('unknowns',[])+protocol['limitations']))
        for f,d in zip(features,descriptions):
            public['user_evidence']['memories'].append(dict(evidence_id='measured-peeling-'+f['sample_id'],user_id='actionsense:'+query['user_id'],event=json.dumps(d),source_kind='verified_user_record',source_ref='sha256:'+f['motion']['sha256'],task_scope='dataset:actionsense',event_time=None))
        write(folder/'public_input.json',public);load_public_handoff(folder/'public_input.json',n,ROOT)
        validate_user_evidence(public['user_evidence']);normalize_profile(public['profile'])
        criterion=dict(schema='actionsense.persona20.criterion/1',scope=SCOPE,clip_id=n,binding=public['binding'],feature='low_motion_fraction',primary_alpha=.1,intervals={str(a):bounds(features,a) for a in ALPHAS},support=features,protocol=artifact(out/'protocol.json'))
        write(folder/'criterion.private.json',criterion)
        old=Path(rows[n]['report']);require(sha(old)==rows[n]['run_sha256'],'Historical run changed')
        old_protocol=read(old.parent/'protocol.json');commit=old_protocol['git']['commit'];producer=Path(trees[commit])
        case=read(old.parent/'condition_receipt.json')['case'];case.update(name=f'clip{n}_source_history_persona20',profile_handoff=str(folder/'public_input.json'))
        write(folder/'cases.json',dict(cases=[case]))
        inputs += [artifact(old),artifact(old.parent/'protocol.json'),artifact(old.parent/'job/prepared.json'),artifact(case['controls_manifest']),artifact(folder/'public_input.json'),artifact(folder/'criterion.private.json'),artifact(folder/'cases.json')]
        runtime_out=STAGING/'validation_runs/actionsense_persona20_20261114'/out.name/f'clip{n}'
        plan=dict(schema='actionsense.persona20.plan/1',clip_id=n,producer=str(producer),producer_commit=commit,old_run=str(old),
          private_criterion=str(folder/'criterion.private.json'),public_input=str(folder/'public_input.json'),cases=str(folder/'cases.json'),
          prepared_run=str(runtime_out/'prepare'/('001_'+case['name'])),actual_run=str(runtime_out/'actual'/('001_'+case['name'])),
          shared_lock=str(RUNTIME/'outputs/scale100/isaac_queue.lock'),max_model_calls=15,automatic_retries=False,inputs=inputs)
        verify(plan);write(folder/'plan.json',plan)
        index.append(dict(clip_id=n,user_id=query['user_id'],semantic_action=query['action'],support_ids=[f['clip_id'] for f in features],plan=str(folder/'plan.json'),interval=criterion['intervals']['0.1'],status='CRITERION_FROZEN_NOT_RUN',task_success=None,persona_constraints_pass=None))
    write(out/'selection.json',dict(protocol=artifact(out/'protocol.json'),cases=index))
    return dict(status='20_SOURCE_CONTRACTS_FROZEN',count=len(index),out=str(out))

def command(plan, prepare=False):
    folder=Path(plan['cases']).parent
    target=Path(plan['prepared_run'] if prepare else plan['actual_run']).parent
    cmd=[str(PYTHON),'-B','scripts/persona_run/batch.py','--cases',plan['cases'],'--output-root',str(target),
      '--backend','codex','--api-id','codex','--model','gpt-6-astra','--reasoning-effort','medium','--staging-root',str(STAGING),'--runtime-root',str(RUNTIME),
      '--no-render','--timeout','1900','--archive-root',str(target.parent/'archives'),'--archive-max-file-mib','512','--archive-max-decoded-mib','512']
    if prepare:cmd.append('--prepare-only')
    return cmd

def preflight(path):
    plan=read(path);verify(plan);out=Path(path).parent
    with (out/'prepare.log').open('x') as f:
        proc=subprocess.run(command(plan,True),cwd=plan['producer'],env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=600)
    require(proc.returncode==0,'Native prepare failed; see prepare.log')
    trial=Path(plan['prepared_run']);report=read(trial/'run.json')
    require(report['status']=='PREPARED','Native preparation blocked')
    old=read(Path(plan['old_run']).parent/'job/prepared.json');new=read(trial/'job/prepared.json')
    for k in ('clip_id','source_sample','persona','component_implementation','embodiment','simulation_command','native_food_qualification'):
        require(old[k]==new[k],'Qualified native field changed: '+k)
    checked={}
    for rel,h in old['source_files'].items():
        if rel=='profile_policy_input.json' or rel.startswith('profile_binding/'):continue
        require(new['source_files'].get(rel)==h and sha(trial/'job'/rel)==h,'Qualified source/module changed: '+rel)
        checked[rel]=h
    require(read(trial/'job/profile_policy_input.json')==read(plan['public_input']),'Prepared context differs')
    receipt=dict(status='PREPARED_QUALIFIED_BYTES_UNCHANGED',plan=artifact(path),run=artifact(trial/'run.json'),checked_native_files=checked,task_criteria_changed=False,new_model_calls=0)
    write(out/'preflight.json',receipt);return dict(status=receipt['status'],clip_id=plan['clip_id'],files=len(checked))

def execute(path):
    plan=read(path);verify(plan);out=Path(path).parent;proof=read(out/'preflight.json')
    require(proof['plan']==artifact(path),'Wrong preparation proof')
    require(not Path(plan['actual_run']).parent.exists() and not(out/'launch.json').exists(),'One fresh attempt only')
    with (out/'actual.log').open('x') as f:
        proc=subprocess.Popen(command(plan),cwd=plan['producer'],env=environment(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(status='LAUNCHED_ONCE',clip_id=plan['clip_id'],pid=proc.pid,at=datetime.now(timezone.utc).isoformat(),command=command(plan),cwd=plan['producer'],plan=artifact(path),shared_lock=plan['shared_lock'],max_model_calls=15)
    write(out/'launch.json',receipt);return receipt

def measured_work(trace,events):
    work=[e for e in events if e.get('action',{}).get('skill')=='peel_strip']
    require(work,'No executed peeling work; persona is unmeasurable')
    start=min(e['start_s'] for e in work);end=max(e['end_s'] for e in work)
    frames=[f for f in trace if start<=f['t']<=end]
    t=np.array([f['t'] for f in frames]);xyz=np.array([f['native_tool_position_m'] for f in frames])
    return t,xyz,dict(start_s=start,end_s=end,frames=len(frames),interior_frames_removed=0,executed_peel_actions=len(work))

def score(path):
    plan=read(path);verify(plan);out=Path(path).parent;trial=Path(plan['actual_run']);run=read(trial/'run.json')
    require(run.get('status')=='COMPLETED' and run.get('valid_executions')==1,'Only completed real model executions can be scored')
    public=read(plan['public_input']);requests=sorted((trial/'job').glob('spool/*/requests/*.json'))
    require(1<=len(requests)<=15,'Wrong model-call count')
    for request in requests:
        r=read(request);require(r['expected_model']=='gpt-6-astra' and r['expected_reasoning_effort']=='medium','Wrong actual model')
        require(r['task'].get('profile_memory_context')==public,'Actual request missing frozen source history')
    integrity=read(trial/'execution_integrity.json');require(integrity['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE','Model/actions integrity failed')
    ev=trial/'job/evidence';trace=read(ev/'trace.json');events=read(ev/'execution_events.json');criterion=read(plan['private_criterion'])
    try:
        t,xyz,window=measured_work(trace,events)
        checks={str(a):dict(**low_motion_fraction(t,xyz,a),**criterion['intervals'][str(a)]) for a in ALPHAS}
        for a,c in checks.items():c['passed']=judge(c['value'],c)
        persona=checks['0.1']['passed'];reason=None
    except ValueError as exc:checks={};window=None;persona=None;reason=str(exc)
    result=dict(schema='actionsense.persona20.result/1',scope=SCOPE,clip_id=plan['clip_id'],user_id=public['binding']['user_id'],
      task_success=run['task_success'],persona_constraints_pass=persona,joint_task_persona_success=bool(run['task_success'] and persona) if persona is not None else None,
      physical_quality=run.get('physical_quality'),valid_executions=1,measured_persona_executions=int(persona is not None),
      status='SCORED' if persona is not None else 'PERSONA_UNMEASURABLE',reason=reason,checks=checks,window=window,
      model='gpt-6-astra',reasoning_effort='medium',model_calls=len(requests),executed_actions=len(events),new_executions=1,
      actual_request_context_exact=True,original_results_changed=False,original_task_criteria_changed=False,
      source_run=artifact(trial/'run.json'),criterion=artifact(plan['private_criterion']),plan=artifact(path),
      evidence=[artifact(p) for p in [ev/'trace.json',ev/'execution_events.json',trial/'execution_integrity.json',*requests]],
      archive=read(trial/'archive.json') if (trial/'archive.json').exists() else None)
    write(out/'persona_result.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','preflight','execute','score']);p.add_argument('--out',type=Path);p.add_argument('--review',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.mode=='prepare':
        if a.out is None or a.review is None:p.error('prepare requires --out and --review')
        result=prepare(a.out,a.review)
    else:
        if a.plan is None:p.error('--plan required')
        result=globals()[a.mode](a.plan)
    print(json.dumps(result,indent=2,allow_nan=False))
