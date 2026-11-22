"""Prospective WLASL source-history cohort; immutable native contracts, separate metrics.

No score-dependent candidate selection, threshold fitting, or model retry. The
source intervals are derived from the frozen user4 evidence, excluding the
target action. Native reference windows are explicitly development calibration.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from datetime import datetime, timezone

ROOT=Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
FROZEN=Path('/home/haichao/code/PersonaRobotBench-heavy6-astra-validation-20261113')
COMMIT='79a51979912287f4d30ce2cd5276bce867962c1d'
PYTHON=Path('/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python')
RUNTIME=Path('/home/haichao/code/PersonaRobotBench')
STAGING=Path('/home/haichao/code/persona_pilot_staging')
LOCK=RUNTIME/'outputs/scale100/isaac_queue.lock'
PILOT=ROOT/'results/v2d_persona_pilot/wlasl314_20261114_attempt01/persona'
BASE_CRITERIA=PILOT/'criteria.private.json'
BASE_SHA='49664d0b7cd57b9fea00721ffc19c5a21e55f2c7d3ebcdafc90f6c5aead8e263'
MODULES=('components_sign_humanoid_kinematics.py','components_sign_humanoid_scene.py','components_sign_humanoid_metrics.py','components_sign_humanoid.py')
SCORE_MODULES=('v2d_source_motion_features','v2d_robot_motion_features','v2d_persona_validity','v2d_persona_contract','rescore_saved_sign_persona')
MECHANICS=('family','form','hands','hand_contact','criteria','control_placement','scene','controls_required')
SCOPE='PROSPECTIVE_DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY: no original-persona promotion, identity proof, complete ASL recognition or causal conditioning claim.'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def artifact(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def load(p,name,expected=None):
    raw=Path(p).read_bytes()
    if expected:require(hashlib.sha256(raw).hexdigest()==expected,'Changed executed source: '+str(p))
    m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m;exec(compile(raw,str(p),'exec'),m.__dict__);return m
def score_module():
    for n in SCORE_MODULES:load(PILOT/'score_modules'/f'{n}.py',n)
    return sys.modules['rescore_saved_sign_persona']
def environment():
    e=os.environ.copy();e.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PRB_ISAAC_LOCK=str(LOCK));return e
def logged(cmd,log,cwd=FROZEN,timeout=600):
    with Path(log).open('x')as f:r=subprocess.run(cmd,cwd=cwd,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    require(r.returncode==0,'Command failed, retained '+str(log))
def frozen():
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=FROZEN,text=True).strip()==COMMIT,'Changed frozen commit')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=FROZEN,text=True),'Dirty frozen producer')
def mechanics(c):return {k:c.get(k)for k in MECHANICS}

def source_rules(public):
    """Original admitted evidence, with the entire query action excluded."""
    import numpy as np
    require(sha(BASE_CRITERIA)==BASE_SHA,'Original user evidence changed')
    require(public['binding']['source_dataset']=='wlasl' and public['binding']['user_id']=='4','No admitted original WLASL history for this user')
    supports={x['support_id']:x for x in public['support']};rules=[]
    for rule in read(BASE_CRITERIA)['constraints']:
        r=copy.deepcopy(rule);ev=[x for x in r['evidence'] if x['action']!=public['semantic_action'] and x['sample_id'] in supports]
        require(len(ev)>=6 and len({x['action']for x in ev})>=3,'Insufficient action-excluded comparable support')
        for x in ev:
            require(supports[x['sample_id']]['user_id']=='4' and supports[x['sample_id']]['semantic_action']==x['action'],'Foreign history')
            require(abs(x['ratio']-x['value']/x['baseline'])<1e-12,'Changed original source ratio')
        r.update(evidence=ev,minimum=float(np.percentile([x['ratio']for x in ev],10)),maximum=float(np.percentile([x['ratio']for x in ev],90)))
        r.pop('neutral_value');r['applicability']='New prospective development adapter; original reliability gates and original evidence unchanged, query action excluded.'
        rules.append(r)
    return rules

def public_with_history(public,rules):
    import numpy as np
    p=copy.deepcopy(public)
    p['user_evidence']['memories']=[x for x in p['user_evidence']['memories']if not x['evidence_id'].startswith('observed-history-')]
    # Rebuild descriptive paragraphs, never carry old quantitative directives.
    descriptions={'lateral_range':'right wrist lateral excursion in the body frontal plane','frontal_path':'right wrist cumulative path in the body frontal plane (left/right plus up/down, excluding depth)'}
    paras=[f"Task: {p['semantic_action']}.",'Task wording is templated from the released action label, not dataset-verbatim.',
      'Released participant: WLASL user 4. No released demographic, dominant-hand or preference facts are available.',
      f"Other-action source history: {len(p['support'])} released recordings. Chronological precedence is not established."]
    observations=[]
    for r in rules:
        obs=dict(feature=r['feature'],description=descriptions[r['feature']],observed_median_ratio=float(np.median([x['ratio']for x in r['evidence']])),units='dimensionless ratio',source_wrist='right',support_ids=[x['sample_id']for x in r['evidence']],independent_recordings=len(r['evidence']),comparison='Each recording divided by the median of other-user recordings of the same action and provider; monocular MHR estimates, not official 3D measurement')
        observations.append(obs)
        p['user_evidence']['memories'].append(dict(evidence_id='observed-history-'+r['feature'],event='Descriptive historical observation: '+json.dumps(obs,ensure_ascii=False),source_kind='verified_user_record',source_ref='sha256:'+BASE_SHA,task_scope='other-action released source history',event_time=None,user_id='wlasl:4'))
        paras.append(f"Across {len(r['evidence'])} other-action recordings, the median historical ratio for {descriptions[r['feature']]} was {obs['observed_median_ratio']:.9g}, normalized to other-user recordings on each same action/provider.")
    paras.append('These are descriptive history observations, not requested numeric targets or unique identity claims. Different tasks and embodiments can require different motion.')
    p['personalized_instruction']='\n\n'.join(paras)+'\n'
    forbidden={'minimum','maximum','neutral_value','criteria_path','target'}
    def walk(v):
        if isinstance(v,dict):
            require(not forbidden.intersection(v),'Private criterion in public input')
            for x in v.values():walk(x)
        elif isinstance(v,list):
            for x in v:walk(x)
    walk(p)
    sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    validate_user_evidence(p['user_evidence']);normalize_profile(p['profile'])
    return p,observations

def catalog(out):
    frozen();out=Path(out).resolve();require(not out.exists(),'Fresh catalog required');out.mkdir(parents=True)
    sys.path.insert(0,str(FROZEN))
    from persona_bridge.v2d_registry import sign_contracts,choose_sign_contract
    idx=read(FROZEN/'motion_player/index.json')['samples'];manifest={x['sample_id']:x for x in read(FROZEN/'manifests/wlasl.json')['samples']};contracts=sign_contracts(FROZEN)
    rows=[]
    for i in range(301,401):
        public=read(ROOT/f'reports/v2d_criteria_prompt_completion_20261114/history/run06/clip{i}/policy_input.json');e=next(x for x in idx if x['number']==i);source=manifest[e['sample_id']]
        row=dict(clip_id=i,sample_id=e['sample_id'],user_id=str(source['user_id']),action=source['action'],status='BLOCKED',reason=None)
        try:
            rules=source_rules(public);contract=choose_sign_contract(e,source,contracts)
            if contract is None:
                choices=list((FROZEN/'configs/tasks/development').glob(f'*clip{i}.json'))
                choices=[p for p in choices if read(p).get('source_condition',{}).get('sample_id')==e['sample_id']]
                require(len(choices)==1,'No exact frozen native contract');contract=choices[0]
            c=read(contract);require(c['source_condition']['sample_id']==e['sample_id'],'Foreign contract')
            p,observed=public_with_history(public,rules)
            d=out/f'clip{i}';write(d/'policy_input.json',p);write(d/'source_rules.json',rules);write(d/'history_observations.json',observed)
            row.update(status='SOURCE_ELIGIBLE_NATIVE_CONTRACT_PRESENT',contract=artifact(contract),family=c.get('family','yes'),mechanics_sha256=digest(mechanics(c)),public_input=artifact(d/'policy_input.json'),source_rules=artifact(d/'source_rules.json'),support_records=len(p['support']),quantitative_supports=len(rules[0]['evidence']),original_controls_required=c['controls_required'])
        except (ValueError,KeyError)as exc:row['reason']=str(exc)
        rows.append(row)
    eligible=[r['clip_id']for r in rows if r['status'].startswith('SOURCE_ELIGIBLE')]
    result=dict(schema='wlasl_persona20.source_inventory.v1',rows=rows,eligible_ids=eligible,selection_order='Ascending clip ID among source-eligible exact native contracts; final admission also requires frozen compatible neutral reference. Never inspect model outcomes for selection.',reused_pilot314=True,original_source_evidence=artifact(BASE_CRITERIA),source_manifest=artifact(FROZEN/'manifests/wlasl.json'),new_models=0,new_simulations=0)
    write(out/'catalog.json',result);return result

def native_for(protocol,job):
    sys.path[:0]=[str(job/'scripts'),str(job),str(FROZEN)]
    for name in MODULES:
        stem=Path(name).stem;sys.modules.pop(stem,None)
    probe=load(job/'scripts/sign_cry_equivalence_probe.py','_wlasl20_probe',protocol['frozen_source_hashes']['scripts/sign_cry_equivalence_probe.py'])
    return probe.load_native(job,{n:protocol['frozen_source_hashes']['scripts/'+n]for n in MODULES})

def rebuild(native,c,protocol,out,names=None):
    import numpy as np
    from pxr import Usd
    from components_sign_humanoid_kinematics import joint_graph,HandModel
    spec=native.build_scene(out/'initial.usda',hand_asset=protocol['external_hand_asset']['path'],g1_asset=protocol['robot_body_asset']['path'],two_hands=c.get('hands') in ('mirrored','two'),face_visor=c.get('scene',{}).get('face_visor'),extra_sites=c.get('scene',{}).get('extra_sites'))
    graph=joint_graph(Usd.Stage.Open(str(out/'initial.usda')),spec['links']['pelvis']);names=names or list(graph['limits'])
    require(set(names)==set(graph['limits']),'Joint set mismatch')
    def forbidden(*args):raise AssertionError('CPU inspection cannot step physics')
    env=native.SignHumanoidEnvironment(names,lambda:np.zeros(len(names)),forbidden,forbidden,spec,HandModel(graph,spec['links']),c,out,spec['physics_hz'])
    return spec,graph,env

def verify_protocol(folder):
    p=read(folder/'protocol.json');job=folder/'job';captured={}
    for rel,h in p['frozen_source_hashes'].items():require(sha(job/rel)==h,'Changed frozen input '+rel);captured[str(job/rel)]=h
    for rel,h in p.get('linked_input_code_hashes',{}).items():require(sha(Path(p['source_root'])/rel)==h,'Changed linked source');captured[str(Path(p['source_root'])/rel)]=h
    for key in ('external_hand_asset','robot_body_asset'):
        a=p[key];require(sha(a['path'])==a['entrypoint_sha256'],'Changed asset entrypoint');captured[a['path']]=a['entrypoint_sha256']
        for rel,h in a['directory_file_hashes'].items():require(sha(Path(a['directory'])/rel)==h,'Changed asset');captured[str(Path(a['directory'])/rel)]=h
    c=read(job/'configs/tasks'/Path(p['contract_source_path']).name)
    source=next(x for x in read(job/'manifests/wlasl.json')['samples']if x['sample_id']==p['source_sample']['sample_id'])
    identity=dict(dataset='wlasl',sample_id=source['sample_id'],user_id=str(source['user_id']),semantic_action=source['action'],variation_id=source['provenance']['source_record']['variation_id'])
    require(c['source_condition']==identity,'Source mismatch');require(sha(job/'configs/tasks'/Path(p['contract_source_path']).name)==p['contract_sha256'],'Contract hash mismatch')
    return p,c,captured

def scorer(native,c):
    # Read the actual frozen producer selector instead of maintaining another map.
    tree=ast.parse(Path(native.__file__).read_text())
    nodes=[x for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name)and t.id=='scorer'for t in x.targets)]
    require(len(nodes)==1,'Ambiguous native score selector')
    ns=dict(native.__dict__,c=c);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),native.__file__,'exec'),ns)
    return ns['scorer']

def raw_audit(folder,out):
    folder=Path(folder).resolve();out=Path(out).resolve();require(not out.exists(),'Fresh audit required');out.mkdir(parents=True)
    p,c,hashes=verify_protocol(folder);job=folder/'job';v=read(folder/'episode/verification.json');e=read(folder/'execution.json')
    for n in ['protocol.json','execution.json','episode/verification.json','episode/trace.json','episode/scene.json','episode/measurements.json','episode/autonomous_events.json']:hashes[str(folder/n)]=sha(folder/n)
    native=native_for(p,job);spec,graph,env=rebuild(native,c,p,out,v['joint_names'])
    norm=lambda x:json.loads(json.dumps(x,allow_nan=False))
    trace=read(folder/'episode/trace.json');events=read(folder/'episode/autonomous_events.json');rows=norm([native.measurements(x,spec)for x in trace if x['phase']!='initial_settle']);checked=norm(scorer(native,c)(rows,c['criteria'],v['joint_limits_rad']))
    require(norm(spec)==read(folder/'episode/scene.json'),'Scene differs');require(rows==read(folder/'episode/measurements.json'),'Measured raw mismatch');require(checked==v['scoring'],'Original scorer mismatch')
    require([list(graph['limits'][n])for n in v['joint_names']]==v['joint_limits_rad'],'Joint limits differ')
    require(v['source_condition']==c['source_condition'] and v['clip_id']==p['clip_id'] and v['contract_sha256']==p['contract_sha256'],'Verification source differs')
    require(e['driver_exit']==0 and not e['cleanup_errors'] and all(x['intact']for x in e['input_integrity'].values()),'Unhealthy original execution')
    if p['mode']!='astra':
        require([x['action']for x in events]==norm(env.controls[p['mode']]),'Original control action sequence differs')
        require(all(x['result']['status']=='success'for x in events),'Incomplete original control actions')
        require(e['model_requested']is False and p['max_model_requests']==0,'Control invoked model')
        calls=0
    else:
        require(e['broker_exit']==0,'Broker failure')
        # Compile producer-pinned auditor; its dependency closure was verified above.
        a=load(job/'scripts/audit_component_inference.py','_wlasl20_inference',p['frozen_source_hashes']['scripts/audit_component_inference.py'])
        inf=a.audit(folder/'episode/verification.json',folder/'episode/autonomous_events.json',folder/'spool',folder/'inference');require(inf['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE','Inference audit failed')
        calls=inf['model_calls'];hashes.update(inf['evidence_sha256']);require(1<=calls<=6,'Unexpected model budget')
    for path,h in hashes.items():require(sha(path)==h,'Input changed during audit')
    result=dict(status='RAW_RECHECK_PASS',clip_id=p['clip_id'],source_condition=c['source_condition'],task_success=checked['outcome']=='PASS',physical_quality=checked['physical_checks_pass'],model_calls=calls,actions=len(events),scoring=checked,input_hashes=hashes,mechanics=mechanics(c),new_simulations=0)
    write(out/'audit.json',result);return result

def calibrate(folder,out,qualification=None):
    folder=Path(folder).resolve();out=Path(out).resolve();require(not out.exists(),'Fresh calibration required');out.mkdir(parents=True)
    qualified_hashes={}
    if qualification:
        q=read(qualification);controls=q['controls']
        require(q['status']=='QUALIFIED_COMPLETE_ORIGINAL_TASK_CONTROLS' and len(controls)==q['control_count'] and {x['mode']:x['original_expected_task']for x in controls}==q['original_controls_required'],'Incomplete original qualification')
        require(all(x['physical_success']and all(x['checks'].values())for x in controls),'Invalid matched original suite')
        positive=next(x for x in controls if x['mode']=='positive');require(Path(positive['native_directory']).resolve()==folder,'Foreign positive reference')
        qualified_hashes[str(Path(qualification).resolve())]=sha(qualification)
        for row in controls:
            for rel,h in row['metadata_sha256'].items():
                path=Path(row['native_directory'])/rel;require(sha(path)==h,'Original control evidence changed');qualified_hashes[str(path)]=h
    audit=raw_audit(folder,out/'raw');require(audit['model_calls']==0 and audit['task_success']and audit['physical_quality'],'Reference is not healthy original positive')
    p,c,captured=verify_protocol(folder);require(p['mode']=='positive','Fixed original positive role required')
    m=score_module();inputs=m.Inputs();sig,driver=m.signature(p,inputs,folder/'job');trace=read(folder/'episode/trace.json');events=read(folder/'episode/autonomous_events.json');window=m.native_window(trace,events);features=m.measured_features(folder/'episode',trace,window)
    inputs.verify();cal=dict(schema='wlasl20.native_calibration.v1',status='FROZEN_BEFORE_NEW_MODEL',reference=artifact(folder/'protocol.json'),reference_audit=artifact(out/'raw/audit.json'),reference_source=c['source_condition'],native_signature=sig,scene_sha256=m.digest(m.canonical_scene(read(folder/'episode/scene.json'))),mechanics=mechanics(c),features=features,window=window,qualification=artifact(qualification)if qualification else None,input_hashes={**audit['input_hashes'],**inputs.hashes,**qualified_hashes},scope=SCOPE,new_model_features_read=False)
    write(out/'calibration.json',cal);return cal

def batch_command(cases,out,prepare=False):
    cmd=[str(PYTHON),'-B','scripts/persona_run/batch.py','--cases',str(cases),'--output-root',str(out),'--api-id','codex','--backend','codex','--model','gpt-6-astra','--reasoning-effort','medium','--staging-root',str(STAGING),'--runtime-root',str(RUNTIME),'--no-render','--timeout','1900','--archive-root',str(out.parent/'archives'),'--archive-max-file-mib','512','--archive-max-decoded-mib','512']
    return cmd+(['--prepare-only']if prepare else [])

def prepare(catalog_path,number,calibration,out):
    frozen();out=Path(out).resolve();require(not out.exists(),'Fresh prepare required');out.mkdir(parents=True)
    row=next(r for r in read(catalog_path)['rows']if r['clip_id']==number);require(row['status'].startswith('SOURCE_ELIGIBLE'),'Ineligible source')
    for key in ('contract','public_input','source_rules'):require(sha(row[key]['path'])==row[key]['sha256'],'Catalog input changed')
    cal=read(calibration);c=read(row['contract']['path']);require(mechanics(c)==cal['mechanics'],'Reference mechanics incompatible')
    for path,h in cal['input_hashes'].items():require(sha(path)==h,'Reference changed')
    rules=read(row['source_rules']['path']);skipped=[];retained=[]
    for rule in rules:
        v=cal['features']['right'][rule['feature']]
        if v<.15:skipped.append(dict(feature=rule['feature'],reason='Frozen MIN_AXIS_MOTION .15 not met',neutral_value=v));continue
        r=copy.deepcopy(rule);r['neutral_value']=v;retained.append(r)
    require(retained,'No nondegenerate native reference feature')
    public=read(row['public_input']['path']);require(public['binding']['query_id']==c['source_condition']['sample_id'],'Public source differs')
    criteria=dict(schema='wlasl20.prospective_development.v1',binding=public['binding'],constraints=retained,skipped=skipped,source_evidence=artifact(BASE_CRITERIA),native_calibration=artifact(calibration),scope=SCOPE)
    write(out/'policy_input.json',public);write(out/'criteria.private.json',criteria);shutil.copyfile(calibration,out/'calibration.private.json')
    name=f'clip{number}_descriptive_history_persona';cases=dict(cases=[dict(clip_id=number,name=name,authored_persona='A',embodiment='g1',contract=str(Path(row['contract']['path']).relative_to(FROZEN)),profile_handoff=str(out/'policy_input.json'),backend='codex',model='gpt-6-astra',reasoning_effort='medium')]);write(out/'cases.json',cases)
    logged(batch_command(out/'cases.json',out/'prepare',True),out/'prepare.log')
    trial=out/'prepare'/('001_'+name);p,c,captured=verify_protocol(trial/'sign');native=native_for(p,trial/'sign/job');spec,_,env=rebuild(native,c,p,out)
    m=score_module();ins=m.Inputs();sig,_=m.signature(p,ins,trial/'sign/job');require(sig==cal['native_signature'] and m.digest(m.canonical_scene(spec))==cal['scene_sha256'],'Reference native scene/runtime differs')
    require(p['max_model_requests']==6 and p['mode']=='astra','Unexpected budget')
    request=native.task_request(types.SimpleNamespace(instruction_mode='described',number=number),c,native.SKILLS,spec=spec,profile=public)
    require(request['profile_memory_context']==public and request['source_conditioning_instruction']==public['personalized_instruction'],'Profile not consumed')
    write(out/'cpu_actor_request.json',request)
    inputs={**captured,**ins.hashes,**cal['input_hashes']}
    shutil.copyfile(__file__,out/'frozen_worker.py')
    for path in [out/'frozen_worker.py',Path(catalog_path),Path(calibration),out/'policy_input.json',out/'criteria.private.json',out/'calibration.private.json',out/'cases.json',out/'cpu_actor_request.json']:
        inputs[str(path.resolve())]=sha(path)
    for n in SCORE_MODULES:inputs[str(PILOT/'score_modules'/f'{n}.py')]=sha(PILOT/'score_modules'/f'{n}.py')
    plan=dict(schema='wlasl20.actual_plan.v1',status='CPU_PREPARED',clip_id=number,source_condition=c['source_condition'],source_contract=row['contract'],producer=str(FROZEN),producer_commit=COMMIT,model='gpt-6-astra',reasoning_effort='medium',max_calls=6,identity_retries=0,shared_lock=str(LOCK),active_timeout_s=1900,public_input=artifact(out/'policy_input.json'),criteria=artifact(out/'criteria.private.json'),calibration=artifact(out/'calibration.private.json'),actual_directory=str(out/'actual'/('001_'+name)),command=batch_command(out/'cases.json',out/'actual'),input_hashes=inputs,scope=SCOPE,prospective_task=None,prospective_persona=None)
    write(out/'plan.json',plan);return {k:plan[k]for k in ('status','clip_id','command')}

def verify_plan(path):
    frozen();p=read(path)
    require(p['max_calls']==6 and p['identity_retries']==0 and p['model']=='gpt-6-astra' and p['reasoning_effort']=='medium','Changed model scope')
    for x,h in p['input_hashes'].items():require(sha(x)==h,'Changed prepared input '+x)
    return p

def execute(path):
    path=Path(path).resolve();p=verify_plan(path);out=path.parent
    require(not(out/'actual').exists()and not(out/'launch.json').exists(),'One attempt only')
    with(out/'actual.log').open('x')as f:proc=subprocess.Popen(p['command'],cwd=FROZEN,env=environment(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    r=dict(status='LAUNCHED_ONCE',pid=proc.pid,plan=artifact(path),command=p['command'],cwd=str(FROZEN),launched_at=datetime.now(timezone.utc).isoformat(),shared_lock=str(LOCK));write(out/'launch.json',r);return r

def score_plan(path):
    path=Path(path).resolve();p=verify_plan(path);out=path.parent/'score';require(not out.exists(),'Fresh score only');out.mkdir()
    trial=Path(p['actual_directory']);run=read(trial/'run.json');require(run['status']=='COMPLETED'and run['valid_executions']==1,'No valid execution')
    audit=raw_audit(trial/'sign',out/'raw');require(run['task_success']==audit['task_success'],'Task report differs')
    public=read(p['public_input']['path']);requests=[]
    for x in sorted((trial/'sign/spool').glob('*/requests/*.json')):
        r=read(x);require(r['expected_model']=='gpt-6-astra'and r['expected_reasoning_effort']=='medium','Wrong actual model')
        require(r['task']['profile_memory_context']==public and r['task']['source_conditioning_instruction']==public['personalized_instruction'],'Actual profile substitution');requests.append(artifact(x))
    require(len(requests)==audit['model_calls'],'Request count mismatch')
    m=score_module();cal=read(p['calibration']['path']);criteria=read(p['criteria']['path']);folder=trial/'sign';protocol=read(folder/'protocol.json');inputs=m.Inputs();sig,_=m.signature(protocol,inputs,folder/'job')
    require(sig==cal['native_signature'] and m.digest(m.canonical_scene(read(folder/'episode/scene.json')))==cal['scene_sha256'],'Actual neutral compatibility failed')
    trace=read(folder/'episode/trace.json');events=read(folder/'episode/autonomous_events.json');window=m.native_window(trace,events);features=m.measured_features(folder/'episode',trace,window)
    checks=[]
    for r in criteria['constraints']:
        value=features['right'][r['feature']];rho=value/r['neutral_value'];checks.append(dict(feature=r['feature'],measured=value,neutral=r['neutral_value'],ratio=rho,minimum=r['minimum'],maximum=r['maximum'],passed=r['minimum']<=rho<=r['maximum']))
    result=dict(schema='wlasl20.actual_score.v1',clip_id=p['clip_id'],source_condition=p['source_condition'],status='SCORED',task_success=audit['task_success'],persona_constraints_pass=all(x['passed']for x in checks),physical_quality=audit['physical_quality'],checks=checks,model_calls=audit['model_calls'],native_actions=audit['actions'],window=window,measured_features=features,actual_profile_exact=True,requests=requests,source_run=artifact(trial/'run.json'),criteria=p['criteria'],calibration=p['calibration'],public_input=p['public_input'],raw_audit=artifact(out/'raw/audit.json'),original_persona_unchanged=True,new_executions=1,replays=0,scope=SCOPE)
    for x,h in audit['input_hashes'].items():require(sha(x)==h,'Raw changed during score')
    verify_plan(path);write(out/'result.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['catalog','calibrate','prepare','execute','score','raw-audit']);p.add_argument('--out',type=Path);p.add_argument('--catalog',type=Path);p.add_argument('--id',type=int);p.add_argument('--calibration',type=Path);p.add_argument('--native',type=Path);p.add_argument('--qualification',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.stage=='catalog':r=catalog(a.out)
    elif a.stage=='calibrate':r=calibrate(a.native,a.out,a.qualification)
    elif a.stage=='prepare':r=prepare(a.catalog,a.id,a.calibration,a.out)
    elif a.stage=='execute':r=execute(a.plan)
    elif a.stage=='raw-audit':r=raw_audit(a.native,a.out)
    else:r=score_plan(a.plan)
    print(json.dumps({k:v for k,v in r.items()if k not in ('input_hashes','rows','scoring','measured_features')},indent=2))
if __name__=='__main__':main()
