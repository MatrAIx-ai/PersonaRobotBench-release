#!/usr/bin/env python3
"""Retain exact ActionSense20 model actions and recompute persona without inference."""
import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import types

import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def child(root,rel):
    p=(Path(root)/rel).resolve();require(p.is_relative_to(Path(root).resolve()),'Archive path escape');return p
def scan(raw):
    return any(re.search(p,raw) for p in (rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b',rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',rb'(?i)\bBearer\s+[A-Za-z0-9_./+=-]{24,}'))


def bundle(plan_path,out):
    plan_path=Path(plan_path).resolve();base=plan_path.parent;plan=read(plan_path);out=Path(out).resolve()
    import actionsense_persona20 as pilot
    pilot.verify(plan);result=read(base/'persona_result.json');v2=read(base/'persona_result_v2.json');trial=Path(plan['actual_run']);batch_path=trial.parent/'batch.json';batch=read(batch_path)
    require(batch['status']=='COMPLETED','Terminal archived batch required')
    row=next(r for r in batch['runs'] if r['clip_id']==plan['clip_id'] and Path(r['run_dir'])==trial)
    require(sha(trial/'run.json')==row['report_sha256']==result['source_run']['sha256'],'Actual report changed')
    for rec in result['evidence']:require(sha(rec['path'])==rec['sha256'],'Actual evidence changed')
    native=Path(row['archive']['manifest_path']);manifest=read(native)
    require(manifest['clip_id']==plan['clip_id'],'Wrong native archive')
    out.mkdir(parents=True,exist_ok=False);files=[]
    def retain(src,rel,expected=None,compress=False):
        src=Path(src);raw=src.read_bytes();original=digest(raw)
        if expected:require(original==expected,'Original archive bytes changed: '+str(src))
        decoded=gzip.decompress(raw) if src.suffix=='.gz' else raw
        require(not scan(decoded),'Credential-like content in '+str(src))
        if compress:raw=gzip.compress(raw,compresslevel=6,mtime=0)
        dest=child(out,rel);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        files.append(dict(path=rel,sha256=digest(raw),decoded_sha256=digest(decoded),source_sha256=original,source_path=str(src),bytes=len(raw)))
    for f in manifest['files']:
        retain(child(native.parent,f['archive_relative']),'native_archive/'+f['archive_relative'],f['stored_sha256'])
        require(files[-1]['decoded_sha256']==f['decoded_sha256'],'Native decoded bytes changed')
        source_hash=files[-1]['sha256'] if f['encoding']=='gzip_original' else files[-1]['decoded_sha256']
        require(source_hash==f['source_sha256'],'Original source bytes changed')
    retain(native,'native_archive/manifest.json');retain(native.parent/'manifest.sha256','native_archive/manifest.sha256')
    retain(child(native.parent,manifest['actions_index']['path']),'native_archive/'+manifest['actions_index']['path'],manifest['actions_index']['sha256'])
    for name in ('public_input.json','criterion.private.json','persona_result.json','persona_result_v2.json','plan.json','cases.json','launch.json','preflight.json'):
        retain(base/name,'persona/'+name)
    retain(base.parent/'protocol.json','persona/protocol.json')
    retain(batch_path,'persona/batch.json')
    retain(ROOT/'scripts/actionsense_persona_pilot.py','persona/source_feature.py')
    retain(ROOT/'scripts/actionsense_persona20.py','persona/source_pilot.py')
    retain(ROOT/'scripts/actionsense_persona20_pacing_v2.py','persona/source_pacing_v2.py')
    retain(base.parent.parent/'pacing_v2/protocol.json','persona/pacing_v2_protocol.json')
    retain(__file__,'persona/source_archive.py')
    # Explicitly preserve measured robot inputs even when an old native
    # archiver omitted a large file under its historical default size cap.
    for filename in ('trace.json','execution_events.json'):
        rel='job/evidence/'+filename
        match=next((f for f in manifest['files'] if f['source_relative']==rel),None)
        if match:
            target='native_archive/'+match['archive_relative']
        else:
            target='persona/raw_'+filename+'.gz';retain(trial/rel,target,compress=True)
        if filename=='trace.json':trace_path=target
        else:events_path=target
    report=dict(schema='actionsense.persona20.lossless_bundle/1',clip_id=plan['clip_id'],status='RETAINED',
      files=files,stored_bytes=sum(f['bytes'] for f in files),trace_path=trace_path,events_path=events_path,
      original_native_archive_status=manifest['status'],original_native_missing_evidence=manifest['missing_evidence'],
      task_success=result['task_success'],persona_constraints_pass=v2['persona_constraints_pass'],v1_full_pacing_persona_constraints_pass=result['persona_constraints_pass'],physical_quality=result['physical_quality'],
      model_calls=result['model_calls'],executed_actions=result['executed_actions'],new_model_calls_by_archive=0,new_simulations=0)
    write(out/'retention_manifest.json',report)
    verified=verify(out);write(out/'reproduction.json',verified);return verified


def functions(source,names,scope):
    tree=ast.parse(Path(source).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes}==set(names),'Stored pure scorer function missing')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)


def verify(out):
    out=Path(out);manifest=read(out/'retention_manifest.json')
    for f in manifest['files']:
        p=child(out,f['path']);raw=p.read_bytes();decoded=gzip.decompress(raw) if p.suffix=='.gz' else raw
        require(digest(raw)==f['sha256'] and digest(decoded)==f['decoded_sha256'],'Retained bytes differ')
        require(not scan(decoded),'Credential-like archived content')
    def record(rel):
        p=child(out,rel);return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
    scope={'np':np,'require':require}
    functions(out/'persona/source_feature.py',('low_motion_fraction','judge'),scope)
    functions(out/'persona/source_pilot.py',('measured_work',),scope)
    result=read(out/'persona/persona_result.json');criterion=read(out/'persona/criterion.private.json')
    trace=record(manifest['trace_path']);events=record(manifest['events_path'])
    t,xyz,window=scope['measured_work'](trace,events)
    require(window==result['window'],'Archived action window differs')
    checks={}
    for alpha in (.05,.1,.2):
        key=str(alpha);m=scope['low_motion_fraction'](t,xyz,alpha)
        require(abs(m['value']-result['checks'][key]['value'])<1e-12,'Retained persona recomputation differs')
        checks[key]=scope['judge'](m['value'],criterion['intervals'][key])
        require(checks[key]==result['checks'][key]['passed'],'Retained criterion verdict differs')
    require(checks['0.1']==result['persona_constraints_pass'],'Primary verdict differs')
    scope['pilot']=types.SimpleNamespace(measured_work=scope['measured_work'],low_motion_fraction=scope['low_motion_fraction'])
    functions(out/'persona/source_pacing_v2.py',('optional_pause_fraction',),scope)
    v2=read(out/'persona/persona_result_v2.json')
    for alpha in (.05,.1,.2):
        m=scope['optional_pause_fraction'](trace,events,alpha)
        require(abs(m['value']-v2['checks'][str(alpha)]['value'])<1e-12,'V2 measured optional pause differs')
        require(scope['judge'](m['value'],criterion['intervals'][str(alpha)])==v2['checks'][str(alpha)]['passed'],'V2 retained verdict differs')
    return dict(status='LOSSLESS_HASH_AND_PERSONA_RECOMPUTATION_PASS',clip_id=manifest['clip_id'],stored_bytes=manifest['stored_bytes'],file_count=len(manifest['files']),
      task_success=result['task_success'],persona_constraints_pass=v2['persona_constraints_pass'],v1_full_pacing_persona_constraints_pass=result['persona_constraints_pass'],physical_quality=result['physical_quality'],
      model_calls=0,simulations=0,credential_pattern_matches=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true');a=p.parse_args()
    print(json.dumps(verify(a.out) if a.verify else bundle(a.plan,a.out),indent=2))
