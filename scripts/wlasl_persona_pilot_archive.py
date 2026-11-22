#!/usr/bin/env python3
"""Retain one WLASL pilot's exact original action archive plus separate persona evidence.

No simulator, model request, old-archive mutation or primary-score promotion.
The optional --verify mode recomputes persona from the retained compressed bodies.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import types

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x')as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def child(root,relative):
    p=(root/relative).resolve();require(p.is_relative_to(root.resolve()),'Archive path escape');return p

def verified_pilot(plan):
    path=ROOT/'scripts/wlasl_persona_pilot.py'
    expected=next(x['sha256']for x in plan['inputs']if x['path']==str(path))
    raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==expected,'Pilot source changed')
    m=types.ModuleType('_verified_wlasl_pilot');m.__file__=str(path);exec(compile(raw,str(path),'exec'),m.__dict__);return m

def scan(raw):
    patterns=(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b',
              rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
              rb'(?i)\bBearer\s+[A-Za-z0-9_./+=-]{24,}')
    return any(re.search(p,raw)for p in patterns)

def bundle(plan_path,out):
    plan_path=Path(plan_path).resolve();out=Path(out).resolve();require(not out.exists(),'Fresh retained bundle required')
    plan=read(plan_path);pilot=verified_pilot(plan);pilot.check_plan(plan)
    base=plan_path.parent;trial=Path(plan['actual_directory']);batch_path=base/'actual/batch.json';batch=read(batch_path)
    rows=[r for r in batch['runs']if r['clip_id']==314 and Path(r['run_dir']).resolve()==trial]
    require(batch['status']=='COMPLETED' and len(rows)==1,'Exact terminal episode required')
    row=rows[0];require(sha(trial/'run.json')==row['report_sha256'],'Original episode report changed')
    pointer=trial/'archive.json'
    if not pointer.exists():
        receipt=dict(row['archive']);receipt.update(schema='same_episode_native_batch_archive_pointer.v1',
            origin='New metadata pointer to unchanged native batch archive; not a new archive/trial',
            batch_manifest=pilot.artifact(batch_path),source_run=pilot.artifact(trial/'run.json'),original_archive_modified=False,new_trials=0)
        write(pointer,receipt)
    if not(base/'score/result.json').exists():pilot.score(plan_path)
    result=read(base/'score/result.json')
    for path,h in result['input_hashes'].items():require(sha(path)==h,'Scored input changed')
    manifest_path=Path(row['archive']['manifest_path']);original=manifest_path.parent;manifest=read(manifest_path)
    require(manifest['clip_id']==314 and Path(manifest['source_run_dir']).resolve()==trial,'Foreign archive identity')
    out.mkdir(parents=True);records=[]
    def copy(src,rel,expected=None):
        raw=Path(src).read_bytes();h=hashlib.sha256(raw).hexdigest()
        if expected:require(h==expected,'Original archive byte mismatch: '+str(src))
        decoded=gzip.decompress(raw)if str(rel).endswith('.gz')else raw
        require(not scan(decoded),'Credential-like bytes detected in '+str(rel))
        dest=child(out,rel);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        require(sha(dest)==h,'Copied bytes mismatch')
        records.append(dict(path=str(rel),sha256=h,bytes=len(raw),decoded_sha256=hashlib.sha256(decoded).hexdigest(),source_path=str(src)))
        return decoded
    for f in manifest['files']:
        decoded=copy(child(original,f['archive_relative']),'native_archive/'+f['archive_relative'],f['stored_sha256'])
        require(hashlib.sha256(decoded).hexdigest()==f['decoded_sha256']==f['source_sha256'],'Decoded original input differs')
    copy(manifest_path,'native_archive/manifest.json')
    copy(original/'manifest.sha256','native_archive/manifest.sha256')
    copy(child(original,manifest['actions_index']['path']),'native_archive/'+manifest['actions_index']['path'],manifest['actions_index']['sha256'])
    additions={
        'persona/result.json':base/'score/result.json',
        'persona/raw_task_audit.json':base/'score/raw_recheck/audit.json',
        'persona/criteria.private.json':Path(plan['private_criteria']['path']),
        'persona/calibration.private.json':Path(plan['calibration']['path']),
        'persona/policy_input.json':Path(plan['public_input']['path']),
        'persona/history_observations.json':base/'history_observations.json',
        'persona/plan.json':plan_path,'persona/launch.json':base/'launch.json',
        'persona/cases.json':base/'cases.json','persona/batch.json':batch_path,
        'persona/pilot_source.py':ROOT/'scripts/wlasl_persona_pilot.py',
        'persona/archive_source.py':Path(__file__).resolve(),
    }
    for name,rec in plan['score_modules'].items():additions['persona/score_modules/'+name+'.py']=Path(rec['path'])
    for rel,src in additions.items():copy(src,rel)
    pilot.check_plan(plan)
    report=dict(schema='wlasl_source_persona_same_episode_bundle.v1',clip_id=314,status='RETAINED_AND_BYTE_VERIFIED',
        original_archive_status=manifest['status'],original_archive_missing_evidence=manifest['missing_evidence'],
        original_archive_manifest=dict(path=str(manifest_path),sha256=sha(manifest_path)),
        original_archive_modified=False,source_run=pilot.artifact(trial/'run.json'),
        task_success=result['task_success'],persona_constraints_pass=result['persona_constraints_pass'],
        physical_quality=result['physical_quality'],model_calls=result['model_calls'],executed_actions=result['action_count'],
        action_index_rows=manifest['actions_index']['rows'],action_index_meaning=manifest['actions_index']['meaning'],
        files=records,file_count=len(records),stored_bytes=sum(r['bytes']for r in records),credential_pattern_matches=0,
        new_model_calls=0,new_simulations=0,new_trials=0,
        scope='Original PARTIAL archive preserved exactly. Separate prospective development persona supplement closes this pilot-specific criterion only; original source-persona rule remains blocked.')
    write(out/'retention_manifest.json',report)
    return verify(out)

def verify(out):
    out=Path(out).resolve();manifest=read(out/'retention_manifest.json')
    for r in manifest['files']:
        p=child(out,r['path']);require(sha(p)==r['sha256'],'Retained byte mismatch')
        raw=p.read_bytes();decoded=gzip.decompress(raw)if p.suffix=='.gz'else raw
        require(hashlib.sha256(decoded).hexdigest()==r['decoded_sha256'],'Decoded retained byte mismatch')
        require(not scan(decoded),'Credential-like content in retained bundle')
    code={Path(r['path']).stem:r for r in manifest['files']if r['path'].startswith('persona/score_modules/')}
    order=('v2d_source_motion_features','v2d_robot_motion_features','v2d_persona_validity','v2d_persona_contract','rescore_saved_sign_persona')
    for name in order:
        p=child(out,code[name]['path']);m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m;exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)
    module=sys.modules['rescore_saved_sign_persona'];episode=out/'native_archive/files/sign/episode'
    trace=module.motion.read_record(episode,'trace.json');events=read(episode/'autonomous_events.json');window=module.native_window(trace,events)
    result=read(out/'persona/result.json');criteria=read(out/'persona/criteria.private.json')
    score=module.original.score(criteria,episode,{'metrics':{'ready_s':window['start_s']}},result['task_success'])
    require(score==result['raw_persona_score'],'Retained compressed-body persona regression differs')
    require(window==result['window'],'Retained full action window differs')
    return dict(status='BUNDLE_HASH_AND_PERSONA_RECOMPUTATION_PASS',clip_id=314,files=manifest['file_count'],stored_bytes=manifest['stored_bytes'],
                task_success=result['task_success'],persona_constraints_pass=result['persona_constraints_pass'],physical_quality=result['physical_quality'],
                exact_retained_score_reproduced=True,credential_pattern_matches=0,api_calls=0,simulations=0,new_trials=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true');a=p.parse_args()
    result=verify(a.out)if a.verify else bundle(a.plan,a.out);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
