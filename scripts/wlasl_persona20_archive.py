"""Copy one genuine WLASL actual archive plus a separate development persona sidecar.

Full requests/responses/actions/measured body traces are retained. No new model,
simulation, or changes to original archive/primary scores.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import types

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def require(ok,msg):
    if not ok:raise ValueError(msg)
def child(root,rel):
    p=(root/rel).resolve();require(p.is_relative_to(root.resolve()),'Archive path escape');return p
def secret(raw):return any(re.search(p,raw)for p in (rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}',rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',rb'(?i)\bBearer\s+[A-Za-z0-9_./+=-]{24,}'))
def worker(base,plan):
    p=base/'frozen_worker.py';require(sha(p)==plan['input_hashes'][str(p)],'Frozen worker changed');m=types.ModuleType('_w20_archive_worker');m.__file__=str(p);exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__);return m
def bundle(plan_path,out):
    plan_path=Path(plan_path).resolve();base=plan_path.parent;out=Path(out).resolve();require(not out.exists(),'Fresh archive required')
    p=read(plan_path);w=worker(base,p);w.verify_plan(plan_path);trial=Path(p['actual_directory']);batch=read(base/'actual/batch.json')
    require(batch['status']=='COMPLETED','Terminal batch required');rows=[r for r in batch['runs']if r['clip_id']==p['clip_id']and Path(r['run_dir']).resolve()==trial];require(len(rows)==1,'Foreign/duplicate actual')
    row=rows[0];require(sha(trial/'run.json')==row['report_sha256'],'Changed episode report')
    result=read(base/'score/result.json');require(result['source_run']['sha256']==sha(trial/'run.json'),'Different scored run')
    manifest_path=Path(row['archive']['manifest_path']);archive=manifest_path.parent;manifest=read(manifest_path)
    require(manifest['clip_id']==p['clip_id']and Path(manifest['source_run_dir']).resolve()==trial,'Foreign archive')
    audit=read(base/'score/raw/audit.json');before={**audit['input_hashes'],**p['input_hashes']}
    for path,h in before.items():require(sha(path)==h,'Changed bound source')
    out.mkdir(parents=True);records=[]
    def retain(src,rel,expected=None,compress=False):
        raw=Path(src).read_bytes();h=hashlib.sha256(raw).hexdigest()
        if expected:require(h==expected,'Original archive source changed')
        payload=gzip.compress(raw,mtime=0)if compress else raw
        decoded=gzip.decompress(payload)if rel.endswith('.gz')else payload
        require(not secret(decoded),'Credential pattern in '+rel)
        dest=child(out,rel);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
        records.append(dict(path=rel,sha256=sha(dest),decoded_sha256=hashlib.sha256(decoded).hexdigest(),source_sha256=h,source_path=str(src),bytes=len(payload)))
        return decoded
    for f in manifest['files']:
        decoded=retain(child(archive,f['archive_relative']),'native_archive/'+f['archive_relative'],f['stored_sha256'])
        require(hashlib.sha256(decoded).hexdigest()==f['source_sha256']==f['decoded_sha256'],'Decoded original differs')
    for name in ['manifest.json','manifest.sha256',manifest['actions_index']['path']]:retain(child(archive,name),'native_archive/'+name)
    additions={'result.json':base/'score/result.json','raw_audit.json':base/'score/raw/audit.json','criteria.private.json':Path(p['criteria']['path']),'calibration.private.json':Path(p['calibration']['path']),'policy_input.json':Path(p['public_input']['path']),'plan.json':plan_path,'launch.json':base/'launch.json','cases.json':base/'cases.json','batch.json':base/'actual/batch.json','frozen_worker.py':base/'frozen_worker.py','archive_source.py':Path(__file__).resolve()}
    for rel,src in additions.items():retain(src,'persona/'+rel)
    for name in w.SCORE_MODULES:retain(w.PILOT/'score_modules'/f'{name}.py','persona/score_modules/'+name+'.py')
    cal=read(p['calibration']['path']);reference=Path(cal['reference']['path']).parent
    for name in ['trace.json','scene.json','autonomous_events.json','verification.json']:
        src=reference/'episode'/name;retain(src,'reference/'+name+'.gz',cal['input_hashes'][str(src)],True)
    retain(reference/'protocol.json','reference/protocol.json',cal['reference']['sha256'])
    cp=read(reference/'protocol.json');src=reference/'job/configs/tasks'/Path(cp['contract_source_path']).name;retain(src,'reference/contract.json',cp['contract_sha256'])
    for path,h in before.items():require(sha(path)==h,'Source changed during retention')
    receipt=dict(schema='wlasl20.lossless_same_episode.v1',clip_id=p['clip_id'],status='RETAINED_AND_BYTE_VERIFIED',source_run=result['source_run'],original_archive=artifact(manifest_path),original_archive_status=manifest['status'],original_archive_missing_evidence=manifest['missing_evidence'],original_archive_modified=False,task_success=result['task_success'],persona_constraints_pass=result['persona_constraints_pass'],physical_quality=result['physical_quality'],model_calls=result['model_calls'],native_actions=result['native_actions'],action_index_rows=manifest['actions_index']['rows'],files=records,bytes=sum(x['bytes']for x in records),new_trials=0,new_models=0,new_simulations=0,scope=w.SCOPE)
    w.write(out/'retention_manifest.json',receipt);return verify(out)
def artifact(p):return dict(path=str(p),sha256=sha(p))
def verify(out):
    out=Path(out).resolve();m=read(out/'retention_manifest.json')
    for r in m['files']:
        p=child(out,r['path']);require(sha(p)==r['sha256'],'Retained byte mismatch');raw=p.read_bytes();decoded=gzip.decompress(raw)if p.suffix=='.gz'else raw
        require(hashlib.sha256(decoded).hexdigest()==r['decoded_sha256']and not secret(decoded),'Decoded/secret mismatch')
    for n in ['v2d_source_motion_features','v2d_robot_motion_features','v2d_persona_validity','v2d_persona_contract','rescore_saved_sign_persona']:
        p=out/'persona/score_modules'/f'{n}.py';mod=types.ModuleType(n);mod.__file__=str(p);sys.modules[n]=mod;exec(compile(p.read_bytes(),str(p),'exec'),mod.__dict__)
    mod=sys.modules['rescore_saved_sign_persona'];episode=out/'native_archive/files/sign/episode';trace=mod.motion.read_record(episode,'trace.json');events=mod.motion.read_record(episode,'autonomous_events.json');window=mod.native_window(trace,events);features=mod.measured_features(episode,trace,window);result=read(out/'persona/result.json');criteria=read(out/'persona/criteria.private.json')
    require(window==result['window']and features==result['measured_features'],'Retained feature/window mismatch')
    for rule,check in zip(criteria['constraints'],result['checks']):
        value=features['right'][rule['feature']];rho=value/rule['neutral_value'];require(value==check['measured']and rho==check['ratio']and check['passed']==(rule['minimum']<=rho<=rule['maximum']),'Retained criterion mismatch')
    return dict(status='EXACT_RETAINED_PERSONA_RECOMPUTATION_PASS',clip_id=m['clip_id'],task_success=m['task_success'],persona_constraints_pass=m['persona_constraints_pass'],physical_quality=m['physical_quality'],model_calls=m['model_calls'],native_actions=m['native_actions'],files=len(m['files']),bytes=m['bytes'],new_models=0,new_simulations=0)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true');a=p.parse_args();print(json.dumps(verify(a.out)if a.verify else bundle(a.plan,a.out),indent=2))
if __name__=='__main__':main()
