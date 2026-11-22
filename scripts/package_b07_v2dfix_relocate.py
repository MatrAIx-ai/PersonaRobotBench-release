#!/usr/bin/env python3
"""Verify/materialize private dependency payload and rewrite fresh interface roots.
No simulator/model launch. Does not certify a relocated SDK runtime.
"""
import argparse,hashlib,json,pathlib,shutil,sys

def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--bundle-root',required=True);a.add_argument('--materialize',action='store_true');a.add_argument('--receipt',required=True);args=a.parse_args()
 manifest=json.loads(pathlib.Path(args.manifest).read_text());dst=pathlib.Path(args.bundle_root).resolve();rows=[]
 for x in manifest['files']:
  src=pathlib.Path(x['path']);target=dst/x['relocation_path'];actual=sha(src)if src.is_file()else None
  if actual!=x['sha256']or actual is None:raise ValueError('Missing or modified dependency: '+str(src))
  if args.materialize:
   target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():
    if not target.is_file()or sha(target)!=actual:raise ValueError('Destination collision: '+str(target))
   else:shutil.copy2(src,target)
   if sha(target)!=actual:raise ValueError('Copied hash mismatch')
  rows.append({'logical_path':x['relocation_path'],'source_sha256':actual,'target':str(target),'copied':args.materialize})
 # Paths under workspace can move together; external dependencies need named SDK installation.
 original=manifest['workspace_root_at_audit'];interfaces=pathlib.Path(args.manifest).parent/'interfaces';rewritten=[]
 for p in sorted(interfaces.glob('*.json')):
  obj=json.loads(p.read_text());cmds={}
  for k,c in obj['commands'].items():
   cmds[k]=[t.replace(original,str(dst/'workspace'))if isinstance(t,str)else t for t in c]
  execute=cmds['execute'];out=execute[execute.index('--output')+1]
  if original in out or out==obj.get('attempt_directory'):raise ValueError('Output not fresh/relocated')
  rewritten.append({'id':obj['source_binding']['clip_id'],'commands':cmds,'fresh_output':out,'python_bindings':obj.get('bindings'),'external_sdk_resolution':'EXPLICIT_INSTALL_REQUIRED_NOT_AUTOMATICALLY_REWRITTEN'})
 receipt={'schema':'b07_v2dfix_dependency_relocation_preflight.v1','status':'COPIED_HASH_VERIFIED_RUNTIME_NOT_RUN'if args.materialize else 'ALL_SOURCE_HASHES_VERIFIED_LOGICAL_RELOCATION_DRY_RUN','manifest_sha256':sha(pathlib.Path(args.manifest)),'count':len(rows),'bytes':sum(x['bytes']for x in manifest['files']),'files':rows,'rewritten_fresh_interfaces':rewritten,'independent_environment_runtime_verified':False,'model_or_physics_run':False,'external_environment_required':manifest['environment']}
 pathlib.Path(args.receipt).open('x').write(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'files':len(rows),'interfaces':len(rewritten),'runtime_verified':False,'materialized':args.materialize}))
if __name__=='__main__':main()
