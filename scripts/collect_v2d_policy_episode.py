"""Persist a sealed remote policy episode locally and verify every file hash.

No original/source files are changed or deleted. A live unfinished episode is
polled by its actual PID; observation failures never trigger a simulator restart.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path,PurePosixPath
import shlex
import subprocess
import time
import uuid


def auxiliary_control_provenance(report):
    common=report.get('model_calls')==0 and report.get('source_replay') is False
    if report.get('control')=='recorded_policy_prefix':
        hashes=[report.get(k) for k in ('recorded_episode_sha256','recorded_trace_sha256')]
        count=report.get('prefix_count')
        return (common and report.get('original_motion_loaded') is False and report.get('original_motion_modified') is False
            and all(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in hashes)
            and type(count) is int and 1<=count<=24 and len(report.get('reused_actions',[]))==count
            and len(report.get('executed_reused_actions',[]))<=count)
    return common and (report.get('control') in ('clamp','open','idle') or
        (report.get('control')=='launch' and report.get('mode')=='auxiliary_sports' and report.get('original_motion_loaded') is False))


def remote_manifest(host,root,*,allow_engineering_partial=False,allow_auxiliary_control=False,allow_engineering_control=False):
    code="import json,hashlib;from pathlib import Path\n"
    code+=f"root=Path({root!r});report=json.loads((root/'episode.json').read_text());pid=report['owner_pid']\n"
    accepted=('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED','ENGINEERING_ERROR') if allow_engineering_partial else ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED')
    if allow_auxiliary_control:accepted+=('MEASURED_AUXILIARY_CONTROL','AUXILIARY_CONTROL_STOPPED','INITIALIZATION_REJECTED','ENGINEERING_ERROR')
    if allow_engineering_control:accepted+=('MEASURED_IDLE_CONTROL',)
    code+=inspect.getsource(auxiliary_control_provenance)+"\nauxiliary=auxiliary_control_provenance(report)\n"
    code+="engineering=report['status']=='MEASURED_IDLE_CONTROL' and report.get('mode') in ('idle','rgb_idle') and report.get('model_calls')==0 and report.get('source_replay') is False\n"
    code+=f"sealed=report['status'] in {accepted!r} and 'trace_sha256' in report\n"
    code+=f"if auxiliary and not {allow_auxiliary_control!r}:sealed=False\n"
    code+="if report['status'] in ('MEASURED_AUXILIARY_CONTROL','AUXILIARY_CONTROL_STOPPED','INITIALIZATION_REJECTED') and not auxiliary:sealed=False\n"
    code+="if report['status']=='MEASURED_IDLE_CONTROL' and not engineering:sealed=False\n"
    code+="proc=Path('/proc/'+str(pid));live=False;files=[]\n"
    code+="if proc.exists():\n args=(proc/'cmdline').read_bytes().decode(errors='replace').split(chr(0));state=(proc/'stat').read_text().split(') ',1)[1].split()[0];live=state!='Z' and str(root) in args\n"
    code+="if sealed:\n for p in sorted(root.rglob('*')):\n  if p.is_symlink():raise ValueError('Unexpected artifact symlink')\n  if p.is_file():files.append({'path':p.relative_to(root).as_posix(),'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})\n"
    code+="print(json.dumps({'status':report['status'],'id':report['id'],'pid':pid,'live':live,'sealed':sealed,'auxiliary_control':auxiliary,'engineering_control':engineering,'files':files}))"
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,'/usr/bin/python3 -c '+shlex.quote(code)],
        capture_output=True,text=True,check=True,timeout=60)
    return json.loads(result.stdout)


def receipt_classification(manifest):
    if manifest['status']=='MEASURED_IDLE_CONTROL':
        if not manifest.get('engineering_control'):raise ValueError('Unvalidated engineering-control provenance')
        return 'ENGINEERING_CONTROL_ALL_FILES_VERIFIED',False
    if manifest.get('auxiliary_control') or manifest['status'] in ('MEASURED_AUXILIARY_CONTROL','AUXILIARY_CONTROL_STOPPED','INITIALIZATION_REJECTED'):
        return 'AUXILIARY_CONTROL_ALL_FILES_VERIFIED',False
    if manifest['status']=='ENGINEERING_ERROR':return 'ENGINEERING_PARTIAL_ALL_FILES_VERIFIED',False
    if manifest['status'] in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED'):return 'SEALED_EPISODE_ALL_FILES_VERIFIED',True
    raise ValueError('Unsupported terminal artifact classification')


def collect(host,remote,target,*,allow_engineering_partial=False,allow_auxiliary_control=False,allow_engineering_control=False):
    target=Path(target).resolve();pending=target.with_name(target.name+'.partial-'+uuid.uuid4().hex)
    # Keep source outputs on the server until the user-owned local copy verifies.
    while True:
        manifest=remote_manifest(host,remote,allow_engineering_partial=allow_engineering_partial,allow_auxiliary_control=allow_auxiliary_control,allow_engineering_control=allow_engineering_control)
        if manifest['sealed']:break
        if not manifest['live'] or manifest['status']=='ENGINEERING_ERROR':
            raise RuntimeError('Unsealed episode requires engineering review; no restart performed')
        time.sleep(2)
    for item in manifest['files']:
        path=PurePosixPath(item['path'])
        if path.is_absolute() or '..' in path.parts or '\\' in item['path'] or ':' in item['path']:
            raise ValueError('Artifact path escapes local collection root')
    if target.exists():
        saved=target/'transfer_receipt.private.json'
        if not saved.is_file() or json.loads(saved.read_text(encoding='utf-8')).get('files')!=manifest['files']:
            raise FileExistsError('Preserve existing local artifacts; their transfer does not match this episode')
        for item in manifest['files']:
            path=target/item['path']
            if path.is_symlink() or not path.resolve().is_relative_to(target) or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError('Previously collected copy changed; do not overwrite it')
        kind,policy_trial=receipt_classification(manifest)
        return {'id':manifest['id'],'local_directory':str(target),'status':'REUSED_VERIFIED_SEALED_COPY','data_kind':kind,'completed_policy_trial':policy_trial,'file_count':len(manifest['files'])}
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['scp','-q','-r','-o','BatchMode=yes','-o','ConnectTimeout=12',host+':'+remote,str(pending)],check=True)
    for item in manifest['files']:
        path=pending/item['path']
        if path.is_symlink() or not path.resolve().is_relative_to(pending.resolve()):raise ValueError('Unsafe copied artifact path')
        if path.stat().st_size!=item['size'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Copied artifact hash mismatch; partial directory retained for review')
    again=remote_manifest(host,remote,allow_engineering_partial=allow_engineering_partial,allow_auxiliary_control=allow_auxiliary_control,allow_engineering_control=allow_engineering_control)
    if not again['sealed'] or again['files']!=manifest['files']:
        raise ValueError('Remote episode changed during collection; do not treat the copy as sealed')
    kind,policy_trial=receipt_classification(manifest)
    receipt={'status':kind,
        'episode_status':manifest['status'],'completed_policy_trial':policy_trial,'auxiliary_control':manifest.get('auxiliary_control',False),'engineering_control':manifest.get('engineering_control',False),'id':manifest['id'],'remote_root':remote,
        'file_count':len(manifest['files']),'total_bytes':sum(x['size'] for x in manifest['files']),
        'files':manifest['files'],'source_or_remote_files_deleted':False,'new_model_calls':0,'new_physics_steps':0}
    (pending/'transfer_receipt.private.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    if pending.resolve().parent!=target.parent:raise ValueError('Verified copy escaped the intended destination directory')
    for attempt in range(6):
        try:
            pending.rename(target);break
        except PermissionError:
            # OneDrive/Windows can briefly hold a newly copied directory open.
            # Keep the verified copy intact; never overwrite another target.
            if target.exists() or attempt==5:raise
            time.sleep(.5*(attempt+1))
    return {'id':manifest['id'],'local_directory':str(target),'status':receipt['status'],'completed_policy_trial':policy_trial,'file_count':receipt['file_count'],'total_bytes':receipt['total_bytes']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--host',required=True);p.add_argument('--remote-root',required=True);p.add_argument('--target',type=Path,required=True)
    p.add_argument('--allow-engineering-partial',action='store_true',help='Explicitly preserve an interrupted/error record; never count it as a completed policy trial')
    p.add_argument('--allow-auxiliary-control',action='store_true',help='Explicitly preserve an independent authored control; never count it as a source replay or completed policy trial')
    p.add_argument('--allow-engineering-control',action='store_true',help='Explicitly collect a measured idle/RGB engineering control; never a completed model trial')
    a=p.parse_args();print(json.dumps(collect(a.host,a.remote_root,a.target,allow_engineering_partial=a.allow_engineering_partial,allow_auxiliary_control=a.allow_auxiliary_control,allow_engineering_control=a.allow_engineering_control)))
