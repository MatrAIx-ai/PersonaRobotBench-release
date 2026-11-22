"""Losslessly archive rejected trial snapshots before releasing root-disk cache.

Original motion arrays, JSON results, measured traces, current candidates and
the portable source replay bundles are excluded. Every archived USD is hashed
and read back before any original is removed; a durable archive is then verified.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tarfile
import time
import argparse
import subprocess
import signal

parser=argparse.ArgumentParser();parser.add_argument('--stop-unverified-xz',action='store_true');args=parser.parse_args()
prior_receipt=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019/rejected_scene_archive_receipt.json')
if prior_receipt.exists():
    prior=json.loads(prior_receipt.read_text());archived=Path(prior['archive'])
    if prior.get('status')=='DURABLE_ARCHIVE_VERIFIED' and archived.is_file():
        h=hashlib.sha256()
        with archived.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        assert h.hexdigest()==prior['archive_sha256']
        print(json.dumps({'status':'ALREADY_DURABLE_AND_HASH_VERIFIED','archive':str(archived)}))
        raise SystemExit(0)
if args.stop_unverified_xz:
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name)==os.getpid():continue
        try:
            if process.stat().st_uid!=os.getuid():continue
            command=(process/'cmdline').read_bytes().split(b'\0')
            if b'/dev/shm/robobench_repair50_20261019/archive_rejected_repair50_scenes_cs01.py' not in command:continue
            pid=int(process.name);os.kill(pid,signal.SIGSTOP)
            if Path('/dev/shm/robobench_repair50_20261019/rejected_scene_archive_receipt.json').exists():
                os.kill(pid,signal.SIGCONT)
                raise RuntimeError('Existing verified transaction must finish; do not interrupt')
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
            print('STOPPED_UNVERIFIED_SLOW_COMPRESSION',pid,flush=True)
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019').resolve()
names=['world_candidates_605','world_candidates_606','world_candidates_607','world_candidates_607_cor78',
       'physics605_world_candidates_source','physics606_world_candidates_source','physics607_world_candidates_source']
files=[]
for name in names:
    folder=root/name
    assert folder.is_dir() and folder.resolve().parent==root
    for p in folder.rglob('*.usdc'):
        assert p.resolve().is_relative_to(root) and not p.is_symlink()
        files.append(p)
assert files
temp=Path('/dev/shm/robobench_repair50_20261019/rejected_scene_snapshots_v1.tar.zst')
durable=root/'rejected_scene_snapshots_v1.tar.zst'
assert not temp.exists() and not durable.exists()


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


manifest={p.relative_to(root).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
with temp.open('xb') as target:
    compressor=subprocess.Popen(['zstd','--long=27','-3','-T2','-c'],stdin=subprocess.PIPE,stdout=target,stderr=subprocess.PIPE)
    with tarfile.open(fileobj=compressor.stdin,mode='w|') as archive:
        for p in files:archive.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
    compressor.stdin.close();error=compressor.stderr.read().decode();assert compressor.wait()==0,error
print('ARCHIVE_WRITTEN',len(files),temp.stat().st_size,flush=True)
decompressor=subprocess.Popen(['zstd','-dc',str(temp)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
verified=0
with tarfile.open(fileobj=decompressor.stdout,mode='r|') as archive:
    for member in archive:
        assert member.name in manifest and member.isfile()
        h=hashlib.sha256();stream=archive.extractfile(member)
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        assert h.hexdigest()==manifest[member.name]['sha256']
        verified+=1
while decompressor.stdout.read(1024*1024):pass
assert decompressor.wait()==0 and verified==len(manifest)
receipt={'scope':'REJECTED_DERIVED_USD_SNAPSHOTS_ONLY','members':manifest,'archive':str(durable),
         'temporary_archive':str(temp),'archive_sha256':sha(temp),'verified_all_members_before_unlink':True,
         'original_source_arrays_removed':False,'measured_traces_removed':False,
         'raw_bytes':sum(r['bytes'] for r in manifest.values()),'archive_bytes':temp.stat().st_size,
         'status':'TEMP_ARCHIVE_VERIFIED'}
index=Path('/dev/shm/robobench_repair50_20261019/rejected_scene_archive_receipt.json')
index.write_text(json.dumps(receipt,indent=2))
# Only exact files proved identical to the complete tmpfs archive may be removed.
for p in files:
    assert p.resolve().is_relative_to(root) and sha(p)==manifest[p.relative_to(root).as_posix()]['sha256']
    p.unlink()
shutil.copy2(temp,durable)
assert sha(durable)==receipt['archive_sha256']
receipt.update(status='DURABLE_ARCHIVE_VERIFIED',free_bytes_after=shutil.disk_usage(root).free)
(root/'rejected_scene_archive_receipt.json').write_text(json.dumps(receipt,indent=2))
index.write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k!='members'},indent=2),flush=True)
