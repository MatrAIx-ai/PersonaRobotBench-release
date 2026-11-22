"""Recover byte-identical archived rejected scenes into an explicit scratch root."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import subprocess
import tarfile
import uuid

p=argparse.ArgumentParser();p.add_argument('--relative',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019')
receipt=json.loads((root/'rejected_scene_archive_receipt.json').read_text());archive=Path(receipt['archive'])


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


assert sha(archive)==receipt['archive_sha256']
a.output=a.output.resolve();assert a.output.is_relative_to(root) or a.output.is_relative_to(Path('/dev/shm/robobench_repair50_20261019'))
a.output.mkdir(parents=True,exist_ok=True);wanted=set(a.relative)
for relative in wanted:
    name=PurePosixPath(relative)
    assert not name.is_absolute() and '..' not in name.parts and ':' not in relative and relative in receipt['members']
process=None
if archive.suffix=='.zst':
    process=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
    stream=tarfile.open(fileobj=process.stdout,mode='r|')
else:stream=tarfile.open(archive,'r|xz')
restored=[]
with stream:
    for member in stream:
        if member.name not in wanted:continue
        assert member.isfile();target=(a.output/member.name).resolve();assert target.is_relative_to(a.output)
        target.parent.mkdir(parents=True,exist_ok=True)
        data=stream.extractfile(member).read();digest=hashlib.sha256(data).hexdigest()
        assert digest==receipt['members'][member.name]['sha256']
        if target.exists():assert sha(target)==digest
        else:
            with target.open('xb') as f:f.write(data)
        restored.append({'relative':member.name,'path':str(target),'sha256':digest})
        if len(restored)==len(wanted):break
if process:
    # Requested members are hash-verified; the complete archive was verified
    # when created. Do not decompress unrequested multi-gigabyte snapshots.
    process.terminate();process.wait()
assert {r['relative'] for r in restored}==wanted
out=a.output/('restore_receipt_'+uuid.uuid4().hex+'.json')
out.write_text(json.dumps({'archive_sha256':receipt['archive_sha256'],'restored':restored,'trajectory_synthesis':False},indent=2))
print(json.dumps({'restored':len(restored),'receipt':str(out)}))
