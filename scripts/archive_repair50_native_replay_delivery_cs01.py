"""Private portable native hand/object replay delivery, never a task-success claim."""
from pathlib import Path
import argparse, hashlib, json, shutil, tarfile

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
base=root/'outputs/repair50_20261019'
assert not a.output.exists() and not a.output.with_suffix('.pending').exists()
assert shutil.disk_usage(a.output.parent).free>3*1024**3
acceptance=json.loads((base/'arctic47_replay_acceptance_v1.json').read_text())
assert acceptance['status']=='PASS_ALL_47_ORIGINAL_FRAME_PACKAGES_AND_NATIVE_REPLAYS'
assert {x['id'] for x in acceptance['samples']}==set(range(454,501))
members=[]
pending=a.output.with_suffix('.pending')
with tarfile.open(pending,'x:gz') as tar:
    for number in range(454,501):
        packages=list((base/'native_replay47_v1').glob(f'shard_*/{number}/input'))
        assert len(packages)==1
        package=packages[0]
        for file in sorted(package.rglob('*')):
            if not file.is_file():continue
            assert not file.is_symlink()
            relative=f'{number}/input/'+file.relative_to(package).as_posix()
            data=file.read_bytes()
            members.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            tar.add(file,arcname=relative,recursive=False)
        print('ARCHIVED_NATIVE_PACKAGE',number,flush=True)
    for name in ['arctic47_replay_acceptance_v1.json']:
        file=base/name;data=file.read_bytes();relative='evidence/'+name
        members.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        tar.add(file,arcname=relative,recursive=False)
with tarfile.open(pending,'r:gz') as tar:
    assert set(tar.getnames())=={x['path'] for x in members}
    for item in members:
        data=tar.extractfile(item['path']).read()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
pending.rename(a.output)
report=dict(status='PRIVATE_NATIVE_REPLAY_ARCHIVE_READBACK_VERIFIED',
    scope='47 native MANO-to-Sharpa hand/object kinematic baseline packages; no full-body G1, physical task, persona or Astra success',
    ids=list(range(454,501)),archive=str(a.output),bytes=a.output.stat().st_size,
    sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),members=members,
    all_members_readback_verified=True,source_arrays_or_timestamps_modified=False,
    public_redistribution_authorized=False,complete_benchmark_acceptance=False)
receipt=a.output.with_name(a.output.name+'.receipt.json')
with receipt.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps({k:v for k,v in report.items() if k!='members'}),flush=True)
