"""Verify a private CS01 replay delivery before unpacking into a fresh directory."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, tarfile

p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
receipt=json.loads(a.archive.with_name(a.archive.name+'.receipt.json').read_text(encoding='utf-8'))
assert receipt['status']=='PRIVATE_NATIVE_REPLAY_ARCHIVE_READBACK_VERIFIED'
assert receipt['all_members_readback_verified'] and not receipt['complete_benchmark_acceptance']
assert not receipt['source_arrays_or_timestamps_modified']
assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==receipt['sha256']
assert a.archive.stat().st_size==receipt['bytes']
destination=a.destination.resolve();pending=destination.with_name(destination.name+'.pending')
assert not destination.exists() and not pending.exists()
expected={x['path']:x for x in receipt['members']};assert len(expected)==len(receipt['members'])
with tarfile.open(a.archive,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(expected) and {m.name for m in members}==set(expected)
    assert sum(m.size for m in members)<5*1024**3
    for member in members:
        relative=PurePosixPath(member.name)
        assert member.isfile() and not relative.is_absolute() and '..' not in relative.parts
        assert '\\' not in member.name and ':' not in member.name
        assert pending.joinpath(*relative.parts).resolve().is_relative_to(pending.resolve())
    pending.mkdir()
    for member in members:
        item=expected[member.name];data=tar.extractfile(member).read()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
        file=pending.joinpath(*PurePosixPath(member.name).parts);file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb') as f:f.write(data)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
pending.rename(destination)
report=dict(status='PRIVATE_ARCHIVE_AND_UNPACKED_MEMBERS_HASH_VERIFIED',ids=receipt['ids'],
    archive_sha256=receipt['sha256'],members_verified=len(expected),scope=receipt['scope'],
    source_arrays_or_timestamps_modified=False,public_redistribution_authorized=False,
    complete_benchmark_acceptance=False,destination=str(destination))
with (destination/'local_readback_verification.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
