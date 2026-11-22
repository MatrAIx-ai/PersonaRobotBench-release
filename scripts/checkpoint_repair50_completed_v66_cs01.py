"""Private checkpoint of completed diagnostics only; never includes active runs."""
from pathlib import Path
import hashlib
import json
import tarfile

root=Path(__file__).resolve().parents[1]
ram=Path('/dev/shm/robobench_repair50_resume_20261020')
names=['left607_hard_palm_joint18_31_v56','ball606_gravity_regions_v61','body_hand_coordinates47_v58',
       'source_body_position_adapter_v59','source_body_position_adapter_v60','source_body_position_adapter_v63']
files=[]
for name in names:
    folder=ram/name
    assert folder.resolve().parent==ram.resolve() and folder.is_dir()
    if name.startswith('source_body_position_adapter'):
        assert all((folder/str(n)/'report.json').exists() for n in (454,470))
    else:assert (folder/'report.json').exists()
    for path in folder.rglob('*'):
        assert not path.is_symlink()
        if path.is_file():files.append(path)
    log=folder.with_suffix('.log')
    if log.is_file():files.append(log)
    launch=ram/(name+'_launch.json')
    if launch.is_file():files.append(launch)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

members={p.relative_to(ram).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
destination=root/'outputs/repair50_resume_20261020/completed_source_and_contact_v66_private.tar.gz'
assert not destination.exists()
with tarfile.open(destination,'w:gz',compresslevel=3) as archive:
    for p in files:archive.add(p,arcname=p.relative_to(ram).as_posix(),recursive=False)
with tarfile.open(destination,'r:gz') as archive:
    assert len(archive.getmembers())==len(members)
    for member in archive.getmembers():
        assert member.isfile()
        data=archive.extractfile(member).read()
        assert len(data)==members[member.name]['bytes']
        assert hashlib.sha256(data).hexdigest()==members[member.name]['sha256']
assert all(sha(p)==members[p.relative_to(ram).as_posix()]['sha256'] for p in files)
receipt=dict(status='PASS_ARCHIVE_AND_ALL_MEMBER_SERVER_READBACK',private=True,
             bytes=destination.stat().st_size,sha256=sha(destination),members=members,full_task_acceptances=0,
             warning='v59 body adapter has incorrect rest-basis convention; retained historical failure, superseded by explicit v60/v63')
destination.with_name('completed_source_and_contact_v66_private.receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k!='members'}))
