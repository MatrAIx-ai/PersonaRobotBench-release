"""Persist completed private diagnostics, excluding active runs and prior FK archives."""
from pathlib import Path
import hashlib
import json
import tarfile

ram = Path('/dev/shm/robobench_repair50_resume_20261020')
root = Path(__file__).resolve().parents[1]
destination = root/'outputs/repair50_resume_20261020/contact_diagnostics_v50_private.tar.gz'
receipt = destination.with_name('contact_diagnostics_v50_private.receipt.json')
assert not destination.exists() and not receipt.exists()
excluded = ('smplx_source', 'left_joint607_18_30_v45', 'ball606_gravity_aware_v49')
files = sorted(p for p in ram.rglob('*') if p.is_file()
               and not any(p.relative_to(ram).parts[0].startswith(prefix) for prefix in excluded))
assert files

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

before = {p.relative_to(ram).as_posix(): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in files}
temporary = ram/'contact_diagnostics_v50_private.partial.tar.gz'
assert not temporary.exists()
with tarfile.open(temporary, 'w:gz', compresslevel=3) as archive:
    for path in files:
        archive.add(path, arcname=path.relative_to(ram).as_posix(), recursive=False)
with tarfile.open(temporary, 'r:gz') as archive:
    members = archive.getmembers()
    assert len(members) == len(files)
    for member in members:
        data = archive.extractfile(member).read()
        assert len(data) == before[member.name]['bytes']
        assert hashlib.sha256(data).hexdigest() == before[member.name]['sha256']
assert all(digest(p) == before[p.relative_to(ram).as_posix()]['sha256'] for p in files)
# Only a verified archive is copied to persistent storage. Original outputs stay.
import shutil
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(temporary, destination)
archive_sha = digest(temporary)
assert digest(destination) == archive_sha
record = dict(status='PASS_ARCHIVE_AND_ALL_MEMBER_READBACK', private_restricted_source_derivatives=True,
              archive=str(destination), bytes=destination.stat().st_size, sha256=archive_sha,
              excluded_active_or_previously_archived_prefixes=list(excluded),
              members=before, physical_task_acceptances=0)
receipt.write_text(json.dumps(record, indent=2))
print(json.dumps({k:v for k,v in record.items() if k!='members'}), flush=True)
