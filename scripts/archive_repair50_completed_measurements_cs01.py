"""Copy completed private experiments to hash-verified archives, without deleting inputs."""
from pathlib import Path
import argparse, hashlib, json, shutil, tarfile

p=argparse.ArgumentParser()
p.add_argument('--folders',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

for folder in a.folders:
    assert folder.is_dir() and not folder.is_symlink()
    reports=list(folder.rglob('report.json'));assert reports,'No terminal measurement report'
    for report in reports:
        data=json.loads(report.read_text())
        rows=data.get('samples',[data]);assert rows
        assert all(row.get('status') not in (None,'RUNNING') for row in rows),f'Nonterminal report {report}'
    archive=a.output/(folder.name+'.tar.gz');receipt=a.output/(folder.name+'_receipt.json')
    if receipt.exists():
        saved=json.loads(receipt.read_text());assert sha(archive)==saved['archive_sha256']
        print(folder.name,'EXISTING_ARCHIVE_HASH_VERIFIED',flush=True);continue
    assert not archive.exists(),'Uncommitted archive must be inspected before retrying'
    assert shutil.disk_usage(a.output).free>512*1024**2
    members=[]
    with tarfile.open(archive,'x:gz') as tar:
        for file in sorted(folder.rglob('*')):
            if not file.is_file():continue
            assert not file.is_symlink()
            name=file.relative_to(folder).as_posix()
            members.append(dict(path=name,bytes=file.stat().st_size,sha256=sha(file)))
            tar.add(file,arcname=name,recursive=False)
    with tarfile.open(archive,'r:gz') as tar:
        assert set(tar.getnames())=={m['path'] for m in members}
        for m in members:
            assert hashlib.sha256(tar.extractfile(m['path']).read()).hexdigest()==m['sha256']
    receipt.write_text(json.dumps(dict(source_folder=str(folder),archive=str(archive),
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,members=members,
        all_members_readback_verified=True,source_artifacts_deleted=False),indent=2))
    print(folder.name,'ARCHIVE_ALL_MEMBERS_VERIFIED',len(members),archive.stat().st_size,flush=True)
