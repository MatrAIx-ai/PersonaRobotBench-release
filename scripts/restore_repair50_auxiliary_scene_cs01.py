"""Restore one byte-verified archived auxiliary scene, never overwrite a file."""
from pathlib import Path
import argparse,hashlib,json,tarfile

p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
root=(Path(__file__).resolve().parents[1]/'outputs/repair50_20261019').resolve()
assert a.receipt.resolve().is_relative_to(root)
r=json.loads(a.receipt.read_text());archive=Path(r['archive']).resolve();target=Path(r['original_scene']).resolve()
assert archive.is_relative_to(root/'archived_auxiliary_scene_caches_v1')
assert target.is_relative_to(root) and target.name=='private_initial_scene.usdc'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==r['archive_sha256']
with tarfile.open(archive,'r:gz') as tar:data=tar.extractfile(r['member']).read()
assert len(data)==r['original_bytes'] and hashlib.sha256(data).hexdigest()==r['original_sha256']
if target.exists():
    assert hashlib.sha256(target.read_bytes()).hexdigest()==r['original_sha256']
    print('ALREADY_RESTORED',target)
else:
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as stream:stream.write(data)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==r['original_sha256']
    print('RESTORED',target)
