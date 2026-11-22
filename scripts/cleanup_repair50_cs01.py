"""Remove explicitly scoped, reproducible caches; preserve all source/evidence."""
from pathlib import Path
import json
import os
import shutil
import time

home = Path('/home/myid/zl00705').resolve()
project = home / 'RoboBench_interaction_20261010'
assert home.is_dir() and project.is_dir()
report = {'before': dict(zip(('total', 'used', 'free'), shutil.disk_usage(home))), 'removed': []}
partial = project / 'data/private/arctic47_authorized_20261019/body_models_incomplete_no_space_20261019'
if partial.exists():
    assert partial.resolve().is_relative_to(project.resolve()) and not partial.is_symlink()
    # A full CRC-verified source archive and a complete tmpfs copy must exist first.
    assert (partial.parent / 'archives/mano_v1_2.zip').stat().st_size == 175200815
    assert Path('/dev/shm/robobench_repair50_20261019/mano/mano_acquisition_receipt.json').exists()
    size = sum(p.stat().st_size for p in partial.rglob('*') if p.is_file() and not p.is_symlink())
    shutil.rmtree(partial)
    report['removed'].append({'path': str(partial), 'bytes': size, 'reason': 'failed extraction, reproducible from verified archive'})
for relative in ('.cache/warp', '.cache/ov', '.nv/ComputeCache'):
    root = home / relative
    if not root.exists() or root.is_symlink():
        continue
    assert root.resolve().is_relative_to(home)
    for p in root.rglob('*'):
        if p.is_symlink() or not p.is_file():
            continue
        st = p.stat()
        if st.st_uid != os.getuid() or time.time() - st.st_mtime < 86400:
            continue
        p.unlink()
        report['removed'].append({'path': str(p), 'bytes': st.st_size, 'reason': 'rebuildable compilation/shader cache, older than 24h'})
report['after'] = dict(zip(('total', 'used', 'free'), shutil.disk_usage(home)))
report['removed_bytes'] = sum(p['bytes'] for p in report['removed'])
out = Path('/dev/shm/robobench_repair50_20261019/cache_cleanup_receipt.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != 'removed'}, indent=2))
