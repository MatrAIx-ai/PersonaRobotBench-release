"""Stop only this task's repository-wide Git/LFS scan under disk pressure."""
from pathlib import Path
import os
import signal
import json

repo=Path('/home/myid/zl00705/RoboBench_interaction_20261010/work/v2d_runtime_8c778f9').resolve()
targets=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        if p.stat().st_uid!=os.getuid():continue
        comm=(p/'comm').read_text().strip()
        if not comm.startswith('git'):continue
        cwd=(p/'cwd').resolve(strict=True)
        if cwd!=repo and not cwd.is_relative_to(repo):continue
        targets.append({'pid':int(p.name),'comm':comm})
    except (OSError,PermissionError):continue
for target in sorted(targets,key=lambda t:t['comm']!='git-lfs'):
    try:os.kill(target['pid'],signal.SIGTERM)
    except ProcessLookupError:pass
report={'reason':'Root filesystem exhausted; replace full-tree LFS scanning with selected-file verified hydration',
        'repository':str(repo),'terminated':targets,'other_repository_processes_affected':False}
Path('/dev/shm/robobench_repair50_20261019/lfs_scan_cancellation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
