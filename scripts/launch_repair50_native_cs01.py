from pathlib import Path
import subprocess
import os
import json

root = Path('/home/myid/zl00705/RoboBench_interaction_20261010')
out = root / 'outputs/repair50_20261019/private_replay/native_verification'
assert not out.exists(), 'Use a fresh output for every verification'
out.mkdir(parents=True)
env = dict(os.environ, ISAAC_GPU_INDEX='3', OPENBLAS_NUM_THREADS='1', ACCEPT_EULA='Y', PYTHONPATH='',
           LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
           XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
           TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
cmd = ['/home/myid/zl00705/envs/sonic-isaac/bin/python', str(root/'scripts/recheck700_native_worker.py'),
       '--input-root', str(out.parent/'input'), '--output', str(out), '--gpu', '3', '--numbers', '605', '606', '607']
with (out/'worker.log').open('wb') as log:
    process = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(out/'launch.json').write_text(json.dumps({'pid':process.pid,'command':cmd,'scope':'SOURCE_REPLAY_ONLY_NOT_PHYSICAL_SUCCESS'},indent=2))
print(json.dumps({'pid':process.pid,'output':str(out)}))
