from pathlib import Path
import argparse
import json
import os
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--numbers', nargs='+', type=int, required=True)
p.add_argument('--gpu', type=int, required=True)
p.add_argument('--mode', choices=['source', 'held-negative'], required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--fits', type=Path, required=True)
p.add_argument('--wrist-adapter', type=Path)
p.add_argument('--finger-adapter', type=Path)
p.add_argument('--variants-dir',type=Path)
a = p.parse_args()
assert set(a.numbers) <= {605, 606, 607}
assert not a.output.exists()
a.output.mkdir(parents=True)
root = Path('/home/myid/zl00705/RoboBench_interaction_20261010')
env = dict(os.environ, ISAAC_GPU_INDEX=str(a.gpu), OPENBLAS_NUM_THREADS='1', ACCEPT_EULA='Y', PYTHONPATH='',
           LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
           XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
           TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
cmd = ['/home/myid/zl00705/envs/sonic-isaac/bin/python', str(root/'scripts/validate_sports_scene_replay_isaac.py'),
       '--numbers', *map(str,a.numbers), '--output', str(a.output), '--fitted-objects', str(a.fits),
       '--body-interpolation', 'linear', '--hand-interpolation', 'rigid-mount']
if a.mode == 'held-negative':
    cmd += ['--no-action']
if a.wrist_adapter:
    cmd += ['--wrist-adapter', str(a.wrist_adapter)]
if a.finger_adapter:
    cmd += ['--finger-adapter', str(a.finger_adapter)]
if a.variants_dir:
    variants=sorted(p for p in a.variants_dir.iterdir() if p.is_dir())
    assert variants and all(any((p/str(n)/'fit.json').is_file() for n in a.numbers) for p in variants)
    cmd += ['--variant-roots', *map(str,variants)]
with (a.output/'worker.log').open('wb') as log:
    process = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
receipt = {'pid':process.pid,'command':cmd,'mode':a.mode,'physics_validated':False}
(a.output/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
