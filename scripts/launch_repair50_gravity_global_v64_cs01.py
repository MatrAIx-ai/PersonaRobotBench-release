"""Launch one bounded CPU diagnostic on CS01; never restart an existing output."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

root = Path(__file__).resolve().parents[1]
ram = Path('/dev/shm/robobench_repair50_resume_20261020')
old = Path('/dev/shm/robobench_repair50_20261019')
output = ram / 'ball606_gravity_global_seeds_v64'
receipt = ram / 'ball606_gravity_global_seeds_v64_launch.json'
assert not output.exists() and not receipt.exists(), 'Inspect existing run rather than relaunching'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH'] = ':'.join([
    str(root/'work/repair50_sharpa_ik_env/lib/python3.11/site-packages/cmeel.prefix/lib'),
    '/home/myid/zl00705/envs/sonic-isaac/lib/python3.11/site-packages/cmeel.prefix/lib',
    '/home/myid/zl00705/envs/sonic-isaac/lib'])
script = root/'scripts/fit_repair50_ball_gravity_global_seeds_v64_cs01.py'
cmd = [str(root/'work/repair50_sharpa_ik_env/bin/python'), str(script),
       '--number', '606', '--input', str(old/'ball606_fixed_hand_object_fit_v24/initial.usdc'),
       '--base-fingers', str(old/'bimanual606_inferred_thumb_window_vector_v16/finger_adapter.json'),
       '--warm-geometry', str(ram/'ball606_canonical_continuation_v39/seed_9'),
       '--output', str(output)]
with (ram/'ball606_gravity_global_seeds_v64.log').open('xb') as log:
    process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(pid=process.pid, command=cmd, output=str(output),
              script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
              bounded_contact_hypotheses=10, max_geometric_nfev=60, max_support_nfev=40,
              task_acceptance='NOT_VALIDATED')
receipt.write_text(json.dumps(record, indent=2))
print(json.dumps(record))
