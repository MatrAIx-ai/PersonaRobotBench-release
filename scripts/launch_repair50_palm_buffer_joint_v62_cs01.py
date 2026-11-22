"""Unobserved left fingers only; no source or wrist edits, no task acceptance."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

root = Path(__file__).resolve().parents[1]
ram = Path('/dev/shm/robobench_repair50_resume_20261020')
output = ram/'left607_palm_buffer_joint24_35_v62'
receipt = ram/'left607_palm_buffer_joint24_35_v62_launch.json'
assert not output.exists() and not receipt.exists()
env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH'] = ':'.join([
    str(root/'work/repair50_sharpa_ik_env/lib/python3.11/site-packages/cmeel.prefix/lib'),
    '/home/myid/zl00705/envs/sonic-isaac/lib/python3.11/site-packages/cmeel.prefix/lib',
    '/home/myid/zl00705/envs/sonic-isaac/lib'])
script = root/'scripts/fit_repair50_palm_buffer_joint_v62_cs01.py'
cmd = [str(root/'work/repair50_sharpa_ik_env/bin/python'), str(script), '--number', '607',
       '--prior', str(root/'outputs/repair50_20261019/wrist_semantic_three607_v2/wrist_adapter.json'),
       '--warm-start', str(ram/'left607_hard_palm_joint18_31_v56/wrist_adapter.json'),
       '--fingers', str(ram/'left607_hard_palm_joint18_31_v56/finger_adapter.json'), '--output', str(output), '--seed-mode', 'warm', '--start-frame', '24', '--end-frame', '35', '--variables', 'left-all']
with (ram/'left607_palm_buffer_joint24_35_v62.log').open('xb') as log:
    process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(pid=process.pid, command=cmd, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
              source_body_or_clock_edits=False,explicit_left_wrist_adapter_may_change=True,bounded_iterations=60, physical_success='NOT_VALIDATED')
receipt.write_text(json.dumps(record, indent=2))
print(json.dumps(record))
