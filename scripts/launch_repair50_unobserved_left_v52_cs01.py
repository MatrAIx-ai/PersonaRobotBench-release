"""Unobserved left fingers only; no source or wrist edits, no task acceptance."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

root = Path(__file__).resolve().parents[1]
ram = Path('/dev/shm/robobench_repair50_resume_20261020')
output = ram/'left607_hardware_range_v52'
receipt = ram/'left607_hardware_range_v52_launch.json'
assert not output.exists() and not receipt.exists()
env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH'] = ':'.join([
    str(root/'work/repair50_sharpa_ik_env/lib/python3.11/site-packages/cmeel.prefix/lib'),
    '/home/myid/zl00705/envs/sonic-isaac/lib/python3.11/site-packages/cmeel.prefix/lib',
    '/home/myid/zl00705/envs/sonic-isaac/lib'])
script = root/'scripts/fit_repair50_unobserved_left_hardware_limits_v52_cs01.py'
cmd = [str(root/'work/repair50_sharpa_ik_env/bin/python'), str(script), '--number', '607',
       '--prior', str(root/'outputs/repair50_20261019/wrist_semantic_three607_v2/wrist_adapter.json'),
       '--warm-start', str(ram/'left607_delayed_bridge_v40/wrist_adapter.json'),
       '--fingers', str(ram/'left607_explicit_missing_fingers_v43.json'), '--output', str(output)]
with (ram/'left607_hardware_range_v52.log').open('xb') as log:
    process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(pid=process.pid, command=cmd, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
              source_and_wrist_edits=False, physical_success='NOT_VALIDATED')
receipt.write_text(json.dumps(record, indent=2))
print(json.dumps(record))
