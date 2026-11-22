"""Launch two source-only morphology diagnostics, without modifying baseline replay."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

root=Path(__file__).resolve().parents[1]
ram=Path('/dev/shm/robobench_repair50_resume_20261020')
output=ram/'source_body_position_adapter_v63'
output.mkdir(exist_ok=False)
script=root/'scripts/derive_repair50_arctic_body_adapter_v63_cs01.py'
records=[]
for number in (454,470):
    command=['/home/myid/zl00705/envs/robobench-usd-audit/bin/python',str(script),
             '--number',str(number),'--output',str(output/str(number))]
    with (output/f'{number}.log').open('xb') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),start_new_session=True)
    records.append(dict(id=number,pid=process.pid,command=command,
                        source_only_derived_adapter=True,task_success='NOT_VALIDATED'))
receipt=dict(mapper_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),samples=records)
(output/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
