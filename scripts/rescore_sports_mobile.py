"""Recompute reports from measured private traces; never reruns/writes motion."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from robot_motion_similarity import compare
from sports_object_scoring import score
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];catalog=json.loads((root/'motion_player/index.json').read_text())
for file in a.input.glob('*/report.json'):
    report=json.loads(file.read_text())
    for row in report['samples']:
        if row['physics_status']!='PASS':continue
        n=row['number'];playback=catalog['samples'][n-1]['playback'];base=root/'outputs/recheck700_20261015/input/motion_player/bundles'/playback['bundle'];meta=json.loads((base/playback['metadata']).read_text());source=base/meta['motion'];digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==row['source_motion_sha256']
        with np.load(source,allow_pickle=False) as s,np.load(file.parent/f'{n:03d}/executed_robot_trace.npz',allow_pickle=False) as e:row['motion_similarity']=compare(s,e)
        with np.load(file.parent/f'{n:03d}/object_trace.npz',allow_pickle=False) as x:row.update(score(x,json.loads((root/f'motion_player/task_models/groups/{row["task_group"]}/object_success.json').read_text())))
        row['task_and_retention_pass']=bool(row['success'] and row['motion_similarity'].get('retention_gate_pass',False));assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
        (file.parent/f'{n:03d}/result.json').write_text(json.dumps(row,indent=2)+'\n')
    file.write_text(json.dumps(report,indent=2)+'\n')
print('RESCORED_PRIVATE_MEASURED_TRACES',flush=True)
