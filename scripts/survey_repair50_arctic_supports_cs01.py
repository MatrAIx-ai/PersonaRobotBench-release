"""Scene-support candidates across all 47 sources, never a physics PASS."""
from pathlib import Path
import argparse, json, os, subprocess, sys

p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
p.add_argument('--numbers',type=int,nargs='+',default=list(range(454,501)))
p.add_argument('--exact-convex-clearance',action='store_true')
p.add_argument('--additional-workbench',action='store_true',help='Audit common authored 0.90x0.60m, 0.75m-high lower workbench; source-only geometry')
a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
assert set(a.numbers)<=set(range(454,501)) and len(set(a.numbers))==len(a.numbers)
root = Path(__file__).resolve().parents[1]
packages = root/'outputs/repair50_20261019/native_replay47_v1'
rows = []
for number in a.numbers:
    package = next(packages.glob('shard_*/'+str(number)+'/input'))
    output = a.output/f'{number}.json'
    command = [sys.executable, str(root/'scripts/fit_repair50_arctic_support_cs01.py'),
               '--input', str(package), '--output', str(output)]
    if a.exact_convex_clearance:command.append('--exact-convex-clearance')
    if a.additional_workbench:command.extend(['--fixed-top-height-m','.75','--fixed-width-m','.9','--fixed-depth-m','.6'])
    with (a.output/f'{number}.log').open('x') as log:
        process = subprocess.run(command, cwd=root, env=dict(os.environ, OPENBLAS_NUM_THREADS='1'),
                                 stdout=log, stderr=subprocess.STDOUT)
    row = dict(id=number, evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
               support_report=str(output), status='ERROR', full_body_G1_clearance='NOT_RUN_MODEL_PENDING',
               physical_task_success='NOT_VALIDATED')
    if process.returncode == 0:
        result = json.loads(output.read_text())
        assert len(result['object_scene_offset_m']) == 3
        row['status'] = result['status']
    rows.append(row)
    report = dict(status='RUNNING' if len(rows) < len(a.numbers) else 'COMPLETED_SCENE_GEOMETRY_SURVEY',
                  expected_ids=a.numbers,exact_convex_clearance=a.exact_convex_clearance,additional_workbench=a.additional_workbench,
                  scope='Native-frame hand collision/support clearance only; no full G1 or physical-success claim',
                  source_motion_or_timestamps_changed=False, samples=rows)
    pending = a.output/'report.pending.json'; pending.write_text(json.dumps(report, indent=2)); pending.replace(a.output/'report.json')
    print(number, row['status'], flush=True)
