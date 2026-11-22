"""Input a numbered clip to view its source body with common task props.

Thresholds use the existing native review panel. Kinematic overlay cannot
validate grasp, material change or task success. NTU source stays local-only.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from motion_player import ensure_bundle,validate_bundle
from motion_criteria import show_criteria

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--number',type=int)
    p.add_argument('--list',action='store_true')
    p.add_argument('--isaac-python',default=os.environ.get('ISAAC_PYTHON',sys.executable))
    p.add_argument('--bundle-root',type=Path,help='Existing authorized bundle cache, including CS01 audit cache')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--export-only',action='store_true')
    p.add_argument('--frame-sweep',action='store_true')
    p.add_argument('--loops',type=int,default=1000)
    a=p.parse_args()
    models=json.loads((ROOT/'motion_player/task_models/index.json').read_text())
    if a.list:
        for group in models['groups']:print(group['task_group'],','.join(map(str,group['numbers'])))
        return
    if a.number is None:p.error('--number required unless --list')
    item=next((r for r in models['samples'] if r['number']==a.number),None)
    if item is None:p.error('Number is not in the 62-clip task-model set')
    index=json.loads((ROOT/'motion_player/index.json').read_text())
    row=index['samples'][a.number-1]
    alternate=(a.bundle_root or ROOT/'outputs/recheck700_20261015/input/motion_player/bundles')/row['playback']['bundle']
    if (alternate/'checksums.json').exists():
        validate_bundle(alternate);bundle=alternate
    else:
        bundle=ensure_bundle(row,index['commit'])
    output=ROOT/'outputs/task_model_replay'/f'{a.number:03d}';output.mkdir(parents=True,exist_ok=True)
    criteria=show_criteria(row,output)
    packet=json.loads(criteria.read_text())
    scene=ROOT/item['scene'];spec=json.loads((scene/'scene.json').read_text())
    packet['gui_text']='TASK PROPS REVIEW - NOT TASK SUCCESS\nSource body motion; authored props do not follow the hands.\n'+packet['gui_text']+'\n\nMissing success evidence:\n'+'\n'.join(spec['missing_success_evidence'])
    criteria.write_text(json.dumps(packet,ensure_ascii=False,indent=2),encoding='utf-8')
    command=[a.isaac_python,str(ROOT/'scripts/local_motion_replay.py'),'--sample',row['key'],'--bundle',str(bundle),
             '--output',str(output),'--task-model-dir',str(scene),'--criteria',str(criteria),'--loops',str(a.loops),
             '--graphics-api','dx12' if os.name=='nt' else 'vulkan']
    if row['playback'].get('kind')=='standalone':command+=['--standalone','--sample-metadata',row['playback']['metadata']]
    if a.export_only:command.append('--export-only')
    elif not a.headless:
        command.append('--gui')
        if packet.get('record'):command.append('--threshold-overlay')
    if a.frame_sweep:command+=['--frame-sweep','--verify-render']
    env={**os.environ,'PYTHONPATH':'','PYTHONUTF8':'1','ACCEPT_EULA':'Y'}
    audit_bin=ROOT/'outputs/recheck700_20261015/bin'
    if (audit_bin/'ffprobe').exists():env['PATH']=str(audit_bin)+os.pathsep+env.get('PATH','')
    subprocess.run(command,cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
