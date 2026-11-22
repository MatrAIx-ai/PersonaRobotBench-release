"""Collect model coverage, independent simulation/replay results and previews."""
import json
import hashlib
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/task_models62';index=json.loads((ROOT/'motion_player/task_models/index.json').read_text())
cpu=json.loads((out/'cpu_audit.json').read_text()) if (out/'cpu_audit.json').exists() else {}
physics=json.loads((out/'isaac_validation.json').read_text()) if (out/'isaac_validation.json').exists() else {}
replay=[]
for row in index['samples']:
    path=out/'source_replay'/f"{row['number']:03d}"/'verification.json'
    if path.exists():
        result=json.loads(path.read_text())
        scene=ROOT/row['scene']/'initial.usda'
        current=(result.get('task_model_sha256')==hashlib.sha256(scene.read_bytes()).hexdigest() and
                 result.get('task_environment_sha256')==hashlib.sha256((ROOT/'motion_player/task_models/shared/environment.usda').read_bytes()).hexdigest())
        replay.append(dict(number=row['number'],status=result.get('status'),error=result.get('error'),
                           current_scene=current,task_group=result.get('task_group'),task_model_sha256=result.get('task_model_sha256')))
result=dict(clip_count=62,group_count=12,cpu_status=cpu.get('status'),
            physics_groups_pass=sum(g['status']=='PASS' for g in physics.get('groups',[])),
            replay_clips_pass=sum(r['status']=='PASS_ISAAC_RENDER' and r['current_scene'] for r in replay),
            replay_clips_checked=sum(r['current_scene'] for r in replay),policy_task_success_count=0,
            pending_numbers=[r['number'] for r in index['samples'] if not any(x['number']==r['number'] and x['status']=='PASS_ISAAC_RENDER' and x['current_scene'] for x in replay)],
            scope='Authored prop coverage and resource checks; zero successful policy demonstrations claimed',
            replay=replay)
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
sheet=Image.new('RGB',(960,4*265),'#202b38');draw=ImageDraw.Draw(sheet)
for i,group in enumerate(index['groups']):
    x=(i%3)*320;y=(i//3)*265
    path=out/group['task_group']/'settled.png'
    if path.exists():
        image=Image.open(path).convert('RGB');image.thumbnail((320,240));sheet.paste(image,(x,y))
    draw.text((x+5,y+242),group['task_group'],fill='white')
sheet.save(out/'models_contact_sheet.jpg',quality=92)
print(json.dumps({k:v for k,v in result.items() if k!='replay'}),flush=True)
