"""Arrange unmodified Isaac Sim RGB screenshots into labeled comparison sheets."""
from pathlib import Path
import hashlib
import json
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent.parent
TASKS={'shared_desk':'Shared Desk',
       'glass_organization':'Glass Organization','lift_table':'Lift Table','travel_packing':'Travel Packing',
       'coffee_station':'Personalized Coffee Station Setup',
       'kitchen_organization':'Personalized Kitchen Organization',
       'shoe_storage':'Personalized Shoe Storage','laundry_organization':'Personalized Laundry Organization',
       'dining_table':'Dining Table Setup','bedside_table':'Bedside Table Setup',
       'mug_handover':'Personalized Handover','living_room':'Living Room Setup'}
import sys
sys.path.insert(0,str(ROOT))
from scripts.task_registry import FOLDERS as NEW_FOLDERS
from scripts.repository_paths import repository_path
for _folder in NEW_FOLDERS:
    _cfg=ROOT/"tasks"/_folder/'config/task.json'
    if _cfg.exists() and (ROOT/"tasks"/_folder/'previews/isaac_capture_manifest.json').exists():
        TASKS[_folder]=json.loads(_cfg.read_text())['title']

def font(size):
    try:return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:return ImageFont.load_default()

def main(only=None):
    tasks=TASKS
    if only:
        from scripts.task_registry import ALL_TASKS
        known={folder for _,_,folder in ALL_TASKS}
        if set(only)-known:raise ValueError('Unknown task packages: '+str(sorted(set(only)-known)))
        tasks={folder:json.loads((ROOT / "tasks" / folder/'config/task.json').read_text())['title'] for folder in sorted(only)}
    for folder,title in tasks.items():
        out=ROOT / "tasks" / folder/'previews'
        manifest=json.loads((out/'isaac_capture_manifest.json').read_text())
        images=[]
        renderers=[]
        personas=tuple(json.loads((ROOT / "tasks" / folder/'config/personas.json').read_text()))
        keys=('initial',*personas)
        for key in keys:
            record=manifest['captures'][key]
            path=repository_path(record['image'], ROOT)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['image_sha256']:
                raise RuntimeError('Capture hash mismatch: '+str(path))
            images.append(Image.open(path).convert('RGB'))
            renderers.append(record['renderer'])
        width,height=images[0].size
        if any(im.size!=(width,height) for im in images):raise RuntimeError('Image dimensions differ.')
        header,label,footer=105,65,70
        sheet=Image.new('RGB',(width*len(images),header+label+height+footer),'#f5f5f2')
        draw=ImageDraw.Draw(sheet)
        task_cfg=json.loads((ROOT / "tasks" / folder/'config/task.json').read_text())
        instruction=task_cfg['instruction']
        center=width*len(images)/2
        draw.text((center,28),title,font=font(38),fill='#17202a',anchor='mt')
        draw.text((center,75),instruction,font=font(25),fill='#405163',anchor='mt')
        # Process tasks: every user ends in the same state; they differ in how the robot gets there.
        outcome='same final state' if task_cfg.get('same_final_state') else 'example outcome'
        labels=('Shared initial scene',*(f'User {persona} · {outcome}' for persona in personas))
        for i,(im,text) in enumerate(zip(images,labels)):
            draw.text((width*(i+.5),header+20),text,font=font(29),fill='#17202a',anchor='mt')
            sheet.paste(im,(i*width,header+label))
        renderer=renderers[0].replace(' RealTimePathTracing','') if len(set(renderers))==1 else 'Isaac Sim'
        note=f'Captured in {renderer} · RTX real-time path tracing · Actual delivered USD geometry · Example outcomes are direct placements'
        draw.text((center,header+label+height+25),note,font=font(24),fill='#405163',anchor='mt')
        path=out/'isaac_persona_comparison.png';sheet.save(path)
        manifest['comparison']={'image':str(path.relative_to(ROOT)),'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'operation':'Original captured RGB pixels pasted without resizing or image alteration; labels added outside screenshots.'}
        (out/'isaac_capture_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('Assembled',path.relative_to(ROOT))

if __name__=='__main__':main(set(sys.argv[1:]) or None)
