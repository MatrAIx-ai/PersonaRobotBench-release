"""CS01 CPU contact sheets of the actual fresh native render captures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument('--audit-root', type=Path, required=True)
a = p.parse_args()
out = a.audit_root/'sheets'
out.mkdir(exist_ok=True)
groups = defaultdict(list)
for path in sorted((a.audit_root/'native').glob('*/verification.json')):
    row = json.loads(path.read_text())
    if row['status'] == 'PASS_ISAAC_RENDER':
        groups[row['dataset']].append((path.parent, row))
manifest = []
for dataset, rows in sorted(groups.items()):
    for offset in range(0, len(rows), 24):
        chunk = rows[offset:offset+24]
        canvas = Image.new('RGB', (1024, ((len(chunk)+3)//4)*216), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, (folder, row) in enumerate(chunk):
            capture = row['captures'][len(row['captures'])//2]
            with Image.open(folder/capture['path']) as im:
                canvas.paste(im.convert('RGB').resize((256, 192)), ((j % 4)*256, (j//4)*216))
            draw.text(((j % 4)*256+6, (j//4)*216+194),
                      f"#{row['number']} frame {capture['frame']}", fill='black')
        name = f'{dataset}_{offset//24+1:02d}.jpg'
        canvas.save(out/name, quality=90)
        manifest.append(dict(path=name, numbers=[r['number'] for _, r in chunk],
                             scope='Actual middle-frame RGB captures; no object/task-success inference.'))
(out/'manifest.json').write_text(json.dumps(manifest, indent=2))
print('Contact sheets:', len(manifest), 'clips:', sum(len(r['numbers']) for r in manifest))
