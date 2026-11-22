"""Compose four native Isaac panel renders into a labeled 2x2 README GIF."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageStat

p = argparse.ArgumentParser()
p.add_argument('--renders', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
panels = [(119, 'Open a jar'), (177, 'Clear a cutting board'),
          (116, 'Retrieve from a cupboard'), (601, 'Put on headphones')]
manifests = [json.loads((a.renders/str(n)/'manifest.json').read_text()) for n, _ in panels]
source_count = len(manifests[0]['frames'])
assert source_count == 100 and all(len(m['frames']) == source_count for m in manifests)
indexes = [round(i*(source_count-1)/79) for i in range(80)]
count = len(indexes)
font = ImageFont.truetype('DejaVuSans.ttf', 18)
small = ImageFont.truetype('DejaVuSans.ttf', 13)
width, height = 420, 378
images = []
for index in indexes:
    image = Image.new('RGB', (width*2, height*2), '#101b2a')
    draw = ImageDraw.Draw(image)
    for i, ((number, title), manifest) in enumerate(zip(panels, manifests)):
        x, y = (i % 2)*width, (i // 2)*height
        frame = manifest['frames'][index]
        with Image.open(a.renders/str(number)/frame['path']) as source:
            draw.text((x+12, y+8), f'{number} | {title}', font=font, fill='#f1f6ff')
            image.paste(source.convert('RGB').resize((420, 315), Image.Resampling.LANCZOS), (x, y+38))
        draw.text((x+12, y+356), f"Sim t={frame['t']:5.1f}s  |  scripted contact reference", font=small, fill='#b8cadc')
    draw.line((width, 0, width, height*2), fill='#53657b', width=2)
    draw.line((0, height, width*2, height), fill='#53657b', width=2)
    images.append(image)
# Shared palette prevents color changes between independently quantized frames.
atlas = Image.new('RGB', (420, 378*((count+9)//10)))
for i, index in enumerate(range(0, count, 10)):
    atlas.paste(images[index].resize((420, 378)), (0, i*378))
palette = atlas.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
quantized = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
gif = a.output/'v2d_representative_2x2.gif'
quantized[0].save(gif, save_all=True, append_images=quantized[1:],
                  duration=[400]+[120]*(count-2)+[1200], loop=0, optimize=True, disposal=2)
images[0].save(a.output/'v2d_representative_2x2_poster.jpg', quality=92)
with Image.open(gif) as check:
    assert check.n_frames == count and check.size == (840, 756)
    assert check.info['loop'] == 0
    for index in range(count):
        check.seek(index)
        assert max(ImageStat.Stat(check.convert('RGB')).stddev) > 8
    for i in range(4):
        box = ((i % 2)*width, (i // 2)*height+38, (i % 2+1)*width, (i // 2)*height+353)
        first = images[0].crop(box).tobytes()
        assert any(images[j].crop(box).tobytes() != first for j in range(1, count))
        manifests[i]['frames'] = [dict(t=manifests[i]['frames'][j]['t'], phase=manifests[i]['frames'][j]['phase']) for j in indexes]
result = dict(schema_version=1, compute_host='CS01', layout='2x2', numbers=[n for n, _ in panels],
              renderer='Isaac Sim RTX / measured authored contact states', physics_resimulated=False,
              source_human_motion_included=False, frames=count, size=[840, 756],
              playback='Each full reference is independently condensed; panel timestamps show simulation time. Not speed-comparable.',
              gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(), bytes=gif.stat().st_size,
              validation='PASS: all frames decoded and all four panels animate', panels=manifests)
(a.output/'v2d_representative_2x2.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k: v for k, v in result.items() if k != 'panels'}, indent=2))
