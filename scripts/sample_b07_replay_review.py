"""Extract six actual frames from an already verified measured replay.

Creates an inspection sheet,not a manual-review verdict. Does not render,
simulate,change source data or infer task/persona/physical success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
from PIL import Image, ImageDraw


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(case):
    audit = json.loads((case/'replay_audit.json').read_text())
    video = Path(audit['video'])
    if not audit['technical_replay_binding_verified'] or digest(video) != audit['video_sha256']:
        raise ValueError('Verified replay and exact video fingerprint required')
    count, fps = audit['decoded_frame_count'], audit['fps']
    if count < 6 or fps <= 0:
        raise ValueError('Replay cannot supply six distinct video frames')
    output, receipt = case/'review6_samples.jpg', case/'review6_indices.json'
    if output.exists() or receipt.exists():
        raise ValueError('Existing inspection artifacts;inspect rather than overwrite')
    indices = [round(k*(count-1)/5) for k in range(6)]
    items = []
    canvas = Image.new('RGB', (1920, 1152), 'white')
    draw = ImageDraw.Draw(canvas)
    with tempfile.TemporaryDirectory(prefix='b07-review6-', dir='/dev/shm') as folder:
        for k, index in enumerate(indices):
            frame = Path(folder)/f'frame_{index}.png'
            command = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(video),
                       '-vf', f'select=eq(n\\,{index})', '-frames:v', '1', str(frame)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            with Image.open(frame) as image:
                if list(image.size) != audit['resolution']:
                    raise ValueError('Decoded frame resolution differs from verified video')
                x, y = (k % 2)*960, (k//2)*384
                draw.text((x+6, y+4), f"ID{audit['id']} actual video frame{index} time{index/fps:.3f}s", fill='black')
                canvas.paste(image.convert('RGB').resize((960, 360)), (x, y+24))
            items.append(dict(index=index, video_time_s=index/fps, frame_sha256=digest(frame)))
    canvas.save(output, quality=95)
    receipt.write_text(json.dumps(dict(id=audit['id'], video_sha256=audit['video_sha256'],
        items=items, contact_sheet_sha256=digest(output), sampler_sha256=digest(Path(__file__)),
        manual_review='PENDING_ACTUAL_INSPECTION', scope='Six decoded frames;not whole-video human review',
        new_model_calls=0, new_physics_steps=0), indent=2)+'\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    args = parser.parse_args()
    print(sample(args.case))
