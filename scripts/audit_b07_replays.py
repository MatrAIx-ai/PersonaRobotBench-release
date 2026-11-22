"""Verify one trace-bound measured replay per B07 ID and make review sheets.

Decoding is not visual review. Contact sheets contain three sampled frames,
not a claim that every frame or task interaction has been visually inspected.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_replay(row, qualified):
    candidates = []
    for filename in row['trace_linked_render_receipts']:
        p = Path(filename)
        render = read(p)
        preferred = row.get('preferred_trace_sha256')
        if preferred and render.get('source_trace_sha256') != preferred:
            continue
        for episode in qualified:
            e = read(Path(episode))
            if render.get('source_trace_sha256') != e.get('trace_sha256'):
                continue
            if render.get('source_scene_sha256') != e.get('asset_scene_sha256'):
                continue
            video = p.parent/'measured_replay.mp4'
            if video.is_file():
                candidates.append((render.get('video_resolution', [0, 0])[0],
                    'dual' in str(p), str(p), episode, video, render))
    if not candidates:
        raise ValueError('No retained video bound to a qualified episode and executed asset scene')
    _, _, filename, episode, video, render = max(candidates, key=lambda x: x[:3])
    return Path(filename), Path(episode), video, render


def audit_one(args):
    row, qualified, output, ffmpeg = args
    result = dict(id=row['id'], issues=[], visual_review='PENDING',
        visual_review_scope='Three sampled frames; full-motion review not established')
    try:
        receipt, episode, video, render = select_replay(row, qualified)
        result.update(render_receipt=str(receipt), render_receipt_sha256=sha(receipt),
            episode=str(episode), episode_sha256=sha(episode), video=str(video),
            source_trace_sha256=render['source_trace_sha256'], video_sha256=sha(video))
        if result['video_sha256'] != render.get('video_sha256'):
            result['issues'].append('video_sha256')
        process = subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-threads', '1',
            '-i', str(video), '-map', '0:v:0', '-f', 'null', '-'],
            capture_output=True, text=True, timeout=240)
        result['full_decode_returncode'] = process.returncode
        if process.returncode or process.stderr.strip():
            result['issues'].append('full_video_decode')
            result['decode_diagnostic'] = process.stderr[:1200]
        capture = cv2.VideoCapture(str(video))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            result.update(decoded_frame_count=count, resolution=[width, height], fps=fps)
            if count != render.get('video_frames') or [width, height] != render.get('video_resolution') or abs(fps-render.get('video_fps', 0)) > 1e-6:
                result['issues'].append('video_metadata_binding')
            strip = Image.new('RGB', (1440, 210), 'white')
            draw = ImageDraw.Draw(strip)
            indices = [0, count//2, count-1]
            result['review_frame_indices'] = indices
            for column, index in enumerate(indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError('Cannot decode sampled review frame')
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((480, 180))
                strip.paste(image, (480*column, 30))
                draw.text((480*column+5, 8), f"ID {row['id']} | frame {index}/{count} | {index/fps:.2f}s", fill='black')
            sheet = output/f"clip_{row['id']}_samples.jpg"
            strip.save(sheet, quality=92)
            result['sample_strip'] = str(sheet)
        finally:
            capture.release()
    except Exception as error:
        result['issues'].append(f'{type(error).__name__}: {error}')
    result['technical_replay_binding_verified'] = not result['issues']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--qualified-scenes', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = read(a.inventory)
    qualified = {r['id']: r['qualified_episode_paths'] for r in read(a.qualified_scenes)}
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(audit_one, [(r, qualified[r['id']], output, ffmpeg) for r in rows]))
    sheets = []
    for index in range(0, len(results), 10):
        page = Image.new('RGB', (1440, 2100), 'white')
        for offset, result in enumerate(results[index:index+10]):
            if result.get('sample_strip'):
                with Image.open(result['sample_strip']) as strip:
                    page.paste(strip, (0, 210*offset))
        path = output/f'review_page_{index//10+1}.jpg'
        page.save(path, quality=94)
        sheets.append(dict(path=str(path), sha256=sha(path), ids=[r['id'] for r in results[index:index+10]]))
    summary = dict(schema='b07_measured_replay_binding.v1', ids=len(results),
        technical_verified_ids=sum(r['technical_replay_binding_verified'] for r in results),
        visual_reviewed_ids=0, visual_review_status='PENDING_MANUAL_SAMPLE_REVIEW',
        issues=[dict(id=r['id'], issues=r['issues']) for r in results if r['issues']],
        sheets=sheets, auditor_sha256=sha(Path(__file__)), ffmpeg_sha256=sha(Path(ffmpeg)),
        inventory_sha256=sha(a.inventory), qualified_scenes_sha256=sha(a.qualified_scenes),
        new_model_calls=0, new_physics_steps=0, git_push=False, assignment_writeback=False)
    (output/'per_id.private.json').write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n')
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
