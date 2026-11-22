#!/usr/bin/env python3
"""Prepare at most ten individually bound AUTSL source-scene commands.

Default is a CPU plan only. --bind additionally executes exact first-frame CPU
binding; neither mode starts SAM2, reconstruction GPU jobs, rendering or export.
Candidates must be actually inspected before the explicit review/export stages.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from batch100_source_scene import ROOT, artifact, verified, locations, plan, bind


def check_eligibility(row, render, review, retarget):
    for key in ('sample_id', 'dataset'):
        if row[key] != render[key] or row[key] != review[key]:
            raise ValueError('Render/review sample identity mismatch')
    if row['dataset'] != 'autsl' or row['user_id'] != render['user_id']:
        raise ValueError('Only exact reviewed AUTSL identities are eligible')
    if (review.get('actual_visual_inspection') is not True
            or row.get('full_video_decode') != 'PASS'
            or render.get('full_source_sequence_rendered') is not True
            or render['frames_written'] != row['frames']
            or render['source_frames'] != row['frames']
            or render.get('original_inputs_unchanged') is not True
            or retarget.get('target_fit_gate', {}).get('passed') is not True):
        raise ValueError('Need full render, actual review and accepted target fit')
    if row['semantic_action'] != render['semantic_action']:
        raise ValueError('Semantic action mismatch')


def prepare(review_report, output, count=10, bind_frames=False):
    if type(count) is not int or not 1 <= count <= 10:
        raise ValueError('Bounded queue requires 1..10 samples')
    review_report, output = Path(review_report).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve existing queue evidence; select a fresh output')
    reviewed = json.loads(review_report.read_text())
    rows = reviewed['samples'][:count]
    if len(rows) != count or len({r['sample_id'] for r in rows}) != count:
        raise ValueError('Not enough distinct reviewed samples')
    manifest_path = ROOT / 'manifests/autsl.json'
    manifest = {r['sample_id']: r for r in json.loads(manifest_path.read_text())['samples']}
    entries = []
    for row in rows:
        rp = verified(row['evidence']); render = json.loads(rp.read_text())
        vp = verified(row['visual_review']); review = json.loads(vp.read_text())
        hp = verified(render['humanoid_retarget_evidence']); humanoid = json.loads(hp.read_text())
        check_eligibility(row, render, review, humanoid)
        sample = manifest[row['sample_id']]
        if sample['user_id'] != row['user_id'] or sample['action'] != row['semantic_action']:
            raise ValueError('Source manifest identity/action mismatch')
        if artifact(render['video'])['sha256'] != row['video_sha256']:
            raise ValueError('Reviewed neutral video changed')
        cfg_path = verified(humanoid['config'])
        attempt = cfg_path.parent.name
        loc = locations('autsl', row['sample_id'], attempt)
        if cfg_path != loc['humanoid_config'].resolve() or loc['output'].exists():
            raise ValueError('Need exact existing config and a new sample-local scene output')
        cfg = json.loads(cfg_path.read_text())
        accepted = verified(cfg['accepted_replay']); camera = verified(cfg['camera_coordinates'])
        body_path = verified(cfg['body_result']); body = json.loads(body_path.read_text())
        if body['status'] != 'PASS_RGB_BODY_HANDS_ONLY' or body['sample_id'] != row['sample_id'] or body['user_id'] != row['user_id']:
            raise ValueError('Body inference does not bind the reviewed sample')
        frame = body['frames'][0]
        if frame['local_frame_zero_based'] != 0:
            raise ValueError('Require the same sample first source frame')
        body_frame = verified({'path': str(body_path.parent / frame['frame_file']), 'sha256': frame['sha256']})
        planned = plan('autsl', row['sample_id'], attempt)
        entries.append({
            'dataset': 'autsl', 'sample_id': row['sample_id'], 'user_id': row['user_id'],
            'semantic_action': row['semantic_action'], 'frames_existing_reviewed_motion': row['frames'],
            'attempt': attempt, 'source_video_sha256': body['source_video_sha256'],
            'source_local_frame_zero_based': 0, 'original_source_frame_zero_based': frame['source_frame_zero_based'],
            'source_timestamp_ns': frame['source_timestamp_ns'], 'person_bbox_xyxy': frame['person_bbox_xyxy'],
            'person_detection_score': frame['person_detection_score'],
            'bbox_scope': 'Saved detector estimate on this exact body/source frame; not released segmentation ground truth.',
            'inputs': {'render': artifact(rp), 'actual_visual_review': artifact(vp), 'humanoid_retarget': artifact(hp),
                       'humanoid_config': artifact(cfg_path), 'accepted_hand_replay': artifact(accepted),
                       'camera_coordinates': artifact(camera), 'body_result': artifact(body_path),
                       'body_frame': artifact(body_frame), 'moge_clip_result': artifact(loc['clip_result'])},
            'paths': planned['paths'], 'commands': planned['commands'],
            'stages': {'binding': 'NOT_RUN', 'segmentation': 'NOT_RUN', 'mask_review': 'NOT_RUN',
                       'visible_geometry': 'NOT_RUN', 'source_scene_render': 'NOT_RUN'},
            'maximum_segmentation_images': 1, 'candidate_selection': 'REQUIRES_ACTUAL_VIEW_NO_AUTOMATIC_SCORE_SELECTION',
        })
    # All inputs validate before any sample is bound. Binding never mutates sources.
    if bind_frames:
        for entry in entries:
            result = bind(locations('autsl', entry['sample_id'], entry['attempt']))
            entry['binding'] = result
            entry['stages']['binding'] = result['status']
    output.mkdir(parents=True)
    result = {
        'status': 'CPU_BOUND_READY_FOR_COORDINATED_SAM2' if bind_frames else 'CPU_PLAN_ONLY',
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'review_report': artifact(review_report), 'manifest': artifact(manifest_path),
        'driver': artifact(ROOT / 'scripts/batch100_source_scene.py'), 'planner': artifact(__file__),
        'selection_rule': 'First ten rows in the fixed already-fit, full-rendered and actually reviewed 11-sample report; no running jobs selected.',
        'samples': entries, 'selected_samples': len(entries), 'users': sorted({r['user_id'] for r in entries}),
        'source_images_planned': len(entries), 'existing_motion_frames': sum(r['frames_existing_reviewed_motion'] for r in entries),
        'gpu_jobs_started': 0, 'public_upload_or_site_change': False, 'old_masks_or_room_instances_reused': False,
        'execution_order': ['CPU bind each exact frame', 'Root-coordinated one-image SAM2 per sample',
                            'Actually view original RGB and all candidate overlays',
                            'Select/reject candidate with concrete review note', 'CPU visible-surface export only after review',
                            'Root-coordinated source-bound humanoid render then decode/FK/visual audit'],
        'limits': ['Every source image/bbox/mask is per clip; sharing a signer does not authorize reusing a camera, mask or scene.',
                   'No image/depth inference rerun is needed: source-body and per-frame MoGe outputs already exist.',
                   'Predicted depth/intrinsics are not calibrated room geometry; occluded and out-of-image surfaces stay unknown.',
                   'Foreground removal can leave sizeable grey holes around smaller robots. No collision, floor contact or complete-room claim.',
                   'Source RGB, textures, masks and geometry remain private and ignored by Git; no public media from this queue is authorized here.',
                   'All ten currently eligible rows share signer0; this bounded queue is not evidence of multi-user scene coverage.'],
        'primary_metric': 'NOT_EVALUATED', 'final_scene_completeness_if_geometry_exports': 'PARTIAL',
    }
    path = output / 'plan.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    for stage in ('bind', 'segment'):
        # Executable commands are instructions only. No shell/GPU invocation here.
        (output / f'{stage}_commands.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd ' + str(ROOT) + '\n' +
            '\n'.join(r['commands'][stage] for r in entries) + '\n')
    return path, result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-report', type=Path, default=ROOT / 'reports/signing100_first11_cohort_visual_review.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--bind', action='store_true', help='CPU exact-frame binding only; never starts SAM2 or rendering')
    args = p.parse_args()
    path, result = prepare(args.review_report, args.output, args.count, args.bind)
    print(json.dumps({'status': result['status'], 'samples': result['selected_samples'],
                      'images': result['source_images_planned'], 'plan': str(path), 'gpu_jobs_started': 0}))
