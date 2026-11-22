#!/usr/bin/env python3
"""Probe full-body/object reconstruction prerequisites without downloading weights.

HEAD requests use the existing Hugging Face credential in memory. No credential
or redirect URL is written to the report. Access-denied responses are preserved
as blockers; this script never follows alternative mirrors or weakens guards.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    ('full_body_and_hands', 'facebook/sam-3d-body-dinov3', 'model.ckpt'),
    ('full_body_config', 'facebook/sam-3d-body-dinov3', 'model_config.yaml'),
    ('body_geometry_model', 'facebook/sam-3d-body-dinov3', 'assets/mhr_model.pt'),
    ('object_geometry_config', 'facebook/sam-3d-objects', 'checkpoints/pipeline.yaml'),
]


def probe_access(stage: str, repo: str, filename: str, token: str | None) -> dict:
    url = f'https://huggingface.co/{repo}/resolve/main/{filename}'
    req = urllib.request.Request(url, method='HEAD')
    if token:
        req.add_header('Authorization', 'Bearer ' + token)
    result = {'stage': stage, 'repository': repo, 'filename': filename,
              'url': url, 'credential_present': bool(token), 'method': 'HEAD'}
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result.update(status='ACCESSIBLE', http_status=response.status,
                          content_length=response.headers.get('Content-Length'))
    except urllib.error.HTTPError as exc:
        result.update(status='BLOCKED', http_status=exc.code,
                      error_code=exc.headers.get('X-Error-Code'),
                      error_message=exc.headers.get('X-Error-Message'))
    except (urllib.error.URLError, TimeoutError) as exc:
        # Network exception text can contain proxy configuration; keep only class.
        result.update(status='UNVERIFIED', error_type=type(exc).__name__)
    return result


def run(v2d_root: Path, output: Path) -> dict:
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    probes = [probe_access(*row, token) for row in REQUIRED]
    revision = subprocess.run(['git', '-C', str(v2d_root), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    builds = []
    for module in ('v2d_sam3d_body', 'v2d_sam3d', 'v2d_foundation_pose'):
        path = v2d_root / 'reconstruction/modules' / module / 'docker/Dockerfile'
        lines = path.read_text().splitlines()
        builds.append({
            'module': module, 'dockerfile': str(path),
            'base_image_lines': [line for line in lines if line.startswith('FROM ')],
            'explicit_architecture_lines': [line for line in lines if 'TORCH_CUDA_ARCH_LIST=' in line],
            'native_runtime_validation': 'NOT_CHECKED_BY_ACCESS_PROBE',
        })
    result = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'v2d_commit': revision,
        'status': ('BLOCKED' if any(p['status'] == 'BLOCKED' for p in probes)
                   else 'CHECKPOINT_ACCESS_VERIFIED' if all(p['status'] == 'ACCESSIBLE' for p in probes)
                   else 'ACCESS_UNVERIFIED'),
        'checkpoint_access': probes, 'module_build_contracts': builds,
        'inference_performed_by_this_check': False,
        'runtime_evidence_report': 'reports/rgb_first_pilot.md',
        'scope': 'Full visible body + hands + manipulated object; ego hand-only is insufficient',
        'proposed_route': [
            'Same selected ActionSense interval, C01 exocentric RGB at source resolution',
            'MoGe intrinsics/depth + person detection + SAM3D-Body MHR body and hand mesh',
            'SAM2 object mask + SAM3D Objects geometry + FoundationPose object tracking',
            'Frame/time/coordinate alignment with explicit metric uncertainty',
            'MHR hand keypoint to robot adapter; preserve complete human reconstruction as artifact',
            'Robot/object retargeted trajectory loaded and replayed in Isaac',
        ],
        'unresolved': ([
            'Resolve the checkpoint access responses marked BLOCKED or UNVERIFIED above'
        ] if any(p['status'] != 'ACCESSIBLE' for p in probes) else []) + [
            'CUDA 12.4 / Torch 2.5.1 upstream images list architectures 8.0 through 9.0; '
            'native Blackwell execution requires separate runtime evidence; this probe only records upstream build contracts',
            'This access-only check does not validate MHR-to-robot conversion or body/object common coordinates',
            'Knife is the rigid manipulated-object target; cucumber cutting changes topology and '
            'must not be represented as one rigid tracked cucumber throughout the cut',
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'status': result['status'],
                      'http_statuses': [p.get('http_status') for p in probes]}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/rgb_first_preflight.json')
    args = parser.parse_args()
    report = run(args.v2d_root.resolve(), args.output)
    raise SystemExit(2 if report['status'] == 'BLOCKED' else 0)
