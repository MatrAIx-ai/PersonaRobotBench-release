#!/usr/bin/env python3
"""Prepare the native SAM3D Body dependency overlay and shared HF cache.

Requires the existing .venv-v2d Blackwell-capable torch environment and a user
token with normal approval for facebook/sam-3d-body-dinov3. No paid API is used.
Does not replace Torch or install into the existing V2D environment.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from rgb_first_body import ROOT, REVISION, DINOV3_REVISION


DEPENDENCIES = [
    'pytorch-lightning==2.6.6', 'torchmetrics==1.9.0',
    'lightning-utilities==0.15.3', 'yacs==0.1.8', 'roma==1.6.1',
    'omegaconf==2.3.1', 'antlr4-python3-runtime==4.9.3', 'einops==0.8.2',
    'hydra-core==1.3.7', 'iopath==0.1.10', 'fvcore==0.1.5.post20221221',
    'pyrootutils==1.0.4', 'pycocotools==2.0.11', 'dill==0.4.1',
    'rich==15.0.0', 'tensorboard==2.21.0', 'jsonlines==4.0.0',
    'webdataset==1.0.2', 'braceexpand==0.1.7', 'portalocker==4.4.0',
    'termcolor==3.3.0',
]


def main():
    python = ROOT / '.venv-v2d/bin/python'
    uv = ROOT / '.tools/bin/uv'
    hf = ROOT / '.venv-v2d/bin/hf'
    for path in [python, uv, hf]:
        if not path.exists():
            raise FileNotFoundError(f'Existing pilot environment prerequisite missing: {path}')
    overlay = ROOT / '.venv-rgb-body-overlay'
    subprocess.run([str(uv), 'pip', 'install', '--python', str(python),
                    '--target', str(overlay), '--no-deps', *DEPENDENCIES], check=True)
    env = os.environ.copy()
    credentials = ROOT / '.tools/credentials/pilot_tokens.json'
    if not env.get('HF_TOKEN') and credentials.is_file():
        if credentials.stat().st_mode & 0o077:
            raise PermissionError('Credential file must be accessible only by its owner')
        env['HF_TOKEN'] = json.loads(credentials.read_text())['HF_TOKEN']
    # Hugging Face CLI reads credentials from the process environment, never
    # from a command-line token or a printed shell expansion.
    subprocess.run([str(hf), 'download', 'facebook/sam-3d-body-dinov3',
                    '--revision', REVISION, 'model.ckpt', 'model_config.yaml',
                    'assets/mhr_model.pt'], env=env, check=True)
    dino = ROOT.parent / 'dinov3'
    if not dino.exists():
        subprocess.run(['git', 'clone', '--no-checkout', '--filter=blob:none',
                        'https://github.com/facebookresearch/dinov3.git', str(dino)], check=True)
        subprocess.run(['git', '-C', str(dino), 'checkout', '--detach', DINOV3_REVISION], check=True)
    current = subprocess.check_output(['git', '-C', str(dino), 'rev-parse', 'HEAD'], text=True).strip()
    if current != DINOV3_REVISION:
        raise ValueError(f'Existing DINOv3 checkout differs; preserve it and provide a separate pinned checkout: {DINOV3_REVISION}')
    env['PYTHONPATH'] = os.pathsep.join([str(overlay),
        str(ROOT.parent / 'video_to_data/reconstruction/modules/v2d_sam3d_body/lib')])
    subprocess.run([str(python), '-c', 'import sam_3d_body; print("SAM3D Body import PASS")'],
                   env=env, check=True)


if __name__ == '__main__':
    main()
