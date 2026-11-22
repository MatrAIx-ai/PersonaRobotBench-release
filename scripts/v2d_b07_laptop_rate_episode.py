"""Explicit B07 laptop physics-rate variant; actual public-sensor policy unchanged.

No retained action replay,source-human motion edit,threshold change or model
fallback. The installed runtime must match the explicitly supplied fingerprint.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import v2d_laptop_episode as core


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--physics-hz',type=int,choices=(240,480),required=True)
    parser.add_argument('--expected-core-sha256',required=True)
    args,remaining=parser.parse_known_args()
    digest=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    if digest!=args.expected_core_sha256:
        raise ValueError('Explicit laptop runtime fingerprint differs')
    original_setup=core.setup
    def setup(*positional,**keywords):
        c=original_setup(*positional,**keywords)
        c['physics_hz']=args.physics_hz
        return c
    sys.argv[1:]=remaining
    return core.main(setup_fn=setup,score_fn=core.score,entrypoint_path=__file__,
        dependency_modules=('v2d_laptop_episode',),allowed_ids=core.LAPTOP_USE_IDS,description=__doc__)


if __name__=='__main__':raise SystemExit(main())
