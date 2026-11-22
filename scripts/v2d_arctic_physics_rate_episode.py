"""Opt-in G1 policy physics substeps;never replay/retime archived human motion.

The existing action protocol,decision horizon,source/persona handoff and distinct
task checkers are retained. Only the independent policy simulator rate changes.
Existing task interfaces and default source-review behavior are not replaced.
"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import v2d_laptop_episode as core
import v2d_arctic_policy_episode as articulated
from v2d_laptop_reference import LAPTOP_USE_IDS
from v2d_arctic_policy_reference import IDS

ALLOWED_IDS=tuple(sorted(set(IDS)|set(LAPTOP_USE_IDS)))


def setup_at_rate(rate,root,handoff,scene,output,clip_id):
    if type(rate) is not int or rate not in (240,480,960):raise ValueError('Explicit supported physics substep rate required')
    if clip_id not in ALLOWED_IDS:raise ValueError('Registered ARCTIC G1 task required')
    setup=core.setup if clip_id in LAPTOP_USE_IDS else articulated.setup
    c=setup(root,handoff,scene,output,clip_id)
    c['physics_hz']=rate
    c['policy_physics_rate_adapter']={'physics_hz':rate,'scope':'Independent policy simulation only;no source-human arrays,reference timepoints or model decision horizons edited','driver_sha256':core.sha(__file__)}
    return c


def score(c):
    return (core.score if c['clip_id'] in LAPTOP_USE_IDS else articulated.score)(c)


def post_reset(c):
    c['provenance']['policy_physics_rate_adapter']=dict(c['policy_physics_rate_adapter'])
    c['provenance']['physics_hz']=c['physics_hz']
    c['provenance']['physics_dt_s']=c['physics_dt']
    if c['clip_id'] in IDS:articulated.initial_task_gate(c)


def main():
    own=argparse.ArgumentParser(add_help=False);own.add_argument('--physics-hz',type=int,choices=(240,480,960))
    args,rest=own.parse_known_args()
    if args.physics_hz is None:
        if '--help' in rest or '-h' in rest:
            print(__doc__+'\nRequired:--physics-hz {240,480,960};other options match v2d_laptop_episode.py.');return 0
        own.error('Independent policy rate must be explicitly selected with --physics-hz')
    sys.argv=[sys.argv[0],*rest]
    setup=lambda *a,**k:setup_at_rate(args.physics_hz,*a,**k)
    return core.main(setup_fn=setup,score_fn=score,allowed_ids=ALLOWED_IDS,entrypoint_path=__file__,post_reset_fn=post_reset,
        description=__doc__,dependency_modules=('v2d_laptop_episode','v2d_arctic_policy_episode','v2d_arctic_policy_reference','v2d_arctic_policy_checker'))


if __name__=='__main__':raise SystemExit(main())
