"""Opt-in actual sports policy runner at explicit simulator substep rates.

Keep the standard ball/3.05m hoop,distinct task criteria,source/persona handoff,
public sensor/action interface and decision budget. Never replay source motion.
Existing task interfaces and the source-motion player are not replaced.
"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import v2d_laptop_episode as core
import v2d_sports_policy_episode as sports


def setup_at_rate(hz,*args,**kwargs):
    sports.physics_step({'physics_hz':hz})
    c=sports.setup(*args,**kwargs);c['physics_hz']=hz
    return c


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--physics-hz',type=int,choices=(240,480,960))
    a,rest=p.parse_known_args()
    if a.physics_hz is None:
        if '--help' in rest or '-h' in rest:
            print(__doc__+'\nRequired:--physics-hz {240,480,960};other options match v2d_laptop_episode.py.');return 0
        p.error('Independent policy rate must be explicitly selected')
    sys.argv=[sys.argv[0],*rest]
    return core.main(setup_fn=lambda *x,**k:setup_at_rate(a.physics_hz,*x,**k),score_fn=sports.score,
        allowed_ids=sports.IDS,reset_fn=sports.reset,initial_gate_fn=sports.initial_placement_gate,
        entrypoint_path=__file__,description=__doc__,
        dependency_modules=('v2d_laptop_episode','v2d_sports_policy_episode','v2d_sports_policy_checker','sports_object_scoring'))


if __name__=='__main__':raise SystemExit(main())
