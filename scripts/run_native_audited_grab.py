"""Opt-in original native authored grab with read-only bounded-actuation audit."""
import argparse,sys
from pathlib import Path
import probe_v2d_bimanual_grasp as runner
import v2d_laptop_episode as core
from native_actuation_audit import install_native_observer

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--native-limit-certificate',type=Path,required=True);p.add_argument('--total-physics-frames',type=int,default=15360);a,remaining=p.parse_known_args()
    if not 1000<=a.total_physics_frames<=40000:raise ValueError('Bounded authored experiment clock required')
    sys.argv[1:]=remaining;advance=core.advance;execute=runner.execute
    def observed_advance(c,seconds,target):
        if not c.get('_native_observer_installed'):
            if c.get('ankle_controller','imu')!='imu':raise ValueError('This frozen comparison retains original native/IMU controller')
            install_native_observer(core,c,a.native_limit_certificate,__file__);c['_native_observer_installed']=True
        return advance(c,seconds,target)
    def observed_execute(c,report,save,control):
        report['scope']=__doc__+' Independent authored auxiliary only;not source/Astra/persona success. Original movement retained with explicit terminal hold padding.'
        execute(c,report,save,control)
        missing=a.total_physics_frames-len(c['trace'])
        if missing<0:raise RuntimeError('Positive exceeds declared matched clock;do not trim measured physics')
        if missing:core.advance(c,missing*c.get('physics_dt',1/240),c['target'])
        assert len(c['trace'])==a.total_physics_frames
        report.update(matched_clock_frames=a.total_physics_frames,terminal_padding_physics_frames=missing);save()
    core.advance=observed_advance;runner.execute=observed_execute
    return runner.main()

if __name__=='__main__':raise SystemExit(main())
