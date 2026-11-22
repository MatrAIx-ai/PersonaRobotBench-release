"""Independent measured-state walking criteria, frozen before B09 Astra trials.

Scoped task: a free-base H1 walks forward on level ground for at least 8 s.
It does not establish Gait3D video fidelity, identity, cadence or source persona.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

VERSION = 'b09_upright_contact_walking_v1'
THRESHOLDS = dict(min_duration_s=8., min_forward_m=1., max_lateral_m=.6,
    root_height_min_m=.75, root_height_max_m=1.35, upright_cos_min=.85,
    min_stable_fraction=.98, contact_min_N=20., min_supported_fraction=.90,
    min_stance_entries_each=3, min_swing_entries_each=3, min_alternations=5,
    min_foot_height_range_m=.015, max_loaded_foot_median_speed_m_s=.20,
    max_root_step_m=.08, max_joint_velocity_rad_s=30., max_sample_gap_s=.025)

def score(trace, report):
    checks = {}
    metrics = {}
    try:
        assert len(trace)>2
        rows=[r for r in trace if r['t']>=2.]
        t=np.array([r['t'] for r in rows]);dt=np.diff(t)
        xyz=np.array([r['root_position'] for r in rows]);q=np.array([r['root_quaternion_wxyz'] for r in rows])
        feet=np.array([r['foot_positions'] for r in rows]);force=np.array([r['foot_contact_forces'] for r in rows])
        jv=np.array([r['joint_velocities'] for r in rows])
        checks['finite_measured_states']=bool(all(np.isfinite(x).all() for x in [t,xyz,q,feet,force,jv]))
        checks['dense_monotonic_measurements']=bool(np.all(dt>0) and max(dt)<=THRESHOLDS['max_sample_gap_s'])
        checks['unit_quaternions']=bool(np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-4))
        checks['free_base_physics']=report.get('gravity_m_s2')==9.81 and report.get('root_pose_writes_after_initialization')==0
        checks['actual_controller_invocations']=rows[-1]['policy_calls']>rows[0]['policy_calls']
        upright=1-2*(q[:,1]**2+q[:,2]**2)
        stable=(xyz[:,2]>=.75)&(xyz[:,2]<=1.35)&(upright>=.85)
        contact=force[:,:,2]>THRESHOLDS['contact_min_N']
        # Count sustained 60 ms phases; single-sample contact chatter is excluded.
        states=[]
        for foot in range(2):
            runs=[];last=None;start=0
            for i,state in enumerate(contact[:,foot].tolist()+[None]):
                if state!=last:
                    if last is not None and i-start>=3:runs.append((last,start,i))
                    last=state;start=i
            states.append(runs)
        entries=[sum(s for s,_,_ in runs) for runs in states]
        swings=[sum(not s for s,_,_ in runs) for runs in states]
        starts=sorted((start,f) for f,runs in enumerate(states) for s,start,_ in runs if s)
        alternations=sum(starts[i][1]!=starts[i-1][1] for i in range(1,len(starts)))
        speed=np.linalg.norm(np.diff(feet,axis=0)[:,:,:2],axis=2)/dt[:,None]
        med=[]
        for f in range(2):
            loaded=contact[:-1,f]&contact[1:,f]
            med.append(float(np.median(speed[loaded,f])) if loaded.any() else 1e9)
        metrics=dict(duration_s=float(t[-1]-t[0]),forward_m=float(xyz[-1,0]-xyz[0,0]),
            lateral_m=float(abs(xyz[-1,1]-xyz[0,1])),stable_fraction=float(stable.mean()),
            supported_fraction=float(contact.any(axis=1).mean()),stance_entries=entries,swing_entries=swings,
            alternations=alternations,foot_height_range_m=np.ptp(feet[:,:,2],axis=0).tolist(),
            loaded_foot_median_speed_m_s=med,max_root_step_m=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).max()),
            max_joint_velocity_rad_s=float(np.abs(jv).max()))
        checks.update(sustained_duration=metrics['duration_s']>=8.,forward_locomotion=metrics['forward_m']>=1.,
            bounded_lateral_drift=metrics['lateral_m']<=.6,upright_stable=metrics['stable_fraction']>=.98,
            supported_body=metrics['supported_fraction']>=.90,alternating_stance=min(entries)>=3 and alternations>=5,
            alternating_swing=min(swings)>=3,feet_leave_ground=min(metrics['foot_height_range_m'])>=.015,
            stance_not_sliding=max(med)<=.20,no_base_jumps=metrics['max_root_step_m']<=.08,
            bounded_joint_velocity=metrics['max_joint_velocity_rad_s']<=30.)
    except (KeyError,ValueError,IndexError,AssertionError,TypeError) as e:
        checks['valid_measured_trace']=False
        metrics['error']=repr(e)
    return dict(version=VERSION,outcome='PASS' if checks and all(checks.values()) else 'FAIL',
        checks=checks,metrics=metrics,thresholds=THRESHOLDS,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Authored level-ground forward walking only; source fidelity and source persona NOT_VALIDATED')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    result=score(json.loads((a.run/'trace.json').read_text()),json.loads((a.run/'verification.json').read_text()))
    result['trace_sha256']=hashlib.sha256((a.run/'trace.json').read_bytes()).hexdigest()
    (a.run/'walking_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
