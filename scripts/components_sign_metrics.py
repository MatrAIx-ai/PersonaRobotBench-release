"""Measured motor-contract checker, not an ASL recognizer or persona classifier."""
import numpy as np
from components_hands import geometry
from components_sign_scene import measured_wrist_pitch


def measurements(frame, spec):
    palm = frame['bodies'][spec['palm_path']]
    return {
        't': frame['t'],
        'wrist_pitch_rad': measured_wrist_pitch(palm['quaternion_wxyz'], spec['palm_neutral_quaternion_wxyz']),
        'palm_anchor_error_m': float(np.linalg.norm(np.asarray(palm['position'])-spec['wrist_origin_world_m'])),
        'finger_geometry': geometry(frame['finger_joints']),
        'joint_positions_rad': frame['joint_positions_rad'],
    }


def score(rows, criteria, wrist_limit=.95):
    """Require a continuously closed fist during an ordered wrist excursion.

    Signals must come from measured body poses, never commanded targets. A
    neutral -> positive -> negative -> neutral motif (or reversed signs) is an
    authored actuator test. Numerical tolerances are engineering choices, not
    population-derived sign or individual-style labels.
    """
    if len(rows) < 2:
        return {'outcome': 'NOT_EVALUABLE', 'reason': 'Insufficient measurements'}
    times=np.array([r['t'] for r in rows],float)
    pitch=np.array([r['wrist_pitch_rad'] for r in rows],float)
    bends=np.array([[r['finger_geometry'][f]['bend_rad'] for f in ('thumb','index','middle','ring','little')] for r in rows])
    anchors=np.array([r['palm_anchor_error_m'] for r in rows],float)
    joints=np.array([r['joint_positions_rad'] for r in rows],float)
    finite=bool(all(np.isfinite(x).all() for x in (times,pitch,bends,anchors,joints)))
    monotonic=bool(np.all(np.diff(times)>0))
    max_gap=float(np.max(np.diff(times)))
    continuous=max_gap<=criteria['max_sample_gap_s']+1e-8
    if not finite or not monotonic or not continuous:
        return {'outcome':'NOT_EVALUABLE','reason':'Nonfinite, nonmonotonic or discontinuous physical measurements','finite':finite,'monotonic':monotonic,'max_sample_gap_s':max_gap}
    closed=(bends[:,0]>=criteria['thumb_bend_min_rad']) & np.all(bends[:,1:]>=criteria['finger_bend_min_rad'],axis=1)
    amp=criteria['wrist_excursion_min_rad']; neutral=criteria['neutral_tolerance_rad']
    state=0; first_sign=0; completed=[]; begin=None
    for t,p,c in zip(times,pitch,closed):
        if not c:
            state=0; first_sign=0; begin=None; continue
        if state==0 and abs(p)<=neutral:
            state=1; begin=float(t)
        elif state==1 and abs(p)>=amp:
            first_sign=1 if p>0 else -1; state=2
        elif state==2 and p*first_sign<=-amp:
            state=3
        elif state==3 and abs(p)<=neutral:
            completed.append({'start_s':begin,'end_s':float(t),'duration_s':float(t-begin)})
            state=1; begin=float(t)
    valid=[c for c in completed if criteria['motif_min_s']<=c['duration_s']<=criteria['motif_max_s']]
    window=criteria['final_hold_s']
    # Include the frame just before the boundary: no credit for a partial window.
    start=max(0,int(np.searchsorted(times,times[-1]-window,side='right')-1))
    final_ok=bool(times[-1]-times[start]>=window-1e-8 and np.all(closed[start:]) and np.all(np.abs(pitch[start:])<=neutral))
    anchor_ok=bool(np.max(anchors)<=criteria['palm_anchor_max_error_m'])
    wrist_ok=bool(np.max(np.abs(pitch))<=wrist_limit+.03)
    physical=finite and monotonic and anchor_ok and wrist_ok
    checks={'closed_fist_wrist_motif':bool(valid),'final_closed_fist_neutral_hold':final_ok,
            'finite_measurements':finite,'monotonic_time':monotonic,'anchored_palm':anchor_ok,'wrist_limit':wrist_ok}
    return {'outcome':'PASS' if all(checks.values()) else 'FAIL','scope':'AUTHORED_FIST_WRIST_MOTOR_CONTRACT',
            'checks':checks,'physical_checks_pass':physical,'completed_motifs':completed,'valid_motif_count':len(valid),
            'wrist_pitch_min_rad':float(pitch.min()),'wrist_pitch_max_rad':float(pitch.max()),
            'max_palm_anchor_error_m':float(anchors.max()),'closed_fist_fraction':float(closed.mean()),
            'final_finger_bend_rad':dict(zip(('thumb','index','middle','ring','little'),bends[-1].tolist())),
            'final_window_duration_s':float(times[-1]-times[start]),'max_sample_gap_s':max_gap,
            'full_asl_semantic_validation':'N/A','source_persona_success':'N/A',
            'unverified':['ASL S-hand thumb opposition','arm/body location','self collision','sign recognition','source-persona consistency']}
