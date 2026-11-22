"""Frozen authored valve-state checks for the six EPIC B03 tap clips.

Valve angle is a mechanical proxy. No fluid flow or source-motion fidelity is
claimed. Version-2 thresholds were frozen before its physical controls and
model evaluations; earlier development controls used the version-1 checker.
"""
import numpy as np

VERSION='epic_tap_authored_v2'
CLIPS={595:('P30_09_46','turn-off tap'),596:('P30_07_3','turn-off tap'),
       597:('P30_09_3','turn-on tap'),598:('P30_08_8','turn-on tap'),
       599:('P30_07_1','turn-on tap'),600:('P30_08_14','turn-off tap')}
LIMIT=np.pi/3
GATES=dict(angle_tolerance_rad=float(np.deg2rad(3)),tail_window_s=.5,
           max_gap_s=.051,max_tail_velocity_rad_s=.05,min_contact_force_n=.02,
           min_tool_clearance_m=.06,hold_a_min_s=2.,hold_b_max_s=.25,
           inspection_radius_m=.002,inspection_speed_max_m_s=.02,
           max_sampled_contact_force_n=25.,max_sampled_penetration_m=.001)
HOME=np.array([.20,-.20,1.14])


def goal(clip):
    return LIMIT if CLIPS[clip][1]=='turn-on tap' else 0.


def persona(variant):
    if variant not in ('A','B'):raise ValueError('Unknown persona')
    return dict(id=variant,source='designed_explicit_preference_not_source_identity',
        instruction=('Pause at the initial inspection position for at least 2 seconds before operating the tap.'
                     if variant=='A' else 'Operate the tap continuously without an extra pause at the initial inspection position (at most 0.25 seconds).')
            +' Return the tool clear of the handle afterwards.')


def check(trace,clip,variant):
    if clip not in CLIPS or variant not in ('A','B'):raise ValueError('Unknown clip/persona')
    if len(trace)<2:return dict(task_checker={'outcome':'FAIL'},persona_checker={'outcome':'FAIL'},physical_quality={'outcome':'FAIL'},reason='insufficient measured trace')
    a=np.asarray([[f['t'],f['angle_rad'],f['angular_velocity_rad_s'],f['contact_force_n'],*f['tool_position_m'],f['tool_speed_m_s']] for f in trace],float)
    if not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):raise ValueError('Nonfinite or nonmonotonic measured trace')
    dt=np.diff(a[:,0]);tail=a[a[:,0]>=a[-1,0]-GATES['tail_window_s']-1e-8]
    stable_window=tail[-1,0]-tail[0,0]>=GATES['tail_window_s']-.01 and dt.max()<=GATES['max_gap_s']
    angle_error=float(np.abs(tail[:,1]-goal(clip)).max())
    tail_velocity=float(np.abs(tail[:,2]).max())
    tool_clearance=float(np.min(np.linalg.norm(tail[:,4:7]-np.array([0,0,.93]),axis=1))-.12)
    initial_correct=abs(a[0,1]-(LIMIT-goal(clip)))<=GATES['angle_tolerance_rad']
    contact=float(a[:,3].max())
    # Circle vs oriented handle rectangle, restricted to overlapping Z slabs.
    # This is a sampled analytic fixture check, not a general collision audit.
    x=np.cos(a[:,1])*a[:,4]+np.sin(a[:,1])*a[:,5]
    y=-np.sin(a[:,1])*a[:,4]+np.cos(a[:,1])*a[:,5]
    dx=np.maximum.reduce([np.zeros(len(a)),-x,x-.12]);dy=np.maximum(0,np.abs(y)-.01)
    penetration=float(np.minimum(np.maximum(0,.012-np.hypot(dx,dy)),np.maximum(0,.024-np.abs(a[:,6]-.93))).max())
    physics=bool(initial_correct and dt.max()<=GATES['max_gap_s'] and np.all(a[:,1]>=-.04)
                 and np.all(a[:,1]<=LIMIT+.04) and np.all(a[:,4:7]>=np.array([-.35,-.35,.85]))
                 and np.all(a[:,4:7]<=np.array([.35,.35,1.3]))
                 and contact<=GATES['max_sampled_contact_force_n'] and penetration<=GATES['max_sampled_penetration_m'])
    task=bool(stable_window and angle_error<=GATES['angle_tolerance_rad']
              and tail_velocity<=GATES['max_tail_velocity_rad_s']
              and tool_clearance>=GATES['min_tool_clearance_m'] and contact>=GATES['min_contact_force_n'])
    in_inspection=(np.linalg.norm(a[:,4:7]-HOME,axis=1)<=GATES['inspection_radius_m']) & (a[:,7]<=GATES['inspection_speed_max_m_s'])
    exit_indices=np.flatnonzero(~in_inspection)
    end=int(exit_indices[0]) if len(exit_indices) else len(a)
    hold=float(a[max(0,end-1),0]-a[0,0])
    pref=hold>=GATES['hold_a_min_s'] if variant=='A' else hold<=GATES['hold_b_max_s']
    return dict(version=VERSION,task_checker={'outcome':'PASS' if task else 'FAIL'},
        persona_checker={'outcome':'PASS' if task and pref else 'FAIL','source':'authored A/B, not EPIC participant style'},
        physical_quality={'outcome':'PASS' if physics else 'FAIL'},source_persona='N/A',
        source_motion_fidelity='NOT VALIDATED',metrics=dict(angle_error_rad=angle_error,tail_velocity_rad_s=tail_velocity,
            tool_clearance_m=tool_clearance,peak_contact_force_n=contact,sampled_penetration_m=penetration,inspection_hold_s=hold,stable_window=bool(stable_window),initial_state_valid=bool(initial_correct)),
        frozen_gates=GATES)
