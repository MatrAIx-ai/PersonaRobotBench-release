"""Authored complete jar cycle, independent of the source video's endpoint.

Version 1 gates are fixed before physical/model evaluation. The thread is an
explicit compliant mechanical proxy; the input videos do not validate its pitch.
"""
import numpy as np
from scipy.spatial.transform import Rotation

VERSION = 'authored_jar_open_recap_v3'
CLIPS = {144: 'S03_split2_label014', 157: 'S03_split2_label016', 180: 'S04_split1_label062'}
JAR_CENTER = np.array([0., 0., .782])
LID_CLOSED = np.array([0., 0., .85])
HOME = np.array([0., 0., .95])
INSPECTION = np.array([.12, 0., .91])
THREAD = dict(pitch_m=.004, turns=1., axial_stiffness=1800., radial_stiffness=2200.,
              damping=2., force_limit_n=8., torque_limit_nm=.1, friction_nm=.008,
              lid_mass_kg=.06, lid_radius_m=.049, lid_height_m=.016)
GATES = dict(max_gap_s=.026, final_window_s=.5, closed_angle_rad=.08,
             closed_gap_m=.0015, closed_xy_m=.002, min_open_gap_m=.04,
             min_open_lateral_m=.08, final_speed_m_s=.02, final_angular_speed_rad_s=.15,
             min_bilateral_contact_n=.05, max_contact_force_n=25., max_tilt_rad=.0873,
             min_tool_clearance_m=.06, pause_radius_m=.003, pause_speed_m_s=.01,
             pause_a_min_s=2., pause_b_max_s=.25, max_sampled_penetration_m=.001)


def persona(variant):
    if variant not in ('A','B'): raise ValueError('Unknown authored persona')
    return dict(id=variant, source='authored_preference_not_source_user_style', instruction=(
        'After opening, hold the lid still at the side inspection position for at least 2 seconds before recapping.' if variant=='A' else
        'Complete the cycle without an extra inspection pause (at most 0.25 seconds at the side inspection position).'))


def check(trace, clip, variant):
    if clip not in CLIPS or variant not in ('A','B'): raise ValueError('Unknown clip/persona')
    failed=dict(task_checker={'outcome':'FAIL'},persona_checker={'outcome':'FAIL'},physical_quality={'outcome':'FAIL'},source_persona='N/A')
    if len(trace)<3: return dict(failed,reason='Insufficient measured trace')
    t=np.array([f['t'] for f in trace],float);p=np.array([f['lid_position_m'] for f in trace]);q=np.array([f['lid_quaternion_wxyz'] for f in trace])
    v=np.array([f['lid_velocity'] for f in trace]);forces=np.array([f['jaw_contact_n'] for f in trace]);w=np.array([f['wrist_position_m'] for f in trace])
    engaged=np.array([f['thread_engaged'] for f in trace],bool)
    arrays=[t,p,q,v,forces,w]
    if not all(np.isfinite(x).all() for x in arrays) or np.any(np.diff(t)<=0):raise ValueError('Invalid measured trace')
    if not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-4):raise ValueError('Invalid quaternion')
    rot=Rotation.from_quat(q[:,[1,2,3,0]])
    # Match the existing jar scorer's pose-derived velocity. PhysX SDK velocity
    # can disagree with observed object transforms under constrained contacts.
    # Retain SDK values as diagnostics; all numeric gates remain unchanged.
    measured_v=np.zeros_like(v)
    measured_v[1:,:3]=np.diff(p,axis=0)/np.diff(t)[:,None]
    measured_v[1:,3:]=(rot[:-1].inv()*rot[1:]).as_rotvec()/np.diff(t)[:,None]
    # Independently reconstruct total lid rotation from measured orientation.
    yaw=np.unwrap(rot.as_euler('xyz')[:,2]);yaw-=yaw[0]
    tilt=np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1))
    gap=p[:,2]-LID_CLOSED[2];xy=np.linalg.norm(p[:,:2],axis=1)
    valid_time=np.diff(t).max()<=GATES['max_gap_s']
    opened=(~engaged)&(yaw>=2*np.pi-.08)&(gap>=GATES['min_open_gap_m'])&(xy>=GATES['min_open_lateral_m'])
    open_indices=np.flatnonzero(opened)
    # Include the preceding sample: an off-grid episode end otherwise yields a
    # window shorter than 0.5 s even after arbitrarily long stationary holds.
    # This checks a slightly LONGER interval; no acceptance threshold changes.
    begin=max(0,int(np.searchsorted(t,t[-1]-GATES['final_window_s'],side='right'))-1)
    tail=np.arange(len(t))>=begin
    stable_window=t[-1]-t[np.flatnonzero(tail)[0]]>=GATES['final_window_s']-.005
    initial=bool(engaged[0] and np.linalg.norm(p[0]-LID_CLOSED)<.002)
    closed=bool(np.all(engaged[tail]) and np.max(np.abs(yaw[tail]))<=GATES['closed_angle_rad']
        and np.max(np.abs(gap[tail]))<=GATES['closed_gap_m'] and np.max(xy[tail])<=GATES['closed_xy_m'])
    stationary=bool(np.max(np.linalg.norm(measured_v[tail,:3],axis=1))<=GATES['final_speed_m_s'] and np.max(np.linalg.norm(measured_v[tail,3:],axis=1))<=GATES['final_angular_speed_rad_s'])
    released=bool(np.max(forces[tail])<GATES['min_bilateral_contact_n'] and np.min(np.linalg.norm(w[tail]-p[tail],axis=1))>=GATES['min_tool_clearance_m'])
    held_open=bool(open_indices.size and np.any(opened & (forces.min(axis=1)>GATES['min_bilateral_contact_n'])))
    task=bool(initial and valid_time and stable_window and opened.any() and closed and stationary and released and held_open)
    in_pause=opened & (np.linalg.norm(p-INSPECTION,axis=1)<=GATES['pause_radius_m']) & (np.linalg.norm(measured_v[:,:3],axis=1)<=GATES['pause_speed_m_s'])
    pause=float(np.sum(np.diff(t)[in_pause[:-1]&in_pause[1:]]))
    pref=pause>=GATES['pause_a_min_s'] if variant=='A' else pause<=GATES['pause_b_max_s']
    # Thin lid versus oriented jaw boxes: projection onto the measured pad's
    # inward X normal. Z separation excludes approaches above the lid.
    penetrations=[]
    for f in trace:
        lp=np.array(f['lid_position_m']);lr=Rotation.from_quat(np.array(f['lid_quaternion_wxyz'])[[1,2,3,0]]).as_matrix()
        for jp,jq in zip(f['jaw_positions_m'],f['jaw_quaternions_wxyz']):
            jr=Rotation.from_quat(np.array(jq)[[1,2,3,0]]).as_matrix();delta=jr.T@(lp-np.array(jp))
            # Circle/rectangle projection with overlapping Z slabs. This is a
            # sampled fixture diagnostic, not continuous general collision QC.
            planar=np.maximum(np.abs(delta[:2])-np.array([.008,.014]),0.)
            penetrations.append(max(0.,min(.049-np.linalg.norm(planar),.014-abs(delta[2]))))
    penetration=max(penetrations,default=0.)
    physics=bool(initial and valid_time and np.all(p[:,2]>.73) and np.all(p[:,2]<1.15)
        and np.max(tilt)<=GATES['max_tilt_rad'] and np.max(forces)<=GATES['max_contact_force_n']
        and penetration<=GATES['max_sampled_penetration_m'])
    metrics=dict(opened_and_separated=bool(opened.any()),closed_again=closed,held_while_open=held_open,
        released_at_end=released,stationary_at_end=stationary,stable_window=bool(stable_window),
        final_window_coverage_s=float(t[-1]-t[begin]),inspection_pause_s=pause,
        final_angle_rad=float(yaw[-1]),max_open_angle_rad=float(yaw.max()),final_gap_m=float(gap[-1]),
        max_gap_m=float(gap.max()),final_xy_m=float(xy[-1]),max_tilt_rad=float(tilt.max()),
        peak_jaw_contact_n=float(forces.max()),sampled_penetration_m=float(penetration),initial_closed=initial,
        tail_pose_speed_m_s=float(np.linalg.norm(measured_v[tail,:3],axis=1).max()),
        tail_pose_angular_speed_rad_s=float(np.linalg.norm(measured_v[tail,3:],axis=1).max()),
        tail_sdk_speed_m_s=float(np.linalg.norm(v[tail,:3],axis=1).max()),
        tail_sdk_angular_speed_rad_s=float(np.linalg.norm(v[tail,3:],axis=1).max()),
        velocity_measurement='finite difference of saved measured poses; SDK values retained separately')
    return dict(version=VERSION,task_checker={'outcome':'PASS' if task else 'FAIL'},
        persona_checker={'outcome':'PASS' if task and pref else 'FAIL','source':'authored preference'},
        physical_quality={'outcome':'PASS' if physics else 'FAIL'},metrics=metrics,frozen_gates=GATES,
        source_persona='N/A',source_motion_fidelity='NOT VALIDATED')
