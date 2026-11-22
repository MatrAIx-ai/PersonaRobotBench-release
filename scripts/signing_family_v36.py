"""Candidate sourced TID AILE wrist-contact measurements; not yet task acceptance.

Declared engineering approach/hold interpretation of MEB printed15/PDF30.
Independent physical source/shape/contact controls remain required. This module
cannot emit TaskPASS while those calibration terms are incomplete.
"""
import numpy as np
VERSION='TID-AILE-WRIST-CONTACT-COMPONENT-CANDIDATE-36.0'

def check(series):
    if len(series)<15:raise ValueError('insufficient measured frames')
    t=np.array([f['t'] for f in series],float)
    gap=np.array([f['patch_gap_widths'] for f in series],float)
    surface=np.array([f['palm_core_surface_gap_m'] for f in series],float)
    span=np.array([f['mean_hand_span_widths'] for f in series],float)
    pose=np.array([f['bilateral_curved_open_pose_at_abdomen'] for f in series],bool)
    clear=np.array([f['actual_body_nonpenetration'] for f in series],bool)
    points=np.array([f['patch_points_widths'] for f in series],float)
    if points.shape!=(len(t),2,3) or not all(np.isfinite(x).all() for x in [t,gap,surface,span,points]) or np.any(span<=0) or np.any(gap<0) or np.any(surface<0) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite nonnegative dense30fps measured geometry required')
    dt=np.diff(t);speed=np.max(np.linalg.norm(np.diff(points,axis=0),axis=2),axis=1)/dt
    quiet=speed+.005<=.04
    ready=None
    for a in range(len(t)-5):
        b=a+5
        if pose[a:b+1].all() and clear[a:b+1].all() and (gap[a:b+1]>=.5*span[a:b+1]).all() and quiet[a:b].all():ready=b;break
    terms=dict(separated_quiescent_bilateral_ready=ready is not None,actual_entire_episode_nonpenetration=bool(clear.all()))
    metrics=dict(ready_frame=ready)
    if ready is not None:
        contact=(gap<=.15*span)&(surface<=.002)&pose&clear
        hits=np.flatnonzero(contact[ready+1:]);first=int(hits[0]+ready+1) if len(hits) else None
        terms.update(nonvacuous_approach=bool(gap[ready]-gap[-1]>=.35*span[ready]),manual_pose_throughout=bool(pose[ready:].all()),final_contact_hold=bool(contact[-6:].all() and quiet[-5:].all()),single_approach_no_reopening=bool(np.max(gap[ready:]-np.minimum.accumulate(gap[ready:]))<=.05*np.min(span[ready:])))
        if first is None:terms['contact_reached']=False
        else:
            duration=float(t[first]-t[ready]);terms.update(contact_reached=True,bounded_approach_duration=.25<=duration<=3.,contact_then_hold_without_release=bool(contact[first:].all()),measured_approach_motion=bool(np.any(-np.diff(gap[ready:first+1])/np.diff(t[ready:first+1])-.005>.08)))
            metrics.update(first_contact_frame=first,approach_duration_s=duration)
    return dict(version=VERSION,automatic_task_success='NOT_VALIDATED',authored_task_success='NOT_VALIDATED',source_persona_success='N/A',component_status='COMPONENT_PASS' if all(terms.values()) else 'MEASURED_CONSTRAINT_FAIL',terms=terms,metrics=metrics,sufficiency=False,gaps=['Actual source-consistent curved/open thumb/finger shape positive and confusions','Actual proximal-patch contact, region and readback calibration','Physical positive/noop/wrong-order/repeated/wrong-location/wrong-patch controls and visual reviews','Prospective complete class contract and distinct policy episodes'])

def observe(trace,v,patch_mapping,hand_mapping,landmarks,calibration):
    from pathlib import Path
    from signing_tid_abdomen_v3 import observe as abdomen
    from signing_go_v3 import observe as hands
    from signing_digit_geometry_v8 import measure as digits
    from signing_wrist_patch_v35 import observe_patches
    from signing_pair_contact_v33 import PairContact
    from signing_hand_body_guard_v1 import HandBodyGuard
    regions=abdomen(trace,v,calibration,landmarks);shapes=hands(trace,v);pair=PairContact(hand_mapping);guard=HandBodyGuard();names=[Path(x).name for x in v['link_paths']];out=[]
    for raw,region,shape in zip(trace,regions,shapes):
        patch=observe_patches(raw,v,patch_mapping);core=pair.measure(raw,v,'left_hand_C_MC','right_hand_C_MC');physical=guard.measure(raw,v);width=region['shoulder_width_m'];pelvis=np.array(raw['link_positions_m'][names.index('pelvis')]);mcp=digits(raw,v);pose=True;spans=[]
        for side in ['left','right']:
            h=shape['hands'][side];spans.append(h['hand_span_m']);thumb=h['thumb_tip_palm_span'];pose &= bool(region['hands'][side]['abdomen_proxy'] and thumb[0]>=.5 and abs(thumb[2])<=.5 and h['digits']['thumb']['curvature_deg']<=30 and all(25<=h['digits'][d]['curvature_deg']<=110 and .7<=h['digits'][d]['reach_ratio']<=.99 and abs(mcp[side][d]['proximal_radial_splay_rad'])<=.25 for d in ['index','middle','ring','pinky']))
        out.append(dict(t=raw['t'],patch_gap_widths=patch['patch_distance_m']/width,palm_core_surface_gap_m=core['gap_m'],mean_hand_span_widths=float(np.mean(spans)/width),patch_points_widths=[((np.array(patch['patch_points_world_m'][s])-pelvis)/width).tolist() for s in ['left','right']],bilateral_curved_open_pose_at_abdomen=pose,actual_body_nonpenetration=physical['nonpenetration'] and core['nonpenetration'],patch=patch,core_pair=core,physical_guard=physical))
    return out
