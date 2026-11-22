"""Authored functional G1 tasks on source CAD, not source-motion success labels.

Use: operate then close the articulation, grip the base and relocate it.
Grab: grip and relocate the closed object, without an operation requirement.
No fluid delivery, capsule insertion, preference or source-path claim is made.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
try:
    from .v2d_laptop_checker import CONTRACT as PHYSICS,score_trace as geometry_physics_screen,intervals,whole_object_clearance,base_reference_positions,base_grip_measurement
    from .v2d_arctic_policy_reference import family_for,expected_action,GRAB_IDS
except ImportError:
    from v2d_laptop_checker import CONTRACT as PHYSICS,score_trace as geometry_physics_screen,intervals,whole_object_clearance,base_reference_positions,base_grip_measurement
    from v2d_arctic_policy_reference import family_for,expected_action,GRAB_IDS


def contract_for(number):
    action=expected_action(number);family=family_for(number);operation=number not in GRAB_IDS
    noun={'ketchup':'ketchup bottle','capsulemachine':'capsule coffee machine','box':'box','laptop':'laptop'}[family]
    part={'ketchup':'flip-top cap','capsulemachine':'hinged top lever','box':'lid','laptop':'lid'}[family]
    prefix=f'Open the {noun}\'s {part} at least 60 degrees and close it within 10 degrees of its closed stop. ' if operation else ''
    c=deepcopy(PHYSICS);c.update(schema='b07_g1_articulated_policy_contract.v3',clip_id=number,
        object_family=family,source_semantic_action=action,operation_required=operation,closed_rad=float(np.deg2rad(10)),
        instruction=prefix+f'Grip the base of the closed {noun}, lift it at least 5 cm clear of the desk, carry it at least 20 cm to another clear part of the desktop, then put it down upright and release it.')
    c.pop('carry_lid_min_rad')  # Laptop open-lid transfer is a different task.
    c['provenance']={'scope':'Benchmark-authored functional operation and relocation protocol on source CAD. Original source arrays and success certificates are unchanged.',
        'source_semantics':'Released use/grab labels distinguish operation from retrieval; exact angles, distances and durations are authored, not released success labels.',
        'operation':'Use tasks require sustained hand-contact crossing of the absolute60degree opening angle, followed by sustained hand-controlled closing. Accepted initial angles may be within10degrees of the closed stop. Grab tasks have no opening requirement.',
        'grip':'Base grip permits opposing loaded thumb/finger normals within one hand or opposing loaded normal resultants from both hands. Non-hand robot contact invalidates unsupported carry. The instruction does not prescribe one grasp style. Hanging the body from its cap/lid is not a base grip. Contact/hold thresholds are unchanged.',
        'transport':'The whole object must clear the upper tabletop surface by at least5cm, with20cm base-center-of-mass travel during continuous unsupported base grip lasting0.5s, followed by20cm final net relocation of the same point. Body-frame rotation alone is not lift or transport; all numeric thresholds are unchanged.',
        'closed_transfer':'The articulation remains within10degrees of its closed stop during carry and final placement.',
        'physics':'Unchanged shared physical/geometry tolerances; no task-specific threshold fitting to outcomes.',
        'limits':'No claim to fluid dispensing, capsule insertion or separate latch mechanics.',
        'persona':'No behavioral preference inferred from user identity or source action labels.'}
    return c


def score_trace(x,*,start_index,limits,provenance,contract,geometry):
    # Reuse only validated geometry and physical diagnostics, not laptop task success.
    base=geometry_physics_screen(x,start_index=start_index,limits=limits,provenance=provenance,geometry=geometry)
    read=lambda k:np.asarray(x[k])[start_index:]
    t=read('time_s');p=read('object_position_m');q=read('object_quaternion_wxyz')
    rotation=[Rotation.from_quat(q[:,i][:,[1,2,3,0]]) for i in range(2)]
    angle=np.unwrap(-(rotation[0].inv()*rotation[1]).as_rotvec()[:,2]);c=contract
    hand=read('hand_force_N');contact=hand[:,1,:].sum(1)>c['contact_N']
    touched=intervals(contact,t,c['minimum_contact_s']);opened=[];closed=[]
    for a,b in touched:
        # The instruction names an absolute angle from the closed stop, not
        # another60degrees after contact begins at an accepted nonzero angle.
        hit=np.flatnonzero((angle[a:b]>=c['opening_rad'])&(angle[a]<c['opening_rad']))
        if len(hit):opened.append(a+int(hit[0]))
    opened_at=t[min(opened)] if opened else np.inf
    for a,b in touched:
        start=max(a,int(np.searchsorted(t,opened_at)))
        if start>=b:continue
        peak=start
        for i in range(start,b):
            if angle[i]>angle[peak]:peak=i
            if (abs(angle[i])<=c['closed_rad'] and angle[peak]-angle[i]>=c['opening_rad']-c['closed_rad']
                and t[i]-t[peak]>=c['minimum_contact_s']):
                closed.append(i);break
    operation=bool(opened and closed);ready=t[min(closed)] if closed else np.inf
    if not c['operation_required']:ready=t[0]
    grasp,nonhand_contact,grip_metrics=base_grip_measurement(x,start_index,provenance,c['contact_N'])
    unsupported=(read('object_support_force_N').sum(1)<c['contact_N'])&(read('object_floor_force_N').sum(1)<c['contact_N'])
    clearance=whole_object_clearance(p,rotation,provenance,geometry)
    reference=base_reference_positions(p,rotation,provenance)
    held=unsupported&grasp&~nonhand_contact&(clearance>=c['unsupported_lift_m'])&(np.abs(angle)<=c['closed_rad'])&(t>=ready)
    carries=intervals(held,t,c['unsupported_hold_s'])
    travel=max([float(np.linalg.norm(reference[a:b,:2]-reference[a,:2],axis=1).max()) for a,b in carries] or [0.])
    checks={k:base['task_checks'][k] for k in ['released_settled_placement','fully_on_desk','at_tabletop_height','base_flat_on_table','hinge_intact','no_floor_drop']}
    checks.update(controlled_open_then_close=operation if c['operation_required'] else True,
        unsupported_base_gripped_lift=bool(carries),unsupported_planar_transport=travel>=c['planar_transport_m'],
        final_relocated_placement=base['metrics']['final_planar_relocation_m']>=c['planar_transport_m'],
        closed_final_placement=bool(np.all(np.abs(angle[t>=t[-1]-c['settled_s']])<=c['closed_rad'])))
    return {**{k:base[k] for k in ['physical_quality','physical_checks','physical_quality_missing','persona_status','persona_success','persona_gap']},
        'task_success':all(checks.values()),'task_status':'PASS' if all(checks.values()) else 'FAIL','task_checks':checks,
        'metrics':{**base['metrics'],**grip_metrics,'maximum_unsupported_planar_displacement_m':travel,'controlled_opening':bool(opened),'controlled_closing':bool(closed)},
        'source_replay':False,'original_motion_modified':False,'complete_workflow_acceptance':False}


def main():
    import argparse,json,hashlib,sys
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--measurement-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.measurement_dir;report=json.loads((root/'episode.json').read_text());contract=json.loads((root/'frozen_contract.json').read_text())
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if contract!=contract_for(report['id']):raise ValueError('Use the frozen original scorer/contract for this episode')
    canonical=json.dumps(contract,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!=report['contract_sha256']:raise ValueError('Frozen contract binding changed')
    for name,module in [('v2d_arctic_policy_checker',sys.modules[__name__]),('v2d_laptop_checker',sys.modules[geometry_physics_screen.__module__])]:
        if digest(Path(module.__file__))!=report['dependency_sha256'][name]:raise ValueError('Scorer dependency changed')
    reference=sys.modules[expected_action.__module__]
    if digest(Path(reference.__file__))!=report['dependency_sha256']['v2d_arctic_policy_reference']:raise ValueError('Reference/intent mapping changed')
    if digest(root/'measured_state.npz')!=report['trace_sha256'] or digest(root/'private_geometry.npz')!=report['provenance']['private_geometry_sha256']:raise ValueError('Measurement/geometry changed')
    with np.load(root/'measured_state.npz',allow_pickle=False) as z:x={k:z[k] for k in z.files}
    with np.load(root/'private_geometry.npz',allow_pickle=False) as z:g={k:z[k] for k in z.files}
    value=score_trace(x,start_index=report['start_index'],limits=np.asarray(report['joint_limits_rad']),provenance=report['provenance'],contract=contract,geometry=g)
    with a.output.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


if __name__=='__main__':main()
