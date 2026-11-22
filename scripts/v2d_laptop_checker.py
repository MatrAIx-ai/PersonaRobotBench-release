"""Frozen object-state checks for the new G1 laptop policy task, not source replay.

The old Sharpa/source-path contract is retained separately. This policy task
requires opening, actual unsupported grip/lift/transport, and released placement.
Its semantic outcome is not trajectory similarity or persona consistency.
"""
import numpy as np
from scipy.spatial.transform import Rotation


CONTRACT = {
    'schema':'b07_g1_laptop_policy_contract.v3','clip_id':454,
    'instruction':'Open the laptop lid at least 60 degrees, grip its base, lift it at least 5 cm clear of the desk and carry it at least 20 cm to another clear part of the same desktop, then put it down flat and release it.',
    'opening_rad':float(np.deg2rad(60)), 'carry_lid_min_rad':float(np.deg2rad(50)),
    'contact_N':.05,'minimum_contact_s':.1,'unsupported_lift_m':.05,'unsupported_hold_s':.5,
    'planar_transport_m':.20,'settled_s':1.,'linear_speed_m_s':.03,'angular_speed_rad_s':.2,
    'hinge_pivot_error_m':.01,'hinge_axis_error_rad':.05,'joint_tolerance_rad':.001,
    'loaded_penetration_m':.002,'root_tilt_rad':.35,'root_drop_m':.10,
    'support_height_slack_m':.005,'final_base_tilt_rad':float(np.deg2rad(15)),
    'upstream_success_labels':False,
    'provenance':{
        'opening_lift_contact':'Shared authored ARCTIC operation/lift thresholds, frozen before this policy episode.',
        'lift_measurement':'Five centimetres of whole-object clearance: the lowest transformed source-hull point across both parts must be at least5cm above the measured upper tabletop surface. Body-origin rise alone can be caused by tilting and is only diagnostic. Numeric lift/hold thresholds are unchanged; v1/v2 frozen scores are not replaced.',
        'placement_limits':'One second, .03m/s, .2rad/s inherited from the accepted auxiliary454 contract.',
        'transport':'Benchmark-authored20cm net planar transport of the base center of mass during unsupported grip. The same point determines final relocation; rotating an offset body frame is not relocation. Numeric distances are unchanged and not fitted to outcomes.',
        'final_relocation':'The final released location must also be at least20cm from the start; an out-and-back motion is not another part of the desk.',
        'tabletop':'Require actual upward tabletop force, object support geometry at the tabletop height and complete XY footprint containment. Desk legs are not placement supports.',
        'lid':'Ten degree allowance relative to the 60degree opening goal; prevents closed-laptop transport passing.',
        'source_path':'Exact archived path matching belongs to separately reported source similarity, not this new semantic policy task. No old certificate is superseded.',
        'grip':'Base grip may use opposing thumb/finger normals within one hand or opposing loaded normals from both hands. Unsupported transport excludes non-hand robot support. This follows the instruction without prescribing one grasp style; numeric contact/hold thresholds are unchanged. No attachments or object pose commands permitted.',
        'persona':'No preference or style label inferred from a source identity.'}}


def intervals(mask,t,duration):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return [(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if t[b-1]-t[a]>=duration-1e-8]


def whole_object_clearance(positions,rotations,provenance,geometry=None):
    """Minimum actual hull height above the desk, independent of body origins."""
    minima=[]
    for part in range(2):
        if geometry is not None:
            vertices=np.asarray(geometry['object_'+str(part)],float)
        else:
            # A rotated local AABB is conservative when exact hulls are absent.
            lo,hi=np.asarray(provenance['object_local_bounds_m'][part],float)
            corners=np.array([[a,b,c] for a in (0,1) for b in (0,1) for c in (0,1)])
            vertices=lo+corners*(hi-lo)
        if vertices.ndim!=2 or vertices.shape[1]!=3 or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('Finite measured object hull vertices required')
        heights=rotations[part].as_matrix()[:,2,:]@vertices.T+positions[:,part,2,None]
        minima.append(heights.min(1))
    return np.minimum(*minima)-max(provenance['table_top_surface_z_range_m'])


def base_reference_positions(positions,rotations,provenance):
    point=np.asarray(provenance['base_center_of_mass_local_m'],float)
    if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Finite base model center of mass required')
    return rotations[0].apply(point)+positions[:,0]


def base_grip_measurement(x,start_index,provenance,contact_threshold):
    """Method-neutral hand grip; reject torso/forearm cradling as unsupported."""
    read=lambda key:np.asarray(x[key])[start_index:]
    thumb,finger=read('thumb_force_vector_N')[:,0],read('finger_force_vector_N')[:,0]
    tn,fn=np.linalg.norm(thumb,axis=-1),np.linalg.norm(finger,axis=-1)
    single=((np.sum(thumb*finger,axis=-1)<-.2*tn*fn)&(tn>contact_threshold)&(fn>contact_threshold)).any(1)
    paths=provenance['contact_diagnostic_body_paths'];filters=provenance['contact_diagnostic_environment_paths']
    matrix=read('robot_environment_force_N')
    if matrix.shape!=(len(single),len(paths),len(filters),3) or not np.isfinite(matrix).all():
        raise ValueError('Complete normal-force measurements for both hands and non-hand bodies required')
    indices=[[i for i,p in enumerate(paths) if '/'+side+'_hand/' in p] for side in ('left','right')]
    if not all(indices):raise ValueError('Both hand contact channels required')
    base=filters.index('/World/object/bottom');parts=[base,filters.index('/World/object/top')]
    vectors=[matrix[:,ids,base].sum(1) for ids in indices];norms=[np.linalg.norm(v,axis=-1) for v in vectors]
    bimanual=(np.sum(vectors[0]*vectors[1],axis=-1)<-.2*norms[0]*norms[1])&(norms[0]>contact_threshold)&(norms[1]>contact_threshold)
    nonhand=[i for i in range(len(paths)) if i not in indices[0] and i not in indices[1]]
    other=np.linalg.norm(matrix[:,nonhand][:,:,parts],axis=-1).sum((1,2))>contact_threshold
    return single|bimanual,other,{'one_hand_base_grip_frames':int(single.sum()),
        'bimanual_base_grip_frames':int(bimanual.sum()),'nonhand_object_contact_frames':int(other.sum())}


def score_trace(x, *, start_index, limits, provenance, contract=CONTRACT, geometry=None):
    """Consume actual telemetry. Missing fields are errors, never fabricated zeros."""
    t=np.asarray(x['time_s'],float)[start_index:]
    if len(t)<3 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or np.diff(t).max()>1/240+1e-7:
        raise ValueError('Continuous measured 240Hz telemetry required')
    read=lambda key:np.asarray(x[key])[start_index:]
    pos,quat,vel=read('object_position_m'),read('object_quaternion_wxyz'),read('object_velocity')
    hand,thumb,finger=read('hand_force_N'),read('thumb_force_vector_N'),read('finger_force_vector_N')
    floor,support=read('object_floor_force_N'),read('object_support_force_N')
    q,v=read('joint_position_rad'),read('joint_velocity_rad_s')
    for key in x:
        if np.asarray(x[key]).dtype.kind in 'fi' and not np.isfinite(np.asarray(x[key])).all():
            raise ValueError('Nonfinite actual measurements: '+key)
    if pos.shape!=(len(t),2,3) or quat.shape!=(len(t),2,4) or vel.shape!=(len(t),2,6):
        raise ValueError('Both measured object parts required')
    r=[Rotation.from_quat(quat[:,i][:,[1,2,3,0]]) for i in range(2)]
    rel=r[0].inv()*r[1];angle=np.unwrap(-rel.as_rotvec()[:,2])
    ideal=Rotation.from_rotvec(np.c_[np.zeros(len(t)),np.zeros(len(t)),-angle])
    axis_error=(ideal.inv()*rel).magnitude();pivot=np.linalg.norm(pos[:,0]-pos[:,1],axis=1)
    c=contract; contacted=hand.sum((1,2))>c['contact_N']
    grasp,nonhand_contact,grip_metrics=base_grip_measurement(x,start_index,provenance,c['contact_N'])
    open_intervals=intervals(contacted,t,c['minimum_contact_s'])
    opening_indices=[]
    for a,b in open_intervals:
        reached=np.flatnonzero((angle[a:b]-angle[a]>=c['opening_rad'])&(angle[a:b]-angle[0]>=c['opening_rad']))
        if len(reached):opening_indices.append(a+int(reached[0]))
    controlled_open=bool(opening_indices)
    opened_at=t[min(opening_indices)] if opening_indices else np.inf
    lift=pos[:,0,2]-pos[0,0,2]
    clearance=whole_object_clearance(pos,r,provenance,geometry)
    base_reference=base_reference_positions(pos,r,provenance)
    unsupported=(support.sum(1)<c['contact_N'])&(floor.sum(1)<c['contact_N'])
    held=unsupported&grasp&~nonhand_contact&(clearance>=c['unsupported_lift_m'])&(angle>=c['carry_lid_min_rad'])&(t>=opened_at)
    carries=intervals(held,t,c['unsupported_hold_s'])
    displacement=max([float(np.linalg.norm(base_reference[a:b,:2]-base_reference[a,:2],axis=1).max()) for a,b in carries] or [0.])
    tabletop=read('object_tabletop_support_force_N')
    released=(hand.sum((1,2))<c['contact_N'])&~nonhand_contact&(tabletop.sum(1)>c['contact_N'])
    settled=released&(np.linalg.norm(vel[:,:,:3],axis=-1).max(1)<=c['linear_speed_m_s'])&(np.linalg.norm(vel[:,:,3:],axis=-1).max(1)<=c['angular_speed_rad_s'])
    endings=intervals(settled,t,c['settled_s'])
    placed=bool(endings and endings[-1][1]==len(t))
    table=np.asarray(provenance['table_xy_bounds_m'])
    corners=np.array([[a,b,d] for a in (0,1) for b in (0,1) for d in (0,1)])
    full_support=True;lowest=[]
    tail=t>=t[-1]-c['settled_s']
    for part in range(2):
        bounds=np.asarray(provenance['object_local_bounds_m'][part])
        vertices=(bounds[0]+corners*(bounds[1]-bounds[0])) if geometry is None else np.asarray(geometry['object_'+str(part)])
        world=np.stack([r[part][i].apply(vertices)+pos[i,part] for i in np.flatnonzero(tail)])
        full_support &= bool(np.all(world[...,:2]>=table[0]-1e-4) and np.all(world[...,:2]<=table[1]+1e-4))
        if geometry is not None:
            edges=np.asarray(geometry['table_xy_equations'])
            full_support &= bool(np.all(world[...,:2]@edges[:,:2].T+edges[:,2]<=1e-4))
        lowest.append(world[:,:,2].min(1))
    zmin,zmax=provenance['table_top_surface_z_range_m']
    supported_height=bool(np.all(np.asarray(lowest)>=zmin-c['support_height_slack_m']) and
                          np.all(lowest[0]<=zmax+c['support_height_slack_m']))
    up_local=r[0][0].inv().apply([0,0,1]);base_up=r[0][tail].apply(up_local)
    base_flat=bool(np.all(base_up[:,2]>=np.cos(c['final_base_tilt_rad'])))
    final_relocation=float(np.linalg.norm(base_reference[-1,:2]-base_reference[0,:2]))
    checks={'hand_controlled_opening':bool(controlled_open),'unsupported_gripped_lift':bool(carries),
            'unsupported_planar_transport':displacement>=c['planar_transport_m'],
            'final_relocated_placement':final_relocation>=c['planar_transport_m'],
            'released_settled_placement':placed,'fully_on_desk':full_support,
            'at_tabletop_height':supported_height,'base_flat_on_table':base_flat,
            'hinge_intact':bool(pivot.max()<=c['hinge_pivot_error_m'] and axis_error.max()<=c['hinge_axis_error_rad']),
            'no_floor_drop':not bool((floor>c['contact_N']).any())}
    root=read('root_position_m');root_q=read('root_quaternion_wxyz')
    up=Rotation.from_quat(root_q[:,[1,2,3,0]]).apply([0,0,1]);tilt=np.arccos(np.clip(up[:,2],-1,1))
    limit_error=np.maximum(limits[:,0]-q,q-limits[:,1]).max()
    physical={'finite_continuous_measurement':True,'root_upright':bool(tilt.max()<c['root_tilt_rad'] and root[:,2].min()>root[0,2]-.1),
        'no_nonfoot_floor_contact':bool(read('nonfoot_floor_force_N').max()<c['contact_N']),
        'joint_limits':bool(limit_error<=c['joint_tolerance_rad']),
        'loaded_hand_object_depth':bool(read('loaded_hand_penetration_m').max()<=c['loaded_penetration_m']),
        'all_colliders_enabled':provenance['collision_disabled_count']==0,
        'no_external_attachments_or_state_commands':all(provenance[k]==0 for k in ('runtime_object_pose_commands','runtime_root_pose_commands','external_object_forces','hand_object_constraints'))}
    # This screen is deliberately scoped. Global mesh/self-contact geometry,
    # actuator speed/effort and positive controls still require their audits.
    status='FAIL' if not all(physical.values()) else 'NOT_EVALUATED'
    return {'task_success':all(checks.values()),'task_status':'PASS' if all(checks.values()) else 'FAIL',
        'task_checks':checks,'physical_quality':status,'physical_checks':physical,
        'physical_quality_missing':['Independent whole-body geometry audit','Actuator velocity/effort audit','Matched positive and negative physical controls'],
        'persona_status':'UNVERIFIED','persona_success':None,
        'persona_gap':'Source identity and independent labels are available; no calibrated behavioral feature/semantic validation contract.',
        'metrics':{'opening_excursion_rad':float(np.ptp(angle)),'maximum_lift_m':float(lift.max()),
                    'maximum_whole_object_clearance_m':float(clearance.max()),
                    'maximum_lift_metric':'Legacy body-origin rise diagnostic; whole-object clearance determines lift success',
                    'transport_reference':'Base model center of mass',
                    **grip_metrics,
                    'legacy_base_origin_final_relocation_m':float(np.linalg.norm(pos[-1,0,:2]-pos[0,0,:2])),
                   'maximum_unsupported_planar_displacement_m':displacement,'maximum_root_tilt_rad':float(tilt.max()),
                   'final_planar_relocation_m':final_relocation,
                   'maximum_loaded_penetration_m':float(read('loaded_hand_penetration_m').max()),'maximum_joint_limit_violation_rad':float(max(0,limit_error))},
        'source_replay':False,'original_motion_modified':False,'complete_workflow_acceptance':False}


def main():
    import argparse,json,hashlib
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measurement-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.measurement_dir.resolve(strict=True)
    report=json.loads((root/'episode.json').read_text())
    contract=json.loads((root/'frozen_contract.json').read_text())
    if contract['schema']!=CONTRACT['schema']:raise ValueError('Use the frozen original scorer for this older episode; never silently rescore under changed criteria')
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    canonical=json.dumps(contract,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!=report['contract_sha256']:raise ValueError('Frozen criteria changed')
    if digest(Path(__file__))!=report['dependency_sha256']['v2d_laptop_checker']:raise ValueError('Run the exact frozen scorer snapshot for this episode')
    if digest(root/'measured_state.npz')!=report['trace_sha256']:raise ValueError('Measured trace changed')
    if digest(root/'private_geometry.npz')!=report['provenance']['private_geometry_sha256']:raise ValueError('Source geometry binding changed')
    with np.load(root/'measured_state.npz',allow_pickle=False) as z:x={key:z[key] for key in z.files}
    with np.load(root/'private_geometry.npz',allow_pickle=False) as z:geometry={key:z[key] for key in z.files}
    value=score_trace(x,start_index=report['start_index'],limits=np.asarray(report['joint_limits_rad']),
                      provenance=report['provenance'],contract=contract,geometry=geometry)
    with a.output.open('x',encoding='utf-8') as file:json.dump(value,file,indent=2)


if __name__=='__main__':main()
