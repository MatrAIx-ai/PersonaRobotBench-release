"""Object-state criteria for authored ARCTIC manipulation contracts.

Source human/kinematic trajectories cannot count as physical positive controls.
Missing telemetry/provenance returns NOT_EVALUABLE. Identity never substitutes
for task success, and these contracts do not assert software/food/fluid outcomes.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation

def sustained(mask,time,seconds):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return [(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if time[b-1]-time[a]>=seconds]

def evaluate_states(x,c,initial_angle,initial_root_z,fixture_info=None):
    t=np.asarray(x['time'],float);names=list(np.asarray(x['object_names']).astype(str))
    if set(names)!={'bottom','top'} or len(names)!=2 or len(t)<3:raise ValueError('Both physical object parts and time samples required')
    if not np.isfinite(t).all() or not np.all(np.diff(t)>0) or np.diff(t).max()>c['max_sample_gap_s']+1e-8:raise ValueError('Missing or invalid simulation timestamps')
    for key,tail in [('position',(2,3)),('quaternion_wxyz',(2,4)),('linear_velocity',(2,3)),('angular_velocity',(2,3)),('hand_force',(2,2)),('floor_force',(2,)),('support_force',(2,)),('hinge_angle_rad',())]:
        v=np.asarray(x[key]);assert v.shape==(len(t),)+tail and np.isfinite(v).all(),key
        if key.endswith('force') and v.min()<-1e-8:raise ValueError('Contact magnitudes must be nonnegative')
    q=np.asarray(x['quaternion_wxyz']);assert np.max(abs(np.linalg.norm(q,axis=-1)-1))<1e-3
    b,top=names.index('bottom'),names.index('top');rot=Rotation.from_quat(q[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(t),2,3,3)
    relative=np.swapaxes(rot[:,b],-1,-2)@rot[:,top]
    angle=np.unwrap(-Rotation.from_matrix(relative).as_rotvec()[:,2])
    supplied=np.unwrap(np.asarray(x['hinge_angle_rad']));assert np.max(abs(angle-supplied))<1e-3,'Joint-angle measurement inconsistent with actual body rotations'
    ideal=Rotation.from_rotvec(np.c_[np.zeros(len(t)),np.zeros(len(t)),-angle]).as_matrix()
    residual=Rotation.from_matrix(np.swapaxes(ideal,-1,-2)@relative).magnitude()
    pivot_error=np.linalg.norm(np.asarray(x['position'])[:,b]-np.asarray(x['position'])[:,top],axis=-1)
    hand=np.asarray(x['hand_force']).sum((1,2))>=c['hand_contact_N']
    support=np.asarray(x['support_force']).sum(1)>=c['support_contact_N'];floor=(np.asarray(x['floor_force'])>=c['floor_contact_N']).any(1)
    contact=sustained(hand,t,c['min_hand_contact_s'])
    checks={'physical_hand_contact':bool(contact),'no_floor_drop':not bool(floor.any()),
            'hinge_pivot_intact':bool(pivot_error.max()<=c['max_pivot_error_m'] and residual.max()<=c['max_hinge_axis_error_rad']),
            'joint_within_shared_model_limits':bool(angle.min()>=c['joint_min_rad']-c['joint_limit_tolerance_rad'] and angle.max()<=c['joint_max_rad']+c['joint_limit_tolerance_rad'])}
    metrics={'maximum_pivot_error_m':float(pivot_error.max()),'maximum_hinge_axis_error_rad':float(residual.max()),
             'hinge_range_rad':[float(angle.min()),float(angle.max())],'initial_hinge_angle_rad':float(initial_angle),
             'contact_samples':int(hand.sum()),'floor_contact_samples':int(floor.sum())};events=[]
    if c['operation'] in ('articulate_and_restore','articulate_keep_control'):
        deviation=abs(angle-initial_angle);reached=np.flatnonzero(deviation>=c['minimum_articulation_excursion_rad'])
        checks['articulation_excursion']=bool(len(reached))
        eligible=np.zeros(len(t),bool)
        if len(reached):eligible[reached[0]:]=True
        returned=sustained(eligible&(deviation<=c['restore_tolerance_rad']),t,c['restore_hold_s'])
        if c['operation']=='articulate_and_restore':checks['restore_after_operation']=bool(returned)
        metrics['restoration_observed_diagnostic_only']=bool(returned)
        engaged=hand&(deviation>=c['minimum_articulation_excursion_rad']*.5)
        checks['hand_contact_during_operation']=bool(sustained(engaged,t,c['min_hand_contact_s']))
        # A passive hinge can swing first and merely touch a hand later. Require
        # an actual excursion within a sustained contact episode, rather than
        # borrowing the excursion from a different, uncontrolled time interval.
        controlled=[]
        for start,end in contact:
            excursion=float(np.ptp(angle[start:end]))
            if excursion>=c['minimum_articulation_excursion_rad']:
                controlled.append(dict(start_s=float(t[start]),end_s=float(t[end-1]),excursion_rad=excursion))
        checks['hand_controlled_articulation_excursion']=bool(controlled)
        metrics['hand_controlled_articulation_episodes']=controlled
        if len(reached):events.append({'event':'excursion_reached','time_s':float(t[reached[0]])})
        if returned:events.append({'event':'restored','time_s':float(t[returned[0][0]])})
        metrics['maximum_articulation_excursion_rad']=float(deviation.max())
    elif c['operation']=='lift_and_hold_without_articulation':
        lift=np.asarray(x['position'])[:,b,2]-initial_root_z
        held=hand&(~support)&(~floor)&(lift>=c['minimum_lift_m'])
        holds=sustained(held,t,c['minimum_lift_hold_s'])
        checks['unsupported_lift_with_hand_contact']=bool(holds)
        checks['object_not_articulated']=bool(np.max(abs(angle-initial_angle))<=c['restore_tolerance_rad'])
        metrics['maximum_root_lift_m']=float(lift.max())
        if holds:events.append({'event':'lift_hold','start_s':float(t[holds[0][0]]),'end_s':float(t[holds[0][1]-1])})
    else:raise ValueError('Unknown operation')
    # A contact transient must not qualify a later dropped or unsupported prop.
    tail=t>=t[-1]-c['terminal_support_hold_s']
    retained=hand|support
    if 'base_dock_intact' in x or fixture_info is not None:
        assert fixture_info is not None,'Fixture telemetry requires explicit fixture provenance'
        assert c['operation'] in ('articulate_and_restore','articulate_keep_control'),'No fixture substitution for free-object grasp'
        expected=np.array(fixture_info['fixture_pose_position_m']);expected_q=np.array(fixture_info['fixture_pose_quaternion_wxyz'])
        dp=np.linalg.norm(np.asarray(x['position'])[:,b]-expected,axis=1)
        dq=(Rotation.from_quat(expected_q[[1,2,3,0]]).inv()*Rotation.from_quat(q[:,b][:,[1,2,3,0]])).magnitude()
        intact=(dp<=fixture_info['measured_intact_translation_tolerance_m'])&(dq<=fixture_info['measured_intact_rotation_tolerance_rad'])
        supplied=np.asarray(x['base_dock_intact']);assert supplied.dtype==np.bool_ and supplied.shape==t.shape
        assert np.array_equal(intact,supplied),'Fixture state differs from actual measured object pose'
        checks['authored_environment_fixture_intact']=bool(intact.all())
        retained=retained|intact
        metrics['authored_environment_fixture_intact_fraction']=float(intact.mean())
        metrics['fixture_is_separate_authored_scene_variant']=True
    checks['retained_or_supported_at_end']=bool(retained[tail].all())
    return {'condition_result':'PASS' if all(checks.values()) else 'FAIL','checks':checks,
            'failed_checks':[k for k,v in checks.items() if not v],'metrics':metrics,'events':events}

def score_measurement(report_path,contracts_path):
    report_path=Path(report_path);result={'task_outcome':'NOT_EVALUABLE','success':None,'source_persona_success':'NOT_VALIDATED'}
    try:
        measured=json.loads(report_path.read_text());contracts=json.loads(Path(contracts_path).read_text())
        task=next(t for t in contracts['samples'] if t['id']==measured['id']);c=contracts['groups'][task['group']]
        assert measured['sample_id']==task['sample_id']
        assert measured['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY'
        assert all(measured[k]==0 for k in ('object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints'))
        assert measured['collision_disabled_count']==0 and measured['collision_enabled_count']>0
        trace=report_path.parent/'private_measured_trace.npz';assert hashlib.sha256(trace.read_bytes()).hexdigest()==measured['measured_trace_sha256']
        snapshot=report_path.parent/'driver_snapshot.py';assert snapshot.exists() and hashlib.sha256(snapshot.read_bytes()).hexdigest()==measured['driver_sha256'],'Missing matching driver snapshot'
        if measured.get('measurement_schema')=='arctic_physical_state_v4':
            observer=report_path.parent/'contact_observer_snapshot.py'
            assert observer.exists() and hashlib.sha256(observer.read_bytes()).hexdigest()==measured['contact_observer_sha256'],'Missing matching contact observer snapshot'
        with np.load(trace,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
        initial=measured['initial_measured_object_state'];qb=np.asarray(initial['bottom']['quaternion_wxyz']);qt=np.asarray(initial['top']['quaternion_wxyz'])
        relative=(Rotation.from_quat(qb[[1,2,3,0]]).inv()*Rotation.from_quat(qt[[1,2,3,0]])).as_matrix()
        angle=float(-Rotation.from_matrix(relative).as_rotvec()[2]);root_z=initial['bottom']['position_m'][2]
        fixture=measured.get('passive_appliance_dock')
        if fixture:
            assert measured['sample_id'].split('/')[1].startswith('capsulemachine_use_')
            assert fixture['hand_object_constraints']==0 and fixture['object_environment_constraints']==1
            assert fixture['actual_state_measured_every_substep'] and fixture['requires_semantic_review']
            from pxr import Usd,UsdPhysics
            scene=report_path.parent/'private_physical_initial.usdc'
            assert hashlib.sha256(scene.read_bytes()).hexdigest()==measured['initial_physical_scene_sha256']
            stage=Usd.Stage.Open(str(scene));joint=UsdPhysics.FixedJoint(stage.GetPrimAtPath(fixture['joint_path']))
            assert joint and joint.GetJointEnabledAttr().Get() is not False
            assert not joint.GetBody0Rel().GetTargets()
            assert [str(v) for v in joint.GetBody1Rel().GetTargets()]==[fixture['base_body_path']]
            assert UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(fixture['base_body_path'])).GetKinematicEnabledAttr().Get() is False
        outcome=evaluate_states(x,c,angle,root_z,fixture)
        result.update(outcome,task_outcome=outcome['condition_result'],success=outcome['condition_result']=='PASS',
                      id=measured['id'],evidence_link=task['evidence_link'],control=measured['control'],
                      contract_status=contracts['status'],contract_sha256=hashlib.sha256(Path(contracts_path).read_bytes()).hexdigest(),
                      scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      measured_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                      complete_benchmark_acceptance=False,astra_validation='NOT_RUN')
        if fixture:result['separate_authored_fixture_variant_requires_semantic_review']=True
    except (AssertionError,ValueError,KeyError,TypeError,IndexError,FileNotFoundError) as error:result['error']=str(error)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--measurement',type=Path,required=True);p.add_argument('--contracts',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(score_measurement(a.measurement,a.contracts),f,indent=2)
