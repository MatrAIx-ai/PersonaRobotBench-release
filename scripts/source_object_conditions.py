"""Measured object checks for source-locked replay; never read authored references.

PASS here is a contact-replay diagnostic, not autonomous/policy success.
Unknown thread engagement/contact area is never replaced by a pose proxy.
"""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from object_state_conditions import violation

def rot(q):return Rotation.from_quat(np.asarray(q)[[1,2,3,0]])

def transformed_spec(spec,case):
    out=copy.deepcopy(spec)
    if case.get('object_scene_spec'):return out
    matrix=np.asarray(case.get('scene_only_transform',np.eye(4)));matrix=matrix.copy()
    if 'scene_only_transform' not in case:matrix[:3,3]=case['scene_only_translation_m']
    r=Rotation.from_matrix(matrix[:3,:3]);shift=matrix[:3,3]
    for region in out.get('regions',{}).values():
        # Preserve oriented boxes under a scene rigid transform (not AABB rotation).
        origin=np.asarray(region.get('frame_origin',[0,0,0]));q=region.get('frame_quaternion_wxyz',[1,0,0,0]);newq=(r*rot(q)).as_quat()
        region['frame_origin']=(r.apply(origin)+shift).tolist();region['frame_quaternion_wxyz']=newq[[3,0,1,2]].tolist()
    return out

def score_source_objects(spec,case,objects,contacts,arrays):
    spec=transformed_spec(spec,case);frames=objects['frames'];paths=objects['paths'];cfg=spec['config'];checks=[];missing=[];metrics={}
    result={'scope':'SOURCE_LOCKED_OBJECT_STATE_DIAGNOSTIC_V1','task_outcome':'NOT_EVALUABLE','autonomous_success_validated':False,'checks':checks,'metrics':metrics}
    def check(name,value):checks.append({'name':name,'passed':bool(value)})
    def idx(name):return next(i for i,path in enumerate(paths) if path.endswith('/'+name))
    def state(f,i):return {'position':f['positions_m'][i],'quaternion_wxyz':f['quaternions_wxyz'][i]}
    times=np.array([f['t'] for f in frames]);hold=cfg['time_window_rules']['hold_s'];gap=cfg['time_window_rules']['max_gap_s']
    start=max(0,np.searchsorted(times,times[-1]-hold+1e-9,side='right')-1);final=frames[start:]
    contact_by_time={round(f['t'],8):f for f in contacts['frames']}
    check('full_original_episode',len(times)==len(arrays['target_times_seconds']) and np.array_equal(times,arrays['target_times_seconds']))
    check('final_window_coverage',len(final)>=2 and times[-1]-times[start]>=hold-1e-8 and np.all(np.diff(times[start:])<=gap+1e-8))
    if not all(c['passed'] for c in checks):result['task_outcome']='FAIL';return result
    targets=list(spec.get('goals',{})) or (['headphone'] if spec.get('headphone') else ['jar','lid'])
    for name in targets:
        i=idx(name);speed=max(float(np.linalg.norm(f['velocities'][i][:3])) for f in final);angular=max(float(np.linalg.norm(f['velocities'][i][3:])) for f in final)
        metrics[name]={'final_max_speed_m_s':speed,'final_max_angular_speed_rad_s':angular}
        check(name+':at_rest',speed<=.05 and angular<=.2)
    if spec.get('goals'):
        rules=cfg['task_rules'].get('object_state',{});tolerance=rules.get('region_tolerance_m',.002)
        for name,goal in spec['goals'].items():
            i=idx(name);obj=spec['objects'][name]
            initial=violation(obj,state(frames[0],i),spec['regions'][goal['initial_region']]);distance=max(violation(obj,state(f,i),spec['regions'][goal['final_region']]) for f in final)
            metrics[name].update(initial_corner_violation_m=initial,final_corner_violation_m=distance)
            check(name+':starts_in_source',initial<=tolerance);check(name+':fully_in_destination',distance<=tolerance)
            selected=[contact_by_time.get(round(f['t'],8)) for f in final]
            if any(f is None or goal['support_id'] not in f.get('support_contact_force_N',{}) for f in selected):missing.append(name+':support_contact');continue
            support=min(f['support_contact_force_N'][goal['support_id']][i] for f in selected);hand=max(f.get('robot_contact_force_N',f['hand_contact_force_N'])[i] for f in selected)
            metrics[name].update(final_min_support_N=support,final_max_robot_contact_N=hand)
            check(name+':destination_support',support>=rules.get('support_force_min_N',.05));check(name+':released',hand<=rules.get('release_force_max_N',.05))
        if 'residue' in spec:
            region=spec['regions']['board'];occupants=[];fractions=[]
            from interaction_geometry import region_local
            for f in final:
                on=[]
                for name in spec['objects']:
                    point=region_local(np.asarray(f['positions_m'][idx(name)]),region)
                    if np.all(point>=region['min']) and np.all(point<=region['max']):on.append(name)
                area=(region['max'][0]-region['min'][0])*(region['max'][1]-region['min'][1])
                occupants.append(sum(name in spec['goals'] for name in on));fractions.append(sum(name.startswith('crumb_') for name in on)*np.pi*spec['residue']['radius_m']**2/area)
            target=cfg['target_rules']['scene_relation'];initial_area=(region['max'][0]-region['min'][0])*(region['max'][1]-region['min'][1]);initial_fraction=spec['residue']['initial_count']*np.pi*spec['residue']['radius_m']**2/initial_area
            metrics['board']={'final_max_rigid_occupants':max(occupants),'final_max_residue_board_area_fraction':max(fractions),'initial_residue_board_area_fraction':initial_fraction}
            if initial_fraction<=target['residue_fraction']['residue_max']:
                result.setdefault('review_warnings',[]).append('Initial modeled residue already satisfies the upstream board-area bound; this check alone does not demonstrate residue removal.')
            check('board_empty',max(occupants)<=target['board_occupants']['occupancy_max'])
            # Preserve the existing planar footprint / board-area measurement.
            check('modeled_residue_within_original_limit',max(fractions)<=target['residue_fraction']['residue_max'])
    elif spec.get('headphone'):
        i=idx('headphone');torso=arrays['g1_link_names'].tolist().index('torso_link');ear_local=np.asarray(spec['headphone']['ear_targets_local'])+np.array([0,0,.385]);cup_local=np.asarray(spec['headphone']['earcups_local'])
        distances=[]
        for k,f in enumerate(frames):
            ears=rot(arrays['g1_quaternions_wxyz'][k,torso]).apply(ear_local)+arrays['g1_positions_m'][k,torso]
            cups=rot(f['quaternions_wxyz'][i]).apply(cup_local)+f['positions_m'][i];distances.append(np.linalg.norm(cups-ears,axis=-1))
        target=cfg['target_rules']['scene_relation'];wear=target['earcup_distances']['wear_distance_max_m'];detach=target['earcup_distances']['detach_distance_min_m']
        fs=[contact_by_time.get(round(f['t'],8)) for f in final]
        if any(f is None or 'head_contact_force_N' not in f for f in fs):missing.append('head_and_hand_contact')
        else:
            head=np.array([f['head_contact_force_N'][i] for f in fs]);hand=np.array([f['hand_contact_force_N'][i] for f in fs])
            metrics['headphone'].update(initial_earcup_distances_m=distances[0].tolist(),final_max_earcup_distance_m=float(np.max(distances[start:])),final_min_earcup_distance_m=float(np.min(distances[start:])),final_min_head_force_N=float(head.min()),final_max_head_force_N=float(head.max()),final_max_hand_force_N=float(hand.max()))
            if spec['task_group']=='headphone_put_on':
                check('initially_detached',min(distances[0])>=detach);check('earcups_at_ears',np.max(distances[start:])<=wear);check('supported_by_head',head.min()>=target['head_support_force']['head_support_min_N']);check('hands_released',hand.max()<=target['hand_support_force']['hand_support_max_N'])
            else:
                check('initially_worn',max(distances[0])<=wear);check('earcups_detached',np.min(distances[start:])>=detach);check('head_released',head.max()<=target['head_support_force']['head_support_max_N'])
                metrics['headphone']['initial_head_support_N']=None
                # Upstream take-off checks initial distances and final support;
                # it does not require an initial load measurement. Keep this
                # limitation explicit without inventing an extra success rule.
    else:
        missing.append('physical_thread_engagement_and_release')
        result['reason']='Free rigid lid separation cannot establish screw disengagement; a physical thread model is required.'
    result['unavailable_measurements']=missing
    result['task_outcome']='FAIL' if any(not c['passed'] for c in checks) else 'NOT_EVALUABLE' if missing else 'PASS'
    return result
