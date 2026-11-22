"""Versioned authored-scene checks using measured object states, not joint poses.

This is an explicit alternative to the upstream planar-contact-area contract.
Unknown force/pose measurements remain unavailable. No contact area is invented.
"""
import copy,math,bisect
import numpy as np
from scipy.spatial.transform import Rotation

VERSION='object_state_v1'

def configure(spec,config):
    out=copy.deepcopy(config)
    rules={'version':VERSION,'rest_speed_max_m_s':.05,'rest_angular_speed_max_rad_s':.2}
    if spec['goals']:
        rules.update(region_tolerance_m=.002,support_force_min_N=.05,release_force_max_N=.05)
        # Only the explicitly authored rigid cartons/tubs have this orientation goal.
        upright=[n for n in spec['goals'] if spec['objects'][n].get('geometry')=='labeled_rigid_container' or spec['objects'][n].get('label')=='sealed supply carton']
        if upright:rules.update(upright_objects=upright,upright_max_angle_rad=math.radians(10))
    out['task_rules']['object_state']=rules
    return out

def packet_config(packet,spec):
    packet=copy.deepcopy(packet);record=packet['record']
    for key in ['config','original_config']:
        if key in record:record[key]=configure(spec,record[key])
    group=record['group'];group['goal']=str(group.get('goal',''))+' | object_state_v1: measured object outcome; legacy score shown separately.'
    group['requirements']=[{'key':'object pose / quaternion','unit':'m / quaternion'},{'key':'object translation / angular speed','unit':'m/s / rad/s'}]+([{'key':'goal-region corner violation','unit':'m'},{'key':'goal support / hand contact force','unit':'N'}] if spec['goals'] else group.get('requirements',[]))
    group.setdefault('parameter_notes',{}).update({
        'region_tolerance_m':'Maximum corner violation of the goal region (meters), not a volume-overlap ratio.',
        'support_force_min_N':'Measured contact force on the required support. Does not estimate contact area.',
        'release_force_max_N':'Maximum measured hand contact on placed objects; no finger-pose proxy.',
        'upright_max_angle_rad':'Draft orientation tolerance only for named authored cartons/tubs; review this task assumption.',
        'rest_speed_max_m_s':'Finite difference of measured object translation.',
        'rest_angular_speed_max_rad_s':'Finite difference of measured object quaternion.'})
    return packet

def rotation(state):
    q=state['quaternion_wxyz'];return Rotation.from_quat([*q[1:],q[0]])

def corners(cfg,state):
    if 'measurement_bounds_local' in cfg:lo=cfg['measurement_bounds_local']['min'];hi=cfg['measurement_bounds_local']['max']
    else:
        half=np.array(cfg['size'])/2 if cfg['kind']=='box' else np.array([cfg['size'][0],cfg['size'][0],cfg['size'][2]/2]);lo=-half;hi=half
    return rotation(state).apply([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])+state['position']

def violation(cfg,state,region):
    from interaction_geometry import region_local
    points=region_local(corners(cfg,state),region)
    return float(max(0.,np.max(np.asarray(region['min'])-points),np.max(points-np.asarray(region['max']))))

def augment(spec,frames,trace,initial):
    from interaction_scoring import signal
    # No robot joint array is read here. Object timestamps, poses and forces only.
    supports=list(spec['supports']);names=list(spec['goals']) or (['headphone'] if spec.get('headphone') else ['jar','lid'])
    previous={};states={}
    upright=configure(spec,spec['config'])['task_rules']['object_state'].get('upright_objects',[])
    for f in trace:
        objects={}
        for name in names:
            try:
                obj=f['objects'][name];p=np.asarray(obj['position'],float);rot=rotation(obj)
                assert p.shape==(3,) and np.isfinite(p).all()
                prior=previous.get(name);dt=f['t']-prior[0] if prior else 0.
                speed=float(np.linalg.norm(p-prior[1])/dt) if dt>0 else None
                angular=float((prior[2].inv()*rot).magnitude()/dt) if dt>0 else None
                goal=spec['goals'].get(name);cfg=spec['objects'][name]
                item={'position':p.tolist(),'quaternion_wxyz':obj['quaternion_wxyz'],'speed_m_s':speed,'angular_speed_rad_s':angular,'valid':True}
                if goal:
                    force=np.asarray(obj['contact_forces_N'],float);assert force.ndim==2 and force.shape[1]==3 and len(force)>=len(supports) and np.isfinite(force).all()
                    item.update(class_id=cfg['class_id'],boundary_violation_m=violation(cfg,obj,spec['regions'][goal['final_region']]),initial_boundary_violation_m=violation(cfg,obj,spec['regions'][goal['initial_region']]),
                        support_force_N=float(np.linalg.norm(force[supports.index(goal['support_id'])])),hand_force_N=float(np.linalg.norm(force[len(supports):],axis=-1).sum()),
                        upright_angle_rad=float(math.acos(np.clip(rot.apply([0,0,1])[2],-1,1))))
                objects[name]=item;previous[name]=(f['t'],p,rot)
            except (KeyError,ValueError,AssertionError,IndexError,TypeError):objects[name]={'valid':False}
        states[round(f['t'],7)]=objects
    for frame in [initial]+frames:
        obs=states.get(round(frame['t'],7),{});frame['measurements']['object_states']=signal(obs,'1',all(obs.get(n,{}).get('valid',False) for n in names))
        valid=bool(obs) and all(v.get('valid') and v.get('speed_m_s') is not None for v in obs.values())
        metrics={'rest_speed_max_m_s':max([v.get('speed_m_s') or 0 for v in obs.values()],default=0),'rest_angular_speed_max_rad_s':max([v.get('angular_speed_rad_s') or 0 for v in obs.values()],default=0)}
        if spec['goals'] and valid:
            metrics.update(region_tolerance_m=max(v['boundary_violation_m'] for v in obs.values()),support_force_min_N=min(v['support_force_N'] for v in obs.values()),release_force_max_N=max(v['hand_force_N'] for v in obs.values()))
            if upright:metrics['upright_max_angle_rad']=max(obs[n]['upright_angle_rad'] for n in upright)
        frame['measurements']['object_state_metrics']=signal(metrics,'1',valid)
    return frames,initial

def evaluate(spec,config,initial,frames,window=None):
    rules=config['task_rules']['object_state'];hold=config['time_window_rules']['hold_s'];gap=config['time_window_rules']['max_gap_s']
    result={'outcome':'NOT_EVALUABLE','checks':[],'scope':'AUTHORED_SCENE_OBJECT_STATE_V1','condition_version':VERSION}
    def check(name,passed):result['checks'].append({'name':name,'passed':bool(passed)})
    if not frames:return result
    end=(window or {}).get('end_s');end=frames[-1]['t'] if end is None else end
    start=(window or {}).get('start_s');start=end-hold if start is None else start
    selected=[f for f in frames if start-1e-6<=f['t']<=end+1e-6]
    if not window or window.get('start_s') is None:
        index=max(0,bisect.bisect_right([f['t'] for f in frames],start+1e-6)-1)
        selected=[f for f in frames[index:] if f['t']<=end+1e-6]
    result['selected_frames']=len(selected)
    if len(selected)<2 or selected[-1]['t']-selected[0]['t']<hold-1e-6 or any(not 0<y['t']-x['t']<=gap+1e-6 for x,y in zip(selected,selected[1:])):
        result['reason']='Object-state final window lacks required duration or sampling coverage';return result
    observations=[f['measurements'].get('object_states',{}) for f in selected]
    if any(not o.get('valid') or any(v.get('speed_m_s') is None or v.get('angular_speed_rad_s') is None for v in o['value'].values()) for o in observations):
        result['reason']='Measured object pose/velocity/contact state unavailable';return result
    values=[o['value'] for o in observations]
    check('object_translation_at_rest',all(v['speed_m_s']<=rules['rest_speed_max_m_s'] for obs in values for v in obs.values()))
    check('object_rotation_at_rest',all(v['angular_speed_rad_s']<=rules['rest_angular_speed_max_rad_s'] for obs in values for v in obs.values()))
    if spec['goals']:
        init=initial['measurements'].get('object_states',{})
        if not init.get('valid'):result.update(outcome='NOT_EVALUABLE',reason='Initial object state missing');return result
        check('exact_object_identity',all(set(obs)==set(spec['goals']) and all(obs[n]['class_id']==g['class_id'] for n,g in spec['goals'].items()) for obs in values))
        check('initial_objects_in_source_region',all(init['value'][n]['initial_boundary_violation_m']<=rules['region_tolerance_m'] for n in spec['goals']))
        check('objects_fully_in_goal_region',all(v['boundary_violation_m']<=rules['region_tolerance_m'] for obs in values for v in obs.values()))
        check('objects_supported_by_goal_surface',all(v['support_force_N']>=rules['support_force_min_N'] for obs in values for v in obs.values()))
        check('placed_objects_released',all(v['hand_force_N']<=rules['release_force_max_N'] for obs in values for v in obs.values()))
        if rules.get('upright_objects'):check('named_containers_upright',all(obs[n]['upright_angle_rad']<=rules['upright_max_angle_rad'] for obs in values for n in rules['upright_objects']))
        if 'residue' in spec:
            if any(not f['measurements'].get(key,{}).get('valid',False) for f in selected for key in ['board_occupants','residue_fraction']):
                result.update(outcome='NOT_EVALUABLE',reason='Measured board occupancy or residue unavailable');return result
            target=config['target_rules'].get('scene_relation',config['target_rules'].get('_unassigned',{}))
            check('board_occupants_within_limit',all(len(f['measurements']['board_occupants']['value'])<=target['board_occupants']['occupancy_max'] for f in selected))
            check('modeled_residue_within_limit',all(f['measurements']['residue_fraction']['value']<=target['residue_fraction']['residue_max'] for f in selected))
    result['outcome']='PASS' if all(c['passed'] for c in result['checks']) else 'FAIL'
    return result
