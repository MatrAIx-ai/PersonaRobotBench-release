"""Object-placement outcome from measured policy rollout, never action targets."""
import numpy as np
from object_state_conditions import violation

def score(spec,names,frames):
    if not spec.get('goals'):
        return {'task_outcome':'NOT_EVALUABLE','reason':'Task-specific mechanism/event adapter required; joint motion is insufficient.'}
    cfg=spec['config'];hold=cfg['time_window_rules']['hold_s'];gap=cfg['time_window_rules']['max_gap_s']
    rules=cfg.get('task_rules',{}).get('object_state',{});checks=[];metrics={}
    def check(name,value):checks.append({'name':name,'passed':bool(value)})
    times=np.asarray([f['t'] for f in frames]);end=times[-1];start=max(0,int(np.searchsorted(times,end-hold,side='right')-1));final=frames[start:]
    if len(final)<2 or end-times[start]<hold-1e-8 or np.max(np.diff(times[start:]))>gap+1e-8:
        return {'task_outcome':'NOT_EVALUABLE','reason':'Completion hold window not covered.'}
    try:
        for name,goal in spec['goals'].items():
            i=names.index(name);obj=spec['objects'][name]
            state=lambda f:{'position':f['positions_m'][i],'quaternion_wxyz':f['quaternions_wxyz'][i]}
            initial=violation(obj,state(frames[0]),spec['regions'][goal['initial_region']])
            corners=max(violation(obj,state(f),spec['regions'][goal['final_region']]) for f in final)
            velocities=np.asarray([f['velocities'][i] for f in final]);assert np.isfinite(velocities).all()
            speed=float(np.linalg.norm(velocities[:,:3],axis=1).max());angular=float(np.linalg.norm(velocities[:,3:],axis=1).max())
            support=min(f['support_contact_force_N'][goal['support_id']][i] for f in final)
            contact=max(f['robot_contact_force_N'][i] for f in final)
            acted=max(f['robot_contact_force_N'][i] for f in frames)
            values=[initial,corners,speed,angular,support,contact,acted];assert np.isfinite(values).all()
            metrics[name]=dict(initial_corner_violation_m=initial,final_corner_violation_m=corners,
                               final_speed_m_s=speed,final_angular_speed_rad_s=angular,
                               final_min_support_N=support,final_max_robot_contact_N=contact,peak_robot_contact_N=acted)
            check(name+':starts_in_source',initial<=rules.get('region_tolerance_m',.002))
            check(name+':fully_in_goal',corners<=rules.get('region_tolerance_m',.002))
            check(name+':at_rest',speed<=rules.get('rest_speed_max_m_s',.05) and angular<=rules.get('rest_angular_speed_max_rad_s',.2))
            check(name+':actual_goal_support',support>=rules.get('support_force_min_N',.05))
            check(name+':released_from_robot',contact<=rules.get('release_force_max_N',.05))
            check(name+':robot_object_contact_observed',acted>=.05)
            if name in rules.get('upright_objects',[]):
                from scipy.spatial.transform import Rotation
                qs=np.asarray([f['quaternions_wxyz'][i] for f in final]);up=Rotation.from_quat(qs[:,[1,2,3,0]]).apply([0,0,1])
                angle=float(np.arccos(np.clip(up[:,2],-1,1)).max());metrics[name]['upright_angle_rad']=angle
                check(name+':upright',angle<=rules['upright_max_angle_rad'])
    except (KeyError,ValueError,AssertionError,IndexError) as error:
        return {'task_outcome':'NOT_EVALUABLE','reason':'Missing/invalid object telemetry: '+str(error)}
    return {'task_outcome':'PASS' if all(v['passed'] for v in checks) else 'FAIL','checks':checks,'metrics':metrics,
            'scope':'Physical object-placement diagnostic; not persona success or grasp-and-lift certification'}
