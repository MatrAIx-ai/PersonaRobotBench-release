"""Measured-state contact skills. No reference playback or scripted task order."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from v2d_autonomous_policy import AutonomousPlanner, VERSION, persona, schema, run_loop, measured_stability

SKILLS = {
    'grasp': 'Requires object=<named catalog object>, target=none. Approach the named object using its current pose and calibrated finger geometry, descend and close. Requires no completed grasp currently retaining hand contact. Incidental contact after an interrupted approach does not prevent reacquisition. Does not lift.',
    'adjust_grip': 'Requires object=<named catalog object>, target=none. After a completed grasp, adjust finger closure on the named object in place using grip_scale. Incidental approach contact alone is not a completed grasp. Does not move or release the arm.',
    'move': 'Requires object=<named catalog object> and an available named movement target. Move the held object to the named target using live-start IK. lift raises from current pose; waypoint_i are cupboard clearance points; destination_clearance is above destination; destination lowers to the goal. Choose the route/order yourself. No automatic intermediate waypoints.',
    'align_head': 'Requires object=<named catalog object>, target=none. While holding a headphone close to the head, correct the measured object orientation and center to the ears. Repeat only when current measured error warrants it.',
    'seat': 'Requires object=<named catalog object>, target=none. For an aligned put-on headphone or a placed item already over its destination: lower gently by at most 2 cm until actual goal support contact is measured. Corrects small grasp slip/IK clearance. Does not open fingers. Headphones must first be aligned within 3 cm of both ears.',
    'release': 'Requires object=<named catalog object>, target=none. Open fingers at the current position. Only valid if the object is physically supported by its goal support or head.',
    'withdraw': 'Requires object=<named catalog object>, target=none, even after release: use the released object name, never object=none. Move the open hand away from the released object; keeps fingers open.',
    'hold': 'Hold current joint targets for duration_s; physics continues. Can pause before movement or let vibrations settle. Use object=none,target=none.',
    'observe': 'Advance one measured sample without other action and request fresh state. Use object=none,target=none.',
    'done': 'Finish manipulation and settle for 1 second. Independent checkers decide success; done never grants PASS. Use object=none,target=none.',
}
DESCRIPTIONS = {
    'headphone_put_on': 'Put the headphone onto the head aligned with both ears, supported by the head, then release and withdraw the hand.',
    'headphone_take_off': 'Remove the headphone from the head and keep it physically held and still in the robot hand away from both ears.',
    'clear_board': 'Clear the specified objects and modeled residue from the board into the destination region and release them on its support.',
    'retrieve_items': 'Retrieve the box from the cabinet and place/release it on the destination surface.',
    'retrieve_replace_items': 'Return the box to its assigned cabinet region and release it on its support.',
}


class ContactEnvironment:
    def __init__(self, namespace):
        self.g = namespace
        self.spec = namespace['spec']
        self.plans = {p['object']: p for p in self.spec['contact_transfer']['plans']}
        self.headphone = bool(self.spec.get('headphone'))
        self.grasps = {}
        self.acquired = set()
        self.fault_used = False
        self.reapproach_needed = False
        self.targets = ['lift', 'destination_clearance', 'destination']
        if not self.headphone:
            self.targets += [f'waypoint_{i}' for i in range(max((len(p.get('transit_waypoints', [])) for p in self.plans.values()), default=0))]
        self.profile = persona(self.spec['task_group'], namespace['a'].persona)
        if self.spec.get('in_hand_friction_initialization'):
            self.capture_grasp('headphone')
            if self.held('headphone'):self.acquired.add('headphone')

    def palm(self):
        if 'palm_probe' in self.g:
            p, q = self.g['palm_probe'].get_world_poses()
            return p[0], Rotation.from_quat([*q[0,1:], q[0,0]]).as_matrix()
        from interaction_geometry import forward_kinematics
        q = dict(zip(self.g['names'], self.g['robot'].get_joint_positions()[0]))
        pose = forward_kinematics(*self.g['graph_data'], q)['/World/Robot/left_hand/left_hand_palm_link']
        return pose[:3,3], pose[:3,:3]

    def pose(self, name):
        p, q = self.g['bodies'][name].get_world_poses()
        return p[0], Rotation.from_quat([*q[0,1:], q[0,0]]).as_matrix()

    def capture_grasp(self, name):
        op, rot = self.pose(name)
        pp, pr = self.palm()
        self.grasps[name] = (rot.T@(pp-op), rot.T@pr)

    def observe(self):
        f = self.g['trace'][-1]
        objects = {n: {k: v for k, v in o.items() if k != 'contact_forces_N'} for n, o in f['objects'].items()}
        for n in self.plans:
            objects[n]['supported_at_goal'] = self.supported(n)
            objects[n]['completed_grasp'] = n in self.acquired
        return dict(time_s=f['t'], objects=objects, head=f.get('head'),
                    measurements=self.g['frames'][-1]['measurements'],
                    measured_object_stability=measured_stability(self.g['trace'],list(self.plans)),
                    recent_2s_object_stability=measured_stability(self.g['trace'],list(self.plans),window=2.),
                    persona=self.profile, current_user=self.profile['id'],
                    initial_state_ready=self.g['report']['initial_state_ready'],
                    max_furniture_contact_N=self.g['max_furniture'],
                    robot=dict(joint_names=self.g['names'], joint_positions_rad=f['joint_positions_rad']))

    def supported(self, name):
        force=np.linalg.norm(self.g['trace'][-1]['objects'][name]['contact_forces_N'], axis=-1)
        if self.headphone:
            return bool(force[len(self.g['supports'])] > .05)
        support=self.spec['goals'][name]['goal_support'] if 'goal_support' in self.spec['goals'][name] else self.spec['goals'][name].get('support_id', 'destination')
        return bool(force[self.g['supports'].index(support)] > .05) if support in self.g['supports'] else False

    def held(self, name):
        return self.g['trace'][-1]['objects'][name]['hand_contact_N'] > .1

    def hold(self, duration, label):
        self.g['execute'](label, duration)

    def fingers(self, name, closed, scale):
        p=self.plans[name]
        return {n: v + ((self.spec.get('thumb_closure_scale', 1)*scale if '_thumb_' in n else scale) if closed else -4)*p['closure_delta'].get(n,0)
                for n,v in p['fit'].items()}

    def motion(self, label, seconds, center, rotation, speed, fingers=None):
        target=np.asarray(center, float)
        interrupted=(self.g['a'].stress=='short_motion_once' and not self.fault_used)
        if interrupted:
            self.fault_used=True
            target=self.palm()[0]+.35*(target-self.palm()[0])
        self.g['execute'](label, seconds/speed, target, rotation, fingers)
        error=float(np.linalg.norm(self.palm()[0]-center))
        return {'status': 'failed' if interrupted or error>.015 else 'success',
                'palm_target_error_m': error, 'fault_injection': 'one_motion_stopped_at_35_percent' if interrupted else None,
                'reason': 'Motion interrupted: observe current pose and replan.' if interrupted else 'Measured palm target check.'}

    def execute(self, action):
        skill,name,target=action['skill'],action['object'],action['target']
        speed,scale=action['speed_scale'],action['grip_scale']
        if skill in ('hold','observe','done'):
            self.hold(action['duration_s'] if skill=='hold' else (1 if skill=='done' else .025), 'policy:'+skill)
            return dict(status='success', finished=skill=='done')
        if name not in self.plans:
            return dict(status='failed', reason='This skill requires an actual object from the catalog.')
        p=self.plans[name];op,rot=self.pose(name)
        try:
            if skill=='grasp':
                if self.held(name) and name in self.acquired:
                    return dict(status='failed', reason='Object already has a completed grasp and measured hand contact. Inspect state; adjust grip or move it.')
                # Incidental contact during an interrupted open-hand approach is
                # not acquisition. It must not prevent a fresh measured-pose grasp.
                self.acquired.discard(name)
                if self.headphone and getattr(self,'reapproach_needed',False):
                    # An interrupted approach can leave open fingers touching
                    # the cup. Move outward before rotating/reapproaching, rather
                    # than sweeping the fingers through the worn object.
                    pp,current_rotation=self.palm()
                    cup=op+rot@np.array(self.spec.get('grasp_cup_local',[0,.095,0]))
                    outward=pp-cup
                    if np.linalg.norm(outward)<1e-6:
                        return dict(status='failed',reason='Cannot establish outward recovery clearance from measured cup pose.')
                    result=self.motion(name+':recovery_clearance',1,pp+.06*outward/np.linalg.norm(outward),current_rotation,speed,self.fingers(name,False,scale))
                    if result['status']!='success':return result
                    self.reapproach_needed=False
                    op,rot=self.pose(name)
                pr=rot@np.array(p['palm_rotation_in_object']) if self.headphone else np.array(p['palm_rotation'])
                cup=op+rot@np.array(self.spec.get('grasp_cup_local',[0,.095,0])) if self.headphone else op
                center=cup-pr@np.array(p['offset'])
                approach=np.array(self.spec.get('approach_vector_world',rot@np.array([0,.06,0]))) if self.headphone else np.array([0,0,.13])
                opened=self.fingers(name,False,scale)
                result=self.motion(name+':approach',2,center+approach,pr,speed,opened)
                if result['status']!='success':
                    self.reapproach_needed=bool(result.get('fault_injection'))
                    return result
                # Approach contact can move the object. Recompute the descent
                # from its measured current pose, not the pre-approach pose.
                op,rot=self.pose(name)
                pr=rot@np.array(p['palm_rotation_in_object']) if self.headphone else np.array(p['palm_rotation'])
                cup=op+rot@np.array(self.spec.get('grasp_cup_local',[0,.095,0])) if self.headphone else op
                center=cup-pr@np.array(p['offset'])
                result=self.motion(name+':descend',2,center,pr,speed,opened)
                if result['status']!='success':return result
                # Verify the live cup fit before closing. A late open-hand
                # correction can push a worn object off its support; return to
                # the outward reapproach route instead of forcing contact.
                corrections=[]
                if self.headphone:
                    op,rot=self.pose(name)
                    pr=rot@np.array(p['palm_rotation_in_object'])
                    center=op+rot@np.array(self.spec.get('grasp_cup_local',[0,.095,0]))-pr@np.array(p['offset'])
                    pp,actual_rotation=self.palm()
                    position_error=float(np.linalg.norm(center-pp))
                    rotation_error=float(Rotation.from_matrix(actual_rotation.T@pr).magnitude())
                    corrections.append(dict(position_error_m=position_error,rotation_error_rad=rotation_error))
                    if position_error>.015 or rotation_error>.10:
                        self.reapproach_needed=True
                        return dict(status='failed',reason='Live earcup grasp alignment is unsafe; fingers remain open. Reapproach from outward clearance.',grasp_alignment=corrections)
                self.g['execute'](name+':close',1/speed,fingers=self.fingers(name,True,scale))
                self.capture_grasp(name)
                if self.held(name):self.acquired.add(name)
                return dict(status='success' if self.held(name) else 'failed', reason='Measured hand contact after closure.', hand_contact_N=self.g['trace'][-1]['objects'][name]['hand_contact_N'],grasp_alignment=corrections if self.headphone else [])
            if skill=='adjust_grip':
                if name not in self.acquired:
                    return dict(status='failed',reason='No completed grasp to adjust; reacquire from the current measured object pose.')
                self.g['execute'](name+':adjust_grip',1/speed,fingers=self.fingers(name,True,scale))
                self.capture_grasp(name)
                return dict(status='success' if self.held(name) else 'failed', reason='Measured hand contact after grip adjustment.')
            if skill=='release':
                if not self.supported(name):return dict(status='failed',reason='No measured goal support. Release refused to avoid dropping.')
                self.g['execute'](name+':release',1/speed,fingers=self.fingers(name,False,scale))
                self.acquired.discard(name)
                return dict(status='success',hand_contact_N=self.g['trace'][-1]['objects'][name]['hand_contact_N'])
            if skill=='withdraw':
                pp,pr=self.palm()
                delta=rot@np.array([0,.1,.02]) if self.headphone else np.array([0,0,.13])
                return self.motion(name+':withdraw',2,pp+delta,pr,speed,self.fingers(name,False,scale))
            if name not in self.acquired:return dict(status='failed',reason='No completed grasp; incidental contact cannot authorize transport. Reacquire first.')
            if not self.held(name):return dict(status='failed', reason='No measured hand contact; reacquire before moving.')
            if skill=='seat':
                if self.headphone:
                    distances=self.g['frames'][-1]['measurements']['earcup_distances']['value']
                    if self.spec['task_group']!='headphone_put_on' or max(distances)>.03:
                        return dict(status='failed',reason='Align the put-on headphone within 3 cm of both ears before contact-seeking descent.')
                else:
                    goal=self.spec['goals'][name];bounds=self.spec['regions'][goal['final_region']]
                    from interaction_geometry import region_local
                    local=region_local(op,bounds)
                    if not np.all(local[:2]>=np.array(bounds['min'][:2])) or not np.all(local[:2]<=np.array(bounds['max'][:2])):
                        return dict(status='failed',reason='Object is not above its target region; move there before seating.')
                for step in range(10):
                    if self.supported(name):return dict(status='success',reason='Measured support contact established.')
                    pp,pr=self.palm()
                    r=self.motion(name+':seat',.3,pp+[0,0,-.002],pr,speed)
                    if r['status']!='success':return r
                return dict(status='success' if self.supported(name) else 'failed',reason='Bounded 2 cm contact-seeking descent finished.',supported_at_goal=self.supported(name))
            # The object may slip slightly inside the fingers. Solve every new
            # endpoint from the current measured grasp rather than an old fit.
            self.capture_grasp(name)
            if name not in self.grasps:self.capture_grasp(name)
            relpos,relrot=self.grasps[name]
            if self.headphone:
                hp,hq=self.g['head'].get_world_poses()
                dr=Rotation.from_quat([*hq[0,1:],hq[0,0]]).as_matrix() if self.spec['task_group']=='headphone_put_on' else np.array(p['object_destination_rotation'])
                # Take-off fixtures retain the put-on calibration; its destination
                # would put the object BACK on the head. Define a free-space target
                # relative to the measured head instead of replaying reversed joints.
                if self.spec['task_group']=='headphone_put_on':
                    dest=hp[0]+dr@np.array([0,0,.003])
                else:
                    dr=Rotation.from_quat([*hq[0,1:],hq[0,0]]).as_matrix()
                    dest=hp[0]+dr@np.array([.16,0,.003])
            else:dr=np.array(self.pose(name)[1]);dest=np.array(p['destination'])
            if skill=='align_head':
                if not self.headphone or self.spec['task_group']!='headphone_put_on':return dict(status='failed',reason='No head-placement goal in this task.')
                # Re-measure slip inside fingers when refining the final placement.
                self.capture_grasp(name);relpos,relrot=self.grasps[name]
                return self.motion(name+':center_on_head',1,dest+dr@relpos,dr@relrot,speed)
            if skill!='move':return dict(status='failed',reason='Unknown physical action')
            if target=='lift':dr=rot;dest=op+np.array([0,0,self.spec.get('headphone_lift_m',.05) if self.headphone else .12])
            elif target=='destination_clearance':dest=dest+np.array([0,0,self.spec.get('headphone_clearance_m',.06) if self.headphone else p.get('transport_lift_m',.12)])
            elif target.startswith('waypoint_'):
                i=int(target.split('_')[1]);points=p.get('transit_waypoints',[])
                if i>=len(points):return dict(status='failed',reason='Target not available for this object.')
                dest=np.array(points[i])+[0,0,p.get('transport_lift_m',.12)]
            elif target!='destination':return dict(status='failed',reason='Select an available movement target.')
            result=self.motion(name+':'+('lower' if target=='destination' else target),2,dest+dr@relpos,dr@relrot,speed)
            if not self.held(name) and not self.supported(name):result.update(status='failed',reason='Object lost measured hand contact during movement.')
            return result
        except RuntimeError as exc:
            # IK failures are actionable feedback. Unexpected/programming errors propagate.
            if 'IK' not in str(exc):raise
            return dict(status='failed',reason=str(exc))

    def record(self, events):
        self.g['report']['autonomous_events']=events
        (self.g['out']/'autonomous_events.json').write_text(json.dumps(events,indent=2))

    def target_catalog(self):
        if not self.headphone:
            return {n:{'destination':p['destination'],'waypoints':{f'waypoint_{i}':v for i,v in enumerate(p.get('transit_waypoints',[]))}} for n,p in self.plans.items()}
        hp,hq=self.g['head'].get_world_poses();r=Rotation.from_quat([*hq[0,1:],hq[0,0]])
        destination=hp[0]+r.apply([.16 if self.spec['task_group']=='headphone_take_off' else 0,0,.003])
        return {'headphone':{'destination_object_center':destination.tolist(),'destination_clearance':'6 cm above destination','lift':'5 cm above current object','waypoints':{}}}


def run(namespace):
    env=ContactEnvironment(namespace)
    task=dict(key=f"v2d_clip{env.spec['number']}_autonomous", clip_id=env.spec['number'],
              instruction=DESCRIPTIONS[env.spec['task_group']], allowed_skills=list(SKILLS), skill_interface=SKILLS,
              objects=list(env.plans), goals=env.spec.get('goals',{}), regions=env.spec.get('regions',{}),
              target_catalog=env.target_catalog(),
              control_scope=VERSION+': privileged state; calibrated reusable IK skills; no prescribed task order, no reference trajectory playback; explicit persona.',
              execution_contract='Choose your own objects, route, order, speed and grip. Up to 8 actions per plan. Each action is checked against actual state. A failed action discards remaining steps and requests a new plan. observe also ends a plan for fresh feedback. Physical motion or IK failures require reconsidering the current pose. No automatic task solution or success override. A hold only maintains joint targets; it does not certify a still object. Plans run without a new model decision until observe, completion, or failure. Verify the requested stationary interval using observe and recent_2s_object_stability before starting irreversible transport; check window_s as well as measured speed. If an object keeps moving, reconsider grip or wait and observe again.',
              criteria=env.spec['config'], budget=dict(max_decisions=20,max_actions=80,max_sim_seconds=240))
    # Source-user conditioning frozen by prepare_autonomous_astra.py, when present.
    user=Path(__file__).resolve().parents[1]/'source_user.json'
    if user.exists():
        task.update(json.loads(user.read_text()))
    # Optional new persona_bridge source context, frozen at job preparation.
    # Legacy jobs have no file and retain their original behavior and scorer.
    if (user.parent/'profile_policy_input.json').is_file():
        from v2d_profile_handoff import attach_public_handoff
        namespace['report']['profile_handoff'] = attach_public_handoff(task, user.parent)
    task['quality_requirements']={'final_hold_s':.5,'object_translation_speed_max_m_s':.05,'object_angular_speed_max_rad_s':.2,
        'note':'Use measured_object_stability, not the biased raw solver velocity. For take-off retain actual hand contact; for placed objects release only on physical support. Waiting, slower motion or grip adjustment can be chosen if still unstable. All quality failures are retained.'}
    planner=AutonomousPlanner(namespace['a'].planner_spool,task,schema(list(SKILLS),list(env.plans),env.targets))
    namespace['planner']=planner
    namespace['report'].update(control_scope=VERSION,persona=env.profile,stress=namespace['a'].stress)
    outcome=run_loop(env,planner)
    namespace['report']['autonomous_status']=outcome['status']
    namespace['report']['astra_decisions']=planner.decisions
    planner.close(outcome['status'])
