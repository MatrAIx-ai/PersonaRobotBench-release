"""Astra-selected jar actions over real hand contacts and the unchanged screw model."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from v2d_autonomous_policy import AutonomousPlanner, VERSION, persona, schema, run_loop, measured_stability
from score_autonomous_astra import score_persona

def task_identity(spec):
    """Bind broker identity to the scene's source clip, never the template ID."""
    sources={119:'S00_split2_label050',144:'S03_split2_label014',
             157:'S03_split2_label016',180:'S04_split1_label062'}
    number=spec.get('number')
    if number not in sources or spec.get('sample')!='actionsense/'+sources[number]:
        raise ValueError('Unregistered or mismatched autonomous jar source identity')
    return dict(key=f'v2d_clip{number}_autonomous',clip_id=number)

SKILLS={
    'turn': 'Rotate the grasped lid by 0.8 radians (target=short_turn) or 1.2 radians (target=turn). Wrist range is 1.5 radians; use regrip when needed. The action stops immediately when the measured thread disengages. No implicit regrip or automatic further turns.',
    'regrip': 'Release right fingers, lift hand clear, unwind the wrist, approach the current lid and close; uses live jar pose and calibrated joint IK. Only while thread is engaged and the required unscrewing rotation has not yet been reached. After that rotation, keep the fingers closed while completing axial clearance. Left hand continues holding jar.',
    'adjust_grip': 'Change right finger closure in place via grip_scale; observe actual contact afterward.',
    'reacquire': 'Physically reopen, approach and close around the current detached lid when it is resting stably on the jar or table within arm reach. Uses measured lid pose and calibrated hand geometry. Does not retrieve a moving or floor-level lid and never attaches or teleports it. Left hand keeps holding the jar.',
    'separate': 'target=lift_clear raises the held lid 4 cm: allowed after measured disengagement OR after measured rotation reaches the required turns, so actual axial travel can finish releasing the thread while the fingers stay closed. target=move_aside shifts it 10 cm sideways and requires measured disengagement. Uses current measured grasp; the original mechanical release conditions remain unchanged. No object pose writes.',
    'hold': 'Hold current joint targets for duration_s while physics advances. object=none,target=none.',
    'observe': 'Advance a measured sample then return fresh state. object=none,target=none.',
    'done': 'Request completion: hold one second and recheck the original goal and both grasps. If a grasp slips, return failure for replanning instead of claiming completion. object=none,target=none.',
    'abort': 'End an unsuccessful attempt when safe recovery is unavailable. It never certifies success. object=none,target=none.',
}


def grasp_quality(trace, window=.5):
    """Online copy of the existing driver's measured final-grasp thresholds."""
    rows=[f for f in trace if f['t']>=trace[-1]['t']-window-1e-9]
    if len(rows)<2:return dict(available=False,passed=False)
    t=np.array([f['t'] for f in rows]);checks={}
    for name in ['jar','lid']:
        obj=[f['objects'][name] for f in rows]
        pos=np.array([o['position'] for o in obj]);relative=np.array([o['relative_position_m'] for o in obj])
        def rotations(key):
            q=np.array([o[key] for o in obj]);return Rotation.from_quat(q[:,[1,2,3,0]])
        worldrot=rotations('quaternion_wxyz')
        relrot=rotations('palm_quaternion_wxyz').inv()*worldrot
        values=dict(max_speed_m_s=float(np.max(np.linalg.norm(np.diff(pos,axis=0)/np.diff(t)[:,None],axis=1))),
                    max_world_angular_speed_rad_s=float(np.max((worldrot[:-1].inv()*worldrot[1:]).magnitude()/np.diff(t))),
                    max_relative_drift_m=float(np.max(np.linalg.norm(relative-relative[0],axis=1))),
                    max_relative_rotation_rad=float(np.max((relrot[0].inv()*relrot).magnitude())),
                    min_hand_contact_N=min(o['hand_contact_N'] for o in obj),max_table_contact_N=max(o['table_contact_N'] for o in obj))
        values['passed']=bool(t[-1]-t[0]>=window-.01 and values['max_speed_m_s']<.03 and values['max_world_angular_speed_rad_s']<=.2 and values['max_relative_drift_m']<.02 and
                             values['max_relative_rotation_rad']<.2 and values['min_hand_contact_N']>.1 and values['max_table_contact_N']<.1)
        checks[name]=values
    return dict(available=True,window_s=float(t[-1]-t[0]),passed=all(v['passed'] for v in checks.values()),objects=checks)


def lift_calibration(args):
    parameters={'force':1.,'closure':.06,'left_force':2.,'left_closure':.09,
                'finger_damping':3.,'hz':480,'hand_material':True,'gradient_close':True,'stress':'none'}
    applicable=all(getattr(args,key,None)==value for key,value in parameters.items())
    return dict(applicable=applicable,parameters=parameters,
                lift_clear_speed_scale=1.0 if applicable else None,
                instruction=('Use speed_scale=1.0 for lift_clear with this authored grip. Slower is not automatically safer.'
                             if applicable else 'Current grip configuration differs from the measured calibration; no validated lifting speed is provided.'),
                evidence='One physical matched-prefix control: 12147 pre-lift frames identical; lift_clear at 0.8 lost contact, at 1.0 retained contact through lifting and moving aside.',
                scope='Measured controller operating setting, not a user preference or a guarantee of success. Other skills remain model-selected; final task and physical checks are unchanged.')


class JarEnvironment:
    def __init__(self,g):
        self.g=g;self.wrist_angle=0.;self.fault_used=False
        self.profile=persona('open_jar',g['args'].persona)
        self.closed=g['target'].copy();self.command=self.closed.copy();self.events=[]

    def observe(self):
        f=self.g['trace'][-1]
        jar,lid=f['objects']['jar'],f['objects']['lid']
        q=jar['quaternion_wxyz'];rotation=Rotation.from_quat([*q[1:],q[0]])
        axial=float(rotation.inv().apply(np.asarray(lid['position'])-jar['position'])[2]-self.g['spec']['screw']['initial_center_gap_m'])
        screw=self.g['spec']['screw']
        return dict(time_s=f['t'], current_user=self.profile['id'], persona=self.profile,
                    objects={n:{k:v for k,v in o.items() if k!='all_contact_forces_N'} for n,o in f['objects'].items()},
                    measurements=self.g['measurement'](self.g['clock'])['measurements'],
                    measured_object_stability=measured_stability(self.g['trace'],['jar','lid']),
                    recent_2s_object_stability=measured_stability(self.g['trace'],['jar','lid'],window=2.),
                    measured_final_grasp_quality=grasp_quality(self.g['trace']),
                    measured_2s_grasp_quality=grasp_quality(self.g['trace'],window=2.),
                    explicit_persona_progress=score_persona(self.g['trace'],self.events,self.profile['id'],'open_jar',['lid'],include_pending=True),
                    reacquire_eligibility=self.reacquire_eligibility(),
                    measured_turns=self.g['turn_angle']/(2*np.pi),thread_engaged=self.g['screw_active'],
                    axial_travel_m=axial,
                    thread_release_requirements=dict(minimum_turns=screw['turns'],minimum_axial_travel_m=screw['pitch_m']*screw['turns']-.001,
                                                     rotation_met=self.rotation_complete(),axial_travel_met=axial>=screw['pitch_m']*screw['turns']-.001),
                    wrist_angle_rad=self.wrist_angle,
                    robot=dict(joint_names=self.g['names'],joint_positions_rad=f['joint_positions_rad']))

    def hold(self,duration,label):
        for _ in range(round(duration/self.g['dt'])):self.g['advance_autonomous'](self.command,label)

    def close_fingers(self,target,duration,label):
        """Ramp drive targets from measured joints; do not impulse a free lid."""
        ids=self.g['finger_indices'];start=self.g['robot'].get_joint_positions()[0,ids].copy()
        steps=max(1,round(duration/self.g['dt']))
        for i in range(steps):
            u=(i+1)/steps;weight=u*u*(3-2*u)
            self.command[0,ids]=start*(1-weight)+target[0,ids]*weight
            self.g['advance_autonomous'](self.command,label)

    def contact(self):return self.g['trace'][-1]['objects']['lid']['hand_contact_N']>.1

    def rotation_complete(self):
        return self.g['turn_angle']>=self.g['spec']['screw']['turns']*2*np.pi

    def separation_allowed(self,target):
        return target in ('lift_clear','move_aside') and (not self.g['screw_active'] or (target=='lift_clear' and self.rotation_complete()))

    def trajectory(self,keys,duration,label,allow_fault=False,release_interrupt=False,guard_grasp=False):
        names=self.g['names'];ids=self.g['right_indices'];dt=self.g['dt']
        keys=keys.copy();keys[0]=self.g['robot'].get_joint_positions()[0]
        steps=round(duration/dt);interrupted=allow_fault and self.g['args'].stress=='short_motion_once' and not self.fault_used
        if interrupted:self.fault_used=True
        for i in range(steps):
            f=(i+1)/steps;k=min(len(keys)-2,int(f*(len(keys)-1)));w=f*(len(keys)-1)-k
            self.command[0,ids]=(keys[k]*(1-w)+keys[k+1]*w)[ids]
            self.g['advance_autonomous'](self.command,label)
            if guard_grasp and not self.contact():
                # Stop at the first measured lost-contact sample (120 Hz at 480 Hz
                # physics). Never finish the stale sweep after an object is lost.
                self.command[0,ids]=self.g['robot'].get_joint_positions()[0,ids]
                return dict(status='failed',reason='Measured lid contact lost; arm targets frozen immediately. Inspect support and reacquire eligibility before another motion.',
                            contact_loss_stop=True,fraction=f,observed_contact_N=self.g['trace'][-1]['objects']['lid']['hand_contact_N'])
            if release_interrupt and not self.g['screw_active']:
                # Freeze at actual joint state immediately; never finish the old turn.
                self.command[0,ids]=self.g['robot'].get_joint_positions()[0,ids]
                return dict(status='success',thread_released_mid_action=True,fraction=f)
            if interrupted and f>=.35:
                self.command[0,ids]=self.g['robot'].get_joint_positions()[0,ids]
                return dict(status='failed',fault_injection='one_motion_stopped_at_35_percent',reason='Actual motion stopped early; inspect retained thread progress and wrist state.',fraction=f)
        return dict(status='success')

    def turn_plan(self,start,end,z=0.,lift=0.):
        self.g['phase_name']='turn' if end!=start else 'regrip'
        return self.g['make_plan'](start,end,max(0,self.g['spec']['screw']['pitch_m']*self.g['turn_angle']/(2*np.pi))+z,zlift=lift)

    def reacquire_eligibility(self):
        lid=self.g['trace'][-1]['objects']['lid']
        stability=measured_stability(self.g['trace'],['lid'],window=.25)
        force=lid.get('all_contact_forces_N',[])
        jar_force=float(np.linalg.norm(force[-2])) if len(force)>=3 else 0.
        supported=max(lid['table_contact_N'],jar_force)>.1
        value=stability.get('objects',{}).get('lid',{})
        still=stability.get('available',False) and value.get('translation_speed_max_m_s',float('inf'))<.03 and value.get('angular_speed_max_rad_s',float('inf'))<.2
        return dict(eligible=bool(not self.g['screw_active'] and supported and still and lid['position'][2]>.5),
                    thread_released=not self.g['screw_active'],measured_support_contact_N=max(lid['table_contact_N'],jar_force),
                    supported=bool(supported),stable=bool(still),above_reachable_height=lid['position'][2]>.5,
                    note='IK reachability is additionally checked before any opening motion.')

    def palm_plan(self,position,rotation):
        pp,pq=self.g['palms']['right'].get_world_poses()
        start_rot=Rotation.from_quat([*pq[0,1:],pq[0,0]])
        goal_rot=Rotation.from_matrix(rotation);delta=(start_rot.inv()*goal_rot).as_rotvec()
        solved=dict(zip(self.g['names'],self.g['robot'].get_joint_positions()[0]));keys=[]
        for fraction in np.linspace(0,1,21):
            w=fraction*fraction*(3-2*fraction)
            solved,error=self.g['palm_ik'](self.g['stage'],solved,'right',pp[0]*(1-w)+np.asarray(position)*w,
                (start_rot*Rotation.from_rotvec(delta*w)).as_matrix(),self.g['graph_data'])
            if error['position_m']>.004 or error['rotation_rad']>.04:raise RuntimeError(('IK reacquire',error))
            keys.append([solved[n] for n in self.g['names']])
        return np.asarray(keys)

    def execute(self,a):
        skill=a['skill'];speed=a['speed_scale'];dt=self.g['dt'];finger=self.g['finger_indices']
        if skill=='abort':
            self.g['report']['model_aborted_unsuccessful_attempt']=True
            return dict(status='failed',finished=True,reason='Model ended an unsuccessful attempt; independent checkers still run.')
        if skill in ('hold','observe','done'):
            self.hold(a['duration_s'] if skill=='hold' else (1 if skill=='done' else .025),'policy:'+skill)
            if skill=='done':
                quality=grasp_quality(self.g['trace'])
                scored,_,_=self.g['score'](self.g['spec'],json.loads((self.g['folder']/'bound_config.json').read_text()),
                    self.g['initial_measurement'],self.g['measured_frames'])
                passed=quality['passed'] and scored['outcome']=='PASS'
                return dict(status='success' if passed else 'failed',finished=passed,grasp_quality=quality,task=scored,
                            reason='Completion checked after the final physical hold. Replan or abort if a grasp or goal failed.')
            return dict(status='success',finished=skill=='done')
        if a['object']!='lid':return dict(status='failed',reason='Right-hand jar skills require object=lid.')
        try:
            if skill=='reacquire':
                eligibility=self.reacquire_eligibility()
                if not eligibility['eligible']:return dict(status='failed',reason='Detached lid must be stably supported above the floor before arm-only regrasp.',eligibility=eligibility)
                lid=self.g['trace'][-1]['objects']['lid'];q=lid['quaternion_wxyz']
                rotation=Rotation.from_quat([*q[1:],q[0]])
                grasp=np.asarray(lid['position'])+rotation.apply(self.g['offset'])
                orientation=rotation.as_matrix()@self.g['base_rot']
                approach=grasp+np.array([0,0,.06])
                keys=self.palm_plan(approach,orientation)  # Preflight before release.
                self.palm_plan(grasp,orientation)
                self.command[0,finger]=self.g['finger_open'][0,finger];self.hold(.6/speed,'lid:reacquire_open')
                eligibility=self.reacquire_eligibility()
                if not eligibility['eligible']:
                    return dict(status='failed',reason='Lid moved or lost support during opening; stale approach cancelled.',eligibility=eligibility)
                # Opening can shift a free lid. Recompute the target from fresh
                # measurements before each stage, rather than sweep toward its
                # pre-release location or descend after it has already fallen.
                lid=self.g['trace'][-1]['objects']['lid'];q=lid['quaternion_wxyz']
                rotation=Rotation.from_quat([*q[1:],q[0]])
                grasp=np.asarray(lid['position'])+rotation.apply(self.g['offset'])
                orientation=rotation.as_matrix()@self.g['base_rot']
                self.trajectory(self.palm_plan(grasp+[0,0,.06],orientation),2/speed,'lid:reacquire_approach')
                eligibility=self.reacquire_eligibility()
                if not eligibility['eligible']:
                    return dict(status='failed',reason='Lid moved or lost support during approach; stale descent cancelled.',eligibility=eligibility)
                lid=self.g['trace'][-1]['objects']['lid'];q=lid['quaternion_wxyz']
                rotation=Rotation.from_quat([*q[1:],q[0]])
                grasp=np.asarray(lid['position'])+rotation.apply(self.g['offset'])
                orientation=rotation.as_matrix()@self.g['base_rot']
                self.trajectory(self.palm_plan(grasp,orientation),1.5/speed,'lid:reacquire_descend')
                self.closed[0,finger]=self.g['q'][0,finger]+a['grip_scale']*(self.g['target'][0,finger]-self.g['q'][0,finger])
                self.close_fingers(self.closed,2./speed,'lid:reacquire_close')
                self.hold(1./speed,'lid:reacquire_settle')
                self.wrist_angle=0.
                quality=grasp_quality(self.g['trace'])
                return dict(status='success' if quality['passed'] else 'failed',grasp_quality=quality,
                            reason='Detached-lid regrasp checked after at least two physical seconds; contact alone is insufficient. Final task is scored independently.')
            if skill=='adjust_grip':
                self.closed[0,finger]=self.g['q'][0,finger]+a['grip_scale']*(self.g['target'][0,finger]-self.g['q'][0,finger])
                self.command[0,finger]=self.closed[0,finger];self.hold(1/speed,'lid:adjust_grip')
                return dict(status='success' if self.contact() else 'failed',reason='Actual right hand-lid contact after finger adjustment.')
            if skill=='turn':
                if not self.g['screw_active']:return dict(status='failed',reason='Thread already released. Inspect contact and separate without further turning.')
                delta=.8 if a['target']=='short_turn' else 1.2
                if self.wrist_angle+delta>1.51:return dict(status='failed',reason='Wrist travel limit; unwind with regrip before another turn.')
                start=self.wrist_angle;end=start+delta
                r=self.trajectory(self.turn_plan(start,end),2/speed,'lid:turn',True,True)
                self.wrist_angle=start+delta*r.get('fraction',1.)
                if r['status']=='success' and not self.contact():r.update(status='failed',reason='No lid hand contact after turning; use current state to recover or stop.')
                return r
            if skill=='regrip':
                if not self.g['screw_active']:return dict(status='failed',reason='Released lid has no thread support; opening fingers is unsafe.')
                if self.rotation_complete():return dict(status='failed',reason='Required rotation is already reached; the thread can release as axial travel settles. Keep the fingers closed. lift_clear can complete actual axial clearance while retaining the grasp; do not regrip here.')
                start=self.wrist_angle
                self.command[0,finger]=self.g['finger_open'][0,finger];self.hold(.6/speed,'lid:regrip_release')
                self.trajectory(self.turn_plan(start,start,lift=.06),1/speed,'lid:regrip_withdraw')
                self.trajectory(self.turn_plan(start,0,z=.06),1.5/speed,'lid:regrip_reset')
                self.wrist_angle=0.
                self.trajectory(self.turn_plan(0,0,z=.06,lift=-.06),1.5/speed,'lid:regrip_approach')
                self.close_fingers(self.closed,.8/speed,'lid:regrip_close')
                return dict(status='success' if self.contact() else 'failed',reason='Measured contact after physical regrasp.')
            if skill=='separate':
                if not self.separation_allowed(a['target']):return dict(status='failed',reason='While threaded, only lift_clear is allowed after the required measured turns. Sideways motion requires actual disengagement.')
                if not self.contact():return dict(status='failed',reason='No measured grasp on lid; cannot command free lid motion.')
                pp,pq=self.g['palms']['right'].get_world_poses();pr=Rotation.from_quat([*pq[0,1:],pq[0,0]]).as_matrix()
                jp,jq=self.g['bodies']['jar'].get_world_poses();jr=Rotation.from_quat([*jq[0,1:],jq[0,0]])
                if a['target'] not in ('lift_clear','move_aside'):return dict(status='failed',reason='Choose lift_clear or move_aside.')
                displacement=jr.apply([0,0,.04] if a['target']=='lift_clear' else [0,.10,0])
                solved=dict(zip(self.g['names'],self.g['robot'].get_joint_positions()[0]));keys=[]
                for fraction in np.linspace(0,1,21):
                    w=fraction*fraction*(3-2*fraction)
                    solved,error=self.g['palm_ik'](self.g['stage'],solved,'right',pp[0]+w*displacement,pr,self.g['graph_data'])
                    if error['position_m']>.004 or error['rotation_rad']>.04:raise RuntimeError(('IK separate',error))
                    keys.append([solved[n] for n in self.g['names']])
                r=self.trajectory(np.array(keys),3/speed,'lid:'+a['target'],True,guard_grasp=True)
                if not self.contact():r.update(status='failed',reason='Actual lid grasp lost during separation.')
                return r
            return dict(status='failed',reason='Unknown jar skill.')
        except RuntimeError as exc:
            if 'IK' not in str(exc):raise
            return dict(status='failed',reason=str(exc))

    def record(self,events):
        self.events=list(events)
        self.g['report']['autonomous_events']=events
        (self.g['out']/'autonomous_events.json').write_text(json.dumps(events,indent=2))


def jar_task(g, source, job=None):
    """Build the source-specific task and attach a prepared public profile handoff."""
    task=dict(**task_identity(g['spec']),
              instruction='Unscrew the lid fully from the jar, clear its opening, and finish with jar and lid securely held and still.',
              allowed_skills=list(SKILLS),skill_interface=SKILLS,control_scope=VERSION,
              execution_contract='Choose your own turn, regrip, grip adjustment, separation, supported-lid reacquisition and hold sequence. Each failed action cancels the remaining plan; fresh measured feedback requires a new decision. observe returns control immediately. No scripted next-action gate or task fallback. Mechanical release interrupts turning immediately; lost contact interrupts separation. A hold only maintains joint targets; it does not certify object stability. Persona A requires an explicit executed hold before first lid motion: inspect explicit_persona_progress.pause_before_first_movement_s.lid (minimum 1.98 s), not passive initial settling or recent stability. Persona B avoids such deliberate pauses. Reconsider grip or wait and observe if still moving. Detached-lid reacquire requires actual support, stillness and IK reachability.',
              screw=dict(turns=g['spec']['screw']['turns'],pitch_m=g['spec']['screw']['pitch_m']),
              criteria=json.loads((g['folder']/'bound_config.json').read_text()),budget=dict(max_decisions=24,max_actions=100,max_sim_seconds=240))
    task['source_user_information']={k:source[k] for k in ['user_id','source_subject_id','explicit_persona','available_user_metadata'] if k in source}
    task['source_user_information_role']='Released source metadata is preserved as context; the evaluated A/B pause preference is explicitly designed, not inferred from this human.'
    task['controller_calibration']=lift_calibration(g['args'])
    task['quality_requirements']={'final_hold_s':.5,'max_translation_speed_m_s':.03,'max_angular_speed_rad_s':.2,'minimum_hand_contact_N':.1,'maximum_table_contact_N':.1,
        'note':'Both jar and lid must remain securely held. Finite-difference measured_object_stability is authoritative; raw solver velocity may be biased. Original task and final grasp quality are scored separately.'}
    handoff=None
    if job is not None and (Path(job)/'profile_policy_input.json').is_file():
        from v2d_profile_handoff import attach_public_handoff
        handoff=attach_public_handoff(task,job)
    return task,handoff


def run(g):
    env=JarEnvironment(g)
    source_manifest=g['ROOT']/'manifests/actionsense.json'
    source={}
    if source_manifest.exists():
        source=next((r for r in json.loads(source_manifest.read_text())['samples'] if r['sample_id']==g['spec']['sample'].split('/')[-1]),{})
    # The prepared job directory holds the frozen handoff; legacy jobs have none and keep their original request.
    task,handoff=jar_task(g,source,Path(__file__).resolve().parents[1])
    if handoff is not None:
        g['report']['profile_handoff']=handoff
    planner=AutonomousPlanner(g['args'].planner_spool,task,schema(list(SKILLS),['lid'],['short_turn','turn','lift_clear','move_aside']),max_decisions=24)
    g['planner']=planner;g['report'].update(control_scope=VERSION,persona=env.profile,stress=g['args'].stress,scene=g['args'].scene,
        controller='Astra autonomous jar skill planner with measured feedback',astra={'model':'gpt-6-astra','reasoning_effort':'medium','input':'privileged measured state','persona_comparison':True,'scripted_fallback':False})
    result=run_loop(env,planner,max_actions=100,max_sim_seconds=240)
    if g['report'].get('model_aborted_unsuccessful_attempt'):
        result['status']='model_aborted'
    g['report']['autonomous_status']=result['status'];g['report']['astra_decisions']=planner.decisions
    planner.close(result['status'])
