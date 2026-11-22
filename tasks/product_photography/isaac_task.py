"""Native joint-drive task adapter with measured camera grasp and stable hold."""
import math,re
import numpy as np
from pxr import UsdGeom
from isaacsim.core.experimental.prims import Articulation,RigidPrim
from tasks.product_photography.task_logic import CONFIG,initial_state,make_observation,evaluate,read_config,_logic
from tasks.product_photography.contacts import CameraContacts

def as_numpy(value):return value.numpy() if hasattr(value,'numpy') else np.asarray(value)

from tasks.product_photography.execution_evidence import bilateral,measured_velocities

class PersonalizedTask:
    def __init__(self,persona='A'):
        make_observation(initial_state(),persona);self.persona=persona
        import omni.usd
        self.stage=omni.usd.get_context().get_stage()
        self.robot=Articulation('/World/Robot');self.camera=RigidPrim('/World/Objects/camera',reset_xform_op_properties=True)
        self.ledger=CameraContacts();self.phase='initial';self.step_index=0
        self.runtime_evidence={};self.air_hold=0.;self.stable=0.;self.lifted=False
    def object_state(self):
        cache=UsdGeom.XformCache();state={}
        for n,c in CONFIG['objects'].items():
            if n=='camera':continue
            m=cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(c['prim_path']));q=m.ExtractRotationQuat()
            state[n]={'position':list(m.ExtractTranslation()),'orientation_wxyz':[float(q.GetReal()),*map(float,q.GetImaginary())]}
        p,q=self.camera.get_world_poses();state['camera']={'position':as_numpy(p)[0].tolist(),'orientation_wxyz':as_numpy(q)[0].tolist()}
        return state
    def observations(self):
        obs=make_observation(self.object_state(),self.persona)
        obs['robot']={'joint_names':list(self.robot.dof_names),'joint_positions_rad':as_numpy(self.robot.get_dof_positions())[0].tolist(),'joint_velocities_rad_s':as_numpy(self.robot.get_dof_velocities())[0].tolist()}
        obs['runtime']=self.runtime_evidence
        return obs
    def reset(self,persona=None,reset_objects=True):
        if persona is not None:make_observation(initial_state(),persona);self.persona=persona
        if reset_objects:
            pose=initial_state()['camera'];self.camera.set_world_poses(positions=[pose['position']],orientations=[pose['orientation_wxyz']]);self.camera.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
        self.runtime_evidence={};self.air_hold=0.;self.stable=0.;self.lifted=False;self.step_index=0
        home=read_config('robot.json')['home_joint_positions_rad'];values=np.zeros((1,len(self.robot.dof_names)),dtype=np.float32)
        for i,n in enumerate(self.robot.dof_names):
            for pattern,target in home.items():
                if re.fullmatch(pattern,n):values[0,i]=target
        self.robot.set_dof_positions(values);self.robot.set_dof_velocities(np.zeros_like(values));self.robot.set_dof_position_targets(values)
        self.ledger.pairs.pairs.clear()
        self.previous_state=self.object_state()
        self.initial_bottom=_logic.validate_state(self.object_state())['camera'][0][2]
        self.start_recording()
    def grasp_held_objects(self):
        """Objects currently under a bilateral finger grasp (robot-controlled)."""
        return ['camera'] if self.ledger.pairs.grasped() else []

    def apply_joint_targets(self,targets):
        names=list(self.robot.dof_names)
        if set(targets)-set(names) or not all(math.isfinite(float(v)) for v in targets.values()):raise ValueError('Invalid joint targets')
        if targets:self.robot.set_dof_position_targets([list(targets.values())],dof_indices=[names.index(n) for n in targets])
    def before_step(self,dt):
        if abs(dt-CONFIG['physics_dt'])>1e-9:raise ValueError('Configured physics dt required')
        self.step_index+=1;self.ledger.begin(self.phase,self.step_index)
    def after_step(self,dt):
        state=self.object_state();native_v,native_w=self.camera.get_velocities()
        v,w=map(np.asarray,measured_velocities(self.previous_state,state,dt));self.previous_state=state
        grasped=self.ledger.pairs.grasped();loaded=bilateral(self.ledger.current);bottom=_logic.validate_state(state)['camera'][0][2]
        airborne=bottom-self.initial_bottom>CONFIG['evaluation']['pickup_height_m']
        self.air_hold=self.air_hold+1 if airborne and loaded else 0.
        self.lifted|=max(0,self.air_hold-1)*dt>=.1
        cfg=CONFIG['evaluation'];slow=bool(np.isfinite(v).all() and np.isfinite(w).all() and np.linalg.norm(v)<cfg['transport_linear_speed_limit_m_s'] and np.linalg.norm(w)<cfg['transport_angular_speed_limit_rad_s'])
        ready=grasped and self.lifted and slow and evaluate(state,self.persona,require_contacts=False)['success']
        self.stable=self.stable+1 if ready else 0.
        self.runtime_evidence={'camera':{'grasped':grasped,'lifted':self.lifted,'stable_hold_s':max(0,self.stable-1)*dt,'linear_velocity':v.tolist(),'angular_velocity':w.tolist(),'native_linear_velocity':as_numpy(native_v)[0].tolist(),'native_angular_velocity':as_numpy(native_w)[0].tolist()}}
        self.trace.append(self.snapshot(self.step_index))
    def record_step(self,dt):
        # Shared-runner hook. Velocities are differenced, so dt=0 only restarts the trace.
        if dt==0:
            self.previous_state=self.object_state();self.initial_bottom=_logic.validate_state(self.previous_state)['camera'][0][2]
            self.start_recording()
        else:self.after_step(dt)
    def snapshot(self, step):
        import copy
        sample={'step':step,'time_s':step*CONFIG['physics_dt'],'phase':self.phase,
                'objects':self.object_state(),'runtime':self.runtime_evidence,
                'robot':self.observations()['robot'],'contacts':self.ledger.current}
        sample['contact_events']=self.ledger.lifecycle
        return copy.deepcopy(sample)

    def start_recording(self):
        """Start a new measured episode, optionally after reset settling."""
        self.step_index=0
        self.phase='initial'
        self.ledger.begin(self.phase,0)
        self.trace=[self.snapshot(0)]

    def score(self):
        state=self.object_state()
        state['_trajectory']=self.trace
        result=evaluate(state,self.persona)
        result['final_object_state']={k:v for k,v in state.items() if k!='_trajectory'}
        result['contact_source']='Native PhysX contact reports'
        return result
