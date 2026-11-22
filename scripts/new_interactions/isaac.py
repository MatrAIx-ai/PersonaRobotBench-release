"""Robot-only action adapter with measured states, contacts and fresh RGB."""
import copy,json,math,os
from pathlib import Path
import numpy as np
from scripts.task_kit_isaac import PersonalizedTask as Base,as_numpy
from scripts.new_interactions.logic import InteractionLogic

class InteractionTask(Base):
    def __init__(self,root,persona='A'):
        super().__init__(root,persona)
        self.logic=InteractionLogic(root);self.trace=[];self.contacts=[];self.contact_errors=[];self.tick=None
        self.annotators={};self.render_products=[];self.frames={};self.frame_meta={};self.frame_step=None;self.step_index=0
        from omni.physx import get_physx_simulation_interface
        self.subscription=get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)
        self.camera_stats={'captures':0,'physics_steps_added':0}
        from pxr import UsdPhysics
        import omni.usd
        self.limits={}
        for prim in omni.usd.get_context().get_stage().Traverse():
            if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetPath().HasPrefix('/World/Robot'):
                j=UsdPhysics.RevoluteJoint(prim);self.limits[prim.GetName()]=(math.radians(j.GetLowerLimitAttr().Get()),math.radians(j.GetUpperLimitAttr().Get()))

    def _contacts(self,headers,data):
        if self.tick is None:return
        from pxr import PhysicsSchemaTools
        try:
            for h in headers:
                if h.num_contact_data<=0:continue
                actors=[str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)]
                if not any(a.startswith(('/World/Objects/','/World/Fixtures/')) for a in actors):continue
                impulse=sum(sum(float(v)**2 for v in data[i].impulse)**.5 for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
                if impulse>1e-8:self.contacts.append(dict(time_s=self.tick,actors=actors,impulse_Ns=impulse))
        except Exception as e:self.contact_errors.append(str(e))

    def reset(self,persona=None,reset_objects=True):
        if not reset_objects:raise ValueError('Scored episodes require the shared initial layout')
        self.tick=None
        super().reset(persona,True)
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager
        for _ in range(30):SimulationManager.step();RenderingManager.render()
        self.trace=[];self.contacts=[];self.contact_errors=[];self.step_index=0
        self.start_time=SimulationManager.get_simulation_time();self.start_step=SimulationManager.get_num_physics_steps()
        self.frames.clear();self.frame_meta.clear();self.frame_step=None
        self.camera_stats={'captures':0,'physics_steps_added':0}

    def object_state(self):
        state=super().object_state()
        for n,prim in {**self.objects,**self.fixture_links}.items():
            linear,angular=prim.get_velocities()
            state[n].update(linear_velocity=as_numpy(linear)[0].tolist(),angular_velocity=as_numpy(angular)[0].tolist())
        return state

    def before_step(self,dt):
        if abs(dt-self.config['physics_dt'])>1e-10:raise ValueError('Unexpected dt')
        self.tick=(self.step_index+1)*dt

    def record_step(self,dt):
        from isaacsim.core.simulation_manager import SimulationManager
        if dt==0:
            if self.trace:raise ValueError('Reset before starting an episode')
        else:
            if not self.trace:raise ValueError('Record time zero first')
            self.step_index+=1
        t=SimulationManager.get_simulation_time()-self.start_time
        count=SimulationManager.get_num_physics_steps()-self.start_step
        if count!=self.step_index or abs(t-self.step_index*self.config['physics_dt'])>1e-5:raise RuntimeError('Physics and recorder clocks differ')
        if self.contact_errors:raise RuntimeError(self.contact_errors[0])
        self.trace.append(dict(time_s=t,state=self.object_state(),robot_joints=as_numpy(self.robot.get_dof_positions())[0].tolist()))

    def apply_joint_targets(self,targets):
        if not isinstance(targets,dict):raise ValueError('Expected named joint targets')
        for n,v in targets.items():
            if n not in self.limits or isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not self.limits[n][0]<=v<=self.limits[n][1]:raise ValueError('Invalid robot joint target: '+n)
        super().apply_joint_targets(targets)

    def enable_cameras(self,cameras=('/World/Cameras/Overview',),resolution=(640,400)):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom
        names=[p.rsplit('/',1)[-1].lower() for p in cameras]
        if len(set(names))!=len(names) or any(n in self.annotators for n in names):raise ValueError('Duplicate cameras')
        if any(not omni.usd.get_context().get_stage().GetPrimAtPath(p).IsA(UsdGeom.Camera) for p in cameras):raise ValueError('Unknown camera')
        if len(resolution)!=2 or any(type(x)!=int or x<=0 for x in resolution):raise ValueError('Invalid resolution')
        rep.orchestrator.set_capture_on_play(False)
        self.resolution=tuple(resolution)
        super().enable_cameras(cameras,resolution)
        self.frame_step=None

    def _capture(self):
        if not self.annotators or self.frame_step==self.step_index or (self.frame_step is not None and self.step_index-self.frame_step<8):return
        import carb,omni.replicator.core as rep
        from isaacsim.core.simulation_manager import SimulationManager
        settings=carb.settings.get_settings();playing=settings.get_as_bool('/app/player/playSimulations')
        before=SimulationManager.get_num_physics_steps();t=SimulationManager.get_simulation_time()
        try:
            settings.set_bool('/app/player/playSimulations',False)
            rep.orchestrator.step(delta_time=0.,rt_subframes=1,pause_timeline=False,wait_for_render=True)
        finally:settings.set_bool('/app/player/playSimulations',playing)
        added=SimulationManager.get_num_physics_steps()-before
        self.camera_stats['captures']+=1;self.camera_stats['physics_steps_added']+=added
        if added or abs(SimulationManager.get_simulation_time()-t)>1e-9:raise RuntimeError('RGB advanced physics')
        for n,a in self.annotators.items():
            data=as_numpy(a.get_data())
            if data.ndim!=3 or data.shape[:2]!=self.resolution[::-1]:raise RuntimeError('Camera has no fresh RGB')
            self.frames[n]=data[...,:3].astype(np.uint8).copy()
            self.frame_meta[n]=dict(physics_step=self.step_index,time_s=self.trace[-1]['time_s'] if self.trace else 0.)
        self.frame_step=self.step_index

    def observations(self):
        state=self.trace[-1]['state'] if self.trace else self.object_state()
        obs=self.logic.make_observation(state,self.persona)
        obs['robot']=dict(joint_names=list(self.robot.dof_names),joint_positions_rad=as_numpy(self.robot.get_dof_positions())[0].tolist(),joint_velocities_rad_s=as_numpy(self.robot.get_dof_velocities())[0].tolist())
        obs['time_s']=self.trace[-1]['time_s'] if self.trace else 0.
        self._capture()
        if self.annotators:obs.update(cameras={n:a.copy() for n,a in self.frames.items()},camera_metadata=copy.deepcopy(self.frame_meta))
        return obs

    def score(self):
        r=self.logic.score_trace(self.trace,self.contacts,self.persona)
        r.update(physics_steps=self.step_index,trace_samples=len(self.trace),contact_events=len(self.contacts),camera_diagnostics=self.camera_stats,final_object_state=self.object_state())
        dest=os.environ.get('PERSONABENCH_TRACE_DIR')
        if dest:
            import gzip
            p=Path(dest);p.mkdir(parents=True,exist_ok=True)
            for n,data in [('trace',self.trace),('contacts',self.contacts)]:
                (p/(n+'.json.gz')).write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
        return r

    def close(self):
        for a in self.annotators.values():a.detach()
        for p in self.render_products:p.destroy()
        self.subscription=None;self.annotators={};self.render_products=[]
