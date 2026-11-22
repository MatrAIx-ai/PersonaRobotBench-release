"""Real joint-action environment. Instantiate only after SimulationApp starts.

Objects are reset before an episode; step() only commands robot joints. Source
reference coordinates and expected goal regions are never policy observations.
"""
import hashlib,json
from pathlib import Path
import numpy as np

class PolicySimEnv:
    def __init__(self,folder,app,physics_dt=1/480,control_dt=1/60,max_seconds=12.,evaluate_each_step=True):
        self.folder=Path(folder);self.app=app;self.dt=physics_dt
        self.substeps=int(round(control_dt/physics_dt));assert abs(self.substeps*physics_dt-control_dt)<1e-10
        self.control_dt=control_dt;self.max_seconds=max_seconds;self.world=None
        self.evaluate_each_step=evaluate_each_step
        self.meta=json.loads((self.folder/'policy_scene.json').read_text());self.spec=self.meta['object_scene_spec']

    def reset(self,seed=0):
        from pxr import Usd,UsdGeom,UsdPhysics
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        self.close();SimulationManager.enable_usd_notice_handler(True)
        self.ctx=omni.usd.get_context();self.ctx.open_stage(str(self.folder/self.meta['scene']))
        for _ in range(5):self.app.update()
        self.stage=self.ctx.get_stage();self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.world=World(physics_dt=self.dt,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        self.robot=self.world.scene.add(Articulation(self.meta['robot_path'],name='policy_robot'))
        self.object_names=list(self.spec['objects']);self.object_paths=[]
        self.robot_paths=[str(p.GetPath()) for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.meta['robot_path'])) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert self.robot_paths and all(not UsdPhysics.RigidBodyAPI(self.stage.GetPrimAtPath(p)).GetKinematicEnabledAttr().Get() for p in self.robot_paths)
        for name in self.object_names:
            path=self.spec['objects'][name]['path']
            if not self.stage.GetPrimAtPath(path):path=path.replace('/World/Objects/','/World/SourceSceneCandidate/Objects/')
            prim=self.stage.GetPrimAtPath(path);assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            assert any(c.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(c).GetCollisionEnabledAttr().Get() is not False for c in Usd.PrimRange(prim))
            self.object_paths.append(path)
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):continue
            joint=UsdPhysics.Joint(prim);targets=list(joint.GetBody0Rel().GetTargets())+list(joint.GetBody1Rel().GetTargets())
            strings=list(map(str,targets))
            assert not (any(v.startswith(self.meta['robot_path']+'/') for v in strings) and any(v in self.object_paths for v in strings)),'Forbidden robot/object constraint'
        self.filters=list(self.robot_paths);self.support_filters={}
        for prim in self.stage.Traverse():
            path=str(prim.GetPath())
            if '/SourceSceneCandidate/Supports/' not in path or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
            assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            name=path.split('/Supports/',1)[1].split('/')[0]
            self.support_filters.setdefault(name,[]).append(len(self.filters));self.filters.append(path)
        self.object_filter_start=len(self.filters);self.filters.extend(self.object_paths)
        cache=UsdGeom.XformCache(0)
        initial=[cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(v)) for v in self.object_paths]
        self.initial_positions=np.asarray([m.ExtractTranslation() for m in initial],np.float32)
        self.initial_quats=np.asarray([[m.ExtractRotationQuat().GetReal(),*m.ExtractRotationQuat().GetImaginary()] for m in initial],np.float32)
        self.objects=self.world.scene.add(RigidPrim(self.object_paths,name='policy_objects',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=[list(self.filters) for _ in self.object_paths],max_contact_count=65536))
        self.link_probe=self.world.scene.add(RigidPrim(self.robot_paths,name='policy_robot_links',reset_xform_properties=False))
        from physx_joint_events import JointBreakObserver
        self.break_observer=JointBreakObserver()
        self.world.reset()
        # PhysX may enumerate a multi-object view in a different order from the
        # authored dictionary. Keep measured rows, reset states and labels in
        # that actual order; otherwise a valid signal can score the wrong prop.
        resolved=list(map(str,self.objects.prim_paths))
        assert len(resolved)==len(self.object_paths) and set(resolved)==set(self.object_paths)
        order=[self.object_paths.index(path) for path in resolved]
        self.object_names=[self.object_names[i] for i in order]
        self.initial_positions=self.initial_positions[order];self.initial_quats=self.initial_quats[order]
        self.object_paths=resolved
        self.joint_names=list(self.robot.dof_names)
        assert len(self.joint_names)==len(set(self.joint_names))==len(self.meta['initial_joint_positions_rad'])
        self.q0=np.asarray([self.meta['initial_joint_positions_rad'][n] for n in self.joint_names],np.float32)
        self.limits=np.asarray(self.robot.get_dof_limits())[0]
        assert self.limits.shape==(len(self.joint_names),2) and np.isfinite(self.limits).all()
        assert np.all(self.q0>=self.limits[:,0]-1e-4) and np.all(self.q0<=self.limits[:,1]+1e-4)
        self.q0=np.clip(self.q0,self.limits[:,0],self.limits[:,1])
        if not self.meta['fixed_base']:
            self.robot.set_world_poses(np.asarray([self.meta['base_position_m']],np.float32),np.asarray([self.meta['base_quaternion_wxyz']],np.float32))
            self.robot.set_velocities(np.asarray([self.meta['initial_base_velocities']],np.float32))
        dq=np.asarray([[self.meta.get('initial_joint_velocities_rad_s',{}).get(n,0.) for n in self.joint_names]],np.float32)
        self.robot.set_joint_positions(self.q0[None]);self.robot.set_joint_velocities(dq);self.robot.set_joint_position_targets(self.q0[None])
        # Initialization-only state assignment. There are no object assignments
        # in step(), and every reset reopens the original derived stage.
        self.objects.set_world_poses(self.initial_positions,self.initial_quats);self.objects.set_velocities(np.zeros((len(self.object_names),6),np.float32))
        self.sim=omni.physx.get_physx_simulation_interface();self.t=0.;self.frames=[];self.last_action=self.q0.copy()
        self.frozen_state_updates_during_episode=0
        observation=self.observe();self.record(observation)
        return observation,{'seed':seed,'clock':0.,'task_outcome':'NOT_EVALUABLE','reference_motion_in_observation':False,'goals_in_observation':False}

    def observe(self):
        p,q=self.objects.get_world_poses();links,lq=self.link_probe.get_world_poses()
        qpos=np.asarray(self.robot.get_joint_positions()[0]).copy();qvel=np.asarray(self.robot.get_joint_velocities()[0]).copy()
        result={'joint_positions_rad':qpos,'joint_velocities_rad_s':qvel,'object_names':list(self.object_names),
                'object_positions_m':np.asarray(p).copy(),'object_quaternions_wxyz':np.asarray(q).copy(),
                'object_velocities':np.asarray(self.objects.get_velocities()).copy(),
                'robot_link_positions_m':np.asarray(links).copy(),'robot_link_quaternions_wxyz':np.asarray(lq).copy(),
                'instruction':self.spec.get('instruction',self.spec.get('task_group','')),'time_s':self.t}
        assert all(np.isfinite(v).all() for v in result.values() if isinstance(v,np.ndarray))
        return result

    def record(self,obs):
        force=np.asarray(self.objects.get_contact_force_matrix(dt=self.dt));assert np.isfinite(force).all()
        assert force.shape==(len(self.object_names),len(self.filters),3)
        norms=np.linalg.norm(force,axis=-1);nr=len(self.robot_paths)
        self.frames.append({'t':self.t,'joint_positions_rad':obs['joint_positions_rad'].tolist(),
            'joint_targets_rad':self.last_action.tolist(),'positions_m':obs['object_positions_m'].tolist(),
            'quaternions_wxyz':obs['object_quaternions_wxyz'].tolist(),'velocities':obs['object_velocities'].tolist(),
            'robot_link_positions_m':obs['robot_link_positions_m'].tolist(),
            'robot_link_quaternions_wxyz':obs['robot_link_quaternions_wxyz'].tolist(),
            'robot_contact_force_N':norms[:,:nr].sum(axis=1).tolist(),
            'robot_contact_by_body_N':norms[:,:nr].tolist(),
            'object_contact_force_N':norms[:,self.object_filter_start:].tolist(),
            'joint_break_events':list(self.break_observer.events),
            'support_contact_force_N':{n:norms[:,indices].sum(axis=1).tolist() for n,indices in self.support_filters.items()}})

    def step(self,action):
        action=np.asarray(action,np.float32)
        if action.shape!=self.q0.shape or not np.isfinite(action).all():raise ValueError('Action must be one finite joint-position target per DOF')
        if np.any(action<self.limits[:,0]-1e-5) or np.any(action>self.limits[:,1]+1e-5):raise ValueError('Action exceeds original joint limits')
        self.last_action=action.copy();self.robot.set_joint_position_targets(action[None])
        for _ in range(self.substeps):
            self.sim.simulate(self.dt,self.t);self.sim.fetch_results();self.t+=self.dt
            self.break_observer.pump(self.t)
        obs=self.observe();self.record(obs)
        from policy_object_score import score
        outcome=score(self.spec,self.object_names,self.frames) if self.evaluate_each_step else {'task_outcome':'NOT_EVALUABLE','reason':'Diagnostic defers scoring until complete recorded rollout'}
        succeeded=outcome['task_outcome']=='PASS'
        return obs,float(succeeded),succeeded,self.t>=self.max_seconds,{'task_outcome':outcome['task_outcome'],'object_score':outcome,'object_pose_commands_during_episode':0,'external_object_forces':0,'hand_object_constraints':0}

    @property
    def action_spec(self):
        return {'type':'joint_position_target_rad','joint_names':list(self.joint_names),'lower':self.limits[:,0].tolist(),
                'upper':self.limits[:,1].tolist(),'control_dt_s':self.control_dt,'physics_dt_s':self.dt}

    def close(self):
        if hasattr(self,'break_observer'):self.break_observer.close()
        if self.world is not None:
            from isaacsim.core.api import World
            self.world.stop();World.clear_instance();self.ctx.close_stage();self.world=None
