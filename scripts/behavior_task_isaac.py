"""Runtime recorder: actual simulator state, with no synthetic evidence injection."""
import copy
import math
from isaacsim.core.experimental.prims import RigidPrim, Articulation
import numpy as np
from scripts.task_kit_isaac import PersonalizedTask, as_numpy, read_pose
from scripts.behavior_task_logic import BehaviorLogic, validate_event


class BehaviorTask(PersonalizedTask):
    def __init__(self,root,persona="A"):
        super().__init__(root,persona)
        self.logic=BehaviorLogic(root)
        self.annotators={}
        self.base=RigidPrim("/World/Robot/pelvis")
        self.elapsed=0.0
        self.events=[]
        self.samples=[]
        self.sliding_articulations={name:Articulation(self.config["objects"][name]["prim_path"]) for name in self.config.get("sliding_tools",{})}
        self._served=False
        self._finger_half_gap=.055
        self._contact_forces={}
        self._robot_contact_seen=False
        self._recipient_grasp_time=None
        self._release_recorded=False
        self._clear_participant_views()
        self.contact_status="not_required"
        if self.config["task_type"]=="tool_handover": self._enable_recipient_contacts()

    def reset(self,persona=None,reset_objects=True):
        self.elapsed=0.0
        self.events=[]
        self.samples=[]
        # Drop only this adapter's caches, even if object reset later fails.
        # Never invalidate the shared SimulationManager-owned view.
        self._clear_participant_views()
        super().reset(persona,reset_objects)
        self._served=False
        self._finger_half_gap=.055
        self._robot_contact_seen=False
        self._recipient_grasp_time=None
        self._release_recorded=False
        self._contact_forces={}
        if reset_objects:
            initial=self.logic.initial_state()
            for name,art in self.sliding_articulations.items():
                pose=initial[name]
                art.set_world_poses(positions=[pose["position"]],orientations=[pose["orientation_wxyz"]])
                art.set_dof_positions(np.zeros((1,len(art.dof_names)),dtype=np.float32))
                art.set_dof_velocities(np.zeros((1,len(art.dof_names)),dtype=np.float32))

    def _clear_participant_views(self):
        self._kinematic_sim_view=None
        self._kinematic_stage_id=None
        self._kinematic_views={}

    def _participant_simulation_view(self):
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.usd
        context=omni.usd.get_context()
        view=SimulationManager.get_physics_sim_view()
        if (SimulationManager.get_backend()!="numpy" or context.get_stage() is None
                or view is None or not view.is_valid):
            self._clear_participant_views()
            raise RuntimeError("Participant targets require the current valid SimulationManager NumPy view")
        stage_id=context.get_stage_id()
        if (self._kinematic_stage_id is not None and stage_id!=self._kinematic_stage_id
                and view is self._kinematic_sim_view):
            self._kinematic_views.clear()
            raise RuntimeError("Stage changed before SimulationManager rebuilt its participant view")
        if stage_id!=self._kinematic_stage_id or view is not self._kinematic_sim_view:
            self._kinematic_views={}
            self._kinematic_sim_view=view
            self._kinematic_stage_id=stage_id
        return view

    def _move_participant(self,name,position):
        if not self.config["objects"][name].get("kinematic"):
            raise ValueError("Only benchmark participants may receive kinematic targets")
        simulation_view=self._participant_simulation_view()
        if name not in self._kinematic_views:
            self._kinematic_views[name]=simulation_view.create_rigid_body_view(self.config["objects"][name]["prim_path"])
        orientation=read_pose(self.objects[name])[1]
        from scripts.behavior_task_kinematics import set_target
        set_target(self._kinematic_views[name],position,orientation,np.asarray)

    def before_step(self,dt):
        """Benchmark participant actions; never replace robot actions or fabricate evidence."""
        self._contact_forces={}
        task=self.config["task_type"]; next_time=self.elapsed+dt
        if task=="walking_companion":
            speed=self.config["behavior"]["pace_m_s"][self.persona]
            self._move_participant("human",[0,min(3.15,max(0,next_time-3)*speed),.85])
        elif task=="door_assistance":
            state=super().object_state()
            if state["door"]["joint_position"]>=self.config["behavior"]["open_angle_rad"]:
                position=list(state["human"]["position"])
                position[1]=min(.9,position[1]+.35*dt)
                self._move_participant("human",position)
        elif task=="tool_handover":
            position,orientation=read_pose(self.objects["tool"])
            from scripts.task_kit import rotation
            if math.dist(position,self.config["behavior"]["receiver_hand"])<.16 and rotation(orientation)[1][1]<-.85:
                self._finger_half_gap=max(.017,self._finger_half_gap-.035*dt)
            for side,sign in (("left",-1),("right",1)):
                self._move_participant("receiver_"+side+"_finger",[sign*self._finger_half_gap,.56,1.0])
        elif task=="table_tennis":
            if not self._served:
                self.objects["ball"].set_velocities(linear_velocities=[[0,-2,2.8]],angular_velocities=[[0,0,0]])
                self._served=True
            position,_=read_pose(self.objects["ball"])
            # A physical opponent paddle tracks returns at the far end. It never alters ball poses or scores.
            target=[max(-.65,min(.65,position[0])),1.15,max(.90,min(1.6,position[2]))]
            current,_=read_pose(self.objects["opponent_paddle"])
            delta=np.asarray(target)-np.asarray(current); length=float(np.linalg.norm(delta))
            if length: target=(np.asarray(current)+delta*min(1,2.0*dt/length)).tolist()
            self._move_participant("opponent_paddle",target)

    def _enable_recipient_contacts(self):
        try:
            import omni.physx
            import omni.usd
            from pxr import Sdf, PhysicsSchemaTools
            self._contact_path=PhysicsSchemaTools.intToSdfPath
            stage=omni.usd.get_context().get_stage()
            for name in ("tool","receiver_left_finger","receiver_right_finger"):
                prim=stage.GetPrimAtPath(self.config["objects"][name]["prim_path"])
                prim.AddAppliedSchema("PhysxContactReportAPI")
                prim.CreateAttribute("physxContactReport:threshold",Sdf.ValueTypeNames.Float).Set(0)
            self._contact_subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
            self.contact_status="PhysX contact subscription attached; runtime unvalidated"
        except (ImportError,AttributeError,RuntimeError) as exc:
            self.contact_status="Unavailable: "+str(exc)

    def _on_contacts(self,headers,data):
        try:
            tool=self.config["objects"]["tool"]["prim_path"]
            for header in headers:
                paths=[str(self._contact_path(header.actor0)),str(self._contact_path(header.actor1))]
                if tool not in paths: continue
                other=paths[1] if paths[0]==tool else paths[0]
                impulses=data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]
                force=sum(float(np.linalg.norm(contact.impulse)) for contact in impulses)/self.config["physics_dt"]
                self._contact_forces[other]=self._contact_forces.get(other,0)+force
        except (TypeError,AttributeError,RuntimeError) as exc:
            self.contact_status="Contact report decoding unavailable: "+str(exc)

    def record_step(self,dt):
        if not math.isfinite(float(dt)) or dt<0: raise ValueError("Invalid elapsed simulation time")
        self.elapsed+=float(dt)
        sample={"time":self.elapsed,"objects":super().object_state(),
                "joints":dict(zip(self.robot.dof_names,as_numpy(self.robot.get_dof_positions())[0].tolist())),
                "robot_position":read_pose(self.base)[0]}
        if self.samples and self.samples[-1]["time"]==self.elapsed:
            self.samples[-1]=sample
        else: self.samples.append(sample)
        if dt>0 and self.config["task_type"]=="tool_handover":
            forces=self._contact_forces
            robot_force=sum(v for path,v in forces.items() if path.startswith("/World/Robot/") and any(token in path.lower() for token in ("hand","finger")))
            self._robot_contact_seen |= robot_force>.1
            left=forces.get(self.config["objects"]["receiver_left_finger"]["prim_path"],0)
            right=forces.get(self.config["objects"]["receiver_right_finger"]["prim_path"],0)
            if min(left,right)>=self.config["behavior"]["minimum_grasp_force_n"] and self._recipient_grasp_time is None:
                self._recipient_grasp_time=self.elapsed
                self.record_event({"type":"receiver_grasp","time":self.elapsed,"object":"tool","force_n":min(left,right)})
            if self._recipient_grasp_time is not None and self._robot_contact_seen and robot_force<.02 and min(left,right)>.5 and not self._release_recorded:
                self.record_event({"type":"robot_release","time":self.elapsed,"object":"tool"})
                self._release_recorded=True

    def record_event(self,event):
        """Trusted instrumentation only; action dictionaries never enter this method.

        External sensor extensions must measure the documented quantities. Python
        policy plugins are trusted code, not a security sandbox; fixture injection
        invalidates runtime results even if the geometric evaluator accepts them.
        """
        event=validate_event(event,self.config["task_type"])
        if event["time"]>self.elapsed+1e-6 or event.get("end_time",event["time"])>self.elapsed+1e-6:
            raise ValueError("Instrumentation cannot report future observations")
        if self.events and event["time"]<self.events[-1]["time"]: raise ValueError("Out-of-order instrumentation")
        if event in self.events: raise ValueError("Duplicate instrumentation event")
        self.events.append(event)

    def object_state(self):
        state=super().object_state()
        state["_evidence"]={"schema_version":1,"origin":"simulator","events":copy.deepcopy(self.events),"samples":copy.deepcopy(self.samples)}
        return state

    def score(self):
        result=super().score()
        if not self.config.get("settling_required",True):
            result["checks"].pop("objects_stationary",None)
            result["success"]=bool(result["checks"]) and all(result["checks"].values())
        result["runtime_completion_verified"]=bool(result["success"])
        result["instrumentation_status"]={"trajectory_samples":len(self.samples),"measured_events":len(self.events),
                "recipient_contact_sensor":self.contact_status,
                "external_extractors":"Task-specific contact, visibility, thermal, drawing, suction and metrology extraction must be supplied by trusted simulator instrumentation."}
        return result
