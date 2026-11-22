"""Physical task adapter: robot actions drive joints; observations read simulator state."""
import math
import re
import numpy as np
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
from task_logic import CONFIG, initial_state, make_observation, evaluate, read_config
from scene_state import local_corners, world_corners, fold_angle

def as_numpy(value):
    return value.numpy() if hasattr(value,"numpy") else np.asarray(value)

def read_pose(prim):
    p,q = prim.get_world_poses()
    return as_numpy(p)[0].tolist(),as_numpy(q)[0].tolist()

class PersonalizedTask:
    def __init__(self,persona="A"):
        make_observation(initial_state(),persona)
        self.persona = persona
        self.robot = Articulation("/World/Robot")
        self.objects = {name:(RigidPrim if cfg["movable"] else XformPrim)(cfg["prim_path"], reset_xform_op_properties=True)
                        for name,cfg in CONFIG["objects"].items()}
        self.garments = {name:Articulation(cfg["prim_path"]) for name,cfg in CONFIG["objects"].items() if cfg.get("fold_joints")}
        self.links,self.corners = {},{}
        stage = omni.usd.get_context().get_stage()
        for name in self.garments:
            cfg = CONFIG["objects"][name]
            self.corners[cfg["prim_path"]] = local_corners(stage,cfg["prim_path"])
            for key,joint_cfg in cfg["fold_joints"].items():
                path = joint_cfg["link_path"]
                self.links[path] = RigidPrim(path)
                self.corners[path] = local_corners(stage,path)
        self.contacts = set()
        self.contact_subscription = None
        if self.garments:
            from omni.physx import get_physx_simulation_interface
            self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact_report)

    def _contact_report(self,headers,data):
        from pxr import PhysicsSchemaTools
        from omni.physx.bindings._physx import ContactEventType
        for header in headers:
            pair = tuple(sorted((str(PhysicsSchemaTools.intToSdfPath(header.collider0)),str(PhysicsSchemaTools.intToSdfPath(header.collider1)))))
            if header.type == ContactEventType.CONTACT_LOST:
                self.contacts.discard(pair)
            else:
                self.contacts.add(pair)

    def object_state(self):
        state = {}
        for name,prim in self.objects.items():
            pos,q = read_pose(prim)
            state[name] = {"position":pos,"orientation_wxyz":q}
            cfg = CONFIG["objects"][name]
            if name in self.garments:
                corners = world_corners(self.corners[cfg["prim_path"]],pos,q)
                angles = {}
                for key,joint_cfg in cfg["fold_joints"].items():
                    path = joint_cfg["link_path"]
                    link_pos,link_q = read_pose(self.links[path])
                    corners.extend(world_corners(self.corners[path],link_pos,link_q))
                    angles[key] = fold_angle(q,link_q,joint_cfg["axis"])
                state[name].update({"fold_angles_rad":angles,"world_corners":corners})
                root = cfg["placement_path"]+"/"
                state[name]["hanger_contact"] = any((a.startswith(root) and b.startswith("/World/Closet/Hanger/")) or
                                                     (b.startswith(root) and a.startswith("/World/Closet/Hanger/")) for a,b in self.contacts)
        return state

    def observations(self):
        obs = make_observation(self.object_state(),self.persona)
        obs["robot"] = {"joint_names":list(self.robot.dof_names),
                        "joint_positions_rad":as_numpy(self.robot.get_dof_positions())[0].tolist(),
                        "joint_velocities_rad_s":as_numpy(self.robot.get_dof_velocities())[0].tolist()}
        return obs

    def reset(self,persona=None,reset_objects=True):
        if persona is not None:
            make_observation(initial_state(),persona)
            self.persona = persona
        self.contacts.clear()
        for name,state in (initial_state().items() if reset_objects else []):
            if name in self.garments:
                articulation = self.garments[name]
                articulation.set_world_poses(positions=[state["position"]],orientations=[state["orientation_wxyz"]])
                articulation.set_dof_positions(np.zeros((1,len(articulation.dof_names)),dtype=np.float32))
                articulation.set_dof_velocities(np.zeros((1,len(articulation.dof_names)),dtype=np.float32))
                articulation.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
            else:
                prim = self.objects[name]
                prim.set_world_poses(positions=[state["position"]],orientations=[state["orientation_wxyz"]])
                if CONFIG["objects"][name]["movable"]:
                    prim.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
        home = read_config("robot.json")["home_joint_positions_rad"]
        values = np.zeros((1,len(self.robot.dof_names)),dtype=np.float32)
        for i,name in enumerate(self.robot.dof_names):
            for pattern,target in home.items():
                if re.fullmatch(pattern,name):
                    values[0,i] = target
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)

    def apply_joint_targets(self,targets):
        names = list(self.robot.dof_names)
        if set(targets)-set(names):
            raise ValueError("Unknown robot joints: "+str(sorted(set(targets)-set(names))))
        if not all(math.isfinite(float(v)) for v in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            self.robot.set_dof_position_targets([list(targets.values())],dof_indices=[names.index(name) for name in targets])

    def score(self):
        state = self.object_state()
        result = evaluate(state,self.persona)
        stationary = True
        prims = [prim for name,prim in self.objects.items() if CONFIG["objects"][name]["movable"]]+list(self.links.values())
        for prim in prims:
            linear,angular = prim.get_velocities()
            stationary &= bool(np.linalg.norm(as_numpy(linear)[0]) < .015 and np.linalg.norm(as_numpy(angular)[0]) < .1)
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        result["final_object_state"] = state
        return result
