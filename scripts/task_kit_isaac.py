"""Isaac Sim 6.0 adapter shared by tasks 46-65.

Observations carry exact object poses, fixture joint positions, persona text and G1 joint states.
Actions are named joint-position targets. ``score`` returns persona success, persona-independent
progress and a stationarity check.
"""
import math
import re
import numpy as np
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
from scripts.task_kit import TaskLogic, local_corners, world_corners, fold_angle, joint_value


def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def read_pose(prim):
    p, q = prim.get_world_poses()
    return as_numpy(p)[0].tolist(), as_numpy(q)[0].tolist()


class PersonalizedTask:
    def __init__(self, root, persona="A"):
        self.logic = TaskLogic(root)
        self.config = self.logic.config
        self.logic.make_observation(self.logic.initial_state(), persona)
        self.persona = persona
        self.robot = Articulation("/World/Robot")
        self.objects = {name: (RigidPrim if cfg["movable"] else XformPrim)(cfg["prim_path"], reset_xform_op_properties=True)
                        for name, cfg in self.config["objects"].items()}
        self.articulated = {name: Articulation(cfg["prim_path"]) for name, cfg in self.config["objects"].items() if cfg.get("fold_joints")}
        self.fixture_links = {name: RigidPrim(f["link_path"], reset_xform_op_properties=True) for name, f in self.config.get("fixtures", {}).items()}
        self.fixture_articulations = {}
        for name, f in self.config.get("fixtures", {}).items():
            self.fixture_articulations.setdefault(f["prim_path"], Articulation(f["prim_path"]))
        self.links, self.corners = {}, {}
        stage = omni.usd.get_context().get_stage()
        for name in self.articulated:
            cfg = self.config["objects"][name]
            self.corners[cfg["prim_path"]] = local_corners(stage, cfg["prim_path"])
            for key, joint_cfg in cfg["fold_joints"].items():
                self.links[joint_cfg["link_path"]] = RigidPrim(joint_cfg["link_path"])
                self.corners[joint_cfg["link_path"]] = local_corners(stage, joint_cfg["link_path"])

    def object_state(self):
        state = {}
        for name, prim in self.objects.items():
            pos, q = read_pose(prim)
            state[name] = {"position": pos, "orientation_wxyz": q}
            cfg = self.config["objects"][name]
            if name in self.articulated:
                corners = world_corners(self.corners[cfg["prim_path"]], pos, q)
                angles = {}
                for key, joint_cfg in cfg["fold_joints"].items():
                    link_pos, link_q = read_pose(self.links[joint_cfg["link_path"]])
                    corners.extend(world_corners(self.corners[joint_cfg["link_path"]], link_pos, link_q))
                    angles[key] = fold_angle(q, link_q, joint_cfg["axis"])
                state[name].update({"fold_angles_rad": angles, "world_corners": corners})
        for name, link in self.fixture_links.items():
            pos, q = read_pose(link)
            state[name] = {"joint_position": joint_value(self.config["fixtures"][name], pos, q)}
        return state

    annotators = {}

    def enable_cameras(self, cameras=("/World/Cameras/Overview",), resolution=(640, 400)):
        """Attach RGB annotators so observations carry camera frames for an external policy."""
        import omni.replicator.core as rep
        self.render_products = []
        for path in cameras:
            product = rep.create.render_product(path, tuple(resolution))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.render_products.append(product)
            self.annotators[path.rsplit("/", 1)[-1].lower()] = annotator

    def observations(self):
        obs = self.logic.make_observation(self.object_state(), self.persona)
        obs["robot"] = {"joint_names": list(self.robot.dof_names),
                        "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
                        "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist()}
        if self.annotators:
            frames = {}
            for name, annotator in self.annotators.items():
                data = as_numpy(annotator.get_data())
                frames[name] = data[..., :3].copy() if data.ndim == 3 else None
            obs["cameras"] = frames  # numpy uint8 HxWx3 arrays (None until the first rendered frame)
        return obs

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            self.logic.make_observation(self.logic.initial_state(), persona)
            self.persona = persona
        if reset_objects:
            for name, state in self.logic.initial_state().items():
                if name in self.articulated:
                    art = self.articulated[name]
                    art.set_world_poses(positions=[state["position"]], orientations=[state["orientation_wxyz"]])
                    art.set_dof_positions(np.zeros((1, len(art.dof_names)), dtype=np.float32))
                    art.set_dof_velocities(np.zeros((1, len(art.dof_names)), dtype=np.float32))
                elif name in self.objects:
                    prim = self.objects[name]
                    prim.set_world_poses(positions=[state["position"]], orientations=[state["orientation_wxyz"]])
                    if self.config["objects"][name]["movable"] and not self.config["objects"][name].get("kinematic"):
                        prim.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
            for path, art in self.fixture_articulations.items():
                values = np.zeros((1, len(art.dof_names)), dtype=np.float32)
                for name, f in self.config["fixtures"].items():
                    if f["prim_path"] == path and f["joint_path"].split("/")[-1] in art.dof_names:
                        initial = math.radians(f["initial"]) if f["type"] == "revolute" else f["initial"]
                        values[0, list(art.dof_names).index(f["joint_path"].split("/")[-1])] = initial
                art.set_dof_positions(values)
                art.set_dof_velocities(np.zeros_like(values))
        home = self.logic.read_config("robot.json")["home_joint_positions_rad"]
        values = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    values[0, i] = target
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)

    def apply_joint_targets(self, targets):
        names = list(self.robot.dof_names)
        if set(targets)-set(names):
            raise ValueError("Unknown robot joints: "+str(sorted(set(targets)-set(names))))
        if not all(math.isfinite(float(v)) for v in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            self.robot.set_dof_position_targets([list(targets.values())], dof_indices=[names.index(name) for name in targets])

    def score(self):
        state = self.object_state()
        result = self.logic.evaluate(state, self.persona)
        stationary = True
        prims = [prim for name, prim in self.objects.items() if self.config["objects"][name]["movable"]]
        prims += list(self.links.values())+list(self.fixture_links.values())
        for prim in prims:
            linear, angular = prim.get_velocities()
            stationary &= bool(np.linalg.norm(as_numpy(linear)[0]) < .015 and np.linalg.norm(as_numpy(angular)[0]) < .1)
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        result["final_object_state"] = state
        return result
