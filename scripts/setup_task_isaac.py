"""Physical adapter for setup tasks; all evidence comes from simulator state."""
import math
import numpy as np

from scripts.task_kit import joint_value, quat_multiply, rotation
from scripts.task_kit_isaac import PersonalizedTask, as_numpy, read_pose
from scripts.setup_task_logic import SetupTaskLogic, coupled_fixture_targets


class SetupPersonalizedTask(PersonalizedTask):
    # The passive-fixture hold runs every physics step, which the backend only does for
    # adapters that declare pre-step work (see IsaacBackend.step).
    needs_before_step = True

    def __init__(self, root, persona="A"):
        super().__init__(root, persona)
        self.logic = SetupTaskLogic(root)
        self.config = self.logic.config
        self.history = []
        self.elapsed = 0.0

    def object_state(self):
        state = super().object_state()
        for name, prim in {**self.objects, **self.fixture_links}.items():
            linear, angular = prim.get_velocities()
            state[name]["linear_velocity_m_s"] = as_numpy(linear)[0].tolist()
            state[name]["angular_velocity_rad_s"] = as_numpy(angular)[0].tolist()
        for name, f in self.config.get("fixtures", {}).items():
            if not f.get("parent_fixture"):
                continue
            pp, pq = read_pose(self.fixture_links[f["parent_fixture"]])
            cp, cq = read_pose(self.fixture_links[name])
            inverse = [pq[0], -pq[1], -pq[2], -pq[3]]
            r = rotation(inverse)
            relative_position = [sum(r[i][j]*(cp[j]-pp[j]) for j in range(3)) for i in range(3)]
            relative_orientation = quat_multiply(inverse, cq)
            relative = dict(f, link_initial_position=f.get("parent_offset", [0, 0, 0]))
            state[name]["joint_position"] = joint_value(relative, relative_position, relative_orientation)
        return state

    def hold_fixture_here(self, name):
        """Re-anchor a held fixture at its measured angle: the robot let go here.

        A fixed drive target gives the hinge its stiction, but it would also drag the joint
        back to the authored pose after every push. Re-anchoring on release is what a person
        feels when they let go of a friction hinge.
        """
        import omni.usd
        from pxr import UsdPhysics

        f = self.config["fixtures"][name]
        stage = omni.usd.get_context().get_stage()
        for path, articulation in self.fixture_articulations.items():
            if f["prim_path"] != path:
                continue
            names = list(articulation.dof_names)
            joint_name = f["joint_path"].rsplit("/", 1)[-1]
            if joint_name not in names:
                continue
            value = float(as_numpy(articulation.get_dof_positions())[0][names.index(joint_name)])
            kind = "angular" if f["type"] == "revolute" else "linear"
            attribute = UsdPhysics.DriveAPI(stage.GetPrimAtPath(f["joint_path"]), kind).GetTargetPositionAttr()
            if attribute:
                attribute.Set(math.degrees(value) if f["type"] == "revolute" else value)

    def reset(self, persona=None, reset_objects=True):
        super().reset(persona=persona, reset_objects=reset_objects)
        self.history = []
        self.elapsed = 0.0
        self._sync_fixture_followers()

    def _sync_fixture_followers(self):
        for path, articulation in self.fixture_articulations.items():
            followers = {name: f for name, f in self.config.get("fixtures", {}).items()
                         if f["prim_path"] == path and f.get("coupled_to_fixture")}
            if not followers:
                continue
            names = list(articulation.dof_names)
            # The world-root fixture (e.g. blind "raise") may not be a tensor
            # DOF. Only actual leaders and followers participate in this drive;
            # the backend's root-fixture assist handles unrelated root joints.
            leaders = sorted({f["coupled_to_fixture"] for f in followers.values()})
            required = {name: self.config["fixtures"][name] for name in leaders}
            required.update(followers)
            joints = {name: f["joint_path"].rsplit("/", 1)[-1] for name, f in required.items()}
            if any(f["prim_path"] != path for f in required.values()) or any(names.count(joint) != 1 for joint in joints.values()):
                raise ValueError("Coupling leaders/followers must be unique actual DOFs of the same articulation")
            angles = as_numpy(articulation.get_dof_positions())[0]
            measured = {name: float(angles[names.index(joints[name])]) for name in leaders}
            targets = coupled_fixture_targets({"fixtures": followers}, measured)
            indices = [names.index(followers[name]["joint_path"].rsplit("/", 1)[-1]) for name in targets]
            articulation.set_dof_position_targets([list(targets.values())], dof_indices=indices)

    def before_step(self, dt):
        self._hold_fixtures_where_they_are()
        self._sync_fixture_followers()

    def _hold_fixtures_where_they_are(self):
        """A friction hinge holds a passive fixture wherever the robot leaves it.

        PhysX's joint friction does not resist this panel's gravity moment in this build
        (measured: the tilt joint falls to its limit at friction 5, 8, 12, 20 and 100 alike),
        so the hold is a soft drive whose target follows the measured angle. The joint keeps
        its pose under gravity and stays where it is pushed, instead of springing back to the
        authored pose the way a fixed drive target would.
        """
        import omni.usd
        from pxr import UsdPhysics

        stage = omni.usd.get_context().get_stage()
        for path, articulation in self.fixture_articulations.items():
            names = list(articulation.dof_names)
            angles = as_numpy(articulation.get_dof_positions())[0]
            for name, f in self.config.get("fixtures", {}).items():
                if f["prim_path"] != path or not f.get("hold_drive") or not f.get("hold_follows", True):
                    continue
                joint_name = f["joint_path"].rsplit("/", 1)[-1]
                if joint_name not in names:
                    continue
                value = float(angles[names.index(joint_name)])
                kind = "angular" if f["type"] == "revolute" else "linear"
                drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(f["joint_path"]), kind)
                attribute = drive.GetTargetPositionAttr()
                if attribute:
                    attribute.Set(math.degrees(value) if f["type"] == "revolute" else value)

    def record_step(self, dt):
        self.elapsed += float(dt)
        if self.config.get("careful_handling"):
            name = self.config["careful_handling"]["object"]
            state = self.object_state()[name]
            self.history.append({"time_s": self.elapsed, "position": state["position"],
                                 "linear_velocity_m_s": state["linear_velocity_m_s"]})

    def score(self):
        # The inherited score also independently reads actual rigid-body velocity.
        result = super().score()
        careful = self.config.get("careful_handling")
        if careful and self.persona == careful["persona"]:
            name = careful["object"]
            initial = self.config["objects"][name]["initial_position"]
            traversed = len(self.history) >= 3 and math.dist(self.history[0]["position"], initial) <= .03
            peak = max((math.sqrt(sum(v*v for v in sample["linear_velocity_m_s"])) for sample in self.history), default=math.inf)
            valid_times = all(b["time_s"] > a["time_s"] for a, b in zip(self.history, self.history[1:]))
            sane_steps = all(math.dist(a["position"], b["position"]) <= careful["max_sample_displacement_m"]
                             for a, b in zip(self.history, self.history[1:]))
            result["checks"]["observed_careful_transfer"] = bool(traversed and valid_times and sane_steps and peak <= careful["max_speed_m_s"])
            result["metrics"]["observed_peak_speed_m_s"] = peak if math.isfinite(peak) else None
            result["metrics"]["handling_samples"] = len(self.history)
            result["success"] &= result["checks"]["observed_careful_transfer"]
        return result
