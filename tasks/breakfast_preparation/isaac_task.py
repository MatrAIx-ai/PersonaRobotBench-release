"""Isaac Sim adapter for exact-state observations, joint actions, reset, and scoring."""
import math
import re
import numpy as np
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from task_logic import CONFIG, initial_state, make_observation, evaluate, read_config


def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class PersonalizedTask:
    def __init__(self, persona="A"):
        make_observation(initial_state(), persona)
        self.persona = persona
        from tasks.breakfast_preparation.contacts import FoodContacts
        self.contacts = FoodContacts([cfg['prim_path'] for cfg in CONFIG['objects'].values()])
        self.contacts.connect()
        from tasks.beverage_selection._support.global_contacts import GlobalRobotContacts
        self.ledger=GlobalRobotContacts()
        self.phase='initial'
        self.step_index = 0
        self.runtime_evidence = {}
        self.settled = {name: 0. for name in CONFIG['objects']}
        self.robot = Articulation("/World/Robot")
        self.objects = {
            name: RigidPrim(cfg["prim_path"], reset_xform_op_properties=True)
            for name, cfg in CONFIG["objects"].items()
        }

    def object_state(self):
        state = {}
        for name, prim in self.objects.items():
            position, orientation = prim.get_world_poses()
            state[name] = {
                "position": as_numpy(position)[0].tolist(),
                "orientation_wxyz": as_numpy(orientation)[0].tolist(),
            }
        return state

    def observations(self):
        obs = make_observation(self.object_state(), self.persona)
        obs["robot"] = {
            "joint_names": list(self.robot.dof_names),
            "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
            "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist(),
        }
        return obs

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            make_observation(initial_state(), persona)
            self.persona = persona
        if reset_objects:
            for name, pose in initial_state().items():
                prim = self.objects[name]
                prim.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
                prim.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        self.runtime_evidence = {}
        self.settled = {name: 0. for name in CONFIG['objects']}
        self.step_index = 0
        home = read_config("robot.json")["home_joint_positions_rad"]
        values = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    values[0, i] = target
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)
        self.contacts.pairs.clear()
        self.start_recording()

    def apply_joint_targets(self, targets):
        names = list(self.robot.dof_names)
        unknown = set(targets) - set(names)
        if unknown:
            raise ValueError("Unknown robot joints: " + str(sorted(unknown)))
        if not all(math.isfinite(float(value)) for value in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            self.robot.set_dof_position_targets(
                [list(targets.values())], dof_indices=[names.index(name) for name in targets]
            )

    def before_step(self, dt):
        if abs(dt-CONFIG["physics_dt"])>1e-9:raise ValueError("Configured physics dt required")
        self.step_index += 1
        self.ledger.begin(self.phase,self.step_index)

    def after_step(self, dt):
        cfg = CONFIG['evaluation']
        self.runtime_evidence = {}
        for name, prim in self.objects.items():
            linear, angular = prim.get_velocities()
            linear, angular = as_numpy(linear)[0], as_numpy(angular)[0]
            touching = self.contacts.touching(CONFIG['objects'][name]['prim_path'])
            stationary = (np.isfinite(linear).all() and np.isfinite(angular).all()
                          and np.linalg.norm(linear) < cfg['linear_speed_limit_m_s']
                          and np.linalg.norm(angular) < cfg['angular_speed_limit_rad_s'])
            self.settled[name] = self.settled[name] + dt if stationary and not touching else 0.
            self.runtime_evidence[name] = {'robot_contact': touching,
                'linear_velocity': linear.tolist(), 'angular_velocity': angular.tolist(),
                'settled_time_s': self.settled[name]}

        self.trace.append(self.snapshot(self.step_index))

    def record_step(self, dt):
        """Shared-runner hook: dt=0 restarts the trace, otherwise record this physics step."""
        if dt == 0:
            self.start_recording()
        else:
            self.after_step(dt)

    def snapshot(self, step):
        import copy
        sample={'step':step,'time_s':step*CONFIG['physics_dt'],'phase':self.phase,
                'objects':self.object_state(),'runtime':self.runtime_evidence,
                'robot':self.observations()['robot'],'contacts':self.ledger.current}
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
