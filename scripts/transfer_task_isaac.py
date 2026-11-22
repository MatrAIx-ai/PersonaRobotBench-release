"""Physical trace capture and measured-contact adapter for tasks 66–69.

PhysX contact reports are attempted automatically. Missing reports remain
missing evidence; they never imply table support or a successful grasp.
"""
import copy
import math
import numpy as np
import omni.usd
from scripts.task_kit_isaac import PersonalizedTask as BaseTask, as_numpy
from scripts.transfer_task_logic import TransferLogic, number


class TransferTask(BaseTask):
    def __init__(self, root, persona="A"):
        super().__init__(root, persona)
        self.logic = TransferLogic(root)
        self.trace = []
        self.elapsed = 0.
        self._audit_active = False
        self.mutations = []
        self._pending_contacts = []
        self._contact_subscription = None
        self.contact_capture = "unavailable"
        try:
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysxSchema, Sdf, Usd, UsdPhysics
            stage = omni.usd.get_context().get_stage()
            self.stage = stage
            for cfg in self.config["objects"].values():
                prim = stage.GetPrimAtPath(cfg["prim_path"])
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                # Sleeping bodies stop emitting table-support measurements.
                if self.config['task_id'] in (68, 69):
                    prim.CreateAttribute('physxRigidBody:sleepThreshold', Sdf.ValueTypeNames.Float).Set(0.)
            if self.config['task_id'] in (68, 69):
                for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
                    if prim.IsA(UsdPhysics.RevoluteJoint):
                        drive = UsdPhysics.DriveAPI(prim, 'angular')
                        finger = '_hand_' in prim.GetName()
                        wrist = '_wrist_' in prim.GetName()
                        if drive:
                            drive.CreateStiffnessAttr(10. if finger else 400. if wrist else 1200.)
                            drive.CreateDampingAttr(.4 if finger else 12. if wrist else 35.)
            if self.config['task_id'] == 69:
                # The cup's 6 mm walls and 14 mm handle bars need a small
                # finger contact skin. A large automatic mesh offset can
                # generate load-bearing points outside the named thin bar.
                for path in self.config['gripper_colliders']:
                    prim = stage.GetPrimAtPath(path)
                    while prim.IsInstanceProxy():
                        ancestor = prim.GetParent()
                        while not ancestor.IsInstance():
                            ancestor = ancestor.GetParent()
                        ancestor.SetInstanceable(False)
                        prim = stage.GetPrimAtPath(path)
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(path))
                    collision.CreateContactOffsetAttr(.001)
                    collision.CreateRestOffsetAttr(0.)
            self._contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
            self.contact_capture = "physx_contact_report"
        except (ImportError, AttributeError, RuntimeError) as exc:
            self.contact_capture = "unavailable: "+str(exc)

    def _on_contacts(self, headers, data):
        from pxr import PhysicsSchemaTools
        own = self.config["contact_colliders"]
        for header in headers:
            a = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
            b = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
            if a not in own and b not in own:
                continue
            for i in range(header.contact_data_offset, header.contact_data_offset+header.num_contact_data):
                datum = data[i]
                normal = [float(v) for v in datum.normal]
                impulse = datum.impulse
                try:
                    magnitude = math.sqrt(sum(float(v)**2 for v in impulse))
                except TypeError:
                    magnitude = abs(float(impulse))
                # PhysX also reports zero-impulse speculative/end contacts.
                # They carry no support force and may refer to the old manifold
                # after separation. Persist load-bearing measurements only.
                if magnitude <= 1e-9:
                    continue
                self._pending_contacts.append({"source": "physx_contact_report", "object_collider": a if a in own else b,
                    "other_collider": b if a in own else a, "point_world": [float(v) for v in datum.position],
                    "normal_world": normal if a in own else [-v for v in normal],
                    "normal_force_n": magnitude/self.config["physics_dt"]})

    def reset(self, persona=None, reset_objects=True):
        super().reset(persona, reset_objects)
        self.trace = []
        self.elapsed = 0.
        self._pending_contacts = []

    def before_step(self, dt):
        if abs(number(dt)-self.config['physics_dt']) > 1e-9:
            raise ValueError('Transfer contact capture requires the configured timestep')

    def begin_benchmark_reset(self):
        self._audit_active = False
        self.mutations = []
        self.trace = []
        self.elapsed = 0.
        self._pending_contacts = []

    def start_benchmark_audit(self):
        self._audit_active = True

    def benchmark_mutation(self, kind, **details):
        if self._audit_active:
            self.mutations.append({'time_s': self.elapsed, 'kind': kind, **details})

    def benchmark_evidence(self):
        return {'trace': copy.deepcopy(self.trace),
                'audit': {'mutations': copy.deepcopy(self.mutations),
                          'contact_capture': self.contact_capture}}

    def record_event(self, event):
        """Trusted harness fallback: contact fields plus type='contact', time_s.

        This is for independently measured contacts when PhysX reporting is not
        available. Policies do not pass events through their action dictionary.
        The event is valid only for the next record_step timestamp and is checked
        against the actual object pose/collider geometry at that step.
        """
        if not isinstance(event, dict) or event.get("type") != "contact":
            raise ValueError("Only measured contact events are supported")
        raw = dict(event)
        raw.pop("type")
        event_time = number(raw.pop("time_s"))
        if raw.get("source") != "trusted_external_contact":
            raise ValueError("External events must declare trusted_external_contact")
        if set(raw) != {"source", "object_collider", "other_collider", "point_world", "normal_world", "normal_force_n"}:
            raise ValueError("Unexpected contact fields")
        if abs(event_time-(self.elapsed+self.config["physics_dt"])) > 1e-6:
            raise ValueError("External contact must be synchronized with the next physics step")
        self._pending_contacts.append(copy.deepcopy(raw))

    def record_step(self, dt, targets=None):
        dt = number(dt)
        if dt < 0 or (dt == 0 and self.trace):
            raise ValueError("Only the initial sample may use a zero timestep")
        self.elapsed += dt
        if dt == 0:
            # Reset settling is outside the recorded episode. Never attribute
            # its accumulated impulses to the initial zero-duration sample.
            self._pending_contacts = []
        pose = next(iter(self.object_state().values()))
        sample = {"time_s": self.elapsed, "position": pose["position"],
                  "orientation_wxyz": pose["orientation_wxyz"], "contacts": self._pending_contacts}
        prim = next(iter(self.objects.values()))
        linear, angular = prim.get_velocities()
        sample['linear_velocity_m_s'] = as_numpy(linear)[0].tolist()
        sample['angular_velocity_rad_s'] = as_numpy(angular)[0].tolist()
        self._pending_contacts = []
        self.trace.append(copy.deepcopy(sample))

    def observations(self):
        result = super().observations()
        result["trajectory_samples"] = len(self.trace)
        result["time_s"] = self.elapsed
        result["contact_capture"] = self.contact_capture
        result["recent_contacts"] = copy.deepcopy(self.trace[-1]["contacts"]) if self.trace else []
        return result

    def score(self):
        state = self.object_state()
        state["_trajectory"] = copy.deepcopy(self.trace)
        result = self.logic.evaluate(state, self.persona)
        stationary = True
        for prim in self.objects.values():
            linear, angular = prim.get_velocities()
            stationary &= bool(np.linalg.norm(as_numpy(linear)[0]) < .015 and np.linalg.norm(as_numpy(angular)[0]) < .1)
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        result["final_object_state"] = {key: value for key, value in state.items() if not key.startswith("_")}
        result["trajectory"] = copy.deepcopy(self.trace)
        result["contact_capture"] = self.contact_capture
        result["contact_limitation"] = "Contact-based success requires PhysX reports or independently measured trusted external contacts."
        return result
