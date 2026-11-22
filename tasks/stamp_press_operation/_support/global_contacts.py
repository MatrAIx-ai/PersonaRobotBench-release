"""Native robot contact observer, including furniture and self-contact."""
import math


class GlobalRobotContacts:
    def __init__(self, impulse_threshold_ns=1e-6):
        if not math.isfinite(impulse_threshold_ns) or impulse_threshold_ns < 0:
            raise ValueError("contact impulse threshold must be finite and nonnegative")
        from omni.physx import get_physx_simulation_interface
        self.phase = "initialization"
        self.step = -1
        self.dt = 1 / 120
        self.impulse_threshold_ns = float(impulse_threshold_ns)
        self.events = []
        self.summary = {}
        self.current = []
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.receive)

    def begin(self, phase, step):
        self.phase, self.step, self.current = phase, step, []

    def receive(self, headers, data):
        import numpy as np
        from pxr import PhysicsSchemaTools
        for h in headers:
            a, b = (str(PhysicsSchemaTools.intToSdfPath(h.actor0)),
                    str(PhysicsSchemaTools.intToSdfPath(h.actor1)))
            is_robot = [p.startswith("/World/Robot/") for p in (a, b)]
            if not any(is_robot) or h.num_contact_data == 0:
                continue
            impulse, depth = 0., 0.
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                impulse += float(np.linalg.norm(np.asarray(data[i].impulse)))
                depth = min(depth, float(data[i].separation))
            pair = " <-> ".join(sorted((a, b)))
            event = {"phase": self.phase, "step": self.step, "actors": [a, b],
                     "self_contact": all(is_robot), "impulse_Ns": impulse,
                     "minimum_separation_m": depth, "points": h.num_contact_data}
            self.events.append(event)
            if impulse > self.impulse_threshold_ns:
                self.current.append(event)
            summary = self.summary.setdefault(pair, {"self_contact": all(is_robot), "phases": {}})
            phase = summary["phases"].setdefault(self.phase, {
                "reports": 0, "positive_impulse_reports": 0, "summed_impulse_Ns": 0.,
                "minimum_separation_m": 0., "first_step": self.step, "last_step": self.step})
            phase["reports"] += 1
            phase["positive_impulse_reports"] += int(impulse > self.impulse_threshold_ns)
            phase["summed_impulse_Ns"] += impulse
            phase["minimum_separation_m"] = min(phase["minimum_separation_m"], depth)
            phase["last_step"] = self.step
