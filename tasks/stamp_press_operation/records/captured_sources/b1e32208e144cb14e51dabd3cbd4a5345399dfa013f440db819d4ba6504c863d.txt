"""Measured PhysX contact evidence for contributed manipulation episodes."""
from collections import defaultdict
import numpy as np


class ContactLedger:
    """Subscribe to native contact reports; record robot/fixture contact only.

    Fixtures must carry PhysxContactReportAPI before physics initialization.
    The ledger observes contacts and cannot author the scene or issue actions.
    Contact impulse divided by dt is a per-step average, not a force sensor.
    """
    def __init__(self, fixture_paths, robot_prefix="/World/Robot"):
        from omni.physx import get_physx_simulation_interface
        self.fixture_paths = tuple(fixture_paths)
        self.robot_prefix = robot_prefix
        self.step_index = -1
        self.dt = None
        self.events = []
        self.contact_bodies = set()
        self.current = {}
        self.summary = defaultdict(lambda: {"steps": set(), "count": 0,
                                           "summed_impulse_Ns": 0., "minimum_separation_m": 0.})
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._on_report)

    def begin_step(self, step_index, dt):
        self.step_index, self.dt = int(step_index), float(dt)
        self.contact_bodies.clear()
        self.current = {}

    def _on_report(self, headers, contact_data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                      str(PhysicsSchemaTools.intToSdfPath(header.actor1))]
            robot_actor = next((path for path in actors if path.startswith(self.robot_prefix + "/")), None)
            fixture_actor = next((path for path in actors if path in self.fixture_paths), None)
            if robot_actor is None or fixture_actor is None:
                continue
            impulse, separation = 0., 0.
            for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                item = contact_data[i]
                impulse += float(np.linalg.norm(np.asarray(item.impulse)))
                separation = min(separation, float(item.separation))
            if header.num_contact_data == 0:
                continue
            item = {"step": self.step_index, "robot_body": robot_actor, "fixture_body": fixture_actor,
                    "points": header.num_contact_data, "impulse_Ns": impulse,
                    "minimum_separation_m": separation}
            self.events.append(item)
            if impulse > 1e-9:
                self.contact_bodies.add(fixture_actor)
                self.current.setdefault(fixture_actor, []).append(robot_actor)
            summary = self.summary[robot_actor + " -> " + fixture_actor]
            summary["steps"].add(self.step_index)
            summary["count"] += 1
            summary["summed_impulse_Ns"] += impulse
            summary["minimum_separation_m"] = min(summary["minimum_separation_m"], separation)

    def report(self):
        return {pair: {**{k: v for k, v in item.items() if k != "steps"},
                       "contact_steps": len(item["steps"]),
                       "first_step": min(item["steps"]), "last_step": max(item["steps"])}
                for pair, item in self.summary.items()}

    def close(self):
        self.subscription = None
