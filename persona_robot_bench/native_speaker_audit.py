"""Raw physics audits for Task 87, independently recomputed after recording."""
import copy
import hashlib
import math
from collections import Counter
from pathlib import Path

from tasks.painter_speaker_volume import task_logic

GLOBAL_IMPULSE_THRESHOLD_NS = 1e-6
CAP_IMPULSE_THRESHOLD_NS = 1e-9
HOME_SETTLE_STEPS = 60
FORMAT = "painter_speaker_volume.physics_audit/1"
UNMEASURED = {
    "fresh_render_graph_every_capture": "The common recorder does not expose native render-graph counters.",
    "rendered_motion_visible_when_robot_moves": "The common rollout does not run the standalone RGB-motion audit.",
}


def _sources():
    from tasks.painter_speaker_volume.runtime import source_manifest
    sources = source_manifest()
    root = Path(__file__).resolve().parents[1]
    for name in ("env.py", "evidence.py", "scoring.py", "task_api.py", "sim/isaac_backend.py",
                 "sim/rollout.py", "control/native_skills.py", "external_controller.py"):
        path = root / "persona_robot_bench" / name
        sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sources


class RuntimeAudit:
    """Observe global contacts and the real simulation clock; issue no actions."""

    def __init__(self, task):
        from tasks.stamp_press_operation._support.global_contacts import GlobalRobotContacts
        from omni.physx import get_physx_simulation_interface
        from scripts.planner_native_manipulation import CallbackErrorLatch, guard_callback_construction
        self.task = task
        self._callback_errors = CallbackErrorLatch()
        # The native cap ledger exists before this audit. Replace its unguarded
        # subscription before the measured settling/policy window; releasing the
        # old subscription prevents duplicate reports. Keep the original decoder.
        self.task.ledger.subscription = None
        self.task.ledger.subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._callback_errors.wrap(self.task.ledger._on_report, "SpeakerContactLedger._on_report"))
        if self.task.ledger.subscription is None:
            raise RuntimeError("Native speaker cap contact reports are unavailable")
        with guard_callback_construction([(GlobalRobotContacts, "receive")], self._callback_errors):
            self.contacts = GlobalRobotContacts(GLOBAL_IMPULSE_THRESHOLD_NS)
        if self.contacts.subscription is None:
            raise RuntimeError("Native speaker global contact reports are unavailable")
        self.reset()

    def reset(self):
        self._callback_errors.check()
        self.contacts.events.clear()
        self.contacts.summary.clear()
        self.contacts.current.clear()
        self.task.ledger.events.clear()
        self.mutations = []
        self.sources = _sources()
        self.home_steps = 0
        self.start_clock = None

    @staticmethod
    def clock():
        from isaacsim.core.simulation_manager import SimulationManager
        return {"steps": int(SimulationManager.get_num_physics_steps()),
                "time_s": float(SimulationManager.get_simulation_time())}

    def before_settle(self, step, dt):
        self._callback_errors.check()
        self.home_steps += 1
        self.contacts.begin("home_settling", step)
        self.task.ledger.begin_step(step, dt)

    def start(self):
        self._callback_errors.check()
        self.start_clock = self.clock()

    def before_step(self, step):
        self._callback_errors.check()
        self.contacts.begin("policy", step)

    def payload(self):
        self._callback_errors.check()
        return {"format": FORMAT, "home_settle_steps": self.home_steps,
                "clock_start": self.start_clock, "clock_end": self.clock(),
                "global_contact_events": copy.deepcopy(self.contacts.events),
                "cap_contact_events": copy.deepcopy(self.task.ledger.events),
                "mutations_after_start": copy.deepcopy(self.mutations),
                "source_sha256_start": self.sources, "source_sha256_end": _sources(),
                "volume_display_events": copy.deepcopy(self.task.volume_events),
                "final_volume_display_percent": self.task.volume_percent,
                "unmeasured_audits": dict(UNMEASURED)}

    def close(self):
        self.contacts.subscription = None


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _event(event, cap=False):
    if not isinstance(event, dict) or type(event.get("step")) is not int:
        return False
    if not _number(event.get("impulse_Ns")) or event["impulse_Ns"] < 0:
        return False
    if not _number(event.get("minimum_separation_m")) or type(event.get("points")) is not int or event["points"] < 1:
        return False
    actors = [event.get("robot_body"), event.get("fixture_body")] if cap else event.get("actors")
    return (isinstance(actors, list) and len(actors) == 2 and all(isinstance(v, str) for v in actors)
            and any(v.startswith("/World/Robot/") for v in actors)
            and (cap or event.get("phase") in ("home_settling", "policy")))


def _contact_key(event, cap=False):
    # Both observers receive the same PhysX headers and compute these raw
    # quantities identically. Preserve report multiplicity and zero impulses.
    actors = [event["robot_body"], event["fixture_body"]] if cap else event["actors"]
    return (event["step"], tuple(sorted(actors)), event["impulse_Ns"],
            event["minimum_separation_m"], event["points"])


def evaluate(trace, audit):
    """Reconstruct checks from persisted raw measurements, never asserted passes."""
    missing = {"checks": {"audit_complete": False}, "unmeasured_audits": dict(UNMEASURED),
               "evidence": "Missing or malformed native physics audit; no standalone audit parity claimed."}
    required = {"format", "home_settle_steps", "clock_start", "clock_end", "global_contact_events",
                "cap_contact_events", "mutations_after_start", "source_sha256_start", "source_sha256_end",
                "volume_display_events", "final_volume_display_percent"}
    if not isinstance(audit, dict) or not required <= set(audit) or audit["format"] != FORMAT:
        return missing
    if not isinstance(trace, list) or len(trace) < 2 or not all(isinstance(row, dict) for row in trace):
        return missing
    for key, cap in (("global_contact_events", False), ("cap_contact_events", True)):
        if not isinstance(audit[key], list) or not all(_event(e, cap) for e in audit[key]):
            return missing
    if not isinstance(audit["mutations_after_start"], list) or not isinstance(audit["volume_display_events"], list):
        return missing
    if type(audit["home_settle_steps"]) is not int or not _number(audit["final_volume_display_percent"]):
        return missing
    for key in ("clock_start", "clock_end"):
        clock = audit[key]
        if not isinstance(clock, dict) or type(clock.get("steps")) is not int or not _number(clock.get("time_s")):
            return missing
    for key in ("source_sha256_start", "source_sha256_end"):
        hashes = audit[key]
        if (not isinstance(hashes, dict) or not hashes
                or not all(isinstance(k, str) and isinstance(v, str) and len(v) == 64
                           and all(c in "0123456789abcdef" for c in v) for k, v in hashes.items())):
            return missing
    steps = len(trace) - 1
    if any(not -HOME_SETTLE_STEPS <= event["step"] < steps
           for key in ("global_contact_events", "cap_contact_events") for event in audit[key]):
        return missing
    if any((event["phase"] == "home_settling") != (event["step"] < 0)
           for event in audit["global_contact_events"]):
        return missing
    paths = {f["body_path"]: f["name"] for f in task_logic.read_config("fixture_metadata.json")}
    contact_steps = {}
    for event in audit["cap_contact_events"]:
        if event["fixture_body"] not in paths or not event["robot_body"].startswith("/World/Robot/"):
            return missing
        if event["impulse_Ns"] > CAP_IMPULSE_THRESHOLD_NS:
            contact_steps.setdefault(event["step"], set()).add(paths[event["fixture_body"]])
    reconstruction = task_logic.evaluate(trace, "A", task_logic.read_config("success_criteria.json"))
    metrics = reconstruction.get("metrics", {})
    expected_events = metrics.get("events", [])
    events = audit["volume_display_events"]
    display_matches = (audit["final_volume_display_percent"] == metrics.get("final_volume_percent")
                       and len(events) == len(expected_events))
    for actual, expected in zip(events, expected_events):
        display_matches &= (isinstance(actual, dict) and actual.get("button") == expected["button"]
                            and _number(actual.get("confirmed_time_s"))
                            and abs(actual["confirmed_time_s"] - expected["confirmed_s"]) < 1e-9)
    cross_maps = [row.get("cross_axis_error_m", {}) for row in trace]
    if not all(isinstance(values, dict) for values in cross_maps):
        return missing
    cross_axis = [value for values in cross_maps for value in values.values()]
    cross_complete = all(set(values) == set(task_logic.BUTTONS) for values in cross_maps)
    cross_valid = cross_complete and all(_number(v) and v >= 0 for v in cross_axis)
    contacts_match = all(isinstance(row.get("robot_contacts"), dict)
                         and all(row["robot_contacts"].get(name) is (name in contact_steps.get(index - 1, set()))
                                 for name in task_logic.BUTTONS)
                         for index, row in enumerate(trace) if index > 0)
    positive = [e for e in audit["global_contact_events"] if e["impulse_Ns"] > GLOBAL_IMPULSE_THRESHOLD_NS]
    global_caps = Counter(_contact_key(e) for e in audit["global_contact_events"]
                          if any(actor in paths for actor in e["actors"]))
    cap_reports = Counter(_contact_key(e, cap=True) for e in audit["cap_contact_events"])
    clock_steps = audit["clock_end"]["steps"] - audit["clock_start"]["steps"]
    clock_elapsed = audit["clock_end"]["time_s"] - audit["clock_start"]["time_s"]
    dt = task_logic.CONFIG["physics_dt"]
    checks = {
        "audit_complete": True,
        "only_robot_drive_targets": not audit["mutations_after_start"],
        "no_unintended_robot_contacts": not any(e["phase"] == "policy" and not any(a in paths for a in e["actors"]) for e in positive),
        "initial_home_clear_of_contacts": audit["home_settle_steps"] == HOME_SETTLE_STEPS and not any(e["phase"] == "home_settling" for e in positive),
        "fixture_cross_axis_error_below_1mm": cross_valid and max(cross_axis, default=float("inf")) < .001,
        "source_files_unchanged_during_run": audit["source_sha256_start"] == audit["source_sha256_end"],
        "exact_physics_clock": clock_steps == steps and abs(clock_elapsed - steps * dt) < 1e-5,
        "volume_display_matches_reconstructed_events": bool(display_matches),
        "contact_flags_match_native_ledger": contacts_match,
        "global_contacts_match_cap_ledger": global_caps == cap_reports,
    }
    return {"checks": checks, "unmeasured_audits": dict(UNMEASURED),
            "metrics": {"physics_steps": clock_steps, "elapsed_simulation_s": clock_elapsed,
                        "global_contact_reports": len(audit["global_contact_events"]),
                        "cap_contact_reports": len(audit["cap_contact_events"]),
                        "maximum_cross_axis_error_m": max(cross_axis) if cross_valid and cross_axis else None},
            "evidence": "Checks reconstructed from native PhysX contact events, measured body-relative motion, simulation clock and source hashes."}
