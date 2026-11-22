"""Recheck this package's archived physical evidence without running Isaac Sim.

Requires Python, ffprobe and ffmpeg. Writes only --out, when supplied.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tasks")]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



RUNTIME_CHECK_KEYS = {
    "no_unintended_robot_contacts", "initial_home_clear_of_contacts", "capture_artifacts_match_scored_events",
    "fixture_cross_axis_error_below_1mm", "source_files_unchanged_during_run", "external_policy_source_unchanged",
    "robot_targets_within_vendor_limits_1mrad_tolerance", "fresh_render_graph_every_capture",
    "rendered_motion_visible_when_robot_moves", "exact_physics_clock",
}


def control_specs():
    specs = {"A_seed0_none": {"persona": "A", "seed": 0, "policy": "none", "success": False, "kind": "no_action"}}
    if ROOT.name == "portrait_shutter_timing":
        for label, persona, seed, cue, success, kind in [
            ("B_seed1_baseline", "B", 1, "sampled", True, "sampled_readiness_seed"),
            ("B_seed2_baseline", "B", 2, "sampled", True, "sampled_readiness_seed"),
            ("B_cue_0p2", "B", 0, .2, True, "explicit_early_cue"),
            ("B_cue_17", "B", 0, 17., True, "explicit_late_cue"),
            ("B_no_cue", "B", 0, None, False, "no_readiness_signal"),
            ("A_cue_0p2", "A", 0, .2, False, "infeasible_candid_window"),
        ]:
            specs[label] = {"persona": persona, "seed": seed, "policy": "baseline", "cue": cue,
                            "success": success, "kind": kind}
    return specs


def validate_identity(report, label):
    """Reject relabeled/swapped runs, incomplete source manifests and wrong cue controls."""
    sys.path[:0] = [str(REPO), str(REPO / "tasks")]
    source_check = importlib.import_module(ROOT.name + "._support.evidence_provenance").validate_source_manifest
    spec = ({"persona": label[0], "seed": 0, "policy": "baseline", "success": True}
            if label in ("A_seed0_baseline", "B_seed0_baseline") else control_specs()[label])
    config = json.loads((ROOT / "config/task.json").read_text())
    personas = json.loads((ROOT / "config/personas.json").read_text())
    expected = {"task": ROOT.name, "persona": spec["persona"], "seed": spec["seed"],
                "policy": spec["policy"], "success": spec["success"],
                "instruction": config["instruction"], "persona_record": personas[spec["persona"]]}
    mismatches = [key for key,value in expected.items() if report.get(key) != value]
    try:
        provenance = source_check(report.get("source_sha256"))
    except (ValueError, OSError) as exc:
        mismatches.append(str(exc))
    runtime_checks = report.get("runtime_checks", {})
    if set(runtime_checks) != RUNTIME_CHECK_KEYS or any(value is not True for value in runtime_checks.values()):
        mismatches.append("runtime_checks")
    required_artifacts = {"initial.png", "peak.png", "final.png"}
    if label in ("A_seed0_baseline", "B_seed0_baseline"):
        required_artifacts.add("episode.mp4")
    if ROOT.name == "portrait_shutter_timing" and spec["success"]:
        required_artifacts.add("portrait_01.png")
    if not required_artifacts <= set(report.get("artifacts", {})):
        mismatches.append("required_artifacts")
    initial = report.get("initial_state", {})
    if hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest() != report.get("initial_state_sha256"):
        mismatches.append("initial_state_sha256")
    if not all(key in initial for key in ("fixture_world_states", "robot_joint_velocities_rad_s", "readiness", "indicator_diffuse_color_rgb")):
        mismatches.append("complete_initial_snapshot")
    cue = report.get("external_readiness_time_s")
    cue_spec = spec.get("cue", "sampled" if ROOT.name == "portrait_shutter_timing" else None)
    if cue_spec == "sampled":
        low, high = config["readiness_delay_range_s"]
        if not isinstance(cue, (float, int)) or not low <= cue <= high:
            mismatches.append("sampled_cue_range")
    elif cue != cue_spec:
        mismatches.append("explicit_cue")
    if mismatches:
        raise ValueError(f"Run {label} identity/provenance mismatch: {mismatches}")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(ROOT.name + "_delivery_logic", ROOT / "task_logic.py")
    logic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(logic)
    config = json.loads((ROOT / "config/task.json").read_text())
    summary = json.loads((ROOT / "runtime_report.json").read_text())
    fixtures = {f["body_path"]: f["name"] for f in json.loads((ROOT / "config/fixture_metadata.json").read_text())}
    checks, details, reports = {}, {}, {}
    checks["paired_initial_state"] = bool(summary["paired_checks"]) and all(summary["paired_checks"].values())
    checks["archive_integrity"] = all((ROOT / p).is_file() and digest(ROOT / p) == h
                                       for p, h in summary["archive_sha256"].items())

    def episode(label, report_path, trace_path, contacts_path, expected):
        report = json.loads(report_path.read_text())
        identity_label = label + "_seed0_baseline" if label in ("A", "B") else label
        provenance = validate_identity(report, identity_label)
        raw = gzip.decompress(trace_path.read_bytes())
        trace = json.loads(raw)
        events = json.loads(gzip.decompress(contacts_path.read_bytes()))
        persona = report["persona"]
        current = logic.evaluate(trace, persona, config)
        checks[label + ":initial_matches_trace"] = all(report["initial_state"][key] == trace[0][key] for key in ("positions_m", "velocities_m_s", "robot_joint_positions_rad", "readiness"))
        checks[label + ":opposite_report_matches"] = logic.evaluate(trace, "B" if persona == "A" else "A", config) == report["wrong_persona_evaluation"]
        checks[label + ":completion"] = current["success"] is expected and report["success"] is expected
        checks[label + ":valid_trace"] = current.get("valid_trace") is True
        checks[label + ":report_matches_recomputed_evaluation"] = current == report["evaluation"]
        checks[label + ":trace_integrity"] = hashlib.sha256(raw).hexdigest() == report["trace_sha256"]
        checks[label + ":contacts_integrity"] = digest(contacts_path) == report["contact_events_sha256"]
        checks[label + ":runtime_checks"] = bool(report["runtime_checks"]) and all(report["runtime_checks"].values())
        checks[label + ":source_integrity"] = (provenance["current_source_matched"]
            or provenance.get("original_sources_verified") is True)
        checks[label + ":clock"] = (len(trace) == report["physics_steps"] + 1
            and report["physics_steps"] == round(config["episode_duration_s"] / config["physics_dt"])
            and abs(report["elapsed_simulation_s"] - config["episode_duration_s"]) < 1e-5
            and all(abs(row["time_s"] - i*config["physics_dt"]) < 1e-8 for i,row in enumerate(trace)))
        contacts_by_step, unintended = {}, []
        for event in events:
            if event["step"] < 0 or event["phase"] in ("initialization", "home_settling"):
                continue
            controls = [fixtures[a] for a in event["actors"] if a in fixtures]
            if event["impulse_Ns"] > 1e-6 and not controls:
                unintended.append(event)
            if event["impulse_Ns"] > 1e-9:
                contacts_by_step.setdefault(event["step"], set()).update(controls)
        checks[label + ":native_contacts_match_trace"] = all(
            row["robot_contacts"][name] == (name in contacts_by_step.get(index - 1, set()))
            for index,row in enumerate(trace) if index > 0 for name in fixtures.values())
        checks[label + ":no_unintended_contacts"] = not unintended
        if expected:
            checks[label + ":opposite_persona_fails"] = not logic.evaluate(trace, "B" if persona == "A" else "A", config)["success"]
            mutated = copy.deepcopy(trace)
            for row in mutated:
                row["robot_contacts"] = {name: False for name in row["positions_m"]}
            checks[label + ":removed_contact_evidence_fails"] = not logic.evaluate(mutated, persona, config)["success"]
        details[label] = {"source_provenance": provenance, "metrics": current["metrics"], "trace_samples": len(trace), "native_events": len(events)}
        return report, current

    for persona, entry in summary["episodes"].items():
        report, _ = episode(persona, ROOT / entry["report"], ROOT / entry["trace"], ROOT / entry["contacts"], True)
        reports[persona] = report
        video = ROOT / entry["video"]
        media = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames,width,height,r_frame_rate,duration", "-of", "json", str(video)], text=True))["streams"][0]
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], capture_output=True, text=True)
        checks[persona + ":video_decodes"] = decoded.returncode == 0 and not decoded.stderr.strip()
        checks[persona + ":video_frames"] = int(media["nb_frames"]) == report["video_frames"]
        checks[persona + ":video_duration"] = abs(float(media["duration"]) - config["episode_duration_s"]) < .05
        details[persona]["video"] = media
    checks["initial_state_exactly_equal"] = reports["A"]["initial_state"] == reports["B"]["initial_state"]
    checks["sources_and_seed_equal"] = (reports["A"]["source_sha256"] == reports["B"]["source_sha256"]
                                         and reports["A"]["seed"] == reports["B"]["seed"])
    controls = json.loads((ROOT / "records/robustness_report.json").read_text())
    checks["control_summary_passes"] = controls["all_expected_outcomes"] is True
    checks["complete_control_matrix"] = {e["label"] for e in controls["results"]} == (
        {"A_seed0_none", "B_seed1_baseline", "B_seed2_baseline", "B_cue_0p2", "B_cue_17", "B_no_cue", "A_cue_0p2"}
        if ROOT.name == "portrait_shutter_timing" else {"A_seed0_none"})
    for entry in controls["results"]:
        label = entry["label"]
        required = control_specs()[label]
        checks[label + ":control_identity"] = (entry["expected_success"] is required["success"] and entry["control_kind"] == required["kind"])
        directory = ROOT / entry["archive_directory"]
        checks[label + ":archive_integrity"] = all(digest(directory / p) == h for p,h in entry["archive_sha256"].items())
        report, evaluated = episode(label, directory / "report.json", directory / "trace.json.gz",
                                     directory / "contact_events.json.gz", entry["expected_success"])
        if entry["control_kind"] == "no_action":
            checks[label + ":zero_progress"] = evaluated["metrics"]["progress"] == 0
            checks[label + ":opposite_fails"] = not report["wrong_persona_evaluation"]["success"]
        if entry["expected_safe_withheld"] is not None:
            checks[label + ":safely_withheld"] = evaluated.get("safe_withheld") is entry["expected_safe_withheld"]
            checks[label + ":no_capture"] = not evaluated["metrics"]["capture_times_s"]
        if entry["control_kind"] == "infeasible_candid_window":
            checks[label + ":timing_failure_detected"] = evaluated["checks"].get("persona_capture_timing") is False
    result = {"task": ROOT.name, "success": all(checks.values()), "passed": sum(checks.values()),
        "total": len(checks), "checks": checks, "details": details,
        "scope": "Original physical archive verified against preserved source snapshots and rescored with the current evaluator. Historical episodes do not establish fresh current-revision execution.",
        "source_basis": sorted({entry["source_provenance"]["basis"] for entry in details.values()}),
        "fresh_current_revision_execution": False}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("task", "success", "passed", "total", "source_basis", "fresh_current_revision_execution")} |
                     {"failed": [key for key,value in checks.items() if not value]}, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
