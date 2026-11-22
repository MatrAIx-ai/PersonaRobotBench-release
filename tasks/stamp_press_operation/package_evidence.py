"""Package verified physical rollouts into task-local, shareable records."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import importlib
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initial_difference(a, b):
    differences = {}
    for group in ("positions_m", "velocities_m_s", "robot_joint_positions_rad"):
        differences[group] = max(abs(a[group][key] - b[group][key]) for key in a[group])
    return differences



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
    manifest = importlib.import_module(ROOT.name + "._support.runtime").source_manifest(ROOT)
    spec = ({"persona": label[0], "seed": 0, "policy": "baseline", "success": True}
            if label in ("A_seed0_baseline", "B_seed0_baseline") else control_specs()[label])
    config = json.loads((ROOT / "config/task.json").read_text())
    personas = json.loads((ROOT / "config/personas.json").read_text())
    expected = {"task": ROOT.name, "persona": spec["persona"], "seed": spec["seed"],
                "policy": spec["policy"], "success": spec["success"],
                "instruction": config["instruction"], "persona_record": personas[spec["persona"]]}
    mismatches = [key for key,value in expected.items() if report.get(key) != value]
    if report.get("source_sha256") != manifest:
        mismatches.append("exact_current_source_manifest")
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


def package(runs_root):
    name = ROOT.name
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = ROOT
    previews, records = root / "previews", root / "records"
    previews.mkdir(exist_ok=True)
    records.mkdir(exist_ok=True)
    runs, traces = {}, {}
    for persona in ("A", "B"):
        run = runs_root / f"{persona}_seed0_baseline"
        report = json.loads((run / "report.json").read_text())
        validate_identity(report, f"{persona}_seed0_baseline")
        if not report["success"] or report["wrong_persona_evaluation"]["success"]:
            raise ValueError(f"{name} {persona}: needs successful, persona-specific physical execution")
        for source, expected in report["source_sha256"].items():
            if digest(REPO / source) != expected:
                raise ValueError(f"Source changed after run: {source}")
        if digest(run / "trace.json") != report["trace_sha256"]:
            raise ValueError("Trace hash mismatch")
        if digest(run / report["contact_events_file"]) != report["contact_events_sha256"]:
            raise ValueError("Contact event hash mismatch")
        for artifact, expected in report["artifacts"].items():
            if digest(run / artifact) != expected:
                raise ValueError(f"Artifact hash mismatch: {artifact}")
        runs[persona] = report
        traces[persona] = json.loads((run / "trace.json").read_text())
        if not all(report["initial_state"][key] == traces[persona][0][key] for key in ("positions_m", "velocities_m_s", "robot_joint_positions_rad", "readiness")):
            raise ValueError("Initial snapshot does not match trace")
        shutil.copy2(run / "report.json", records / f"persona_{persona.lower()}_report.json")
        shutil.copy2(run / report["contact_events_file"], records / f"persona_{persona.lower()}_contacts.json.gz")
        # Deterministic compressed archive: retain every 120 Hz sample.
        with (records / f"persona_{persona.lower()}_trace.json.gz").open("wb") as handle:
            with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as stream:
                stream.write((run / "trace.json").read_bytes())
        for frame in ("initial", "peak", "final"):
            shutil.copy2(run / f"{frame}.png", previews / f"persona_{persona.lower()}_{frame}.png")
        shutil.copy2(run / "episode.mp4", previews / f"persona_{persona.lower()}_rollout.mp4")
        for frame in run.glob("portrait_*.png"):
            shutil.copy2(frame, previews / f"persona_{persona.lower()}_{frame.name}")
    a, b = runs["A"], runs["B"]
    difference = initial_difference(a["initial_state"], b["initial_state"])
    paired_checks = {
        "complete_initial_state_exactly_equal": a["initial_state"] == b["initial_state"],
        "same_source_files": a["source_sha256"] == b["source_sha256"],
        "same_seed": a["seed"] == b["seed"],
        "same_external_cue": a["external_readiness_time_s"] == b["external_readiness_time_s"],
        "initial_fixture_position_difference_below_1um": difference["positions_m"] < 1e-6,
        "initial_fixture_velocity_difference_below_1um_s": difference["velocities_m_s"] < 1e-6,
        "initial_robot_joint_difference_below_10urad": difference["robot_joint_positions_rad"] < 1e-5,
    }
    if not all(paired_checks.values()):
        raise ValueError(f"Paired initial state mismatch: {paired_checks}, {difference}")

    font_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font = ImageFont.truetype(font_file, 25)
        small = ImageFont.truetype(font_file, 19)
    except OSError:
        font = ImageFont.load_default(size=25)
        small = ImageFont.load_default(size=19)
    canvas = Image.new("RGB", (1600, 1150), "#101722")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 14), name.replace("_", " ").title(), font=font, fill="white")
    for column, persona in enumerate(("A", "B")):
        for row, frame in enumerate(("peak", "final")):
            image = Image.open(previews / f"persona_{persona.lower()}_{frame}.png").convert("RGB")
            image.thumbnail((788, 492))
            x, y = column * 800 + 6, 95 + row * 520
            canvas.paste(image, (x, y))
            stamp = a if persona == "A" else b
            detail = f"Persona {persona} — {frame}"
            if frame == "peak":
                detail += f" (t={stamp['peak_frame']['time_s']:.2f}s)"
            draw.text((x + 8, y - 29), detail, font=small, fill="#d5dfeb")
    draw.text((16, 1120), "Actual Isaac Sim RGB frames. Peak selects maximum rendered control travel; see video and trace for timing.", font=small, fill="#d5dfeb")
    canvas.save(previews / "persona_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, constrained_layout=True)
    colors = ("#d78211", "#138d91", "#8452ad")
    for axis, persona in zip(axes, ("A", "B")):
        trace, report = traces[persona], runs[persona]
        time = [r["time_s"] for r in trace]
        for index, control in enumerate(trace[0]["positions_m"]):
            axis.plot(time, [r["positions_m"][control] * 1000 for r in trace], color=colors[index], label=control)
        if name == "stamp_press_operation":
            lo, hi = (20, 35) if persona == "A" else (45, 65)
            axis.axhspan(lo, hi, alpha=.12, color="green", label="persona depth band")
        if name == "guided_tile_assistance":
            axis.axhspan(72, 88, alpha=.10, color="green", label="goal band")
        if name == "portrait_shutter_timing":
            cue = report["evaluation"]["metrics"]["first_readiness_s"]
            axis.axvline(cue, color="green", linestyle="--", label="observed readiness")
            for event in report["capture_events"]:
                axis.axvline(event["confirmed_time_s"], color="purple", linestyle=":", label="saved portrait")
        axis.set_title(f"Persona {persona}: physical rollout")
        axis.set_ylabel("Travel (mm)")
        axis.grid(alpha=.2)
        axis.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.savefig(previews / "physical_trace.png", dpi=180)
    plt.close(fig)
    package_controls(runs_root)
    summary = {
        "task": name, "verified_success": True, "paired_checks": paired_checks,
        "maximum_initial_state_difference": difference,
        "initial_state_comparison_tolerances": "1 um position, 1 um/s fixture velocity, 10 urad robot joints",
        "episodes": {p: {"source_output_label": f"{p}_seed0_baseline",
                          "report": f"records/persona_{p.lower()}_report.json",
                          "trace": f"records/persona_{p.lower()}_trace.json.gz",
                          "contacts": f"records/persona_{p.lower()}_contacts.json.gz",
                          "video": f"previews/persona_{p.lower()}_rollout.mp4",
                          "success": runs[p]["success"],
                          "wrong_persona_success": runs[p]["wrong_persona_evaluation"]["success"],
                          "metrics": runs[p]["evaluation"]["metrics"],
                          "runtime_checks": runs[p]["runtime_checks"]} for p in ("A", "B")},
        "archive_sha256": {str(p.relative_to(root)): digest(p) for directory in (previews, records)
                           for p in sorted(directory.rglob("*")) if p.is_file()
                           and p.name not in ("delivery_verification.json", "independent_review.json", "independent_review.md")},
        "limitations": a["modeling_limits"],
        "negative_controls": "records/robustness_report.json",
        "independent_review": "records/independent_review.md",
    }
    (root / "runtime_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary



def package_controls(runs_root):
    """Archive the prescribed full-episode controls alongside the A/B evidence."""
    controls = [("A_seed0_none", "no_action", False, None)]
    if ROOT.name == "portrait_shutter_timing":
        controls += [
            ("B_seed1_baseline", "sampled_readiness_seed", True, None),
            ("B_seed2_baseline", "sampled_readiness_seed", True, None),
            ("B_cue_0p2", "explicit_early_cue", True, None),
            ("B_cue_17", "explicit_late_cue", True, None),
            ("B_no_cue", "no_readiness_signal", False, True),
            ("A_cue_0p2", "infeasible_candid_window", False, None),
        ]
    results = []
    for label, kind, expected, withheld in controls:
        run = runs_root / label
        report = json.loads((run / "report.json").read_text())
        validate_identity(report, label)
        for artifact, expected_hash in report["artifacts"].items():
            if digest(run / artifact) != expected_hash:
                raise ValueError(f"Control artifact changed: {label}/{artifact}")
        evaluation = report["evaluation"]
        checks = {
            "expected_completion": report["success"] is expected and evaluation["success"] is expected,
            "valid_trace": evaluation.get("valid_trace") is True,
            "runtime_integrity": all(report["runtime_checks"].values()),
            "current_source_hashes": all(digest(REPO / p) == h for p, h in report["source_sha256"].items()),
            "trace_hash": digest(run / "trace.json") == report["trace_sha256"],
            "contact_hash": digest(run / report["contact_events_file"]) == report["contact_events_sha256"],
        }
        if kind == "no_action":
            checks["zero_progress"] = evaluation["metrics"]["progress"] == 0.0
            checks["opposite_persona_fails"] = not report["wrong_persona_evaluation"]["success"]
        if expected:
            checks["opposite_persona_fails"] = not report["wrong_persona_evaluation"]["success"]
        if withheld is not None:
            checks["safe_withheld"] = evaluation.get("safe_withheld") is withheld
            checks["no_capture"] = not evaluation["metrics"].get("capture_times_s")
        if kind == "infeasible_candid_window":
            checks["timing_failure_detected"] = evaluation["checks"].get("persona_capture_timing") is False
        if not all(checks.values()):
            raise ValueError(f"Control {label} failed: {checks}")
        target = ROOT / "records" / "controls" / label
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / "report.json", target / "report.json")
        shutil.copy2(run / report["contact_events_file"], target / "contact_events.json.gz")
        with (target / "trace.json.gz").open("wb") as handle:
            with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as stream:
                stream.write((run / "trace.json").read_bytes())
        for name in ("initial.png", "peak.png", "final.png", *[p.name for p in run.glob("portrait_*.png")]):
            if (run / name).is_file():
                shutil.copy2(run / name, target / name)
        results.append({"label": label, "control_kind": kind, "expected_success": expected,
            "observed_success": report["success"], "expected_safe_withheld": withheld,
            "expected_outcome_confirmed": True, "checks": checks,
            "archive_directory": str(target.relative_to(ROOT)),
            "archive_sha256": {p.name: digest(p) for p in sorted(target.iterdir()) if p.is_file()}})
    (ROOT / "records/robustness_report.json").write_text(json.dumps({
        "all_expected_outcomes": True, "episodes": len(results), "results": results,
        "scope": "No-action and, for the shutter, cue-time controls. This is not a geometry/dynamics randomization study."
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Directory containing fresh A_seed0_baseline, B_seed0_baseline and control run folders")
    args = parser.parse_args()
    result = package(args.runs_root.resolve())
    print(json.dumps({"task": ROOT.name, "verified_success": result["verified_success"],
                      "paired_checks": result["paired_checks"]}, indent=2))


if __name__ == "__main__":
    main()
