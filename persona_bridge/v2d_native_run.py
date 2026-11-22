"""Source-bound adapters for measured free-base walking and G1 gestures.

These are new robot-policy trials on the native task fixtures. They never play
source trajectories or convert an authored preference into source-persona success.
"""
from __future__ import annotations

import ast
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

from .v2d_run import read, sha, summary, write

ROOT = Path(__file__).resolve().parents[1]
WALKING_IDS = (*range(1, 49), 99, 100)
GESTURES = {"thumb up": "thumb_up", "thumb down": "thumb_down", "make ok sign": "ok",
            "make victory sign": "victory", "hush (quite)": "hush", "flick hair": "flick_hair",
            "snapping fingers": "snap"}
WALKING_CONTROLS = {"forward_walk": "PASS", "forward_walk_repeat": "PASS", "forward_slow": "PASS",
                    "idle_stand": "FAIL", "no_action": "FAIL", "wrong_backward": "FAIL",
                    "wrong_sideways": "FAIL", "wrong_spin": "FAIL"}
GESTURE_CONTROLS = set(GESTURES.values()) | {"fist", "open_hand", "fingers_only_at_rest", "no_action",
    "hush_at_chest", "flick_reach_only", "flick_far_from_head", "snap_pinch_only", "snap_slow_release"}
WALKING_REQUIRED = ("tree/6.0/Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd", "policy/5.1/checkpoint.pt")
GESTURE_REQUIRED = ("00_g1_29dof_rev_1_0.usda", "08_left_sharpa_wave.usda", "25_right_sharpa_wave.usda")
BUNDLED_GESTURE_CONTROLS = "reports/v2d_tasks/native_gesture_controls_20261112/gesture_controls.json"
BUNDLED_WALKING_CONTROLS = "reports/v2d_tasks/native_walking_controls_20261112/walking_controls.json"


def native_family(row):
    if row.get("dataset") == "gait3d" and row.get("number") in WALKING_IDS and row.get("action") == "walking":
        return "walking"
    if row.get("dataset") == "ntu120" and row.get("action") in GESTURES:
        return "gesture"
    return None


def registered_ids(root=ROOT):
    return tuple(row["number"] for row in read(Path(root) / "motion_player/index.json")["samples"]
                 if native_family(row))


def native_module(family):
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("v2d_r2_walking_run" if family == "walking" else "v2d_g1_gesture_run")


def prerequisites(family, *, root=ROOT, environ=None):
    """Check existing controls and assets without importing or starting Isaac."""
    if family not in ("walking", "gesture"):
        raise ValueError("Unknown native task family")
    root = Path(root)
    env = os.environ if environ is None else environ
    stem = "walk" if family == "walking" else "gesture"
    runner = root / "scripts" / ("v2d_r2_walking_run.py" if family == "walking" else "v2d_g1_gesture_run.py")
    default_assets = (root / "outputs/v2d_tasks/_g1_walk_dev/assets" if family == "walking" else
                      root / "examples/real_human/signing_humanoid_cohort24/shared/assets")
    assets = Path(env.get("PRB_" + family.upper() + "_ASSETS", default_assets)).expanduser().resolve()
    control_variable = "PRB_" + family.upper() + "_CONTROLS"
    default_control = root / f"outputs/v2d_tasks/_g1_{stem}_dev/controls/{family}_controls.json"
    if family == "gesture" and control_variable not in env and not default_control.is_file():
        default_control = root / BUNDLED_GESTURE_CONTROLS
    if family == "walking" and control_variable not in env and not default_control.is_file():
        default_control = root / BUNDLED_WALKING_CONTROLS
    control_path = Path(env.get(control_variable, default_control)).expanduser().resolve()
    if not control_path.is_file():
        raise FileNotFoundError("Existing native controls are required before preparation: " + str(control_path))
    controls = read(control_path)
    driver, checker = (root / "scripts" / f"v2d_g1_{stem}_{kind}.py" for kind in ("control", "score"))
    if (controls.get("status") != "PASS_CONTROLS" or controls.get("driver_sha256") != sha(driver)
            or controls.get("checker_sha256") != sha(checker)):
        raise ValueError("Native controls do not validate the current unchanged driver and checker")
    rows = controls.get("controls", [])
    expected = set(WALKING_CONTROLS) if family == "walking" else GESTURE_CONTROLS
    if (not isinstance(rows, list) or len(rows) != len(expected)
            or {r.get("name") for r in rows} != expected
            or any(r.get("matches_expectation") is not True for r in rows)):
        raise ValueError("Native controls lack complete positive, idle and wrong-action results")
    if family == "walking" and any(r.get("expected") != WALKING_CONTROLS[r["name"]]
        or r.get("outcome") != r.get("expected") or r.get("measurement_status") != "MEASURED_CONTROL_COMPLETED"
        for r in rows):
        raise ValueError("Walking controls have inconsistent measured outcomes")
    if family == "gesture" and any(r.get("expected") != (r["name"] if r["name"] in GESTURES.values() else None)
        or r.get("passed") != ([r["expected"]] if r.get("expected") else []) for r in rows):
        raise ValueError("Gesture controls have inconsistent gesture discrimination outcomes")
    required = WALKING_REQUIRED if family == "walking" else GESTURE_REQUIRED
    for relative in required:
        if not (assets / relative).is_file() or (assets / relative).stat().st_size == 0:
            raise FileNotFoundError("Missing native embodiment/policy asset: " + str(assets / relative))
    # Read the native copy list as data. Preparation does not import numerical
    # modules, simulator code or the scripted-control authoring utilities.
    tree = ast.parse(runner.read_text())
    files = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "FILES" for t in node.targets))
    inputs = [runner, control_path, checker, root / "scripts" / f"v2d_g1_{stem}_render.py",
              *(root / "scripts" / name for name in files)]
    if family == "walking" and control_path == (root / BUNDLED_WALKING_CONTROLS).resolve():
        manifest_path = control_path.parent / "evidence_manifest.json"
        manifest = read(manifest_path)
        if manifest.get("status") != "PASS_CONTROLS" or set(manifest.get("controls", {})) != set(WALKING_CONTROLS):
            raise ValueError("Bundled walking controls lack their complete measured evidence manifest")
        bound = dict(manifest["source_sha256"])
        for record in manifest["controls"].values():
            for item in record.values():
                bound[item["path"]] = item["sha256"]
        for relative, digest in bound.items():
            path = root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts or sha(path) != digest:
                raise ValueError("Bundled walking control source or measured evidence changed: " + relative)
            inputs.append(path)
        # These paths are relative to the selected asset root, including an
        # override. A matching repository copy cannot attest another robot or
        # low-level controller supplied to the actual execution.
        if set(manifest.get("asset_sha256", {})) != set(WALKING_REQUIRED):
            raise ValueError("Bundled walking evidence lacks the pinned robot and policy")
        for relative, digest in manifest["asset_sha256"].items():
            path = assets / relative
            if sha(path) != digest:
                raise ValueError("Selected walking asset differs from the measured controls: " + str(path))
            inputs.append(path)
        inputs.append(manifest_path)
    if family == "gesture" and control_path == (root / BUNDLED_GESTURE_CONTROLS).resolve():
        manifest_path = control_path.parent / "evidence_manifest.json"
        manifest = read(manifest_path)
        if manifest.get("status") != "PASS_CONTROLS" or set(manifest.get("controls", {})) != GESTURE_CONTROLS:
            raise ValueError("Bundled gesture controls lack their complete measured evidence manifest")
        bound = dict(manifest["source_sha256"])
        for record in manifest["controls"].values():
            for item in record.values():
                bound[item["path"]] = item["sha256"]
        for relative, digest in bound.items():
            path = root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts or sha(path) != digest:
                raise ValueError("Bundled gesture control source, asset or measured evidence changed: " + relative)
            inputs.append(path)
        # Validate the assets actually selected for this run, including an
        # explicit directory override; the repository copy cannot attest a
        # different robot installation passed to the native driver.
        for relative, digest in manifest["asset_sha256"].items():
            member = (root / relative).relative_to(default_assets)
            path = assets / member
            if sha(path) != digest:
                raise ValueError("Selected gesture asset differs from the measured controls: " + str(path))
            inputs.append(path)
        inputs.append(manifest_path)
    inputs += sorted(p for p in assets.rglob("*") if p.is_file())
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError("Missing native input: " + str(path))
    return dict(family=family, assets=str(assets), controls=str(control_path),
        input_sha256={str(path.resolve()): sha(path) for path in inputs},
        preparation_scope="Existing control outcomes, current driver/checker hashes and asset files; Isaac dependency closure remains untested")


def verify_inputs(prepared):
    changed = [path for path, digest in prepared["input_sha256"].items()
               if not Path(path).is_file() or sha(path) != digest]
    if changed:
        raise ValueError("Prepared native inputs changed; preserve this attempt and prepare a fresh one")


def gesture_physical(trace, events):
    """Reuse the native finite-state, joint-speed and action-acceptance scope."""
    if len(trace) < 2:
        raise ValueError("Gesture trace has insufficient measured states")
    width = len(trace[0]["joint_positions_rad"])
    if not width or any(len(row["joint_positions_rad"]) != width for row in trace):
        raise ValueError("Gesture trace joint dimensions differ")
    values = [value for row in trace for value in [row["t"], *row["joint_positions_rad"]]]
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        return dict(finite_measured_states=False, bounded_joint_velocity=False,
                    no_rejected_actions=all(e["result"]["status"] == "success" for e in events),
                    max_joint_speed_rad_s=None)
    if any(b["t"] <= a["t"] for a, b in zip(trace, trace[1:])):
        raise ValueError("Gesture trace clock must increase without retiming")
    speed = max(abs(y - x) / (b["t"] - a["t"]) for a, b in zip(trace, trace[1:])
                for x, y in zip(a["joint_positions_rad"], b["joint_positions_rad"]))
    return dict(finite_measured_states=True, bounded_joint_velocity=speed < 12.,
                no_rejected_actions=all(e["result"]["status"] == "success" for e in events),
                max_joint_speed_rad_s=speed)


def audit_provider(run, public_context, number, backend):
    """Bind every native request to the frozen source and actual provider output."""
    from astra_provider import audit_provider_evidence, audit_codex_identity_retry, inference_call_count
    from v2d_contact_astra_policy import validate_response
    job = run / "job"
    verification = read(job / "evidence/verification.json")
    decisions = verification.get("astra_decisions", [])
    paths = list(job.glob("spool/*/requests/*.json"))
    invocations = list(job.glob("inference/*/invocation.json"))
    if not decisions or len(paths) != len(invocations) or len(paths) != len(decisions):
        raise ValueError("Native invocation inventory is incomplete or contains rejected attempts")
    indexed = {read(path)["request_id"]: path for path in invocations}
    if len(indexed) != len(invocations):
        raise ValueError("Duplicate native model invocation IDs")
    for path in paths:
        request = read(path)
        if request["task"].get("clip_id") != number or request["task"].get("source_user_context") != public_context:
            raise ValueError("Actual model request differs from the frozen source profile")
        response_path = path.parent.parent / "responses" / path.name
        receipt = read(response_path.with_suffix(".receipt.json"))
        invocation_path = indexed[request["request_id"]]
        folder = invocation_path.parent
        validate_response(read(response_path), receipt, request, path.read_bytes(), response_path.read_bytes())
        if (receipt.get("backend", "codex") != backend or read(invocation_path) != receipt
                or sha(folder / "request.json") != sha(path) or sha(folder / "response.json") != sha(response_path)
                or sha(folder / "prompt.txt") != receipt["prompt_sha256"]):
            raise ValueError("Native inference artifacts differ from the accepted provider receipt")
        if backend == "api":
            audit_provider_evidence(folder, receipt, request, path.read_bytes(), response_path.read_bytes())
        else:
            audit_codex_identity_retry(folder, receipt, request, path.read_bytes(), response_path.read_bytes())
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines() if line.strip()]
            messages = [e["item"]["text"] for e in events if e.get("type") == "item.completed"
                        and e.get("item", {}).get("type") == "agent_message"]
            if not any(e.get("type") == "turn.completed" for e in events) or not any(
                    json.loads(message) == read(response_path) for message in messages):
                raise ValueError("Native response does not match a completed model invocation")
    return dict(status="PASS_PROVIDER_AND_SOURCE_BINDING", backend=backend,
                model_calls=sum(inference_call_count(read(path)) for path in invocations), accepted_model_decisions=len(decisions))


def run(args, handoff_path, runtime, out):
    from .v2d_backend import environment, settings
    sys.path.insert(0, str(ROOT / "scripts"))
    from v2d_profile_handoff import load_public_handoff
    out = Path(out).resolve()
    destination = out / "native"
    if destination.exists():
        raise ValueError("Use a fresh output directory; previous native attempts are preserved")
    out.mkdir(parents=True, exist_ok=True)
    result = dict(subtask="v2d", clip_id=args.clip_id, status="BLOCKED", execution_status="NOT_RUN",
                  evidence={}, **summary())
    try:
        config = settings(args, require_credentials=not args.prepare_only)
        if getattr(args, "seed", None) is not None:
            raise ValueError("Native walking/gesture resets are unseeded")
        if getattr(args, "embodiment", "g1") != "g1":
            raise ValueError("Native walking/gesture routes require the G1 embodiment")
        if getattr(args, "contract", None) is not None:
            raise ValueError("Native walking/gesture task checkers are fixed; an unrelated --contract cannot be discarded")
        public, raw = load_public_handoff(handoff_path, args.clip_id, ROOT)
        row = next(row for row in read(ROOT / "motion_player/index.json")["samples"] if row["number"] == args.clip_id)
        family = native_family(row)
        if family is None:
            raise ValueError("No free-base walking/gesture adapter for this exact source; B10 IDs49..98 use a separate fixed-pelvis harness runner")
        if family != "gesture" and getattr(args, "source_persona_criteria", None) is not None:
            raise ValueError("No calibrated source-persona criterion adapter is registered for this native route")
        result.update(native_family=family, source_binding=public["binding"], provider_configuration=config,
            metric_scope="Free-base G1 forward walking" if family == "walking" else "Fixed-pelvis, zero-gravity G1/Sharpa measured gesture geometry")
        result["metrics"].update(source_persona="NOT_EVALUATED", authored_persona=None,
            source_motion_fidelity="NOT_VALIDATED", source_persona_reason="No calibrated independent source-persona contract registered")
        prepared = prerequisites(family)
        prepared["input_sha256"].update({str(Path(handoff_path).resolve()): sha(handoff_path),
            str(ROOT / "motion_player/index.json"): sha(ROOT / "motion_player/index.json"),
            str(ROOT / "manifests" / (row["dataset"] + ".json")): sha(ROOT / "manifests" / (row["dataset"] + ".json"))})
        destination.mkdir()
        (destination / "public_handoff.json").write_bytes(raw)
        shutil.copy2(prepared["controls"], destination / "controls.json")
        frozen_persona = None
        if family == "gesture":
            from .v2d_gesture_persona import freeze
            frozen_persona = freeze(args.clip_id, public, destination / "persona",
                                   requested=getattr(args, "source_persona_criteria", None),
                                   handoff_path=handoff_path, root=ROOT)
        context = dict(source=dict(dataset=row["dataset"], user_id=str(row["user_id"])),
            profile_memory_context=public, instruction=public["personalized_instruction"],
            source_persona_evaluation="NOT_EVALUATED")
        if frozen_persona:
            context = frozen_persona["context"]
            prepared["input_sha256"].update(frozen_persona["input_sha256"])
            binding = destination / "persona/binding.json"
            prepared["input_sha256"][str(binding)] = sha(binding)
            result["metrics"].update(source_persona_reason="Frozen same-user support criterion; awaiting measured execution",
                                     source_persona_scope=frozen_persona["audit"]["scope"])
            result["evidence"].update(source_persona_criteria=frozen_persona["criteria_path"],
                                     source_persona_binding=str(binding))
        context_path = destination / "public_context.json"
        write(context_path, context)
        prepared.update(source_binding=public["binding"], public_context_sha256=sha(context_path),
                        backend=config, source_persona="FROZEN_NOT_EVALUATED" if frozen_persona else "NOT_EVALUATED")
        prepared["input_sha256"].update({str(path): sha(path) for path in
            (context_path, destination / "public_handoff.json", destination / "controls.json")})
        write(destination / "prepared.json", prepared)
        result["evidence"].update(prepared=str(destination / "prepared.json"), public_context=str(context_path))
        verify_inputs(prepared)
        if args.prepare_only:
            result.update(status="PREPARED", execution_status="NOT_RUN")
            return result
        native = native_module(family)
        native_out = destination / "run"
        native_out.mkdir()
        options = dict(render_output=False, timeout=args.timeout, runtime=runtime,
                       controls_path=destination / "controls.json", assets=prepared["assets"])
        result["execution_status"] = "STARTED"
        with environment(args):
            if family == "walking":
                native.run_episode(args.clip_id, native_out, context, **options)
            else:
                native.run_episode(args.clip_id, GESTURES[row["action"]], native_out, context_path, **options)
        verify_inputs(prepared)
        execution = read(native_out / "execution.json")
        if execution.get("driver_exit") != 0 or execution.get("broker_exit") != 0 or any(
                key in execution for key in ("driver_cleanup", "broker_cleanup")):
            raise ValueError("Native worker/broker did not finish cleanly")
        protocol = read(native_out / "protocol.json")
        sources = protocol.get("source_files", {})
        if (not sources or protocol.get("query_reference_motion_used") is not False
                or any(Path(name).is_absolute() or ".." in Path(name).parts for name in sources)
                or any(sha(native_out / "job" / name) != value for name, value in sources.items())):
            raise ValueError("Frozen native execution sources changed")
        recording = native_out / "job/evidence"
        verification = read(recording / "verification.json")
        expected_status = "MEASURED_CONTROL_COMPLETED" if family == "walking" else "EXECUTED"
        if verification.get("clip") != args.clip_id or verification.get("status") != expected_status:
            raise ValueError("Native measured verification is missing, incomplete or belongs to another clip")
        if family == "walking":
            integrity = native.audit(native_out, protocol)
            scored = read(recording / "walking_results.json")
            physical = all(integrity["checks"].get(name) is True for name in native.PHYSICAL)
        else:
            integrity = native.audit(native_out, str(row["user_id"]))
            trace, events = read(recording / "trace.json"), read(recording / "events.json")
            scored = native.score(trace, GESTURES[row["action"]], events)
            physical_checks = gesture_physical(trace, events)
            physical = all(physical_checks[name] for name in
                           ("finite_measured_states", "bounded_joint_velocity", "no_rejected_actions"))
            write(native_out / "physical_quality.json", physical_checks)
        if scored.get("outcome") not in ("PASS", "FAIL"):
            raise ValueError("Native checker did not produce an evaluable PASS/FAIL")
        provider = audit_provider(native_out, context, args.clip_id, config["backend"])
        write(native_out / "provider_audit.json", provider)
        write(native_out / "task_score.json", scored)
        task_success = scored["outcome"] == "PASS"
        persona_success, persona_status = None, "NOT_EVALUATED"
        if frozen_persona:
            from .v2d_gesture_persona import evaluate
            persona_score = evaluate(frozen_persona, recording, task_success)
            write(native_out / "source_persona_score.json", persona_score)
            persona_success, persona_status = persona_score["source_persona_success"], persona_score["status"]
            result["evidence"]["source_persona_score"] = str(native_out / "source_persona_score.json")
        result.update(summary(task_success, persona_success, physical, valid=True))
        result["metrics"].update(model_calls=provider["model_calls"], source_persona=persona_status,
            authored_persona=None, source_motion_fidelity="NOT_VALIDATED", native_scoring=scored,
            benchmark_claim=("Single unseeded native gesture trial; frozen independent-support consistency proxy, not identity validation"
                             if frozen_persona else "Single unseeded scoped native trial; source-persona success not evaluated"))
        if frozen_persona:
            result["metrics"]["source_persona_scope"] = frozen_persona["audit"]["scope"]
        result.update(status="COMPLETED", execution_status="EXECUTED")
        result["evidence"].update(protocol=str(native_out / "protocol.json"), execution=str(native_out / "execution.json"),
            verification=str(recording / "verification.json"), task_score=str(native_out / "task_score.json"),
            inference_audit=str(native_out / "final_evidence_audit.json"), provider_audit=str(native_out / "provider_audit.json"))
        if args.render:
            with runtime.lock():
                if family == "walking":
                    native.render(args.clip_id, native_out, runtime=runtime, assets=prepared["assets"])
                else:
                    native.render(native_out, runtime)
            receipt = read(native_out / "replay/render_verification.json")
            video = native_out / "replay/replay.mp4"
            if (receipt.get("status") != "PASS_SAVED_STATE_RENDER"
                    or receipt.get("trace_sha256") != sha(recording / "trace.json")
                    or receipt.get("video_sha256", receipt.get("replay_sha256")) != sha(video)):
                raise ValueError("Native replay is not bound to the measured trace")
            from .v2d_run import _call
            _call(["ffmpeg", "-v", "error", "-i", video, "-f", "null", "-"], out,
                  os.environ.copy(), out / "native_video_decode.log", 120)
            result["evidence"]["replay"] = str(video)
    except Exception as exc:
        import traceback
        (out / "native_failure.log").write_text(traceback.format_exc())
        result.update(status="PARTIAL_REPLAY" if result.get("valid_executions") else
            "BLOCKED" if result["execution_status"] == "NOT_RUN" else "ERROR",
            failure_reason=f"{type(exc).__name__}: {exc}")
        result["evidence"]["failure_log"] = str(out / "native_failure.log")
    return result
