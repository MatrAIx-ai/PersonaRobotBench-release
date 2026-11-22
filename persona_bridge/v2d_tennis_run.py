"""Unified V2D adapter for the fixed-base G1 tennis swing: NTU120 'tennis bat swing', clips 609, 610 and 627 to 630.

The same pattern as v2d_sign_run.py: the source binding and the public profile are validated against the task contract
(configs/tasks/ntu120_tennis_swing_g1_v1.json), the native job runner (scripts/v2d_tennis_g1_run.py) prepares or executes one
Astra Medium episode, and the real outputs are audited (process and input integrity, the measured checker verdict, inference
and action provenance, the frozen source profile in every model request) before the unified result is returned. Controls
are never run here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TENNIS_IDS = (609, 610, 627, 628, 629, 630)
CONTRACT = Path("configs/tasks/ntu120_tennis_swing_g1_v1.json")
EMPTY_PERSONA = dict(id=None, explicit_persona={}, status="NOT_VALIDATED")


def read(path):
    return json.loads(Path(path).read_text())


def validate_binding(contract, public, number, root=ROOT):
    """The contract, the released source record and the public profile name the same clip, user and action; the scene,
    its build record, the criteria and the scorer the contract binds are the files on disk."""
    from .v2d_run import sha
    root = Path(root)
    sample = next((s for s in read(root / "motion_player/index.json")["samples"] if s["number"] == number), None)
    if number not in TENNIS_IDS or sample is None or sample["dataset"] != "ntu120" or sample["action"] != contract["semantic_action"]:
        raise ValueError("The tennis route takes its NTU120 tennis bat swing clips only")
    source = next((s for s in read(root / "manifests/ntu120.json")["samples"] if str(s["sample_id"]) == str(sample["sample_id"])), None)
    if source is None:
        raise ValueError("Tennis source record is unavailable")
    condition = dict(dataset="ntu120", sample_id=str(sample["sample_id"]), user_id=str(sample["user_id"]),
                     semantic_action=sample["action"], variation_id=None)
    if (contract["clips"].get(str(number)) != condition or str(source["user_id"]) != condition["user_id"]
            or source["action"] != condition["semantic_action"]):
        raise ValueError("Tennis contract does not match the selected source user/action")
    binding = public["binding"]
    if (binding["source_dataset"] != "ntu120" or binding["query_id"] != condition["sample_id"]
            or binding["user_id"] != condition["user_id"] or public["semantic_action"] != condition["semantic_action"]):
        raise ValueError("Public source profile does not match the tennis contract")
    if contract.get("persona") != EMPTY_PERSONA:
        raise ValueError("The tennis contract has no validated source-persona checker")
    scene, criteria = contract["scene"], contract["criteria"]
    for path, digest in ((scene["path"], scene["sha256"]), (scene["build"], scene["build_sha256"]),
                         (criteria["path"], criteria["sha256"]), (criteria["scorer"], criteria["scorer_sha256"])):
        if sha(root / path) != digest:
            raise ValueError("The tennis scene, build record, criteria or scorer differ from the contract: " + path)
    return condition


def run(args, handoff_path, runtime, out):
    """Native prepare/execute, then audit the real outputs; never run controls."""
    from .v2d_run import _call, sha, summary, write
    from .v2d_sign_run import child_environment, native_verdict
    sys.path.insert(0, str(ROOT / "scripts"))
    out = Path(out).resolve()
    native_out = out / "tennis"
    if native_out.exists():
        raise ValueError("Use a fresh output directory; previous tennis attempts are preserved")
    result = dict(subtask="v2d", clip_id=args.clip_id, status="BLOCKED", execution_status="NOT_RUN", evidence={}, **summary())
    out.mkdir(parents=True, exist_ok=True)
    try:
        from .v2d_backend import settings
        result["provider_configuration"] = settings(args, require_credentials=not args.prepare_only)
        if getattr(args, "seed", None) is not None:
            raise ValueError("The tennis reset has no seed configuration")
        if getattr(args, "embodiment", "g1") != "g1":
            raise ValueError("This route uses the fixed-base G1 with its Dex3 hands")
        if getattr(args, "source_persona_criteria", None) is not None:
            raise ValueError("This route has no source-persona scorer; do not silently discard --source-persona-criteria")
        from v2d_profile_handoff import load_public_handoff
        public, _ = load_public_handoff(handoff_path, args.clip_id, ROOT)
        contract_path = Path(getattr(args, "contract", None) or ROOT / CONTRACT).expanduser().resolve()
        if contract_path != (ROOT / CONTRACT).resolve():
            raise ValueError("The tennis route uses its own frozen contract " + str(CONTRACT))
        contract = read(contract_path)
        condition = validate_binding(contract, public, args.clip_id, ROOT)
        result["metric_scope"] = contract["scope"]
        result["source_binding"] = public["binding"]
        result["metrics"].update(source_persona="NOT_EVALUATED", authored_persona=None,
            semantic_protocol="described bounded-skill task; unchanged authored object criteria")
        native_args = SimpleNamespace(number=args.clip_id, mode="astra", out=native_out, profile_handoff=Path(handoff_path).resolve())
        if args.prepare_only:
            from v2d_tennis_g1_run import prepare, verify
            native_out.mkdir()
            job, manifest = prepare(native_args, native_out, runtime, root=ROOT)
            integrity = verify(job, manifest)
            if not all(item["intact"] for item in integrity.values()):
                raise ValueError("Prepared tennis input integrity failed")
            write(out / "tennis_input_integrity.json", integrity)
            result["evidence"].update(protocol=str(native_out / "protocol.json"),
                public_context=str(job / "profile_policy_input.json"), input_integrity=str(out / "tennis_input_integrity.json"))
            result.update(status="PREPARED", execution_status="NOT_RUN")
            return result
        command = [str(runtime.python), str(ROOT / "scripts/v2d_tennis_g1_run.py"), "--number", str(args.clip_id),
                   "--mode", "astra", "--out", str(native_out), "--profile-handoff", str(handoff_path)]
        write(out / "tennis_launch.json", dict(command=command, runtime=runtime.record(), seed=None, source_condition=condition,
            contract_sha256=sha(contract_path), handoff_sha256=sha(handoff_path), timeout_s=args.timeout))
        result["execution_status"] = "STARTED"
        launch_error = None
        try:
            _call(command, ROOT, child_environment(runtime, ROOT), out / "tennis_launcher.log", args.timeout)
        except RuntimeError as exc:
            # A measured task failure is a valid trial if its execution, checker and provenance evidence is complete.
            launch_error = str(exc)
        execution = read(native_out / "execution.json")
        recording = native_out / "episode"
        verification = read(recording / "verification.json")
        task, physical = native_verdict(verification, execution)
        from audit_component_inference import audit
        integrity = audit(recording / "verification.json", recording / "autonomous_events.json",
                          native_out / "spool", native_out / "inference")
        requests = list((native_out / "spool").glob("*/requests/*.json"))
        if not requests or any(read(path)["task"].get("profile_memory_context") != public for path in requests):
            raise ValueError("Actual tennis inference did not receive the frozen source profile")
        write(out / "tennis_inference_audit.json", integrity)
        result.update(summary(task, None, physical, valid=True))
        result["metrics"].update(model_calls=integrity["model_calls"], authored_persona=None, source_persona="NOT_EVALUATED",
            native_scoring=verification.get("scoring"), native_launcher_error=launch_error,
            benchmark_claim="Single unseeded scoped G1 tennis-swing episode")
        result.update(status="COMPLETED", execution_status="EXECUTED")
        result["evidence"].update(protocol=str(native_out / "protocol.json"), execution=str(native_out / "execution.json"),
            verification=str(recording / "verification.json"), inference_audit=str(out / "tennis_inference_audit.json"))
        if args.render:
            command = runtime.command([native_out / "job/scripts/components_sign_humanoid_render.py", "--run", recording,
                "--out", out / "replay", "--fps", "6", "--view", "scene", "--renderer", "RayTracedLighting",
                "--subframes", "2", "--size", "1280x960", "--crf", "18", "--robot-material",
                "--label", "G1 + Dex3 | fixed-base tennis swing, authored object criteria; source persona not evaluated"])
            with runtime.lock():
                _call(command, native_out / "job", runtime.environment(native_out / "job"), out / "tennis_render.log", args.timeout)
            rendered = read(out / "replay/render_manifest.json")
            if (rendered.get("status") != "PASS" or rendered.get("final_frame_only") or rendered.get("view") != "scene"
                    or rendered["video_sha256"] != sha(out / "replay/replay.mp4")
                    or any(rendered["source_sha256"][name] != sha(recording / name)
                           for name in ("trace.json", "verification.json", "initial.usda"))):
                raise ValueError("Tennis replay does not match the saved measured episode")
            _call(["ffmpeg", "-v", "error", "-i", out / "replay/replay.mp4", "-f", "null", "-"],
                  out, os.environ.copy(), out / "tennis_video_decode.log", 120)
            result["evidence"]["replay"] = str(out / "replay/replay.mp4")
    except Exception as exc:
        import traceback
        (out / "tennis_failure.log").write_text(traceback.format_exc())
        result.update(status="PARTIAL_REPLAY" if result.get("valid_executions") else
            "BLOCKED" if result["execution_status"] == "NOT_RUN" else "ERROR",
            failure_reason=f"{type(exc).__name__}: {exc}")
        result["evidence"]["failure_log"] = str(out / "tennis_failure.log")
    return result
