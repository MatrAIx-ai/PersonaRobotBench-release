"""Adapt the existing G1/Sharpa sign runner to the unified source-profile run.

Task success is the explicitly supplied native component contract, not general
sign-language recognition. Optional new amplitude candidates remain distinct
from the original pending source-persona criteria and primary success.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .v2d_run import sha

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("examples/real_human/signing_humanoid_cohort38/shared/assets")
# The supervised wrapper stops both owned sessions before native broker drain.
LAUNCHER_CLEANUP_GRACE_S = 12.


def read(path):
    return json.loads(Path(path).read_text())


def evaluation_state(contract):
    """Expose development-only source bindings without claiming held-out evaluation."""
    scope = contract.get("evaluation_scope")
    development = contract.get("source_binding_derivation", {}).get("kind") == "development_exact_source_binding_of_unchanged_native_component_contract"
    if scope is None and not development:
        return {}
    if (not isinstance(scope, dict) or scope.get("scope") != "DEVELOPMENT_ONLY"
            or scope.get("independent_holdout") is not False or not scope.get("reason")):
        raise ValueError("Development sign bindings must retain their explicit non-held-out evaluation scope")
    return dict(evaluation_scope=scope, independent_holdout=False)


def source_persona_state(contract, root=ROOT):
    """Keep a retained frozen criterion pending when this route cannot score it."""
    applicability = contract.get("source_persona_applicability")
    if applicability is None:
        return {"source_persona": "NOT_EVALUATED"}
    condition = contract["source_condition"]
    status = applicability.get("status")
    pending = status == "FROZEN_PENDING_ADAPTER"
    state = "PENDING_SOURCE_PERSONA_ADAPTER" if pending else "N/A"
    root = Path(root).resolve()
    retained = next((row for row in read(root / "manifests/v2d_release/criterion_retention.json")["samples"]
                     if row["dataset"] == condition["dataset"] and row["sample_id"] == condition["sample_id"]), None)
    if (retained is None or retained["user_id"] != condition["user_id"]
            or retained["semantic_action"] != condition["semantic_action"]):
        raise ValueError("Retained source-persona criterion belongs to another source")
    references = retained["source_persona_criteria"]
    if (applicability.get("evaluation_track") != retained["evaluation_track"]
            or applicability.get("retained_source_persona_criteria") != references
            or pending != bool(references)):
        raise ValueError("A retained source-persona criterion cannot be silently converted to N/A or another evaluation track")
    if (status not in ("FROZEN_PENDING_ADAPTER", "N/A")
            or contract.get("source_persona_evaluation") != state
            or applicability.get("frozen_criterion_dropped") is not False
            or applicability.get("current_native_sign_persona_scorer_available") is not False):
        raise ValueError("Inconsistent retained source-persona applicability")
    frozen = 0
    evidence = applicability.get("evidence", [])
    expected_paths = {path for reference in references for path in reference.get("paths", [])}
    if not evidence or (pending and {item["path"] for item in evidence} != expected_paths):
        raise ValueError("Retained source-persona evidence must preserve the authoritative criterion references")
    for item in evidence:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root) or sha(path) != item["sha256"]:
            raise ValueError("Retained source-persona evidence changed or escaped the repository")
        value = read(path)
        if value.get("status") != item.get("status"):
            raise ValueError("Retained source-persona status differs from original evidence")
        binding = value.get("binding", {})
        if (binding.get("query_id") != condition["sample_id"]
                or binding.get("user_id") != condition["user_id"]
                or binding.get("source_dataset") != condition["dataset"]
                or binding.get("source_record_sha256") != retained["source_record_sha256"]):
            raise ValueError("Retained source-persona criterion belongs to another source")
        if value.get("status") == "FROZEN" and value.get("constraints"):
            frozen += 1
    if pending != bool(frozen) or (not pending and applicability.get("retained_source_persona_criteria")):
        raise ValueError("A frozen source-persona criterion cannot be silently converted to N/A")
    return dict(source_persona=state, source_persona_applicability=applicability)


def validate_contract(contract, public, number, root=ROOT):
    """Validate the native source/contract binding before any model launch."""
    sample = next((s for s in read(Path(root) / "motion_player/index.json")["samples"]
                   if s["number"] == number), None)
    from .v2d_registry import SIGN_DATASETS
    if sample is None or sample["dataset"] not in SIGN_DATASETS:
        raise ValueError("The G1 sign adapter currently requires a released WLASL or AUTSL sample")
    dataset = sample["dataset"]
    source = next((s for s in read(Path(root) / f"manifests/{dataset}.json")["samples"]
                   if str(s["sample_id"]) == str(sample["sample_id"])), None)
    if source is None:
        raise ValueError("Sign source record is unavailable")
    # WLASL releases a variation index in its source record; AUTSL releases none (None, as v2d_registry._condition builds it).
    record = source.get("provenance", {}).get("source_record") if isinstance(source.get("provenance"), dict) else None
    condition = dict(dataset=dataset, sample_id=str(sample["sample_id"]), user_id=str(sample["user_id"]),
        semantic_action=sample["action"], variation_id=record.get("variation_id") if isinstance(record, dict) else None)
    if (contract.get("source_condition") != condition or str(source["user_id"]) != condition["user_id"]
            or source["action"] != condition["semantic_action"]):
        raise ValueError("Sign contract does not match the selected source user/action/variation")
    binding = public["binding"]
    if (binding["source_dataset"] != dataset or binding["query_id"] != condition["sample_id"]
            or binding["user_id"] != condition["user_id"] or public["semantic_action"] != condition["semantic_action"]):
        raise ValueError("Public source profile does not match the sign contract")
    if contract.get("persona") != dict(id=None, explicit_persona={}, status="NOT_VALIDATED"):
        raise ValueError("The native sign contract has no validated source-persona checker")
    required = ("version", "scope", "criteria", "semantic_definition", "execution_contract",
                "user_history", "history_usage", "source_persona_status")
    if any(key not in contract for key in required):
        raise ValueError("Incomplete native sign contract")
    source_persona_state(contract, root)
    evaluation_state(contract)
    if contract.get('native_adapter') is not None:
        from .v2d_sign_dispatch import adapter
        adapter(contract, root)
    if contract.get('source_persona_candidate') is not None:
        sys.path.insert(0, str(Path(root) / 'scripts'))
        from sign_history_amplitude import validate_candidate
        validate_candidate(contract, root, public)
    return condition


def child_environment(runtime, job):
    """Keep the provided installation when the native launcher resolves runtime."""
    env = runtime.environment(job)
    env.update(PRB_RUNTIME_ROOT=str(runtime.root), PRB_ISAAC_PYTHON=str(runtime.python),
        PRB_ISAAC_WRAPPER=str(runtime.wrapper) if runtime.wrapper else "none",
        PRB_RUNTIME_DEPS=str(runtime.deps) if runtime.deps else "none",
        PRB_ISAAC_LOCK=str(runtime.lock_path), PRB_GPU_INDEX=str(runtime.gpu_index),
        PRB_CUDA_VISIBLE_DEVICES=runtime.cuda_visible_devices)
    return env


def native_verdict(verification, execution):
    """Physical or semantic FAIL remains a valid trial if the record is complete."""
    groups = execution.get("input_integrity", {})
    if (not groups or not all(item.get("intact") is True for item in groups.values())
            or execution.get("broker_exit") != 0 or execution.get("driver_exit") not in (0, 1)
            or execution.get("cleanup_errors") or execution.get("broker_drain_timed_out")):
        raise ValueError("Native sign execution has incomplete or changed inputs/process evidence")
    task = verification.get("task_outcome")
    if task not in ("PASS", "FAIL"):
        raise ValueError("Native sign checker did not produce an evaluable PASS/FAIL")
    scoring = verification.get("scoring", {})
    if not scoring and not str(verification.get("termination", "")).startswith("MODEL_PROTOCOL_FAILURE"):
        raise ValueError("Native sign result lacks its measured checker output")
    if task == "PASS" and scoring.get("outcome") != "PASS":
        raise ValueError("Native sign task result contradicts its measured checker")
    physical = scoring.get("physical_checks_pass")
    return task == "PASS", physical if type(physical) is bool else None


def replay_view(contract):
    """Use the contract's display framing; legacy contracts keep the front view."""
    replay = contract.get("replay", {})
    if not isinstance(replay, dict) or replay.get("view", "front") not in ("front", "body", "scene"):
        raise ValueError("Sign replay view must be front, body or scene")
    return replay.get("view", "front")


def render_profile(contract_path, contract, root=ROOT):
    """Display sidecar bound to exact contract bytes; no historical contract edits."""
    profile_path = Path(root) / "configs/render/v2d_sign_views.json"
    profile = read(profile_path) if profile_path.is_file() else {"contracts": {}}
    selected = profile.get("contracts", {}).get(Path(contract_path).name)
    if selected is None:
        return dict(view=replay_view(contract), selection="contract_or_legacy_default")
    if selected.get("contract_sha256") != sha(contract_path):
        raise ValueError("Display profile belongs to a different frozen sign contract")
    return dict(view=replay_view({"replay": selected}), selection="display_only_contract_sidecar",
                profile_path=str(profile_path), profile_sha256=sha(profile_path),
                contract_sha256=selected["contract_sha256"])


def supervised_native(arguments):
    """Execute unchanged native code, owning its separate driver/broker sessions."""
    import runpy
    import signal
    import subprocess
    sys.path.insert(0, str(ROOT / "scripts"))
    from astra_process import terminate_group
    original = subprocess.Popen
    owned = []

    def cleanup():
        for process in reversed(owned):
            terminate_group(process)

    def shutdown(signum, _frame):
        cleanup()
        raise SystemExit(128 + signum)

    def start(*args, **kwargs):
        if kwargs.get("start_new_session"):
            # Native main installs its own queue stop handler. Once sessions
            # exist, stop those sessions before unwinding its 60-second drain.
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, shutdown)
        process = original(*args, **kwargs)
        if kwargs.get("start_new_session"):
            owned.append(process)
        return process

    handlers = {sig: signal.signal(sig, shutdown) for sig in (signal.SIGTERM, signal.SIGINT)}
    subprocess.Popen = start
    try:
        from .v2d_sign_dispatch import runner_path
        contract = read(arguments[arguments.index('--contract') + 1]) if '--contract' in arguments else {}
        sys.argv = [str(runner_path(contract, ROOT)), *arguments]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        cleanup()
        subprocess.Popen = original
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def run(args, handoff_path, runtime, out):
    """Use native prepare/execute, then audit real outputs; never run controls."""
    from .v2d_run import _call, native_execution_not_started, sha, summary, write
    sys.path.insert(0, str(ROOT / "scripts"))
    out = Path(out).resolve()
    native_out = out / "sign"
    if native_out.exists():
        raise ValueError("Use a fresh output directory; previous sign attempts are preserved")
    result = dict(subtask="v2d", clip_id=args.clip_id, status="BLOCKED", execution_status="NOT_RUN",
                  evidence={}, **summary())
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.contract is None:
            raise ValueError("Signing requires --contract pointing to the native sample-specific contract")
        from .v2d_backend import settings
        backend_config = settings(args, require_credentials=not args.prepare_only)
        result["provider_configuration"] = backend_config
        if getattr(args, "seed", None) is not None:
            raise ValueError("Native signing reset has no seed configuration")
        if getattr(args, "embodiment", "g1") != "g1":
            raise ValueError("This signing route uses the G1 body and mounted Sharpa hand")
        if getattr(args, "source_persona_criteria", None) is not None:
            raise ValueError("This sign route has no source-persona scorer; do not silently discard --source-persona-criteria")
        from v2d_profile_handoff import load_public_handoff
        public, _ = load_public_handoff(handoff_path, args.clip_id, ROOT)
        contract_path = Path(args.contract).expanduser().resolve()
        contract = read(contract_path)
        condition = validate_contract(contract, public, args.clip_id, ROOT)
        persona_state = source_persona_state(contract, ROOT)
        from sign_history_amplitude import observed_style, score_candidate
        candidate_style = observed_style(contract)
        candidate_qualification = None
        if contract.get('source_persona_candidate', {}).get('primary_score_opt_in'):
            from sign_history_amplitude_qualification import validate_qualification
            candidate_qualification = validate_qualification(contract, ROOT)
        study_state = evaluation_state(contract)
        result.update(study_state)
        profile = render_profile(contract_path, contract, ROOT)
        view = profile["view"]
        from components_sign_humanoid import CONTACT_FAMILIES
        from .v2d_sign_dispatch import adapter, preparation
        selected_adapter = adapter(contract, ROOT)
        family = contract.get("family")
        if selected_adapter is None and ((family is None and condition["semantic_action"] != "yes") or (family is not None and family not in CONTACT_FAMILIES)):
            raise ValueError("Contract has no supported native sign checker family")
        hand = Path(os.environ.get("PERSONA_SHARPA_USD", ROOT / ASSETS / "25_right_sharpa_wave.usda")).expanduser().resolve()
        g1 = ROOT / ASSETS / "00_g1_29dof_rev_1_0.usda"
        for path in (hand, g1):
            if not path.is_file():
                raise FileNotFoundError("Missing signing embodiment asset: " + str(path))
        native_args = SimpleNamespace(number=args.clip_id, mode="astra", out=native_out,
            contract=contract_path, instruction_mode="described", profile_handoff=Path(handoff_path).resolve(),
            hand_asset=hand, g1_asset=g1)
        result["metric_scope"] = contract["scope"]
        if selected_adapter is not None:
            result['native_adapter'] = selected_adapter
            result['native_control_qualification'] = contract['native_adapter']['qualification']
        result["replay_view"] = view
        result["replay_profile"] = profile
        write(out / "sign_render_profile.json", profile)
        result["source_binding"] = public["binding"]
        result["metrics"].update(source_persona="NOT_EVALUATED", authored_persona=None,
            full_asl_semantic_validation="NOT_VALIDATED", semantic_protocol="description-assisted native contract")
        result["metrics"].update(persona_state)
        result["metrics"].update(study_state)
        if candidate_style is not None:
            result['metrics']['source_persona_candidate'] = dict(status='NOT_EVALUATED',
                candidate_success=None, primary_persona_success=None, qualification='PENDING_NATIVE_CONTROLS',
                schema=candidate_style['schema'], criterion_sha256=candidate_style['criterion_sha256'])
            if candidate_qualification is not None:
                result['metrics']['source_persona_candidate']['qualification'] = 'NEW_CRITERION_NATIVE_CONTROL_QUALIFIED'
                result['metrics']['source_persona_candidate']['qualification_report'] = contract['source_persona_candidate']['qualification']
            result['metrics']['observed_source_style'] = candidate_style
        if args.prepare_only:
            prepare, verify = preparation(contract, ROOT)
            native_out.mkdir()
            job, manifest = prepare(native_args, native_out, runtime, root=ROOT)
            integrity = verify(job, manifest)
            if not all(item["intact"] for item in integrity.values()):
                raise ValueError("Prepared sign input integrity failed")
            write(out / "sign_input_integrity.json", integrity)
            result["evidence"].update(protocol=str(native_out / "protocol.json"),
                public_context=str(job / "profile_policy_input.json"), input_integrity=str(out / "sign_input_integrity.json"))
            result.update(status="PREPARED", execution_status="NOT_RUN")
            return result
        command = [str(runtime.python), "-m", "persona_bridge.v2d_sign_run", "--native-launcher",
            "--number", str(args.clip_id), "--mode", "astra", "--out", str(native_out),
            "--contract", str(contract_path), "--instruction-mode", "described", "--profile-handoff", str(handoff_path),
            "--hand-asset", str(hand), "--g1-asset", str(g1)]
        write(out / "sign_launch.json", dict(command=command, runtime=runtime.record(), seed=None,
            source_condition=condition, contract_sha256=sha(contract_path), handoff_sha256=sha(handoff_path),
            replay_profile=profile, timeout_s=args.timeout))
        result["execution_status"] = "STARTED"
        launch_error = None
        try:
            _call(command, ROOT, child_environment(runtime, ROOT), out / "sign_launcher.log", args.timeout,
                  start_marker=native_out / "physics.log", cleanup_grace_s=LAUNCHER_CLEANUP_GRACE_S)
        except RuntimeError as exc:
            # The native driver exits 1 for a measured physical failure. Retain
            # that failure if its execution/checker/provenance evidence is valid.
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
            raise ValueError("Actual sign inference did not receive the frozen source profile")
        if candidate_style is not None and any(read(path)['task'].get('observed_source_style') != candidate_style for path in requests):
            raise ValueError('Actual sign inference did not receive the frozen observed-style candidate summary')
        write(out / "sign_inference_audit.json", integrity)
        result.update(summary(task, None, physical, valid=True))
        result["metrics"].update(model_calls=integrity["model_calls"], authored_persona=None,
            source_persona="NOT_EVALUATED", native_scoring=verification.get("scoring"),
            full_asl_semantic_validation="NOT_VALIDATED", semantic_protocol="description-assisted native contract",
            native_launcher_error=launch_error, benchmark_claim="Single unseeded scoped sign-component smoke")
        result["metrics"].update(persona_state)
        result["metrics"].update(study_state)
        if candidate_style is not None:
            candidate_result = score_candidate(contract, recording)
            if candidate_qualification is not None:
                candidate_result['qualification'] = 'NEW_CRITERION_NATIVE_CONTROL_QUALIFIED'
                candidate_result['qualification_report'] = contract['source_persona_candidate']['qualification']
                candidate_result['primary_persona_success'] = candidate_result['candidate_success']
                combined = summary(task, candidate_result['candidate_success'], physical, valid=True)
                result['metrics'].update(combined.pop('metrics'))
                result.update(combined)
                result['metrics']['original_source_persona'] = persona_state['source_persona']
                result['metrics']['source_persona'] = 'EVALUATED_NEW_HISTORY_AMPLITUDE' if candidate_result['candidate_success'] is not None else 'NOT_EVALUATED_NEW_HISTORY_AMPLITUDE'
                result['metrics']['source_persona_criterion_version'] = candidate_style['schema']
            write(out / 'sign_history_amplitude_candidate.json', candidate_result)
            result['metrics']['source_persona_candidate'] = candidate_result
            result['evidence']['source_persona_candidate'] = str(out / 'sign_history_amplitude_candidate.json')
        if study_state:
            result["metrics"]["benchmark_claim"] = "Explicit development/control smoke on a design/calibration-exposed source; not independent held-out evaluation"
        result.update(status="COMPLETED", execution_status="EXECUTED")
        result["evidence"].update(protocol=str(native_out / "protocol.json"), execution=str(native_out / "execution.json"),
            verification=str(recording / "verification.json"), inference_audit=str(out / "sign_inference_audit.json"))
        if args.render:
            persona_caption = {True: 'PASS', False: 'FAIL', None: 'not evaluated'}[result.get('persona_success')]
            scope_caption = ('source-history amplitude' if candidate_qualification is not None
                             else 'source persona')
            command = runtime.command([native_out / "job/scripts/components_sign_humanoid_render.py", "--run", recording,
                "--out", out / "replay", "--fps", "6", "--view", view, "--renderer", "RayTracedLighting",
                "--subframes", "2", "--size", "1280x960", "--crf", "18", "--robot-material",
                "--label", f"G1 + Sharpa | scoped manual sign; {scope_caption}: {persona_caption}"])
            with runtime.lock():
                _call(command, native_out / "job", runtime.environment(native_out / "job"), out / "sign_render.log", args.timeout)
            rendered = read(out / "replay/render_manifest.json")
            if (rendered.get("status") != "PASS" or rendered.get("final_frame_only") or rendered.get("view") != view
                    or rendered["video_sha256"] != sha(out / "replay/replay.mp4")
                    or any(rendered["source_sha256"][name] != sha(recording / name)
                           for name in ("trace.json", "verification.json", "initial.usda"))):
                raise ValueError("Sign replay does not match the saved measured episode")
            _call(["ffmpeg", "-v", "error", "-i", out / "replay/replay.mp4", "-f", "null", "-"],
                  out, os.environ.copy(), out / "sign_video_decode.log", 120)
            result["evidence"]["replay"] = str(out / "replay/replay.mp4")
    except Exception as exc:
        import traceback
        (out / "sign_failure.log").write_text(traceback.format_exc())
        attempted = result["execution_status"] != "NOT_RUN"
        result.update(status="PARTIAL_REPLAY" if result.get("valid_executions") else
            "ERROR" if attempted else "BLOCKED",
            failure_reason=f"{type(exc).__name__}: {exc}")
        if attempted and not result.get("valid_executions") and native_execution_not_started(native_out):
            result["execution_status"] = "NOT_RUN"
            result["metrics"]["model_calls"] = 0
        result["evidence"]["failure_log"] = str(out / "sign_failure.log")
    timing = out / "sign_launcher.timing.json"
    if timing.is_file():
        result["evidence"]["launch_timing"] = str(timing)
    return result


if __name__ == "__main__":
    if sys.argv[1:2] != ["--native-launcher"]:
        raise SystemExit("Use the unified persona_bridge runner; native launcher is an internal supervised entrypoint")
    supervised_native(sys.argv[2:])
