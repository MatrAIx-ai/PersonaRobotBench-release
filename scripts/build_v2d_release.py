#!/usr/bin/env python3
"""Build an evidence-based runnable subset without changing the 700 source IDs.

No model or simulator is launched. --validate-contact performs CPU preparation,
USD composition and rescoring of archived physical control traces. Controls are
environment evidence, never new Astra or original-human-motion successes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SCHEMA = "personarobotbench.v2d_release.v1"
READY = "VERIFIED_TASK_READY"
PENDING = "PENDING_VERIFICATION"
FILTERED = "FILTERED_UNAVAILABLE"
BASELINE = "reports/v2d_handoff_20261111/sample_status.csv"
LIXIN = "reports/v2d_tasks/results_lixin_b14_b04_b08.csv"
B07 = "reports/v2d_tasks/b07_v2dfix_20261111_m2/per_id_status.json"
REPORT = "reports/v2d_release_20261112"
OLD_IMPORT = '    sys.path.insert(0,str(CHECKERS)) if str(CHECKERS) not in sys.path else None\n'
NEW_IMPORT = '''    # Test/adapter imports may move scripts ahead of an already-added checker
    # path. The two roots both contain task_registry.py; prefer the checker
    # root before importing its legacy top-level preprocessing package.
    if str(CHECKERS) in sys.path:
        sys.path.remove(str(CHECKERS))
    sys.path.insert(0,str(CHECKERS))
'''
OLD_CHECKER_PATH = "CHECKERS=ROOT/'work/persona-branch-review-20261008/success_check'\n"
NEW_CHECKER_PATH = "CHECKERS=ROOT/'success_check'\nif not CHECKERS.is_dir():\n    CHECKERS=ROOT/'work/persona-branch-review-20261008/success_check'\n"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def record_bytes(folder, name):
    path = Path(folder) / name
    return path.read_bytes() if path.is_file() else gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())


def mechanical_config(value):
    """Ignore only documented post-control bookkeeping, not physical settings."""
    result = copy.deepcopy(value)
    transfer = result.get("contact_transfer", {})
    for key in ("validation", "validation_evidence", "validation_metadata_note"):
        transfer.pop(key, None)
    return result


def checker_compatibility(current, archived, expected):
    """Accept only byte identity or the reviewed d6c8981df import-path patch."""
    current, archived = Path(current), Path(archived)
    result = {"current_sha256": sha(current) if current.is_file() else None,
              "archived_sha256": sha(archived) if archived.is_file() else None,
              "expected_archived_sha256": expected, "compatible": False}
    if result["current_sha256"] == expected:
        result.update(compatible=True, reason="Byte-identical checker")
    elif result["archived_sha256"] == expected and current.is_file() and current.read_text() == archived.read_text():
        result.update(compatible=True, reason="Identical source text after CRLF/LF normalization; original raw hashes retained")
    elif (current.name == "interaction_scoring.py" and result["archived_sha256"] == expected
          and current.read_text().count(NEW_IMPORT) == 1
          and current.read_text().count(NEW_CHECKER_PATH) == 1
          and archived.read_text() in (current.read_text().replace(NEW_IMPORT, OLD_IMPORT),
              current.read_text().replace(NEW_IMPORT, OLD_IMPORT).replace(NEW_CHECKER_PATH, OLD_CHECKER_PATH))):
        result.update(compatible=True, reason="Exact reviewed import-precedence and portable success_check path changes only; all scoring logic and thresholds identical")
    return result


def valid_trace_clock(trace):
    values = [frame.get("t") for frame in trace]
    return (len(values) > 1 and all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in values)
            and all(a < b for a, b in zip(values, values[1:])))


def latest_history(root):
    rows = {int(r["clip_id"]): dict(r) for r in csv_rows(root / BASELINE)}
    for item in csv_rows(root / LIXIN):
        row = rows[int(item["clip_id"])]
        row.update(task_outcome=item["task_success"], physical_outcome=item["physical_quality"],
                   source_persona_outcome=item["source_persona_success"],
                   historical_report=LIXIN, historical_astra_status=item["astra_status"],
                   historical_evidence=item["evidence_path"],
                   remaining_work_current=item["remaining_issue"])
    for item in read(root / B07):
        rows[item["id"]].update(contributor_environment_status=item["data_status"],
            contributor_environment_evidence=B07,
            source_persona_outcome="NOT_EVALUATED",
            remaining_work_current="; ".join(item["persona_reason_codes"]))
    # Keep the fresh valid failure. A failed policy is not an unusable scene.
    recent = root / "reports/vexcloud_known_ready_20261111/results.csv"
    if recent.is_file():
        for item in csv_rows(recent):
            rows[int(item["clip_id"])].update(task_outcome=item["task_success"],
                physical_outcome=item["physical_quality"], source_persona_outcome=item["source_persona_success"],
                historical_report=str(recent.relative_to(root)),
                historical_astra_status="COMPLETED_VALID_API_EPISODE",
                historical_evidence=f"reports/vexcloud_known_ready_20261111/evidence/clip{item['clip_id']}_run01",
                raw_api_evidence_status="RAW_RUN_DIRECTORY_NO_LONGER_AT_RECORDED_PATH; committed native snapshots retained")
    return rows


def contact_controls(root, release_row):
    """Recompute archived state scores using the current unchanged task checker."""
    from object_state_conditions import configure, augment
    from interaction_scoring import score
    scene = root / release_row["scene"]
    spec = read(scene / "scene.json")
    hashes = {str(p.relative_to(root)): sha(p) for p in (scene / "initial.usda", scene / "scene.json")}
    result = {"clip_id": release_row["number"], "scope": "Archived scripted physical controls; CPU rescoring, no new simulation or Astra trial",
              "checks": {}, "roles": {}, "input_sha256": hashes}
    positive = root / release_row["output_root"] / release_row["tag"]
    tested = read(positive / "scene_tested.json")
    result["checks"]["mechanical_config_matches_tested"] = mechanical_config(spec) == mechanical_config(tested)
    result["checks"]["bookkeeping_only_config_difference"] = result["checks"]["mechanical_config_matches_tested"]
    if release_row["number"] == 119:
        # Its archived scene descriptor differs in screw geometry and controller
        # settings, not merely annotations. Do not silently reuse that proof.
        result["checks"]["current_jar_contract_revalidated"] = False
        result["reason"] = "Jar scene/controller configuration changed since archived controls; fresh paired controls required"
        return result
    positive_audit = read(positive / "contact_audit.json")
    paired_path = positive / "paired_success_validation.json"
    paired = read(paired_path) if paired_path.is_file() else {}
    evaluation_hashes = paired.get("evaluation_implementation_sha256", {})
    if not evaluation_hashes:
        evaluation_hashes = {name: sha(positive / "tested_scripts" / name)
                             for name in ("interaction_scoring.py", "object_state_conditions.py")}
        result["archived_checker_hash_origin"] = "Tracked tested_scripts snapshot; paired control established by contact_audit.json"
    else:
        result["archived_checker_hash_origin"] = "paired_success_validation.json"
    result["checks"]["archived_paired_validation_pass"] = positive_audit.get("paired_validation_pass") is True
    for name, digest in evaluation_hashes.items():
        path = root / "scripts" / name
        compatibility = checker_compatibility(path, positive / "tested_scripts" / name, digest)
        result.setdefault("checker_compatibility", {})[name] = compatibility
        result["checks"]["current_checker_" + name] = compatibility["compatible"]
        if path.is_file(): hashes[str(path.relative_to(root))] = sha(path)
    for role, key, expected in (("positive", "tag", "PASS"), ("no_action", "negative_tag", "FAIL")):
        folder = root / release_row["output_root"] / release_row[key]
        verification = read(folder / "verification.json")
        raw_trace = record_bytes(folder, "trace.json")
        raw_measurements = record_bytes(folder, "measurements.json")
        trace, measurements = json.loads(raw_trace), json.loads(raw_measurements)
        config = configure(spec, spec["config"])
        measurements, initial = augment(spec, measurements, trace, measurements[0])
        rescored = score(spec, config, initial, measurements)[0]
        expected_hash = (positive_audit.get("scores", {}).get(role, {}).get("trace_sha256")
                         or (positive_audit.get("trace_sha256") if role == "positive" else None))
        digest = hashlib.sha256(raw_trace).hexdigest()
        result["roles"][role] = {"path": str(folder.relative_to(root)), "task_outcome": rescored["outcome"],
            "expected_outcome": expected, "trace_sha256": digest, "trace_binding_available": expected_hash is not None,
            "frames": len(trace), "check_results": rescored["checks"], "physics_validation": verification.get("physics_validation")}
        checks = result["checks"]
        checks[role + "_task_control"] = rescored["outcome"] == expected
        checks[role + "_scene_matches"] = verification.get("scene_sha256") == sha(scene / "initial.usda")
        checks[role + "_physics_pass"] = verification.get("physics_validation") == "PASS"
        checks[role + "_full_g1_joint_record"] = len(verification.get("joint_names", [])) == 43
        checks[role + "_initial_state_ready"] = verification.get("initial_state_ready") is True
        checks[role + "_no_object_teleport"] = verification.get("object_pose_updates") == 0
        checks[role + "_no_external_forces"] = verification.get("external_object_forces") == 0
        checks[role + "_no_hand_object_constraints"] = verification.get("hand_object_constraints") == 0
        checks[role + "_control_identity"] = verification["parameters"]["no_action"] is (role == "no_action")
        checks[role + "_trace_binding"] = expected_hash is None or expected_hash == digest
        checks[role + "_trace_finite_time"] = valid_trace_clock(trace)
        for filename in ("verification.json", "scene_tested.json", "trace.json.gz", "measurements.json.gz"):
            path = folder / filename
            if path.is_file(): hashes[str(path.relative_to(root))] = sha(path)
    result["resolved_checker_modules"] = {}
    for name, module in list(sys.modules.items()):
        if name in ("interaction_scoring", "interaction_geometry", "object_state_conditions", "motion_criteria", "task_registry") or name.startswith(("preprocessing.", "rules.")):
            filename = getattr(module, "__file__", None)
            if filename and Path(filename).is_file():
                path = Path(filename).resolve()
                result["resolved_checker_modules"][name] = {"path": str(path.relative_to(root)), "sha256": sha(path)}
                hashes[str(path.relative_to(root))] = sha(path)
    for path in (root / "success_check").rglob("*.py"):
        hashes[str(path.relative_to(root))] = sha(path)
    return result


def validate_contact(root, staging, runtime, output, python):
    """Fresh source preparation and USD closure; imports USD but no simulator."""
    from pxr import Usd, UsdPhysics
    from persona_bridge.v2d_registry import load_inventory
    inventory = {item["clip_id"]: item for item in load_inventory(root, staging_root=staging)}
    results = {}
    attempt = root / "outputs/v2d_release_20261112" / ("prepare_" + uuid.uuid4().hex[:10])
    attempt.mkdir(parents=True)
    env = dict(os.environ, PRB_RUNTIME_ROOT=str(runtime), PRB_DATA_ROOT=str(staging),
               PRB_ISAAC_PYTHON=str(python), PRB_RUN_PYTHON=str(python))
    for row in read(root / "motion_player/interaction/release_index.json")["rows"]:
        clip = row["number"]
        result = {"clip_id": clip, "checks": {}, "scope": "CPU source preparation and archived physical-control validation"}
        try:
            result = contact_controls(root, row)
            folder = attempt / f"clip_{clip}"
            command = [str(python), "-m", "persona_bridge.run", "--subtask", "v2d", "--clip-id", str(clip),
                       "--staging-root", str(staging), "--runtime-root", str(runtime), "--prepare-only",
                       "--no-render", "--output", str(folder)]
            completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=90)
            (attempt / f"clip_{clip}.log").write_text(completed.stdout + completed.stderr)
            prepared = read(folder / "run.json") if (folder / "run.json").is_file() else {}
            result["preparation"] = {"path": str(folder.relative_to(root)), "status": prepared.get("status"),
                                     "command": command, "new_model_calls": 0, "new_physics_runs": 0}
            result["checks"]["fresh_source_preparation"] = completed.returncode == 0 and prepared.get("status") == "PREPARED"
            item = inventory[clip]
            result["source_binding"] = {key: item[key] for key in ("dataset", "sample_id", "user_id", "source_record_sha256", "source_manifest", "source_file")}
            for filename in ("protocol.json", "public_context.json", "scene_manifest.json", "run.json"):
                path = folder / filename
                if path.is_file():
                    # Preserve small fresh preparation receipts independently of ignored run folders.
                    receipt = output / "preparation" / f"clip_{clip}" / filename
                    receipt.parent.mkdir(parents=True, exist_ok=True)
                    receipt.write_bytes(path.read_bytes())
                    result.setdefault("input_sha256", {})[str(receipt.relative_to(root))] = sha(receipt)
            for relative in ("motion_player/index.json", item["source_manifest"]):
                result.setdefault("input_sha256", {})[relative] = sha(root / relative)
            source = staging / item["source_file"]
            result["source_binding"]["source_file_sha256"] = sha(source)
            result.setdefault("external_input_sha256", {})[str(source)] = sha(source)
            stage = Usd.Stage.Open(str(root / row["scene"] / "initial.usda"), load=Usd.Stage.LoadAll)
            prims = list(stage.Traverse()) if stage else []
            errors = list(stage.GetCompositionErrors()) if stage else ["Stage failed to open"]
            loaded = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
            joints = [p for p in prims if p.IsA(UsdPhysics.Joint)]
            missing_layers = [p.realPath for p in stage.GetUsedLayers() if p.realPath and not Path(p.realPath).is_file()] if stage else []
            result["composition"] = {"prims": len(prims), "articulation_roots": [str(p.GetPath()) for p in loaded],
                "physics_joints": len(joints), "errors": [str(x) for x in errors], "missing_active_layers": missing_layers}
            result["checks"]["usd_complete_active_composition"] = bool(stage) and not errors and not missing_layers
            result["checks"]["g1_articulation_present"] = any(str(p.GetPath()).startswith("/World/Robot") for p in loaded) and len(joints) >= 43
            for layer in stage.GetUsedLayers() if stage else []:
                if layer.realPath:
                    path = Path(layer.realPath)
                    if path.is_file() and path.is_relative_to(root):
                        result.setdefault("input_sha256", {})[str(path.relative_to(root))] = sha(path)
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["checks"]["validation_completed"] = False
        result["eligible"] = bool(result["checks"]) and all(v is True for v in result["checks"].values())
        result["validated_at"] = datetime.now(timezone.utc).isoformat()
        result["new_api_calls"] = 0
        result["new_physics_runs"] = 0
        dump(output / "validation" / f"clip_{clip}.json", result)
        results[clip] = result
        print(f"contact {clip}: {'VALIDATED' if result['eligible'] else 'PENDING'}", flush=True)
    return results


def load_proofs(root, output):
    proofs = {}
    for path in sorted((output / "validation").glob("clip_*.json")):
        proof = read(path)
        hashes = proof.get("input_sha256", {})
        unchanged = bool(hashes) and all((root / p).is_file() and sha(root / p) == digest for p, digest in hashes.items())
        unchanged = unchanged and all(Path(p).is_file() and sha(p) == digest for p, digest in proof.get("external_input_sha256", {}).items())
        proof["current_input_hashes_match"] = unchanged
        checks = proof.get("checks", {})
        proof["eligible"] = (proof.get("eligible") is True and unchanged and bool(checks)
                             and all(value is True for value in checks.values())
                             and path.stem == f"clip_{proof['clip_id']}")
        proof["proof_path"] = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        proofs[proof["clip_id"]] = proof
    return proofs


def classify(inventory, proof, *, source_persona_verified=False):
    """No historical/model success input exists: policy errors cannot filter data."""
    reasons = list(inventory.get("unresolved_reasons", []))
    if inventory.get("route") == "component" and inventory.get("component_family") != "material":
        reasons.append("Current registered controller uses a Cartesian fixture; complete G1 manipulation is not implemented")
    if reasons:
        # A known implementation/asset absence excludes the source from this
        # runnable release; it says nothing about validity of the raw dataset.
        return FILTERED, reasons, False
    if not proof or not proof.get("eligible"):
        reason = "No locally checked source-bound environment/control evidence for the current implementation"
        if proof:
            failed = [k for k, v in proof.get("checks", {}).items() if v is not True]
            reason = proof.get("reason") or proof.get("error") or ("Validation gates not passed: " + ", ".join(failed))
            if proof.get("current_input_hashes_match") is False:
                reason += "; current inputs differ from validation hashes"
        return PENDING, [reason], False
    return READY, [], bool(source_persona_verified)


def release_case(row):
    result = {"clip_id": row["clip_id"], "name": f"clip{row['clip_id']}_task", "embodiment": "g1"}
    for field in ("contract", "profile_handoff", "prepared_scene", "controls_manifest", "runtime_files_manifest"):
        if row.get(field):
            result[field] = row[field]
    return result


def build(root, staging, output):
    from persona_bridge.v2d_registry import load_inventory, source_rows
    original_sha = sha(root / "motion_player/index.json")
    inventory = load_inventory(root, staging_root=staging)
    history, proofs = latest_history(root), load_proofs(root, output)
    tool_report = root / "reports/v2d_tools_113_685_20261112/exclusions.json"
    tool_exclusions = {row["clip_id"]: row for row in read(tool_report)["rows"]} if tool_report.is_file() else {}
    rows = []
    for item in inventory:
        clip = item["clip_id"]
        old = history[clip]
        proof = proofs.get(clip)
        source_proxy_verified = bool(proof and proof.get("source_persona_eligible") is True
                                     and proof.get("source_persona_status") == "SOURCE_SUPPORT_CONSISTENCY_PROXY")
        status, reasons, source_ready = classify(item, proof, source_persona_verified=source_proxy_verified)
        tool_detail = tool_exclusions.get(clip)
        if tool_detail and not tool_detail["ready"]:
            reasons += tool_detail["missing_components"]
        row = {"clip_id": clip, "dataset": item["dataset"], "sample_id": item["sample_id"],
            "user_id": item["user_id"], "semantic_action": item["action"], "batch": old["batch"], "owner": old["owner"],
            "release_status": status, "task_ready": status == READY, "source_persona_ready": source_ready,
            "reason_codes_or_details": reasons, "route": item["route"], "native_runner": item["native_runner"],
            "contract": item.get("contract"), "source_persona_criteria_candidate": (proof or {}).get("source_persona_criteria", item.get("source_persona_criteria")),
            "profile_handoff": proof.get("profile_handoff") if proof else None,
            "source_persona_status": "SOURCE_SUPPORT_CONSISTENCY_PROXY" if source_ready else "NOT_VALIDATED_FOR_RELEASE",
            "source_persona_scope": "Frozen independent same-user support consistency proxy, not identity recognition; historical extraction/calibration not rerun" if source_ready else None,
            "source_manifest": item["source_manifest"], "source_record_sha256": item["source_record_sha256"],
            "source_file": item["source_file"], "source_file_present": item["source_file_present"],
            "enrichment_file_present": item["enrichment_file_present"],
            "historical_task_outcome": old["task_outcome"], "historical_physical_outcome": old["physical_outcome"],
            "historical_source_persona_outcome": old["source_persona_outcome"],
            "historical_report": old.get("historical_report", old.get("source_table_path")),
            "historical_evidence": old.get("historical_evidence", old.get("evidence_path")),
            "historical_astra_status": old.get("historical_astra_status", old.get("astra_status")),
            "contributor_environment_status": old.get("contributor_environment_status"),
            "raw_api_evidence_status": old.get("raw_api_evidence_status", "Not re-audited by this release builder"),
            "validation_evidence": proof.get("proof_path") if proof else None,
            "validation_evidence_sha256": sha(root / proof["proof_path"]) if proof else None,
            "validation_scope": proof.get("scope") if proof else "No local environment validation",
            "repair_evidence": str(tool_report.relative_to(root)) if tool_detail else None,
            "new_model_calls": 0, "new_model_evaluation_trials": 0}
        rows.append(row)
    if len(rows) != 700 or {r["clip_id"] for r in rows} != set(range(1, 701)):
        raise ValueError("Release must account for every source exactly once")
    groups = {"task_ready": [r for r in rows if r["task_ready"]],
              "source_persona_ready": [r for r in rows if r["source_persona_ready"]],
              "filtered": [r for r in rows if r["release_status"] == FILTERED],
              "pending": [r for r in rows if r["release_status"] == PENDING]}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sample_readiness.csv", rows)
    summaries = []
    for dataset in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == dataset]
        summaries.append({"dataset": dataset, "total_source_samples": len(subset),
            "verified_task_ready": sum(r["task_ready"] for r in subset),
            "source_persona_ready": sum(r["source_persona_ready"] for r in subset),
            "pending_verification": sum(r["release_status"] == PENDING for r in subset),
            "filtered_unavailable": sum(r["release_status"] == FILTERED for r in subset)})
    write_csv(output / "dataset_summary.csv", summaries)
    source_inputs = {p: sha(root / p) for p in (BASELINE, LIXIN, B07, "motion_player/index.json")}
    for dataset in {r["dataset"] for r in rows}:
        p = f"manifests/{dataset}.json"; source_inputs[p] = sha(root / p)
    release = {"schema": SCHEMA, "source_count": 700, "counts": {k: len(v) for k, v in groups.items()},
        "builder_sha256": sha(root / "scripts/build_v2d_release.py"),
        "source_ledger_sha256": original_sha, "input_sha256": source_inputs,
        "source_ledger_unchanged": sha(root / "motion_player/index.json") == original_sha,
        "selection_policy": "Environment availability and bound control evidence only; model PASS/FAIL never controls inclusion",
        "task_scope": "Source-conditioned registered G1 tasks under per-case declared fixture/controller scope; no claim of original-human motion fidelity or source scene reconstruction",
        "source_persona_scope": "Separate stricter subset; identity metadata and an authored A/B preference alone do not qualify",
        "new_api_calls": 0, "new_model_evaluation_trials": 0,
        "release_builder_physics_runs": 0,
        "diagnostic_simulation_scope": "Separate auxiliary controls and recorded-action replays may have run; see per-validation and repair evidence. They are not new model evaluation trials.",
        "reference_installation_staging_root": str(staging),
        "rows": rows}
    dump(output / "release.json", release)
    for name, selected in groups.items():
        dump(root / f"manifests/v2d_release/{name}.json", {"schema": SCHEMA,
            "subset": name, "source_count": 700, "sample_count": len(selected),
            "source_ledger_sha256": original_sha, "samples": selected})
    for name in ("task_ready", "source_persona_ready"):
        dump(root / f"configs/persona_run/v2d_{name}.json", {
            "defaults": {"backend": "codex", "model": "gpt-6-astra", "reasoning_effort": "medium", "embodiment": "g1"},
            "cases": [release_case(r) for r in groups[name]]})
    lines = ["# V2D runnable release — 2026-11-12", "",
        "All 700 source IDs and seven original 100-sample manifests remain unchanged. This release filters the execution queue, not the source data or measured model failures.", "",
        "| Dataset | Sources | Task ready | Source-persona ready | Pending validation | Filtered unavailable |",
        "|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['dataset']} | {s['total_source_samples']} | {s['verified_task_ready']} | {s['source_persona_ready']} | {s['pending_verification']} | {s['filtered_unavailable']} |")
    lines += ["", "`VERIFIED_TASK_READY` requires source preparation, complete required G1 assets and source-bound positive/negative environment controls. Contact evidence includes a fresh active USD composition check and archived scripted physical controls rescored against unchanged criteria; it is not a new model rollout. Shared native-family controls, where used, validate the documented controller/fixture, not separate model successes or source-motion fidelity. Read each validation JSON for exact scope and hashes.", "",
        "`FILTERED_UNAVAILABLE` means required inputs/controller/assets are unavailable for this installation and selected full-G1 route. It does not mean the original human recording is corrupt. `PENDING_VERIFICATION` means the interface may exist but sufficient compatible execution evidence has not been checked. Neither group enters the default runnable queue.", "",
        "Astra task failures do not make a valid scene unusable. In particular, 603 stays eligible when its environment controls pass, while its actual API task failure is retained. Historical contributor PASS reports remain separate from current validation.", "",
        f"Source-persona selection contains {len(groups['source_persona_ready'])} executable frozen independent-support consistency proxy case(s). It does not validate identity recognition or persistent style. Authored A/B preferences are not dataset labels; historical source extraction/calibration has not been rerun. A shared scripted physics control and numerical scorer counterfactuals validate the connected checker; they are not new model/persona trials. An empty source-persona queue intentionally launches nothing.", "",
        "PR75 adds 25 source-bound sign contracts (21 reported Astra task passes, four not run). Raw owner-local physics/inference bundles are still required for independent validation. PR73 reports two task-only environment acceptances, but their private dependency installations are not supplied by the report itself.", "",
        "The 196/603 API smoke retains committed native result/action/usage snapshots. Its ignored raw run directories were removed during sparse checkout reapplication; this release does not claim those raw traces/receipts were re-audited. Archived contact control traces in the tracked release are separate retained evidence.", "",
        "## Reproduce", "", "```bash", "# Use the configured Isaac Python for pxr/numpy; this launches no simulator or API.",
        "python scripts/build_v2d_release.py --staging-root /path/to/source-data --runtime-root /path/to/runtime --validate-contact",
        "# Run only the checked subset through the existing pipeline (inference is explicit):",
        "bash scripts/persona_run/batch.sh --cases configs/persona_run/v2d_task_ready.json --source-config configs/persona_run/v2d_task_ready.json --prepare-only --output-root outputs/release_prepare",
        "```", "", "[All 700 rows](sample_readiness.csv) · [Dataset counts](dataset_summary.csv) · [Manifest and provenance](release.json)", ""]
    (output / "README.md").write_text("\n".join(lines))
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--staging-root", type=Path, default=os.environ.get("PRB_DATA_ROOT", ROOT))
    parser.add_argument("--runtime-root", type=Path, default=os.environ.get("PRB_RUNTIME_ROOT", ROOT))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-contact", action="store_true")
    args = parser.parse_args()
    root, staging, runtime = args.root.resolve(), args.staging_root.resolve(), args.runtime_root.resolve()
    output = (args.output or root / REPORT).resolve()
    if args.validate_contact:
        validate_contact(root, staging, runtime, output, Path(sys.executable))
    result = build(root, staging, output)
    print(json.dumps({"source_count": result["source_count"], "counts": result["counts"], "output": str(output)}))


if __name__ == "__main__":
    main()
