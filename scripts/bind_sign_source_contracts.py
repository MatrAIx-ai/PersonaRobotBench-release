"""Audit and bind additional released sign sources to unchanged native contracts.

Default is a read-only plan. --write creates new contracts and provenance reports;
existing differing files are never overwritten. This performs no media inspection,
motion generation, calibration, controls, simulation or model calls.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_bridge import v2d_registry as registry

GENERATOR = "scripts/bind_sign_source_contracts.py"
REPORT_DIR = Path("reports/v2d_blocked_repair_20261113")
RETENTION = Path("manifests/v2d_release/criterion_retention.json")
# Explicitly reviewed original templates, never derivatives generated here.
TEMPLATES = {
    ("autsl", "hungry", None): "configs/tasks/autsl_hungry_humanoid_v1_clip205.json",
    ("autsl", "enjoy_your_meal", None): "configs/tasks/autsl_enjoy_your_meal_humanoid_v1_clip207.json",
    ("autsl", "heavy", None): "configs/tasks/autsl_heavy_humanoid_v1_clip213.json",
    ("autsl", "brother", None): "configs/tasks/autsl_brother_humanoid_v1_clip229.json",
    ("autsl", "cry", None): "configs/tasks/autsl_cry_humanoid_v1_clip216.json",
    ("autsl", "family", None): "configs/tasks/autsl_family_humanoid_v1_clip277.json",
    ("wlasl", "who", 0): "configs/tasks/wlasl_who_humanoid_v1.json",
}
# Reviewed task-design exposure, including calibration examples. These are not
# inferred from all numbers in prose (which also names unviewed query IDs).
DESIGN_EXPOSURE = {
    ("autsl", "hungry"): (225, 246),
    ("autsl", "enjoy_your_meal"): (227, 208, 247, 268),
    ("autsl", "heavy"): (233, 253, 293),
    ("autsl", "brother"): (209, 249, 269, 289),
    ("autsl", "cry"): (235, 255, 275, 295),
    ("autsl", "family"): (237, 217),
    ("wlasl", "computer"): (313, 314, 315, 316, 317),
    ("wlasl", "before"): (321, 322, 323, 324),
    ("wlasl", "thin"): (345, 346, 347, 348, 349, 350, 351),
    ("wlasl", "hot"): (364, 365),
    ("wlasl", "many"): (367, 368),
    ("wlasl", "mother"): (370, 371),
    ("wlasl", "what"): (378,),
    ("wlasl", "bed"): (386, 387, 388, 389),
    ("wlasl", "bowling"): (393, 394),
    ("wlasl", "family"): (396,),
    ("wlasl", "graduate"): (397, 398, 399, 400),
    ("wlasl", "who"): (328, 329),
}
METADATA_CONFLICTS = {
    318: "Official annotation says computer/variation 2, but the archived source URL names Republic of Congo. Requires source-label/media reconciliation before contract binding."
}
IMMUTABLE_FIELDS = (
    "version", "family", "form", "scope", "scene", "hands", "hand_contact",
    "criteria", "semantic_definition", "threshold_provenance", "control_placement",
    "controls_required", "execution_contract", "persona", "excluded_policy_inputs",
    "wrong_location_site", "stroke_sites",
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value, indent=2):
    return (json.dumps(value, indent=indent, ensure_ascii=False, allow_nan=False) + "\n").encode()


def identity(entry, source):
    return registry._condition(entry, source)


def family_key(condition):
    return tuple(condition[key] for key in ("dataset", "semantic_action", "variation_id"))


def support_history(manifest, condition):
    """Released same-user, other-gloss training examples; never the query."""
    result = []
    for source in manifest:
        provenance = source["provenance"]
        metadata = provenance.get("source_record", {})
        split = source.get("split", metadata.get("split"))
        if (str(source["user_id"]) != condition["user_id"] or source["action"] == condition["semantic_action"]
                or str(source["sample_id"]) == condition["sample_id"] or split != "train"):
            continue
        item = dict(sample_id=str(source["sample_id"]), semantic_action=source["action"],
                    signer_id=str(source["user_id"]), split=split)
        if condition["dataset"] == "autsl":
            item.update(class_id=provenance["class_id"], video_sha256=provenance["sha256"])
        else:
            item.update(variation_id=metadata["variation_id"], video_sha256=provenance["video_sha256"])
        result.append(item)
    if not result or len({r["sample_id"] for r in result}) != len(result):
        raise ValueError("Missing or ambiguous independent same-user support")
    return result


def persona_applicability(root, entry, source, retained):
    """Preserve old source-persona criteria as pending, without transferring them."""
    references = retained["source_persona_criteria"]
    records = []
    for relative in sorted({p for ref in references for p in ref.get("paths", [])}):
        value = read(root / relative)
        binding = value.get("binding", {})
        if (value.get("status") != "FROZEN" or not value.get("constraints")
                or binding.get("query_id") != str(entry["sample_id"])
                or binding.get("user_id") != str(entry["user_id"])
                or binding.get("source_dataset") != entry["dataset"]
                or binding.get("source_record_sha256") != registry.json_hash(source)):
            raise ValueError("Retained source-persona criterion is not frozen and exact-source bound")
        records.append(dict(path=relative, sha256=sha(root / relative), status=value["status"],
                            binding=binding, constraint_count=len(value["constraints"])))
    if references and not records:
        raise ValueError("Retained persona references lack readable frozen criteria")
    legacy = root / f"reports/v2d_tasks/interface_snapshots/20261106/clip_{entry['number']}/criteria.json"
    if not records:
        value = read(legacy)
        if value.get("constraints") or value.get("status") == "FROZEN":
            raise ValueError("An available frozen legacy criterion must not be silently dropped")
        if value.get("binding", {}).get("query_id") != str(entry["sample_id"]):
            raise ValueError("Legacy persona record belongs to another query")
        if retained["evaluation_track"] != "TASK_ONLY":
            raise ValueError("Non-task-only release has no retained source-persona criterion")
        records.append(dict(path=str(legacy.relative_to(root)), sha256=sha(legacy),
                            status=value["status"], constraint_count=0, reason=value.get("reason")))
    return dict(status="FROZEN_PENDING_ADAPTER" if references else "N/A",
                evaluation_track=retained["evaluation_track"],
                retained_for_evaluation=retained["retained_for_evaluation"],
                retained_source_persona_criteria=copy.deepcopy(references), evidence=records,
                current_native_sign_persona_scorer_available=False,
                frozen_criterion_dropped=False,
                scope="Task binding only. Existing persona criteria retain their original scene/neutral trace and remain pending a compatible scorer." if references
                      else "No admissible source-persona criterion for this exact source; task-only availability, persona N/A.")


def audit(root=ROOT):
    root = Path(root).resolve()
    entries = [e for e in read(root / "motion_player/index.json")["samples"] if e["dataset"] in registry.SIGN_DATASETS]
    manifests = {dataset: read(root / f"manifests/{dataset}.json")["samples"] for dataset in registry.SIGN_DATASETS}
    sources = {dataset: {str(s["sample_id"]): s for s in rows} for dataset, rows in manifests.items()}
    retained = {row["clip_id"]: row for row in read(root / RETENTION)["samples"]}
    by_clip = {row["number"]: row for row in entries}
    existing, by_family = set(), {}
    for dataset in registry.SIGN_DATASETS:
        for path in sorted((root / "configs/tasks").glob(dataset + "_*humanoid*.json")):
            value = read(path)
            condition = value.get("source_condition")
            if not registry.valid_sign_contract(value, condition, root):
                continue
            if value.get("source_binding_derivation", {}).get("generator") == GENERATOR:
                continue
            existing.add(registry.json_hash(condition))
            by_family.setdefault(family_key(condition), []).append(str(path.relative_to(root)))
    decisions = []
    for entry in sorted(entries, key=lambda e: e["number"]):
        source = sources[entry["dataset"]][str(entry["sample_id"])]
        condition = identity(entry, source)
        if registry.json_hash(condition) in existing:
            continue
        key = family_key(condition)
        candidates = by_family.get(key, [])
        decision = dict(clip_id=entry["number"], source_condition=condition,
                        source_record_sha256=registry.json_hash(source),
                        retained_evaluation_track=retained[entry["number"]]["evaluation_track"],
                        template_candidates=candidates, status="SKIPPED")
        exposed = DESIGN_EXPOSURE.get(key[:2], ())
        if entry["number"] in METADATA_CONFLICTS:
            decision.update(reason="SOURCE_METADATA_CONFLICT", detail=METADATA_CONFLICTS[entry["number"]],
                            source_url=source["provenance"]["source_url"])
        elif not candidates:
            decision.update(reason="NO_NATIVE_LANGUAGE_GLOSS_VARIATION_TEMPLATE")
        elif entry["number"] in exposed:
            decision.update(reason="CALIBRATION_OR_TASK_DESIGN_EXPOSED_QUERY", design_exposure_clip_ids=list(exposed))
        elif key not in TEMPLATES:
            decision.update(reason="NO_REVIEWED_INDEPENDENT_TEMPLATE")
        else:
            relative = TEMPLATES[key]
            template = read(root / relative)
            calibration = template["calibration"]
            if family_key(template["source_condition"]) != key or relative not in candidates:
                raise ValueError("Reviewed template language/gloss/variation differs")
            calibration_entry = by_clip[calibration["clip_id"]]
            calibration_source = sources[calibration_entry["dataset"]][str(calibration_entry["sample_id"])]
            calibration_condition = identity(calibration_entry, calibration_source)
            if (family_key(calibration_condition) != key
                    or calibration_condition["sample_id"] != calibration["sample_id"]
                    or calibration_condition["user_id"] != str(calibration["signer_id"])):
                raise ValueError("Calibration identity/language/gloss/variation differs from the released record")
            if (calibration["sample_id"] == condition["sample_id"]
                    or str(calibration["signer_id"]) == condition["user_id"]):
                decision.update(reason="CALIBRATION_SAME_QUERY_OR_USER", calibration=calibration)
            else:
                applicability = persona_applicability(root, entry, source, retained[entry["number"]])
                decision.update(status="ELIGIBLE", reason="UNCHANGED_INDEPENDENT_NATIVE_TASK_CONTRACT",
                    template=relative, template_sha256=sha(root / relative),
                    design_exposure_clip_ids=list(exposed), source_persona_applicability=applicability,
                    support_count=len(support_history(manifests[entry["dataset"]], condition)))
        decisions.append(decision)
    return decisions, manifests


def derive(decision, manifests, root=ROOT):
    root = Path(root).resolve()
    condition, clip = decision["source_condition"], decision["clip_id"]
    template_path = root / decision["template"]
    template = read(template_path)
    contract = copy.deepcopy(template)
    historical_path = root / template["calibration"]["report"]
    historical = read(historical_path)
    if historical["contract_sha256"] != sha(template_path):
        raise ValueError("Historical calibration no longer attests its exact original template")
    if any(str(v).startswith(("NOT_MET", "NOT_VERIFIABLE")) for v in historical["criteria_status"].values()):
        raise ValueError("Original calibration contains an unmet or unverifiable required criterion")
    output = Path("configs/tasks") / f"{template['version']}_clip{clip}.json"
    report_path = REPORT_DIR / f"sign_binding_clip{clip}.json"
    contract["source_condition"] = condition
    contract["user_history"] = support_history(manifests[condition["dataset"]], condition)
    contract["calibration"]["report"] = str(report_path)
    applicability = copy.deepcopy(decision["source_persona_applicability"])
    contract["source_persona_applicability"] = applicability
    if applicability["status"] == "FROZEN_PENDING_ADAPTER":
        contract["source_persona_evaluation"] = "PENDING_SOURCE_PERSONA_ADAPTER"
        contract["source_persona_status"] = (
            "An exact-source frozen persona criterion exists and is retained in source_persona_applicability. "
            "It belongs to its original scene/neutral trace; this native sign adapter has no compatible persona scorer. "
            "Task-only execution may be measured, but source-persona evaluation remains pending, not N/A or PASS.")
    else:
        contract["source_persona_evaluation"] = "N/A"
    # WHO's original selection was described as the whole release. Preserve that
    # historical statement verbatim in provenance, but correct the new description.
    if key_for_who(condition):
        contract["design_exposure"] = (
            "The original WHO contract design viewed source frames of clips 328 and 329; neither added source was "
            "included in that declared task-design exposure. The complete current release also includes WHO clips "
            "327 and 330. This binding extension inspected no new query media or motion. Historical generic "
            "retarget/style processing is not represented as unseen data or independent task calibration.")
    contract["source_binding_derivation"] = dict(
        generator=GENERATOR, kind="exact_source_binding_of_unchanged_native_component_contract",
        template_contract=decision["template"], template_contract_sha256=sha(template_path),
        historical_calibration_report=str(historical_path.relative_to(root)),
        historical_calibration_report_sha256=sha(historical_path),
        template_design_exposure=template.get("design_exposure"),
        evidence_report=str(report_path),
        note="No new query media or motion inspected. Semantic/numeric criteria, scene and control definitions are inherited unchanged. Same-user cross-sign training support is rebuilt from the released manifest. Historical calibration/control evidence is not a new run. Source-persona applicability is separate from task availability.")
    for field in IMMUTABLE_FIELDS:
        if contract.get(field) != template.get(field):
            raise ValueError("Source binding changed immutable task field: " + field)
    body = encoded(contract, indent=1)
    report = dict(schema="sign_source_binding.v1", status="SOURCE_BOUND_NOT_EXECUTED", clip_id=clip,
        source_condition=condition, source_record_sha256=decision["source_record_sha256"],
        contract_path=str(output), contract_version=contract["version"], contract_sha256=hashlib.sha256(body).hexdigest(),
        query_sample_id=condition["sample_id"], heldout_query_read=False,
        query_exposure_scope="No new query inspection during this binding extension; original task-design exposure is listed separately. Historical generic retarget processing is not claimed absent.",
        template_contract=decision["template"], template_contract_sha256=sha(template_path),
        calibration_evidence=dict(path=str(historical_path.relative_to(root)), sha256=sha(historical_path),
            query_sample_id=historical["query_sample_id"], contract_sha256=historical["contract_sha256"],
            reuse_basis="Identical criteria/scene/calibration sample; inherited measurements, no new calibration run."),
        calibration_sample=historical["calibration_sample"], criteria_status=historical["criteria_status"],
        criteria_sha256=registry.json_hash(contract["criteria"]),
        user_history_sha256=registry.json_hash(contract["user_history"]), support_count=len(contract["user_history"]),
        design_exposure_clip_ids=decision["design_exposure_clip_ids"],
        source_persona_applicability=applicability,
        controls=dict(required=contract["controls_required"], new_control_runs=0,
            historical_report="reports/autsl_sign/repair_autsl_signs_v1.md" if condition["dataset"] == "autsl" else "reports/wlasl_sign_smoke/b04_phase1_v1.md",
            scope="Existing template-family control evidence only; no new execution or source-specific PASS is claimed."),
        new_model_calls=0, new_simulations=0, new_calibration_runs=0, source_motion_modified=False,
        scope="Task contract source binding only; current runtime/preflight and any pending persona adaptation remain separate.")
    return output, body, report_path, encoded(report)


def key_for_who(condition):
    return family_key(condition) == ("wlasl", "who", 0)


def unchanged_or_absent(path, body):
    if path.exists() and path.read_bytes() != body:
        raise ValueError("Refusing to overwrite differing existing artifact: " + str(path))


def build(root=ROOT, *, write=False):
    root = Path(root).resolve()
    decisions, manifests = audit(root)
    outputs = []
    for decision in decisions:
        if decision["status"] != "ELIGIBLE":
            continue
        contract, body, report, report_body = derive(decision, manifests, root)
        for relative, payload in ((contract, body), (report, report_body)):
            unchanged_or_absent(root / relative, payload)
            outputs.append((relative, payload))
        decision.update(status="GENERATED" if write or (root / contract).exists() else "ELIGIBLE",
                        contract=str(contract), binding_evidence=str(report),
                        task_adapter_status="SOURCE_BOUND_REQUIRES_PREFLIGHT",
                        source_persona_status=decision["source_persona_applicability"]["status"])
    summary = dict(schema="sign_source_binding_expansion.v1", generator=GENERATOR,
        baseline="08cd3cb0e: includes proven AUTSL 215 binding; original 81 missing AUTSL reduced to 80 before this expansion",
        original_missing_source_count=len(decisions),
        missing_by_dataset=dict(Counter(d["source_condition"]["dataset"] for d in decisions)),
        decision_counts=dict(Counter(d["status"] for d in decisions)),
        skip_reasons=dict(Counter(d["reason"] for d in decisions if d["status"] == "SKIPPED")),
        generated_clip_ids=[d["clip_id"] for d in decisions if d["status"] == "GENERATED"],
        task_only_available_clip_ids=[d["clip_id"] for d in decisions if d.get("source_persona_status") == "N/A"],
        persona_pending_clip_ids=[d["clip_id"] for d in decisions if d.get("source_persona_status") == "FROZEN_PENDING_ADAPTER"],
        repair_experience=[
            "Exact-source registration can reuse unchanged independently calibrated native semantics; a shared gloss alone is insufficient.",
            "Exclude calibration/design-exposed queries, same-calibration-user candidates, variation mismatches and conflicting source metadata.",
            "Preserve original query/user identities and rebuild same-user, other-gloss train-only support from released manifests.",
            "Bind inherited calibration provenance to the new contract hash without fabricating fresh controls or calibration.",
            "Keep frozen persona criteria and their hashes pending a compatible adapter; task availability does not imply persona applicability.",
            "Original criteria, scene, thresholds and motion remain unchanged. Fresh measured task success requires a separate recorded execution."],
        new_model_calls=0, new_simulations=0, source_motion_modified=False, decisions=decisions)
    report_path = REPORT_DIR / "sign_binding_decisions.json"
    report_body = encoded(summary)
    if write:
        unchanged_or_absent(root / report_path, report_body)
        for relative, payload in [*outputs, (report_path, report_body)]:
            path = root / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(payload)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create audited new artifacts; existing bytes must match")
    args = parser.parse_args()
    report = build(write=args.write)
    print(json.dumps({key: value for key, value in report.items() if key not in ("decisions", "repair_experience")}, indent=2))


if __name__ == "__main__":
    main()
