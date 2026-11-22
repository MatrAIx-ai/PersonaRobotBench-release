"""Read-only inventory of all released V2D identities and current adapters.

Registration, local file presence, historical outcomes and fresh execution are
different facts. This module never imports a simulator, builds a motion package,
calls a model, or treats an archived PASS as a new result.
"""
from __future__ import annotations

from collections import Counter
import ast
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEDGER = "motion_player/index.json"
HISTORICAL_LEDGER = "reports/v2d_tasks/team_audit_20261108/sample_readiness.csv"
DATASETS = {"gait3d", "actionsense", "autsl", "wlasl", "arctic", "epic_kitchens", "ntu120"}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def source_rows(root=ROOT, *, require_full=True):
    rows = read(Path(root) / LEDGER)["samples"]
    ids = [r["number"] for r in rows]
    keys = [(r["dataset"], str(r["sample_id"])) for r in rows]
    if (any(type(n) is not int or n <= 0 for n in ids)
            or len(set(ids)) != len(ids) or len(set(keys)) != len(keys)):
        raise ValueError("Source ledger has duplicate or invalid clip/source identities")
    if require_full and (len(rows) != 700 or Counter(r["dataset"] for r in rows) != Counter({d: 100 for d in DATASETS})):
        raise ValueError("Whole V2D requires exactly 700 unique sources, 100 per released dataset")
    return sorted(rows, key=lambda r: r["number"])


# Released sign datasets with native G1 sign contracts (configs/tasks/<dataset>_*humanoid*.json). AUTSL releases no variation
# index, so its complete condition carries variation_id None.
SIGN_DATASETS = ("wlasl", "autsl")


def _condition(entry, source):
    provenance = source.get("provenance", {})
    record = provenance.get("source_record", {}) if isinstance(provenance, dict) else {}
    return dict(dataset=entry["dataset"], sample_id=str(entry["sample_id"]),
        user_id=str(entry["user_id"]), semantic_action=entry["action"],
        variation_id=record.get("variation_id") if isinstance(record, dict) else None)


@lru_cache(maxsize=8)
def _sign_families(path, modified_ns):
    tree = ast.parse(Path(path).read_text())
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CONTACT_FAMILIES" for t in node.targets))


def valid_sign_contract(value, condition, root=ROOT):
    required = {"version", "scope", "criteria", "semantic_definition", "execution_contract",
                "user_history", "history_usage", "source_persona_status"}
    if (not isinstance(value, dict) or not isinstance(condition, dict)
            or condition.get("dataset") not in SIGN_DATASETS or value.get("source_condition") != condition
            or not required <= value.keys()
            or value.get("persona") != dict(id=None, explicit_persona={}, status="NOT_VALIDATED")):
        return False
    path = Path(root) / "scripts/components_sign_humanoid.py"
    family = value.get("family")
    if value.get('native_adapter') is not None:
        from .v2d_sign_dispatch import adapter
        try:
            return adapter(value, root) is not None
        except (ValueError, OSError, KeyError, TypeError):
            return False
    return condition.get("semantic_action") == "yes" if family is None else family in _sign_families(str(path), path.stat().st_mtime_ns)


def sign_asset_reasons(root=ROOT):
    assets = Path(root) / "examples/real_human/signing_humanoid_cohort38/shared/assets"
    hand = Path(os.environ.get("PERSONA_SHARPA_USD", assets / "25_right_sharpa_wave.usda")).expanduser()
    return ["Missing signing embodiment asset: " + str(path) for path in
            (hand, assets / "00_g1_29dof_rev_1_0.usda") if not path.is_file()]


def sign_contracts(root=ROOT):
    """Index explicit contracts by complete identity, never by gloss alone."""
    found = {}
    for path in sorted(p for dataset in SIGN_DATASETS for p in (Path(root) / "configs/tasks").glob(dataset + "_*humanoid*.json")):
        try:
            value = read(path)
            condition = value.get("source_condition")
            if not valid_sign_contract(value, condition, root):
                continue
        except (OSError, ValueError, TypeError, AttributeError):
            # A broken contract cannot erase unrelated IDs from the inventory.
            continue
        key = json_hash(condition)
        found.setdefault(key, []).append(path)
    return found


def choose_sign_contract(entry, source, contracts):
    matches = contracts.get(json_hash(_condition(entry, source)), [])
    # Version ordering is explicit and independent of historical trial results.
    # Prefer the greatest declared numeric version, then a stable filename.
    import re
    def rank(path):
        version = read(path).get("version", "")
        numbers = re.findall(r"(?:^|_)v(\d+)", version)
        return (int(numbers[-1]) if numbers else 0, path.name)
    return max(matches, key=rank) if matches else None


def matching_criteria(entry, source, root=ROOT, *, candidate_paths=None):
    """Only select frozen, scene-bound contact criteria for the exact source.

    The native adapter repeats full support/handoff validation before use. A
    placeholder, another person's rule, or an incompatible scene is not used.
    """
    root = Path(root)
    binding = dict(source_dataset=entry["dataset"], query_id=str(entry["sample_id"]),
        user_id=str(entry["user_id"]), source_subject_id=str(source.get("source_subject_id", source["user_id"])),
        source_record_sha256=json_hash(source))
    release_path = root / "motion_player/interaction/release_index.json"
    if not release_path.is_file():
        return None
    scene_row = next((r for r in read(release_path)["rows"] if r["number"] == entry["number"]), None)
    if scene_row is None:
        return None
    scene = root / scene_row["scene"]
    if not all((scene / n).is_file() for n in ("initial.usda", "scene.json")):
        return None
    candidates = candidate_paths if candidate_paths is not None else sorted(
        (root / "reports/v2d_tasks/interface_snapshots").glob(
            f"*/clip_{entry['number']}/criteria.json"), reverse=True)
    for path in candidates:
        try:
            c = read(path)
            if (c.get("schema") != "v2d_persona_criteria.v2" or c.get("status") != "FROZEN"
                    or c.get("binding") != binding or c.get("handoff_sha256") or not c.get("constraints")):
                continue
            for rule in c["constraints"]:
                evidence = rule.get("evidence", [])
                if (rule.get("timing") != "whole episode" or rule.get("side") not in ("left", "right")
                        or len(evidence) < 2 or len({e["sample_id"] for e in evidence}) != len(evidence)
                        or any(e["sample_id"] == binding["query_id"] or e["action"] == entry["action"] for e in evidence)
                        or not (0 < rule["neutral_value"] and rule["minimum"] <= rule["maximum"])):
                    raise ValueError("Incompatible support criterion")
            audit = read(path.parent / "final_evidence_audit.json")
            if (audit.get("clip") != entry["number"] or audit.get("scene_sha256") != file_hash(scene / "initial.usda")
                    or audit.get("scene_json_sha256") != file_hash(scene / "scene.json")):
                continue
            return path
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def native_candidates(entry):
    dataset, number = entry["dataset"], entry["number"]
    if dataset == "gait3d":
        return ["scripts/components_gait_run.py"] if 49 <= number <= 98 else ["scripts/v2d_r2_walking_run.py"]
    if dataset == "arctic":
        return ["scripts/arctic_g1_astra_run.py", "scripts/arctic_astra_run.py"]
    if dataset == "ntu120" and (637 <= number <= 672 or 697 <= number <= 700):
        return ["scripts/v2d_g1_gesture_run.py"]
    if dataset == "autsl":
        return ["scripts/components_sign_humanoid_run.py"]
    return []


def load_inventory(root=ROOT, *, staging_root=None, require_full=True):
    """Return all IDs, preserving concrete unresolved prerequisites per row."""
    root = Path(root).resolve()
    staging = Path(staging_root or root).resolve()
    entries = source_rows(root, require_full=require_full)
    manifests, failures = {}, {}
    for dataset in sorted({e["dataset"] for e in entries}):
        try:
            values = read(root / f"manifests/{dataset}.json")["samples"]
            manifests[dataset] = {str(s["sample_id"]): s for s in values}
            if len(manifests[dataset]) != len(values):
                raise ValueError("Duplicate source sample in manifest")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            manifests.pop(dataset, None)
            failures[dataset] = f"Source manifest unavailable: {type(exc).__name__}: {exc}"
    history = {}
    historic = root / HISTORICAL_LEDGER
    if historic.is_file():
        with historic.open(newline="") as stream:
            history = {int(r["clip_id"]): r for r in csv.DictReader(stream)}
    from .v2d_run import CONTACT_IDS
    from .v2d_components_run import ROUTES
    from .v2d_native_run import native_family, prerequisites
    from .v2d_gait_run import registered_ids as gait_ids, prerequisites as gait_prerequisites
    gait_sources = frozenset(gait_ids(root))
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_component_astra import COMPONENTS
    contracts = sign_contracts(root)
    native_checks = {}
    inventory = []
    for entry in entries:
        n, dataset = entry["number"], entry["dataset"]
        source = manifests.get(dataset, {}).get(str(entry["sample_id"]))
        old = history.get(n, {})
        row = dict(clip_id=n, dataset=dataset, sample_id=str(entry["sample_id"]),
            user_id=str(entry["user_id"]), action=entry["action"], batch=old.get("batch"),
            owner=old.get("owner"), source_ledger=LEDGER, source_manifest=f"manifests/{dataset}.json",
            source_record_sha256=json_hash(source) if source else None,
            source_condition=_condition(entry, source) if source else None,
            source_file=source.get("source_file") if source else None,
            source_file_present=False, route=None, native_runner=None,
            native_candidates=native_candidates(entry), contract=None, source_persona_criteria=None,
            recommended_embodiment="g1", registration_status="NEEDS_ADAPTER", preflight_status="BLOCKED",
            unresolved_reasons=[], persona_status="NOT_EVALUATED", task_success=None, persona_success=None,
            valid_executions=0, historical_evidence=old.get("evidence_path") or None,
            historical_status_is_fresh_result=False)
        reasons = row["unresolved_reasons"]
        if source is None:
            reasons.append(failures.get(dataset, "Selected source identity is absent from its manifest"))
        elif str(source.get("user_id")) != row["user_id"] or source.get("action") != row["action"]:
            reasons.append("Source manifest user/action does not match the numbered source ledger")
        if row["source_file"]:
            row["source_file_present"] = (staging / row["source_file"]).is_file()
        if not row["source_file_present"]:
            reasons.append("Source file unavailable under staging root: " + str(row["source_file"]))
        enrich = staging / f"data/enrichment100/{dataset}.json"
        row["enrichment_file_present"] = enrich.is_file()
        if not enrich.is_file():
            reasons.append("Source profile enrichment unavailable: " + str(enrich))
        if n in CONTACT_IDS:
            row.update(route="contact", native_runner="scripts/prepare_autonomous_astra.py")
            if source:
                criteria = matching_criteria(entry, source, root)
                row["source_persona_criteria"] = str(criteria.relative_to(root)) if criteria else None
        elif dataset == "ntu120" and n in TENNIS_IDS:
            # The fixed-base G1 tennis swing in its derived reachable scene (persona_bridge/v2d_tennis_run.py). Its contract
            # is not put on the row: the per-case check reads a row contract as a sign contract; the adapter binds its own.
            row.update(route="tennis", native_runner="scripts/v2d_tennis_g1_run.py")
        elif dataset == "ntu120" and n in DRIBBLE_IDS:
            # The fixed-base G1 dribble in its derived scene (persona_bridge/v2d_dribble_run.py); as for tennis, the adapter
            # binds its own contract.
            row.update(route="dribble", native_runner="scripts/v2d_dribble_g1_run.py")
        elif n in COMPONENTS and COMPONENTS[n][0] in ROUTES:
            driver = COMPONENTS[n][0]
            family = ROUTES[driver][0]
            row.update(route="component", native_runner="scripts/" + driver,
                component_family=family, recommended_embodiment="g1" if family == "material" and (
                    "--spread-cross-axis" not in COMPONENTS[n][1]
                    or COMPONENTS[n][0] == "components_spread_clean.py") else "fixture")
            if n in (121, 123):
                row.update(optional_native_runner='scripts/components_food_g1.py',
                    native_opt_in='G1 requires an explicit exact-source qualified --controls-manifest; fixture remains the default')
        elif source and (dataset == "wlasl" or (dataset in SIGN_DATASETS and choose_sign_contract(entry, source, contracts))):
            # WLASL clips without a contract are reported as such; other sign datasets enter this route only where an
            # explicit contract names their exact source, and keep their previous status otherwise.
            contract = choose_sign_contract(entry, source, contracts)
            if contract:
                row.update(route="sign", native_runner="scripts/components_sign_humanoid_run.py",
                    contract=str(contract.relative_to(root)))
                value = read(contract)
                row["persona_status"] = value.get("source_persona_evaluation", "NOT_EVALUATED")
                row["source_persona_applicability"] = value.get("source_persona_applicability")
                row["task_criterion_status"] = "SOURCE_BOUND_NATIVE_CONTRACT"
                reasons.extend(sign_asset_reasons(root))
            else:
                reasons.append("No explicit native sign contract matches this source user/action/variation")
        elif n in gait_sources:
            row.update(route="gait_stepping", native_runner="scripts/components_gait_run.py",
                recommended_embodiment="g1", task_scope="Fixed-pelvis stepping in place; not free walking")
            try:
                row["native_prerequisites"] = gait_prerequisites(n, root=root)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                reasons.append("B10 stepping prerequisites unavailable: " + str(exc))
        elif native_family(entry):
            family = native_family(entry)
            row.update(route=family, native_runner="scripts/v2d_r2_walking_run.py" if family == "walking" else "scripts/v2d_g1_gesture_run.py")
            if family not in native_checks:
                try:
                    native_checks[family] = (prerequisites(family, root=root), None)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    native_checks[family] = (None, str(exc))
            result, failure = native_checks[family]
            if failure:
                reasons.append(failure)
            else:
                row["native_prerequisites"] = result
        elif dataset == "arctic":
            row.update(route="arctic", native_runner="scripts/arctic_g1_astra_run.py")
            reasons.append("ARCTIC requires explicit --prepared-scene and --controls-manifest bound to this exact source")
        if row["route"]:
            row["registration_status"] = "REGISTERED_REQUIRES_PREFLIGHT"
            row["preflight_status"] = "BLOCKED" if reasons else "REGISTERED_REQUIRES_PREFLIGHT"
        else:
            reasons.append("No unified source-profile/checker adapter registered for this exact source")
        # Native candidates are discoverability metadata, not readiness evidence.
        row["unresolved_reason"] = "; ".join(reasons) or "Native source/profile, assets, controls and runtime still require per-case preparation"
        inventory.append(row)
    return inventory


def case_inventory(row, case, *, root=ROOT, staging_root=None):
    """Apply a case's explicit source/contract selections to inventory checks."""
    root = Path(root).resolve()
    result = dict(row)
    reasons = [r for r in row["unresolved_reasons"] if not r.startswith((
        "Source file unavailable under staging root:", "Source profile enrichment unavailable:",
        "ARCTIC requires explicit"))]
    staging = Path(case.get("staging_root") or staging_root or root).resolve()
    result["staging_root"] = str(staging)
    result["source_file_present"] = bool(row["source_file"] and (staging / row["source_file"]).is_file())
    result["enrichment_file_present"] = (staging / f"data/enrichment100/{row['dataset']}.json").is_file()
    requested = case.get("embodiment", row["recommended_embodiment"])
    result["requested_embodiment"] = requested
    from .v2d_components_run import qualified_drawer_opt_in, qualified_potato_template_opt_in, qualified_cucumber_template_opt_in, qualified_tap_opt_in, native_tap_anchor, qualified_cupboard_opt_in, qualified_cupboard_close_opt_in, qualified_fridge_close_opt_in
    native_articulated = qualified_drawer_opt_in(row['clip_id'], case.get('controls_manifest'))
    native_template = (qualified_potato_template_opt_in(row['clip_id'], case.get('controls_manifest'))
        or qualified_cucumber_template_opt_in(row['clip_id'], case.get('controls_manifest')))
    native_tap = qualified_tap_opt_in(row['clip_id'], case.get('controls_manifest'))
    native_cupboard = qualified_cupboard_opt_in(row['clip_id'], case.get('controls_manifest'))
    native_cupboard_close = qualified_cupboard_close_opt_in(row['clip_id'],case.get('controls_manifest'))
    native_fridge_close = qualified_fridge_close_opt_in(row['clip_id'],case.get('controls_manifest'))
    native_food = (row['route'] == 'component' or native_template) and case.get('controls_manifest') is not None and not (native_articulated or native_tap or native_cupboard or native_cupboard_close or native_fridge_close)
    if native_tap:
        try:
            sys.path.insert(0, str(ROOT/'scripts'))
            if requested != 'g1' or case.get('implementation', 'current') != 'current':
                raise ValueError('Native tap controls opt-in requires a reviewed own source, G1 and current implementation')
            template=native_tap_anchor(row['clip_id'])
            if template==521:
                from native_tap521_qualification import validate_manifest
            else:
                from native_tap507_qualification import validate_manifest
            path = Path(case['controls_manifest']); path = path if path.is_absolute() else root/path
            source = next(entry for entry in source_rows(root) if entry['number'] == row['clip_id'])
            if row['clip_id']in(507,521):
                proof = validate_manifest(path, source=source)
                scope = proof['scope']
            else:
                if template==521:
                    from native_tap_close_source_equivalence import validate_catalog,verify_anchor_actual
                    verify_anchor_actual(root)
                else:
                    from native_tap_source_equivalence import validate_catalog
                proof=validate_manifest(path);validate_catalog(source,Path(proof['producer']['root']))
                scope = f'Own-source authored fixed-base43DOF G1 with explicit qualified{template} mounted-gate mechanics; no target outcome or source-persona inheritance'
                result.update(source_clip_id=row['clip_id'], mechanics_template_clip_id=template)
            result.update(route='component',registration_status='REGISTERED_REQUIRES_PREFLIGHT',controls_manifest=str(path),
                native_runner=f'scripts/components_tap{row["clip_id"]}_g1_astra.py'if row['clip_id']in(507,521)else('scripts/components_tap_close_template_g1.py'if template==521 else'scripts/components_tap_template_g1.py'),
                task_scope=scope, persona_status='N/A')
            result[f'native_tap{template}_control_status']=proof['status']
            reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            reasons.append(('Native tap521'if native_tap_anchor(row['clip_id'])==521 else'Native tap507')+' qualification unavailable or invalid: '+str(exc))
    elif native_fridge_close:
        try:
            if requested!='g1' or case.get('implementation','current')!='current':raise ValueError('Native fridge closing requires own512 G1/current opt-in')
            from native_fridge512_qualification import validate_manifest,SOURCE,SCOPE
            path=Path(case['controls_manifest']);path=path if path.is_absolute()else root/path
            source=next(s for s in source_rows(root)if s['number']==row['clip_id'])
            if row['clip_id']==512:
                proof=validate_manifest(path,source=source)
                if source!=SOURCE:raise ValueError('Native fridge catalog identity differs')
            else:
                from native_fridge_close_source_equivalence import validate_catalog,verify_anchor_actual,SCOPE
                verify_anchor_actual(root);validate_catalog(source,root);proof=validate_manifest(path)
                result.update(source_clip_id=row['clip_id'],mechanics_template_clip_id=512)
            result.update(route='component',registration_status='REGISTERED_REQUIRES_PREFLIGHT',controls_manifest=str(path),
                native_runner='scripts/components_fridge_close_g1_astra.py'if row['clip_id']==512 else'scripts/components_fridge_close_template_g1.py',task_scope=SCOPE,persona_status='N/A',native_fridge512_control_status=proof['status'])
            reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError,ValueError,KeyError,TypeError,StopIteration,subprocess.SubprocessError)as exc:
            reasons.append('Native512 fridge qualification unavailable or invalid: '+str(exc))
    elif native_cupboard_close:
        try:
            if requested!='g1' or case.get('implementation','current')!='current':raise ValueError('Native closing requires reviewed own-source G1/current opt-in')
            from native_cupboard503_qualification import validate_manifest,SOURCE,SCOPE
            path=Path(case['controls_manifest']);path=path if path.is_absolute()else root/path
            source=next(s for s in source_rows(root)if s['number']==row['clip_id'])
            if row['clip_id']==503:
                proof=validate_manifest(path,source=source);scope=SCOPE
                if source!=SOURCE:raise ValueError('Native closing catalog identity differs')
            else:
                from native_cupboard_close_source_equivalence import validate_catalog,SCOPE
                validate_catalog(source,root);proof=validate_manifest(path);scope=SCOPE
                result.update(source_clip_id=row['clip_id'],mechanics_template_clip_id=503)
            result.update(route='component',registration_status='REGISTERED_REQUIRES_PREFLIGHT',controls_manifest=str(path),
                native_runner='scripts/components_cupboard_close_g1_astra.py'if row['clip_id']==503 else'scripts/components_cupboard_close_template_g1.py',task_scope=scope,persona_status='N/A',native_cupboard503_control_status=proof['status'])
            reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError,ValueError,KeyError,TypeError,StopIteration,subprocess.SubprocessError)as exc:
            reasons.append('Native503 closing qualification unavailable or invalid: '+str(exc))
    elif native_cupboard:
        try:
            sys.path.insert(0, str(ROOT/'scripts'))
            if requested != 'g1' or case.get('implementation', 'current') != 'current':
                raise ValueError('Native cupboard controls opt-in requires a reviewed opening source, G1 and current implementation')
            from native_cupboard501_qualification import validate_manifest
            path=Path(case['controls_manifest']);path=path if path.is_absolute() else root/path
            source=next(entry for entry in source_rows(root) if entry['number']==row['clip_id'])
            if row['clip_id']==501:
                proof=validate_manifest(path,source=source);scope=proof['scope']
            else:
                from native_cupboard_source_equivalence import validate_catalog,SCOPE
                proof=validate_manifest(path);validate_catalog(source,Path(proof['producer']['root']));scope=SCOPE
                result.update(source_clip_id=row['clip_id'],mechanics_template_clip_id=501)
            result.update(route='component',registration_status='REGISTERED_REQUIRES_PREFLIGHT',controls_manifest=str(path),
                native_runner='scripts/components_cupboard_g1_astra.py'if row['clip_id']==501 else'scripts/components_cupboard_template_g1.py',
                task_scope=scope,persona_status='N/A',native_cupboard501_control_status=proof['status'])
            reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError,ValueError,TypeError,KeyError,StopIteration,subprocess.SubprocessError) as exc:
            reasons.append('Native cupboard501 qualification unavailable or invalid: '+str(exc))
    elif native_articulated:
        try:
            sys.path.insert(0, str(ROOT/'scripts'))
            if requested != 'g1' or case.get('implementation', 'current') != 'current':
                raise ValueError('Native drawer controls opt-in requires an explicitly reviewed source, G1 and current implementation')
            from native_articulated505_qualification import validate_manifest
            path = Path(case['controls_manifest'])
            path = path if path.is_absolute() else root/path
            source = next(entry for entry in source_rows(root) if entry['number'] == row['clip_id'])
            proof = validate_manifest(path, source=source if row['clip_id']==505 else None)
            if row['clip_id'] != 505:
                from native_articulated_source_equivalence import validate_target
                target = validate_target(proof, source, root)
            result.update(route='component', registration_status='REGISTERED_REQUIRES_PREFLIGHT',controls_manifest=str(path),
                native_runner='scripts/components_articulated_g1_astra.py' if row['clip_id']==505 else 'scripts/components_articulated_source_astra.py',
                task_scope=proof['scope'] if row['clip_id']==505 else target['scope'], persona_status='N/A', native_articulated_control_status=proof['status'])
            reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            reasons.append('Native drawer505 qualification unavailable or invalid: '+str(exc))
    elif native_food:
        try:
            sys.path.insert(0, str(ROOT/'scripts'))
            from native_food_source_equivalence import SIBLINGS, validate_target
            from native_potato_source_equivalence import SIBLINGS as potato_siblings
            from native_potato_template_equivalence import TARGETS as potato_templates
            from native_cucumber_template_equivalence import TARGETS as cucumber_templates
            if row['clip_id'] not in (121, 123, *SIBLINGS, *potato_siblings, *potato_templates, *cucumber_templates) or requested != 'g1' or case.get('implementation', 'current') != 'current':
                raise ValueError('Native food controls opt-in requires exact clip121, exact clip123 or reviewed food siblings, G1 and current implementation')
            if row['clip_id'] in cucumber_templates:
                from native_food121_qualification import validate_manifest
                from native_cucumber_template_equivalence import validate_target
            elif row['clip_id'] in potato_templates:
                from native_food123_qualification import validate_manifest
                from native_potato_template_equivalence import validate_target
            elif row['clip_id'] in (123, *potato_siblings):
                from native_food123_qualification import validate_manifest
                from native_potato_source_equivalence import validate_target
            else:
                from native_food121_qualification import validate_manifest
            path = Path(case['controls_manifest'])
            path = path if path.is_absolute() else root/path
            source = next(entry for entry in source_rows(root) if entry['number'] == row['clip_id'])
            proof = validate_manifest(path, source=source if row['clip_id'] in (121, 123) else None)
            if row['clip_id'] not in (121, 123):
                validate_target(proof, source)
            result.update(controls_manifest=str(path), native_runner='scripts/components_food_g1.py',
                task_scope=proof['scope'], persona_status='N/A', native_food_control_status=proof['status'])
            if native_template:
                result.update(route='component', registration_status='REGISTERED_REQUIRES_PREFLIGHT',
                    native_runner=('scripts/components_cucumber_template_g1.py' if row['clip_id'] in cucumber_templates
                        else 'scripts/components_potato_template_g1.py'),
                    mechanics_template_clip_id=121 if row['clip_id'] in cucumber_templates else 123)
                reasons=[r for r in reasons if not r.startswith('No unified source-profile/checker adapter registered for this exact source')]
        except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            reasons.append('Native food qualification unavailable or invalid: '+str(exc))
    if row["route"] == "component" and row.get("recommended_embodiment") == "fixture" and requested != "fixture" and not (native_food or native_articulated or native_tap or native_cupboard or native_cupboard_close or native_fridge_close):
        reasons.append(f'Native food{row["clip_id"]} G1 requires explicit qualified --controls-manifest' if row['clip_id'] in (121,123) else
            "Registered component requires a Cartesian fixture; the requested G1 controller is unavailable")
    if row["route"] in ("sign", "walking", "gesture", "gait_stepping") and requested != "g1":
        reasons.append("Registered native route requires the G1 embodiment")
    if row["route"] == "arctic":
        for key in ("prepared_scene", "controls_manifest"):
            value = case.get(key)
            path = Path(value) if value else None
            path = root / path if path and not path.is_absolute() else path
            if path is None:
                reasons.append("ARCTIC requires explicit --" + key.replace("_", "-") + " bound to this exact source")
            elif not (path.is_dir() if key == "prepared_scene" else path.is_file()):
                reasons.append("ARCTIC input is unavailable: " + str(path))
            else:
                result[key] = str(path)
        if case.get("embodiment") == "fixture":
            result["native_runner"] = "scripts/arctic_astra_run.py"
        if result.get("prepared_scene"):
            scene = Path(result["prepared_scene"])
            descriptor = scene / ("scene.json" if case.get("embodiment") == "fixture" else "g1_candidate.json")
            try:
                if read(descriptor).get("number") != row["clip_id"]:
                    reasons.append("ARCTIC prepared scene descriptor belongs to another source clip")
            except (OSError, ValueError, TypeError) as exc:
                reasons.append("ARCTIC prepared scene descriptor is unavailable or invalid: " + str(descriptor))
        from . import v2d_arctic_cycle_run
        if v2d_arctic_cycle_run.opted_in(result.get('controls_manifest')):
            try:
                sys.path.insert(0, str(Path(root) / 'scripts'))
                v2d_arctic_cycle_run.exact_condition(row['clip_id'], case.get('embodiment'),
                    result.get('prepared_scene'), result['controls_manifest'])
                result.update(native_runner='scripts/arctic_g1_cycle_run.py',
                    implementation='native_g1_authored_cycle402_goals_v1',
                    task_scope='Explicit authored auxiliary cycle; original source-use/persona NOT_VALIDATED')
            except (OSError, ValueError, TypeError, KeyError) as exc:
                reasons.append('Authored402 cycle qualification unavailable or invalid: '+str(exc))
    if case.get("profile_handoff"):
        try:
            sys.path.insert(0, str(ROOT / "scripts"))
            from v2d_profile_handoff import load_public_handoff
            path = Path(case["profile_handoff"])
            path = path if path.is_absolute() else root / path
            load_public_handoff(path, row["clip_id"], root)
            result["profile_handoff"] = str(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            reasons.append("Explicit source profile is invalid: " + str(exc))
    else:
        if not result["source_file_present"]:
            reasons.append("Source file unavailable under staging root: " + str(row["source_file"]))
        if not result["enrichment_file_present"]:
            reasons.append("Source profile enrichment unavailable: " + str(staging / f"data/enrichment100/{row['dataset']}.json"))
    try:
        for key in ("contract", "source_persona_criteria"):
            if not case.get(key):
                continue
            path = Path(case[key])
            path = path if path.is_absolute() else root / path
            result[key] = str(path)
            if key == "contract":
                if not valid_sign_contract(read(path), row["source_condition"], root):
                    reasons.append("Explicit contract does not match the complete source condition and a supported native sign checker family")
                else:
                    from .v2d_sign_dispatch import runner_path
                    result.update(route="sign", registration_status="REGISTERED_REQUIRES_PREFLIGHT",
                        native_runner=str(runner_path(read(path), root).relative_to(root)))
                    reasons = [r for r in reasons if not r.startswith((
                        "No explicit native sign contract", "No unified source-profile/checker adapter", "Missing signing embodiment asset:"))]
                    reasons.extend(sign_asset_reasons(root))
            elif row["route"] == "gait_stepping":
                frozen = root / "reports/gait3d_source_persona_rule.json"
                if path.resolve() != frozen.resolve() or not path.is_file() or file_hash(path) != file_hash(frozen):
                    reasons.append("Explicit gait source-persona criterion must select the canonical frozen B10 history rule")
            else:
                entry = next(r for r in source_rows(root) if r["number"] == row["clip_id"])
                source = next(s for s in read(root / row["source_manifest"])["samples"] if str(s["sample_id"]) == row["sample_id"])
                if row["route"] != "contact" or matching_criteria(entry, source, root, candidate_paths=[path]) is None:
                    reasons.append("Explicit source-persona criterion is not frozen, source-matched and scene-matched for this route")
    except (OSError, ValueError, TypeError, KeyError, StopIteration) as exc:
        reasons.append("Selected source/contract validation failed: " + str(exc))
    if all(key in case for key in ("backend", "model", "reasoning_effort")):
        from types import SimpleNamespace
        from .v2d_backend import settings
        try:
            result["provider_configuration"] = settings(SimpleNamespace(**case), require_credentials=False)
        except (ValueError, TypeError) as exc:
            reasons.append("Planner configuration is unsupported: " + str(exc))
    result["unresolved_reasons"] = reasons
    result["preflight_status"] = "BLOCKED" if reasons else "REGISTERED_REQUIRES_PREFLIGHT"
    result["unresolved_reason"] = "; ".join(reasons) or "Native source/profile, assets, controls and runtime still require per-case preparation"
    return result


def resolve_clip(number, *, inventory=None, root=ROOT, staging_root=None):
    rows = inventory if inventory is not None else load_inventory(root, staging_root=staging_root)
    found = next((r for r in rows if r["clip_id"] == number), None)
    if found is None:
        raise ValueError(f"Clip {number} is not in the released V2D source ledger")
    return dict(found)


def write_inventory(output, rows, *, root=ROOT, staging_root=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    value = dict(schema_version="persona_bridge.v2d_inventory.v1", source_ledger=LEDGER,
        source_ledger_sha256=file_hash(Path(root) / LEDGER), source_count=len(rows),
        dataset_counts=dict(Counter(r["dataset"] for r in rows)),
        registration_counts=dict(Counter(r["registration_status"] for r in rows)),
        preflight_counts=dict(Counter(r["preflight_status"] for r in rows)),
        staging_root=str(Path(staging_root or root).resolve()), rows=rows,
        scope="Read-only catalog and file-presence preflight; no model/simulator, no native package preparation, no historical result adoption")
    (output / "inventory.json").write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (output / "inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return value
