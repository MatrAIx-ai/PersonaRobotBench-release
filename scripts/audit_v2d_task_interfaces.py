"""Resolve assigned source IDs without treating inventories as runnable tasks.

CPU only. Actual reset/control/score bindings must come from a task package's
task_interface_spec.json. This audit never manufactures a runner or a PASS.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
B07_IDS = [*range(454, 501), 605, 606, 607]
OPERATIONS = ("setup", "reset", "observe", "act", "terminate", "score", "replay")
RESULT_COLUMNS = (
    "clip_id", "dataset", "owner", "task_package", "interface_status",
    "environment_status", "task_success", "source_persona_success",
    "physical_quality", "astra_status", "criteria_path", "evidence_path",
    "replay_path", "remaining_issue",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def document(root: Path, relative: str, required=True):
    path = root / relative
    if not path.is_file():
        if required:
            raise FileNotFoundError(relative)
        return None, {"path": relative, "available": False}
    raw = path.read_bytes()
    return json.loads(raw), {"path": relative, "available": True, "sha256": sha(raw)}


def inventory_rows(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return value.get("samples", value.get("rows", []))


def package_matches(rows, number):
    return [r for r in rows if r.get("number", r.get("clip_id")) == number]


def safe_relative(root, value):
    path = root / value
    # Package/source code must resolve within this checkout, including symlinks.
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Binding escapes checkout: " + str(value))
    return path


def callable_declared(root: Path, endpoint: str):
    if not isinstance(endpoint, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", endpoint):
        return False
    module, function = endpoint.split(":")
    path = safe_relative(root, module.replace(".", "/") + ".py")
    if not path.is_file():
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function for node in tree.body)


def package_binding(root, number, source, matches):
    candidates = [root / f"motion_player/task_models/candidates/clip_{number}"]
    for row in matches:
        for key in ("scene", "package", "package_root"):
            if isinstance(row.get(key), str):
                candidates.append(safe_relative(root, row[key]))
    for package in dict.fromkeys(candidates):
        path = package / "task_interface_spec.json"
        if not path.is_file():
            continue
        binding = read_json(path)
        identity = binding.get("source_binding", {})
        expected = {"clip_id": number, "dataset": source["dataset"],
                    "sample_id": source["sample_id"], "user_id": source["user_id"]}
        if identity != expected:
            raise ValueError(f"Task package source identity mismatch: {path}")
        runtime_id = binding.get("runtime_task_identifier")
        if not isinstance(runtime_id, str) or ":" not in runtime_id:
            raise ValueError("Runtime task identifier needs an explicit namespace")
        return package, binding, sha(path.read_bytes())
    return None, None, None


def legacy_contact_ids(root):
    """Inspect actual preparation code, not the broad scene inventory."""
    path = root / "scripts/prepare_contact_astra.py"
    if not path.is_file():
        return []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ORDER" for t in node.targets):
            values = ast.literal_eval(node.value)
            if all(type(n) is int for n in values):
                return sorted(set([*values, 119]))
    return []


def external_relay_errors(commands):
    """An external actor needs a broker bound to its output and call budget."""
    execute = commands.get('execute', [])
    if not isinstance(execute, list) or '--mode' not in execute:
        return []
    def option(command, key):
        if not isinstance(command, list) or command.count(key) != 1:
            raise ValueError(key)
        index = command.index(key) + 1
        if index >= len(command) or not isinstance(command[index], str) or command[index].startswith('--'):
            raise ValueError(key)
        return command[index]
    try:
        if option(execute, '--mode') != 'external':
            return []
        relay = commands.get('astra_relay')
        if not isinstance(relay, list) or not relay or any(not isinstance(x, str) for x in relay):
            return ['command:astra_relay']
        if option(relay, '--remote-root') != option(execute, '--output'):
            return ['astra_relay_output_mismatch']
        if int(option(relay, '--max-decisions')) != int(option(execute, '--max-decisions')):
            return ['astra_relay_budget_mismatch']
        codex = option(relay, '--codex')
        if not (Path(codex).is_absolute() or re.match(r'^[A-Za-z]:[\\/]', codex)):
            return ['astra_relay_explicit_cli_path_required']
        option(relay, '--host'); option(relay, '--local-root')
    except (ValueError, TypeError):
        return ['astra_relay_incomplete_command']
    return []


def resolve_one(root, source, manifest, model_matches, release_matches):
    number = source["number"]
    records = [r for r in manifest["samples"] if r["sample_id"] == source["sample_id"]]
    if len(records) != 1 or records[0]["user_id"] != source["user_id"]:
        raise ValueError(f"Source index/manifest identity mismatch for {number}")
    record = records[0]
    if record.get("action") != source.get("action"):
        raise ValueError(f"Source action mismatch for {number}")
    package, spec, digest = package_binding(root, number, source, [*model_matches, *release_matches])
    bindings = (spec or {}).get("bindings", {})
    missing = [op for op in OPERATIONS if not callable_declared(root, bindings.get(op))]
    commands = (spec or {}).get("commands", {})
    missing += ["command:" + op for op in ("setup", "reset", "execute", "score", "replay")
                if not isinstance(commands.get(op), list) or not commands[op]
                or any(not isinstance(x, str) for x in commands[op])]
    missing += external_relay_errors(commands)
    embodiment = (spec or {}).get("embodiment", {})
    if embodiment.get("robot") != "Unitree G1" or embodiment.get("complete_articulated_body") is not True:
        missing.append("complete_articulated_G1_with_attached_hands")
    if not callable_declared(root,(spec or {}).get("checkers", {}).get("task")):
        missing.append("measured_semantic_task_checker")
    if not callable_declared(root,(spec or {}).get("checkers", {}).get("physical_quality")):
        missing.append("measured_physical_quality_checker")
    if not callable_declared(root,(spec or {}).get("checkers", {}).get("persona")):
        missing.append("source_persona_checker")
    # Declared callables/commands still require real engineering controls.
    status = "BINDINGS_DECLARED_NOT_EXECUTED" if not missing else "MISSING_IMPLEMENTATION"
    return {
        "source_binding": {"clip_id": number, "dataset": source["dataset"],
                           "sample_id": source["sample_id"], "user_id": source["user_id"],
                           "semantic_action": source["action"],
                           "manifest_record_sha256": sha(json.dumps(record, sort_keys=True, ensure_ascii=False).encode())},
        "runtime_task_identifier": (spec or {}).get("runtime_task_identifier"),
        "task_package": str(package.relative_to(root)) if package else None,
        "task_package_spec_sha256": digest,
        "inventory_matches": {"modeled_tasks": model_matches, "interaction_releases": release_matches},
        "legacy_contact_astra_supported": number in legacy_contact_ids(root),
        "source_playback_binding": source.get("playback"),
        "bindings": {op: bindings.get(op) for op in OPERATIONS},
        "commands": commands,
        "embodiment": embodiment or None,
        "checkers": (spec or {}).get("checkers", {}),
        "interface_status": status,
        "missing_components": missing,
        "environment_status": "NOT_EVALUATED", "task_success": "NOT_RUN",
        "source_persona_success": "NOT_EVALUATED", "physical_quality": "NOT_RUN",
        "astra_status": "NOT_RUN", "model": "gpt-6-astra", "reasoning_effort": "medium",
        "persona_gap": "Source identity alone is not a behavioral criterion; source handoff, independent support extraction/calibration and violating controls still required.",
        "scope": "CPU binding audit only; inventory/package membership, source replay and declared callables never establish G1 execution, task/persona/physical success or actual model inference.",
    }


def audit(root, numbers, owner, batch, attempt, output):
    root, output = root.resolve(), output.resolve()
    if not owner.strip() or not batch.strip() or not re.fullmatch(r"[A-Za-z0-9_-]+", attempt):
        raise ValueError("Nonempty owner/batch and a safe unique attempt are required")
    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate clip IDs")
    source, index_binding = document(root, "motion_player/index.json")
    index = {r["number"]: r for r in source["samples"]}
    if any(n not in index for n in numbers):
        raise ValueError("Unknown source clip ID")
    models, model_binding = document(root, "motion_player/task_models/index.json", required=False)
    releases, release_binding = document(root, "motion_player/interaction/release_index.json", required=False)
    if output.exists():
        raise FileExistsError("Fresh audit output required: " + str(output))
    for n in numbers:
        if (root / f"outputs/v2d_tasks/clip_{n}/{attempt}").exists():
            raise FileExistsError(f"Preserve existing clip_{n}/{attempt}")
    manifest_cache = {}; prepared = []
    # Resolve every identity before writing anything; don't leave a misleading
    # half-written audit if source identities conflict.
    for n in numbers:
        row = index[n]; dataset = row["dataset"]
        if dataset not in manifest_cache:
            manifest_cache[dataset] = document(root, f"manifests/{dataset}.json")
        manifest, manifest_binding = manifest_cache[dataset]
        item = resolve_one(root, row, manifest,
                           package_matches(inventory_rows(models), n),
                           package_matches(inventory_rows(releases), n))
        item.update(schema="v2d_resolved_task_interface.v1", owner=owner, batch=batch,
                    authoring_directory=str(root), source_files={"index": index_binding,
                    "manifest": manifest_binding, "task_models": model_binding, "release_index": release_binding})
        prepared.append(item)
    output.mkdir(parents=True)
    rows = []
    for item in prepared:
        n = item["source_binding"]["clip_id"]
        directory = root / f"outputs/v2d_tasks/clip_{n}/{attempt}"
        directory.mkdir(parents=True)
        item["attempt_directory"] = str(directory)
        (directory / "task_interface.json").write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rows.append(dict(clip_id=n, dataset=item["source_binding"]["dataset"], owner=owner,
                         task_package=item["task_package"] or "", interface_status=item["interface_status"],
                         environment_status=item["environment_status"], task_success=item["task_success"],
                         source_persona_success=item["source_persona_success"], physical_quality=item["physical_quality"],
                         astra_status=item["astra_status"], criteria_path="", evidence_path=str(directory),
                         replay_path="", remaining_issue="; ".join(item["missing_components"])))
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS); writer.writeheader(); writer.writerows(rows)
    summary = {"schema": "v2d_task_interface_batch.v1", "owner": owner, "batch": batch,
               "clip_ids": numbers, "count": len(rows), "attempt": attempt,
               "model_calls": 0, "simulator_calls": 0, "completed_task_acceptances": 0,
               "interfaces": [{"clip_id": i["source_binding"]["clip_id"], "path": str(Path(i["attempt_directory"]) / "task_interface.json"),
                               "status": i["interface_status"]} for i in prepared]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--ids", nargs="+", type=int, default=B07_IDS)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = audit(args.root, args.ids, args.owner, args.batch, args.attempt, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "interfaces"}, indent=2))


if __name__ == "__main__":
    main()
