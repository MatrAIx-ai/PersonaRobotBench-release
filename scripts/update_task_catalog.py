"""Refresh local task status while preserving embedded supplied-PDF designs.

The supplied PDFs are not required. Their original task records and source hashes
already live in docs/task_catalog.json. This command reads package configurations
and existing evidence; it neither builds scenes nor runs validation. The release
catalog covers Tasks 1–100; additional packages have a separate backup catalog.
"""
import argparse
import copy
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.task_registry import ALL_TASKS

CATALOG = ROOT / "docs/task_catalog.json"
MARKDOWN = ROOT / "docs/task_catalog.md"
TASK_INDEX = ROOT / "docs/tasks.md"
BACKUP_CATALOG = ROOT / "backup_tasks/task_catalog.json"
BACKUP_README = ROOT / "backup_tasks/README.md"
HISTORICAL_DESIGN_PDF = "PersonaRobotBench_107_tasks.pdf"
OFFLINE_REPORTS = (
    "validation/document_tasks_report.json", "validation/expansion_tasks_report.json",
    "validation/mengzhao_drafts_report.json", "validation/repository_report.json",
)
VISUAL_REPORTS = (
    "validation/industrial_worksite_visual_review_report.json",
    "validation/isaac6_visual_review_report.json",
    "validation/expansion_visual_review_report.json",
)


def read_json(relative):
    path = ROOT / relative
    return json.loads(path.read_text()) if path.is_file() else None


def reported_pass(report):
    if not report:
        return False
    checks = report.get("checks", {})
    if isinstance(checks, list):
        return (report.get("passed") is True and bool(checks)
                and report.get("check_count") == len(checks)
                and not report.get("failed_checks")
                and all(isinstance(check, dict) and check.get("passed") is True for check in checks))
    return bool(type(report.get("passed")) is int and report["passed"] > 0
                and not report.get("failed") and isinstance(checks, dict)
                and all(value is True for value in checks.values()))


def reviewed_usd_preview(folder, number, package_root="tasks"):
    """Accept a reviewed static publication only while its exact sources match."""
    prefix = package_root + "/" + folder + "/"
    manifest = read_json(prefix + "previews/usd_capture_manifest.json")
    if not manifest:
        return False

    def matches(relative, expected):
        if not isinstance(relative, str) or Path(relative).is_absolute():
            return False
        path = (ROOT / relative).resolve()
        return (path.is_relative_to(ROOT.resolve()) and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected)

    try:
        config = read_json(prefix + "config/task.json")
        personas = read_json(prefix + "config/personas.json")
        layouts = ["initial", *personas]
        if (config["task_id"] != number or manifest["task_id"] != number
                or manifest["folder"] != folder or manifest["physics_steps"] != 0
                or manifest["status"] != "captured"
                or manifest["renderer"] != "HdStormRendererPlugin"
                or list(manifest["captures"]) != layouts):
            return False
        stem = config.get("scene_name", folder)
        for layout, capture in manifest["captures"].items():
            scene = prefix + "scenes/" + (stem + "_g1.usda" if layout == "initial" else "goal_" + layout + ".usda")
            layers = capture["source_layer_hashes"]
            if (capture["task_id"] != number or capture["folder"] != folder
                    or capture["layout"] != layout or capture["scene"] != scene
                    or capture["physics_steps"] != 0 or capture["status"] != "captured"
                    or capture["visual_review_status"] != "reviewed"
                    or not capture["image"].startswith(prefix + "previews/")
                    or capture["visual_review"]["reviewed_image_sha256"] != capture["image_sha256"]
                    or not matches(capture["image"], capture["image_sha256"])
                    or not matches(scene, capture["scene_sha256"])
                    or layers.get(scene) != capture["scene_sha256"]
                    or prefix + "scenes/" + stem + ".usda" not in layers
                    or not all(matches(path, sha) for path, sha in layers.items())):
                return False
        comparison = manifest["comparison"]
        return (comparison["visual_review_status"] == "reviewed"
                and comparison["image"].startswith(prefix + "previews/")
                and comparison["visual_review"]["reviewed_image_sha256"] == comparison["image_sha256"]
                and matches(comparison["image"], comparison["image_sha256"])
                and [source["layout"] for source in comparison["sources"]] == layouts
                and all(source["image"] == manifest["captures"][source["layout"]]["image"]
                        and source["image_sha256"] == manifest["captures"][source["layout"]]["image_sha256"]
                        for source in comparison["sources"]))
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def evidence(folder, number, package_root="tasks"):
    offline = []
    local = package_root + "/" + folder + "/validation_report.json"
    if reported_pass(read_json(local)):
        offline.append(local)
    current_check = "validation/task14_51_replacements_20261017/" + folder + "_checks.json"
    if reported_pass(read_json(current_check)):
        offline.append(current_check)
    interaction_path = package_root + "/" + folder + "/validation.json"
    interaction = read_json(interaction_path)
    if (interaction and interaction.get("status") == "passed"
            and interaction.get("usd_validated") is True
            and type(interaction.get("check_count")) is int
            and interaction["check_count"] > 0
            and isinstance(interaction.get("checks"), list)
            and interaction["check_count"] == len(interaction["checks"])):
        offline.append(interaction_path)
    for path in OFFLINE_REPORTS:
        report = read_json(path)
        if reported_pass(report) and any(folder in key for key in report.get("checks", {})):
            offline.append(path)
    visual = []
    for path in VISUAL_REPORTS:
        report = read_json(path)
        if not report:
            continue
        current_packages = report.get("current_packages")
        matches = (current_packages.get(folder) == number and number in report.get("current_task_ids", [])
                   if current_packages is not None else
                   number in report.get("task_ids", []) and folder in report.get("task_reviews", {}))
        if (matches and report.get("status")
                in ("static_visual_review_complete", "visual_review_complete", "complete")):
            visual.append(path)
    capture = package_root + "/" + folder + "/previews/isaac_capture_manifest.json"
    usd_capture = package_root + "/" + folder + "/previews/usd_capture_manifest.json"
    if (ROOT / usd_capture).is_file():
        capture = usd_capture
        visual = [usd_capture] if reviewed_usd_preview(folder, number, package_root) else []
    capture_exists = (ROOT / capture).is_file()
    return (
        {"status": "recorded_pass" if offline else "not_recorded", "evidence": offline,
         "scope": "Offline composition/evaluator checks recorded in the linked reports; this catalog does not rerun them."},
        {"status": "reviewed_static" if visual else "capture_record_available" if capture_exists else "not_recorded",
         "evidence": visual or ([capture] if capture_exists else []),
         "scope": "Static visual review does not establish physics or task execution."
         if visual else "A capture manifest alone is not a documented completed visual review."},
    )


def refresh(record, package_root="tasks"):
    result = copy.deepcopy(record)
    entries = result["tasks"]
    numbers = [entry["task_id"] for entry in entries]
    if (not numbers or any(type(number) is not int or number < 1 for number in numbers)
            or numbers != sorted(set(numbers))):
        raise ValueError("Catalog must contain ordered, unique positive task IDs")
    if any(entry.get("source", {}).get("kind") not in ("supplied_pdf", "new_repository_design", "shared_google_document")
           for entry in entries):
        raise ValueError("Every catalog entry must identify its PDF, repository-design or shared-document source")
    registry = {number: (alias, folder) for number, alias, folder in ALL_TASKS} if package_root == "tasks" else {}
    if package_root == "tasks" and set(numbers) != set(registry):
        raise ValueError("Release catalog IDs must match the public task registry")
    for entry in entries:
        number = entry["task_id"]
        supplied = entry["source"]["kind"] == "supplied_pdf"
        planned = entry.get("planned_package") or (entry.get("package") if not supplied else None)
        alias, folder = registry.get(number, (planned, planned))
        prefix = package_root + "/" + folder if folder else None
        config = read_json(prefix + "/config/task.json") if prefix else None
        present = bool(folder and all((ROOT / package_root / folder / name).is_file() for name in
                                     ("config/task.json", "task_logic.py", "build_scene.py", "README.md")))
        entry.update({"package": folder if present else None,
                      "alias": alias if present else None,
                      "registered": number in registry and present,
                      "package_status": "present" if present else "in_preparation" if planned else "not_in_local_repository",
                      "package_record": prefix + "/README.md" if present else None,
                      "package_config": prefix + "/config/task.json" if present else None,
                      "task_completion": "not_established"})
        if present:
            entry["offline_validation"], entry["visual_review"] = evidence(folder, number, package_root)
            entry["package_title"] = config.get("title", entry["title"])
            entry["instruction"] = config.get("instruction", entry["instruction"])
        else:
            entry["offline_validation"] = {"status": "not_recorded", "evidence": []}
            entry["visual_review"] = {"status": "not_recorded", "evidence": []}
        if supplied:
            # Preserve the original design, title, historical status, page and
            # exact quotation even if a package adopts different wording.
            continue
        if folder:
            entry["planned_package"] = folder
        personas = read_json(prefix + "/config/personas.json") if prefix else None
        criteria = read_json(prefix + "/config/success_criteria.json") if prefix else None
        entry["design_status"] = "defined" if config and personas and criteria else "in_preparation"
        if not config:
            continue
        entry["title"] = config.get("title", entry["title"])
        entry["instruction"] = config.get("instruction")
        entry["source_personalization"] = personas or {}
        entry["source"]["package_personas"] = prefix + "/config/personas.json" if personas else None
        # Definition ownership is stable when public task numbers are reassigned.
        definition = entry["source"].get("definition", "scripts/expansion_catalog.py")
        entry["source"]["definition"] = definition
        entry["design_sources"] = {
            "definition": definition, "task_config": prefix + "/config/task.json",
            "personas": prefix + "/config/personas.json",
            "success_criteria": prefix + "/config/success_criteria.json",
            "reference_goals": prefix + "/config/reference_goals.json", "assumptions": prefix + "/README.md",
        }
        entry["scene_setup"] = {name: config.get(name, {} if name != "furniture" else [])
                                for name in ("objects", "fixtures", "regions", "furniture")}
        entry["scene_setup"]["coordinates"] = config.get("coordinates", config.get("coordinate_convention"))
        if entry["source"]["kind"] == "shared_google_document":
            entry["scene_setup"].update({key: config[key] for key in ("speaker", "controls", "floor") if key in config})
        entry["success_criteria"] = criteria or {}
        readme = (ROOT / package_root / folder / "README.md").read_text() if present else ""
        assumptions = readme.partition("## Evaluation and assumptions\n")[2]
        assumptions = assumptions.partition("\n## ")[0]
        assumptions = assumptions.partition("\nSuccess requires")[0].strip()
        entry["design_assumptions"] = assumptions or config.get("modeling_limits", "")
    result["updated"] = date.today().isoformat()
    supplied_entries = [entry for entry in entries if entry["source"]["kind"] == "supplied_pdf"]
    extension_entries = [entry for entry in entries if entry["source"]["kind"] == "new_repository_design"]
    extension_ids = format_ids(entry["task_id"] for entry in extension_entries)
    shared_entries = [entry for entry in entries if entry["source"]["kind"] == "shared_google_document"]
    retired = result.get("retired_source_designs", [])
    result["scope"] = (f"{'Release' if package_root == 'tasks' else 'Backup'} catalog: {len(supplied_entries)} supplied PDF designs, "
                       f"{len(extension_entries)} repository designs {extension_ids}, and "
                       f"{len(shared_entries)} shared-document designs. "
                       f"Preserves {len(retired)} retired source designs separately. "
                       "Package and evidence statuses are independent of source table status.")
    result["counts"] = {
        "catalog_entries": len(entries), "source_pdf_designs": len(supplied_entries),
        "new_extension_entries": len(extension_entries),
        "shared_document_entries": len(shared_entries), "retired_source_designs": len(retired),
        "defined_designs": sum(entry["design_status"] == "defined" for entry in entries),
        "local_packages": sum(entry["package_status"] == "present" for entry in entries),
        "registered_packages": sum(entry["registered"] for entry in entries),
        "persona_cases": sum(len(read_json(package_root + "/" + entry["package"] + "/config/personas.json") or {})
                             for entry in entries if entry["package"]),
        "source_designs_without_local_package": [entry["task_id"] for entry in supplied_entries
                                                 if entry["package_status"] != "present"],
        "offline_reported_pass": sum(entry["offline_validation"]["status"] == "recorded_pass" for entry in entries),
        "static_visual_review_recorded": sum(entry["visual_review"]["status"] == "reviewed_static" for entry in entries),
    }
    return result


def format_ids(numbers):
    """Compact ordered task IDs without assigning meaning to their numbers."""
    groups = []
    for number in sorted(set(numbers)):
        if groups and number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    return ", ".join(str(group[0]) if len(group) == 1 else f"{group[0]}–{group[-1]}" for group in groups)


def markdown(record):
    counts = record["counts"]
    total = counts["catalog_entries"]
    missing = format_ids(counts["source_designs_without_local_package"]) or "None"
    extensions = format_ids(entry["task_id"] for entry in record["tasks"]
                            if entry["source"]["kind"] == "new_repository_design")
    lines = [
        "# Release task catalog", "",
        f'The benchmark release contains **{total} task entries, numbered 1–100**, and '
        f'**{counts["persona_cases"]} persona cases**: **{counts["source_pdf_designs"]} supplied-PDF designs**, '
        f'**{counts["new_extension_entries"]} repository extensions ({extensions})**, and '
        f'**{counts.get("shared_document_entries", 0)} shared-document designs**. '
        f'It currently identifies **{counts["local_packages"]} local packages**. '
        "The original PDF statuses are preserved separately from local implementation and evidence.", "",
        "Additional task packages and their separate [backup catalog](../backup_tasks/task_catalog.json) "
        "live under [`backup_tasks/`](../backup_tasks/README.md) and are excluded from the release registry and totals.", "",
        f"Original design IDs without local packages: **{missing}**. "
        "The supplied table marks tasks 20 and 21 as “Done”; that historical status is independent of local package availability.", "",
        f"[Historical 107-task design PDF]({HISTORICAL_DESIGN_PDF}) retains the original supplied designs and numbering. "
        "The [machine-readable catalog](task_catalog.json) preserves original design text, source pages, "
        "new task personas, scene definitions, assumptions and success criteria. "
        "The catalog records all source PDF hashes. The earlier source hashes also remain in the "
        "unchanged [source provenance record](document_tasks.json). "
        "The [earlier 33-task report](document_tasks.md) retains its original scope and validation history.", "",
        *[line for note in record.get("catalog_notes", []) for line in (note, "")],
        "**Evidence labels:** “Offline recorded” means an existing report records passing offline checks. "
        "“Static reviewed” means a linked report records visual inspection of actual static simulator captures. "
        "“Capture record” means a capture manifest is available without a completed review being inferred here. "
        "None of these establishes successful robot manipulation.", "",
        "Refresh local package/configuration/evidence records without the source PDFs:", "",
        "```bash", "python3 scripts/update_task_catalog.py",
        "python3 scripts/export_task_catalog_pdf.py", "```", "",
        "Use `python3 scripts/update_task_catalog.py --check` to detect stale JSON or Markdown without rewriting them.", "",
        "| ID | Task design | Shared instruction | PDF status / new source | Local package | Evidence |",
        "|---:|---|---|---|---|---|",
    ]
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    for entry in record["tasks"]:
        if entry["package"]:
            package = f'[{entry["package"]}](../tasks/{entry["package"]}/README.md)'
        else:
            package = "Not implemented locally" if entry["source"]["kind"] == "supplied_pdf" else "In preparation"
        proof = []
        offline, visual = entry["offline_validation"], entry["visual_review"]
        if offline["status"] == "recorded_pass":
            proof.append(f'[Offline recorded](../{offline["evidence"][0]})')
        if visual["status"] == "reviewed_static":
            proof.append(f'[Static reviewed](../{visual["evidence"][0]})')
        elif visual["status"] == "capture_record_available":
            proof.append(f'[Capture record](../{visual["evidence"][0]})')
        status = entry["source_status"] if entry["source"]["kind"] in ("supplied_pdf", "shared_google_document") else "Repository design"
        instruction = entry["instruction"] or "Definition in preparation"
        lines.append(f'| {entry["task_id"]} | {escape(entry["title"])} | {escape(instruction)} | '
                     f'{status} | {package} | {"; ".join(proof) or "Not recorded"} |')
    lines.extend([
        "", "Task 21’s source design specifies identity-dependent medication selection but does not name "
        "diseases, medicines, prescriptions or doses. No medical mapping has been added to that existing design.", "",
        "Source instructions are task-design data. Package instructions may normalize punctuation/capitalization; "
        "the original quoted wording is retained in JSON. Numerical tolerances and concrete persona examples in "
        "local packages remain implementation choices.", "",
    ])
    return "\n".join(lines)


def task_index(record):
    """Render the runnable release index from actual package configurations."""
    counts = record["counts"]
    lines = [
        "# Release tasks", "",
        f'The release registry contains **{counts["registered_packages"]} tasks, numbered 1–100, '
        f'and {counts["persona_cases"]} persona cases**. Release packages live in '
        "[`tasks/`](../tasks/README.md). Additional packages are retained under "
        "[`backup_tasks/`](../backup_tasks/README.md) and are excluded from release task selection and totals. "
        "This index reads task names and shared instructions from each package's `config/task.json`, "
        "and case IDs from `config/personas.json`. Case labels are local to each task; "
        "A does not identify one person across the benchmark.", "",
        "From the repository root, open a release task by ID (Isaac Sim required):", "",
        "```bash", "bash open_task.sh --task 18", "```", "",
        "Resolve an ID or alias to its package directly with the registry (no simulator required):", "",
        "```bash", "python3 scripts/task_registry.py 18", "```", "",
        "Use the package links below for persona definitions, controls, and task-specific evaluation. "
        "Registration and case counts describe available configurations, not demonstrated policy success. "
        "Tasks **20–21** retain [documented differences and incomplete validation]"
        "(../tasks/README.md#imported-branch-tasks) relative to the [source-design catalog](task_catalog.md).", "",
        "[Project overview](../README.md) · [Persona and policy interface](persona_policy_interface.md)", "",
        "| ID | Task name | Shared instruction | Persona cases | Package README |",
        "| ---: | --- | --- | --- | --- |",
    ]
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    for entry in record["tasks"]:
        folder = entry["package"]
        config = read_json("tasks/" + folder + "/config/task.json")
        personas = read_json("tasks/" + folder + "/config/personas.json")
        label = folder + (" — imported, work in progress" if entry["task_id"] in (20, 21) else "")
        title = config.get("title", entry.get("package_title", entry["title"]))
        lines.append(f'| {entry["task_id"]} | {escape(title)} | {escape(config["instruction"])} | '
                     f'{", ".join(personas)} | [{label}](../tasks/{folder}/README.md) |')
    return "\n".join([*lines, ""])


def backup_readme(record):
    """List retained packages without assigning release registration or success."""
    lines = [
        "# Backup tasks", "",
        "These **13 task packages** are retained for future development and evidence review. "
        "They are outside the benchmark release, whose **100 tasks (IDs 1–100) and 216 persona cases** "
        "live under [`tasks/`](../tasks/README.md). Backup packages are excluded from the public registry, "
        "task selectors and release totals.", "",
        "The packages retain their configurations, scene layers, code, previews and evidence. "
        "Keep the full repository together for shared robot assets and helpers. "
        "Use each package's README and direct scripts for development; historical instructions that "
        "select a backup task by a former public ID or alias describe the earlier registry.", "",
        "## Package inventory", "",
        "IDs below preserve existing configuration identifiers. IDs 109 and 111 remain proposed local "
        "IDs with no shared allocation; moving them here does not reserve them.", "",
        "| Existing ID | Task | Persona cases | Previous status | Package |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for entry in record["tasks"]:
        folder = entry["package"]
        config = read_json("backup_tasks/" + folder + "/config/task.json")
        personas = read_json("backup_tasks/" + folder + "/config/personas.json")
        status = "Registered before archiving" if entry.get("registered_before_archive") else "Standalone; proposed ID"
        title = config["title"].replace("|", "\\|")
        lines.append(f'| {entry["task_id"]} | {title} | {", ".join(personas)} | {status} | '
                     f'[{folder}]({folder}/README.md) |')
    lines.extend([
        "", "The [machine-readable backup catalog](task_catalog.json) preserves the former catalog's "
        "Task 101/104 design records and inventories the other packages from their local definitions. "
        "Original source PDF hashes and historical evidence paths retain their original meaning. "
        "Existing records are not new simulator checks or blanket claims of task completion.", "",
        "## Historical demonstrations and evidence", "",
        "The [Astra demo suite](../docs/astra_task_demos.md) includes recordings for the tile and portrait "
        "packages and Tasks 122 and 127. Controller boundaries, physical repair layers and recorded "
        "source identities are documented there. [Astra batch 2](../docs/astra_batch2_demos.md) retains "
        "recordings for Tasks 123, 128 and 129; [batch 3](../docs/astra_batch3_demos.md) includes Task 101. "
        "These recordings apply to their pinned source snapshots and explicit presentation layers. "
        "The [Task 129/130 revision 2 report]"
        "(../docs/new_interactions/TASK129_130_REVISION2.md#verification-scope) records scene/evaluator "
        "checks and assisted component probes; complete robot execution remains pending. "
        "The [interaction-task development record](../docs/new_interactions/README.md) retains its "
        "original design and validation history.", "",
        "Refresh release and backup indexes without starting Isaac Sim:", "",
        "```bash", "python3 scripts/update_task_catalog.py", "python3 scripts/update_task_catalog.py --check", "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a refresh would change either record")
    args = parser.parse_args()
    result = refresh(json.loads(CATALOG.read_text()))
    if [entry["task_id"] for entry in result["tasks"]] != list(range(1, 101)):
        raise ValueError("The benchmark release must contain exactly Tasks 1–100")
    backup = refresh(json.loads(BACKUP_CATALOG.read_text()), "backup_tasks")
    if any(entry["task_id"] <= 100 for entry in backup["tasks"]):
        raise ValueError("Backup catalog must not contain a release task ID")
    outputs = {
        CATALOG: json.dumps(result, indent=2, ensure_ascii=False) + "\n", MARKDOWN: markdown(result),
        TASK_INDEX: task_index(result),
        BACKUP_CATALOG: json.dumps(backup, indent=2, ensure_ascii=False) + "\n",
        BACKUP_README: backup_readme(backup),
    }
    stale = [path for path, content in outputs.items() if not path.exists() or path.read_text() != content]
    if args.check:
        if stale:
            raise SystemExit("Task records need refreshing: " + ", ".join(str(path.relative_to(ROOT)) for path in stale))
        print("Release and backup task catalogs and indexes are current")
    else:
        for path, content in outputs.items():
            path.write_text(content)
        print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
