"""Check task directory layout, links and persona bindings without running a robot.

USD composition is optional and uses pxr without starting SimulationApp. Reports
are written only when --report is supplied. Existing broken documentation links
are reported separately when the same missing target existed at --baseline.
"""
from __future__ import annotations

import argparse
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]

# Byte-exact historical snapshots. Their relative links were authored against
# the original location and the bytes are pinned by SHA256, so the links cannot
# be repaired without falsifying the record. scripts/replay_published_sample.py
# holds the same binding in DOCUMENTATION_RELOCATIONS.
FROZEN_SNAPSHOTS = {
    "examples/real_human/actionsense_s00_slice/documentation/original_collection_readme.md",
}
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.task_registry import ALL_TASKS, ALIASES, BACKUP_TASKS, STANDALONE_BACKUP_TASKS, resolve_task
from scripts.repository_paths import repository_path

LEGACY_CONFIG_IDS = {"shared_desk": "shared_desk_personalization_v1"}
REQUIRED_FILES = ("README.md", "run_task.py", "config/task.json", "config/personas.json", "config/robot.json")


class _HTMLLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for name, value in attrs if name in {"href", "src", "poster"} and value)


def document_links(text):
    """Read Markdown destinations and HTML media links; ignore fenced examples."""
    text = re.sub(r"(?ms)^\s*(`{3,}|~{3,})[^\n]*\n.*?^\s*\1\s*$", "", text)
    parser = _HTMLLinks()
    parser.feed(text)
    links = list(parser.links)
    for match in re.finditer(r"!?\[[^\]\n]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[\"'][^\n]*?[\"'])?\s*\)", text):
        links.append(match.group(1) or match.group(2))
    for match in re.finditer(r"(?m)^\s*\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))", text):
        links.append(match.group(1) or match.group(2))
    return sorted(set(links))


def local_destination(source, href):
    """Return a repository-relative path, or None for remote/external references."""
    href = unescape(href)
    if not href or href.startswith("#") or any(token in href for token in ("{{", "${", "<", ">")):
        return None
    parsed = urlsplit(href)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    path = unquote(parsed.path)
    if path.startswith(("/home/", "/tmp/", "/mnt/", "/Users/")):
        return None
    target = posixpath.normpath(path.lstrip("/") if path.startswith("/") else posixpath.join(posixpath.dirname(source), path))
    return None if target == ".." or target.startswith("../") else target


def _git(root, *args):
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def _old_task_path(path):
    return path[6:] if path.startswith("tasks/") else path


def tracked_tree(root, ref="HEAD"):
    """Return (files, directories) recorded in a git tree, or (set(), set()) without git.

    A deliberate partial checkout leaves tracked files off disk. This lets a run
    tell that situation apart from a genuinely missing link target.
    """
    listing = _git(root, "ls-tree", "-r", "--name-only", ref)
    if listing is None:
        return set(), set()
    files = set(listing.splitlines())
    return files, {str(parent) for name in files for parent in Path(name).parents}


def check_document_links(root, documents=None, *, baseline_ref=None, tracked=None):
    """Check current destinations; retain baseline missing links as explicit warnings.

    ``tracked`` is an optional (files, directories) pair; paths recorded there are
    accepted when they are absent from the working tree, which is what a partial
    checkout omits and a complete clone materialises.
    """
    root = Path(root)
    all_names = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    names = all_names.split("\0") if all_names is not None else []
    documents_on_disk = {name for name in names if Path(name).suffix.lower() in {".md", ".html"} and (root / name).is_file()}
    if documents is None:
        documents = sorted(documents_on_disk) if all_names is not None else sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    tracked_files, tracked_dirs = tracked if tracked else (set(), set())
    unchecked = sorted({name for name in names if Path(name).suffix.lower() in {".md", ".html"}} - documents_on_disk)
    baseline_files = set((_git(root, "ls-tree", "-r", "--name-only", baseline_ref) or "").splitlines()) if baseline_ref else set()
    baseline_dirs = {str(parent) for name in baseline_files for parent in Path(name).parents}
    old_missing = {}
    result = {"documents": 0, "local_links": 0, "missing": [], "preexisting_missing": []}
    if tracked:
        result["documents_not_in_worktree"] = len(unchecked)
    for source in documents:
        source = Path(source).as_posix()
        if source in FROZEN_SNAPSHOTS:
            continue
        result["documents"] += 1
        for href in document_links((root / source).read_text(encoding="utf-8")):
            target = local_destination(source, href)
            if target is None:
                continue
            result["local_links"] += 1
            if (root / target).exists() or repository_path(target, root).exists() or (tracked_files and (target in tracked_files or target in tracked_dirs)):
                continue
            record = {"document": source, "link": href, "target": target}
            old_source = source if source in baseline_files else _old_task_path(source)
            if baseline_ref and old_source not in old_missing:
                old_text = _git(root, "show", f"{baseline_ref}:{old_source}") or ""
                old_targets = {local_destination(old_source, link) for link in document_links(old_text)}
                old_missing[old_source] = {_old_task_path(name) for name in old_targets if name is not None and name not in baseline_files and name not in baseline_dirs}
            known = _old_task_path(target) in old_missing.get(old_source, set())
            result["preexisting_missing" if known else "missing"].append(record)
    return result


def check_packages(root, tracked=None, allow_unregistered=False):
    root = Path(root)
    tracked_files = tracked[0] if tracked else set()
    failures, scene_paths, uninspected = [], [], []

    def on_disk(path):
        return path.is_file() or bool(tracked_files) and path.relative_to(root).as_posix() in tracked_files

    def package_names(collection):
        if tracked_files:
            return {Path(name).parts[1] for name in tracked_files
                    if name.startswith(collection + "/") and Path(name).parts[2:] == ("config", "task.json")}
        return {path.parent.parent.name for path in (root / collection).glob("*/config/task.json")}

    registered = {folder for _, _, folder in ALL_TASKS}
    expected = registered
    actual = package_names("tasks")
    backup_rows = BACKUP_TASKS + STANDALONE_BACKUP_TASKS
    backup_expected = {folder for _, _, folder in backup_rows}
    backup_actual = package_names("backup_tasks")
    backup_present = (root / "backup_tasks").is_dir() or bool(backup_actual)
    if len(registered) != len(ALL_TASKS) or len({number for number, _, _ in ALL_TASKS}) != len(ALL_TASKS):
        failures.append("Registered task folders and IDs must be unique")
    if actual != expected:
        record = {"missing_packages": sorted(expected - actual), "unexpected_packages": sorted(actual - expected)}
        if allow_unregistered and not record["missing_packages"]:
            record.pop("unexpected_packages")
        else:
            failures.append(record)
    if [number for number, _, _ in ALL_TASKS] != list(range(1, 101)):
        failures.append("Public release IDs must cover 1–100 exactly")
    if backup_present and backup_actual != backup_expected:
        failures.append({"missing_backups": sorted(backup_expected - backup_actual),
                         "unexpected_backups": sorted(backup_actual - backup_expected)})
    rows = [(number, alias, folder, "tasks") for number, alias, folder in ALL_TASKS]
    rows += [(number, None, folder, "backup_tasks") for number, _, folder in backup_rows
             if backup_present]
    for number, alias, folder, collection in rows:
        task = root / collection / folder
        if (root / folder).exists():
            failures.append(f"Task directory remains at repository root: {folder}")
        absent = [name for name in REQUIRED_FILES if not on_disk(task / name)]
        for name in absent:
            failures.append(f"Missing required task file: {collection}/{folder}/{name}")
        if not absent and not ((task / "config/task.json").is_file() and (task / "config/personas.json").is_file()):
            uninspected.append(f"{collection}/{folder}")
            continue
        try:
            config = json.loads((task / "config/task.json").read_text())
            personas = json.loads((task / "config/personas.json").read_text())
            if config.get("task_id") != LEGACY_CONFIG_IDS.get(folder, number):
                failures.append(f"Task ID mismatch: {folder}: {config.get('task_id')} != {number}")
            if not config.get("instruction") or not isinstance(personas, dict) or not personas:
                failures.append(f"Missing instruction or persona cases: {folder}")
            if alias and (resolve_task(number) != folder or resolve_task(alias) != folder):
                failures.append(f"Alias/number mismatch: {number}, {alias}, {folder}")
            names = [config.get("scene_name", folder) + "_g1.usda", *(f"goal_{case}.usda" for case in personas)]
            for name in names:
                path = task / "scenes" / name
                if not on_disk(path):
                    failures.append(f"Missing scene: {path.relative_to(root)}")
                elif path.is_file():
                    scene_paths.append(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append(f"Cannot read task package {folder}: {error}")
    if any(folder not in registered for folder in ALIASES.values()):
        failures.append("An alias points outside the registered task set")
    summary = {"registered_tasks": len(registered), "standalone_tasks": 0,
               "task_folders": len(actual), "backup_task_folders": len(backup_actual),
               "backup_registered_tasks": len(BACKUP_TASKS) if backup_actual else 0,
               "backup_standalone_tasks": len(STANDALONE_BACKUP_TASKS) if backup_actual else 0,
               "failures": failures}, scene_paths
    if tracked:
        summary[0]["packages_not_inspected"] = uninspected
    return summary


def check_usd_composition(paths):
    from pxr import Usd
    failures = []
    for path in paths:
        try:
            stage = Usd.Stage.Open(str(path))
            if stage is None or stage.GetCompositionErrors():
                failures.append(str(path))
        except Exception as error:
            failures.append(f"{path}: {error}")
    return {"scenes_checked": len(paths), "failures": failures, "scope": "USD composition only; no simulation or scene writes"}


def validate(*, usd=False, baseline_ref=None, partial_checkout=False, allow_unregistered_packages=False):
    from persona_bridge.__main__ import validate_catalog
    tracked = tracked_tree(REPO_ROOT) if partial_checkout else None
    packages, scenes = check_packages(REPO_ROOT, tracked, allow_unregistered_packages)
    links = check_document_links(REPO_ROOT, baseline_ref=baseline_ref, tracked=tracked)
    binding = validate_catalog()
    bindings = {key: binding[key] for key in ("task_count", "case_count", "passed", "scope")}
    bindings["failures"] = [row for row in binding["results"] if not row["valid"]]
    if bindings["task_count"] != len(ALL_TASKS) or bindings["passed"] != bindings["case_count"]:
        bindings["failures"].append("Every registered task and persona case must bind successfully")
    report = {"scope": "Task directory migration, local links and persona bindings; no robot execution", "packages": packages, "links": links, "bindings": bindings}
    if partial_checkout:
        report["partial_checkout"] = {
            "accepted_without_worktree_file": "paths recorded in HEAD are treated as present",
            "documents_not_in_worktree": links["documents_not_in_worktree"],
            "scope": "link targets that are tracked but off disk pass; a complete clone reports them as files"}
    if usd:
        report["usd"] = check_usd_composition(scenes)
    report["passed"] = not (packages["failures"] or links["missing"] or bindings["failures"] or report.get("usd", {}).get("failures"))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", action="store_true", help="Also compose every initial/persona USD layer using pxr; no GPU required")
    parser.add_argument("--baseline", help="Optionally classify missing links against an earlier Git revision; otherwise all missing links fail")
    parser.add_argument("--partial-checkout", action="store_true",
                        help="Accept link targets that are recorded in HEAD but absent from the working tree; for deliberately sparse checkouts only")
    parser.add_argument("--allow-unregistered-packages", action="store_true",
                        help="Report task packages that are absent from the registry as a warning; for branches that carry local research packages")
    parser.add_argument("--report", type=Path, help="Write JSON only to this explicitly requested file")
    args = parser.parse_args(argv)
    report = validate(usd=args.usd, baseline_ref=args.baseline, partial_checkout=args.partial_checkout,
                      allow_unregistered_packages=args.allow_unregistered_packages)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
