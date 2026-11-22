"""Read task instructions and authored preference cases without importing Isaac Sim.

Only task.json and personas.json are read. No goal poses, reference layouts or
scorer implementations are inputs to instruction generation.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from scripts.task_registry import ALL_TASKS, resolve_task
from scripts.repository_paths import repository_path


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TaskSpec:
    id: int
    folder: str
    instruction: str
    title: str
    cases: dict

    @property
    def identity(self):
        return {"id": self.id, "folder": self.folder}


def load_task(task, *, repo_root=REPO_ROOT, include_backup=False):
    """Read a public task; backup instructions require an explicit opt-in."""
    if isinstance(task, TaskSpec):
        return task
    rows = list(ALL_TASKS)
    if include_backup:
        from scripts.task_registry import BACKUP_TASKS, STANDALONE_BACKUP_TASKS
        rows += BACKUP_TASKS + STANDALONE_BACKUP_TASKS
    by_folder = {folder: number for number, _, folder in rows}
    folder = str(task)
    if folder not in by_folder:
        if include_backup:
            aliases = {str(number): folder for number, _, folder in rows}
            aliases.update({alias: folder for _, alias, folder in rows})
            folder = aliases.get(str(task), folder)
        if folder not in by_folder:
            try:
                folder = resolve_task(task)
            except KeyError as error:
                raise ValueError(f"Unknown registered task: {task!r}") from error
    root = (repository_path(Path("tasks") / folder, repo_root) if include_backup
            else Path(repo_root) / "tasks" / folder) / "config"
    config = json.loads((root / "task.json").read_text(encoding="utf-8"))
    cases = json.loads((root / "personas.json").read_text(encoding="utf-8"))
    return TaskSpec(by_folder[folder], folder, config["instruction"],
                    config.get("title", folder.replace("_", " ")), cases)


def case_preferences(record):
    """Preserve existing preference keys; Task 87 uses a bespoke flat schema."""
    if "preferences" in record:
        return deepcopy(record["preferences"])
    if "target_shelf_z_m" in record:
        # Task 20 explicitly authors this preference in its persona record.
        return {"target_shelf_z_m": deepcopy(record["target_shelf_z_m"])}
    if "target_volume_percent" in record:
        return {key: deepcopy(record[key]) for key in
                ("music_preference", "target_volume_percent", "button") if key in record}
    return None


def export_case(task, case, *, repo_root=REPO_ROOT, include_backup=False):
    """Export an explicit-input baseline, or only the authored synthetic history.

    A/B labels are namespaced by task. They do not identify the same person
    across tasks. History cases deliberately omit their answer preference_text.
    """
    spec = load_task(task, repo_root=repo_root, include_backup=include_backup)
    if case not in spec.cases:
        raise ValueError(f"Task {spec.id} has cases {', '.join(spec.cases)}, not {case!r}")
    original = spec.cases[case]
    if "history" in original:
        record = {"history": deepcopy(original["history"]),
                  "evidence_source": "legacy_authored_synthetic_history"}
    else:
        record = {"preferences": case_preferences(original),
                  "evidence_source": "legacy_authored_explicit_profile"}
        if original.get("preference_text"):
            record["preference_text"] = original["preference_text"]
    return {
        "persona_id": f"task-{spec.id}/case-{case}",
        "task_preferences": {str(spec.id): record},
        "provenance": {
            "source": (repository_path(Path("tasks") / spec.folder / "config/personas.json", repo_root)
                       .relative_to(repo_root).as_posix() if include_backup
                       else f"tasks/{spec.folder}/config/personas.json"),
            "kind": record["evidence_source"],
            "identity_scope": "task_local_case",
        },
    }


def _text(value):
    return " ".join(value.split()).casefold() if isinstance(value, str) else None


def _equal(left, right):
    """JSON equality without Python's surprising True == 1 coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def bind_case(spec, preferences, *, preference_text=None, history_choice=None):
    """Identify an existing evaluation case, without filling missing preferences.

    An arbitrary new persona can generate an instruction, but it cannot silently
    acquire an existing case's score. Exact structured values (including units
    in their field names) or an exact authored statement are required here.
    """
    matches = []
    for case, record in spec.cases.items():
        if history_choice is not None:
            match = "history" in record and _text(history_choice) == _text(record.get("preference_text"))
        elif preferences is not None:
            match = _equal(preferences, case_preferences(record))
        else:
            match = bool(preference_text) and _text(preference_text) == _text(record.get("preference_text"))
        if match:
            matches.append(case)
    return {
        "task_id": spec.id,
        "case_id": matches[0] if len(matches) == 1 else None,
        "compatibility": "matched_legacy_case" if len(matches) == 1 else "unbound",
        "candidate_cases": matches,
    }


def task_catalog(*, repo_root=REPO_ROOT):
    return [{**(spec := load_task(number, repo_root=repo_root)).identity,
             "title": spec.title, "raw_instruction": spec.instruction,
             "cases": list(spec.cases)} for number, _, _ in ALL_TASKS]
