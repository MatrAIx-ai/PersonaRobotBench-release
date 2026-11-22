"""Resolve current paths and task paths recorded before the directory migration.

Task identifiers remain bare folder names. Historical manifests retain their
original paths and hashes; resolving a path never changes its evidence or hash.
"""
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def repository_path(relative, repo_root=REPO_ROOT):
    """Resolve current or historical task paths without changing file bytes.

    Active packages take precedence. When a whole task package has been moved
    to the backup or retired collection, old bare-folder and tasks/<folder>
    paths resolve to that collection.
    An absent file inside a current package never falls back to an archive.
    """
    root = Path(repo_root)
    path = Path(relative)
    if path.is_absolute():
        try:
            path = path.relative_to(root)
        except ValueError:
            return path
    if path.parts:
        if path.parts[0] == "tasks" and len(path.parts) > 1:
            folder = path.parts[1]
            if not (root / "tasks" / folder).is_dir():
                for collection in ("backup_tasks", "retired_tasks"):
                    if (root / collection / folder).is_dir():
                        path = Path(collection, *path.parts[1:])
                        break
        elif path.parts[0] not in ("backup_tasks", "retired_tasks", "home_backgrounds"):
            folder = path.parts[0]
            for collection in ("tasks", "backup_tasks", "retired_tasks"):
                if (root / collection / folder).is_dir():
                    path = Path(collection) / path
                    break
    current = root / path
    if path.parts and path.parts[0] == "home_backgrounds" and not current.exists():
        archived = root / "backup_tasks" / path
        if archived.exists():
            return archived
    return current
