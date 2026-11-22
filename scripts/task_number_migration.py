"""Verify task-number-only layer changes against immutable capture hashes."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from scripts.repository_paths import repository_path

ROOT = Path(__file__).resolve().parents[1]
RECORD = "validation/task_number_migration.json"


@lru_cache(maxsize=1)
def migration_record():
    return json.loads((ROOT / RECORD).read_text())


def metadata_only_match(data, captured_hash, change):
    """Prove that reversing one header integer restores exact captured bytes."""
    if (captured_hash != change["capture_layer_sha256"]
            or hashlib.sha256(data).hexdigest() != change["current_layer_sha256"]):
        return False
    # Only customLayerData in the root-layer header may contain this change.
    header = re.match(rb"\A#usda 1\.0\n\(\n(.*?)\n\)\n", data, re.DOTALL)
    if not header:
        return False
    metadata = re.search(rb"(?m)^    customLayerData = \{\n(.*?)^    \}\n",
                         header[1], re.DOTALL)
    if not metadata:
        return False
    old = f'        int task_id = {change["captured_task_id"]}\n'.encode()
    new = f'        int task_id = {change["task_id"]}\n'.encode()
    if metadata[1].count(new) != 1 or data.count(new) != 1:
        return False
    restored = data.replace(new, old, 1)
    return hashlib.sha256(restored).hexdigest() == captured_hash


def captured_layer_matches(path, captured_hash, *, current_sha256=None):
    """Accept identical bytes or a fully verified recorded metadata migration."""
    path = Path(path).resolve()
    current_hash = current_sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
    if current_hash == captured_hash:
        return True
    if not path.is_relative_to(ROOT):
        return False
    relative = str(path.relative_to(ROOT))
    for change in migration_record()["tasks"].values():
        if repository_path(change["layer"], ROOT).resolve() == path:
            return metadata_only_match(path.read_bytes(), captured_hash, change)
    return False
