"""Private execution snapshot for an SSH host without repository credentials.

No simulator/model calls. Includes only explicit code, task and dataset roots;
never credentials, Git internals, model caches or previous episode outputs.
The result belongs in ignored outputs, not Git or a public PR.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOTS = ("scripts", "persona_robot_bench", "persona_bridge", "success_check", "configs", "manifests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-folders", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="+", choices=("arctic", "ntu120"), required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    private_root = (ROOT / "outputs").resolve()
    if not out.is_relative_to(private_root) or out.exists():
        parser.error("Use a fresh private file under this checkout's ignored outputs/")
    selected = set()

    def include(relative):
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(relative)
        paths = [path] if path.is_file() else path.rglob("*")
        for item in paths:
            rel = item.relative_to(ROOT)
            if any(part in (".git", "__pycache__", ".codex", "node_modules") for part in rel.parts):
                continue
            if item.name in ("auth.json", ".env", "credentials.json") or item.suffix in (".pyc", ".pyo"):
                continue
            if item.is_file():
                selected.add(rel.as_posix())

    for directory in CODE_ROOTS:
        include(directory)
    for path in ("motion_player/index.json", "motion_player/task_models/index.json", "motion_player/interaction/release_index.json"):
        include(path)
    for folder in args.task_folders:
        target = (ROOT / folder).resolve()
        if (target == ROOT or not target.is_relative_to(ROOT)
                or "/" in folder or "\\" in folder or not target.is_dir()):
            parser.error("Task folders must name direct repository children")
        include(folder)
    if "arctic" in args.datasets:
        include("data/raw/arctic_authorized")
        include("data/raw/arctic_artigrasp")
    if "ntu120" in args.datasets:
        include("data/raw/ntu120")
    for directory in ("persona_bridge", "scripts", "docs/v2d_task_readiness"):
        include(".runtime/v2d-profile/" + directory)
    records = []
    for relative in sorted(selected):
        path = ROOT / relative
        records.append({"path": relative, "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    profile_commit = subprocess.check_output(["git", "-C", ".runtime/v2d-profile", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = {"schema": "v2d_private_execution_snapshot.v1", "source_commit": commit,
                "profile_commit": profile_commit, "task_folders": args.task_folders,
                "datasets": args.datasets, "files": records,
                "scope": "Private execution copy; per-file bytes authoritative, may include explicitly uncommitted repair code. Never public redistribution or evidence of task/persona/model success."}
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=1, dereference=True) as archive:
        for row in records:
            archive.add(ROOT / row["path"], arcname=row["path"], recursive=False)
        info = tarfile.TarInfo("execution_snapshot.private.json")
        info.size = len(data); info.mode = 0o600
        archive.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    sidecar = out.with_suffix(out.suffix + ".manifest.json")
    sidecar.write_text(json.dumps({**manifest, "archive_sha256": digest}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(out), "sha256": digest, "file_count": len(records),
                      "source_bytes": sum(r["bytes"] for r in records), "archive_bytes": out.stat().st_size}))


if __name__ == "__main__":
    main()
