#!/usr/bin/env python3
"""Prepare and read a native replay check of the B05 ARCTIC bundle.

recheck700_native_worker.py runs unchanged. It finds a bundle only under
motion_player/bundles or an old workstation folder, so `prepare` assembles a
fresh input root the way motion_player.ensure_bundle fetches a pinned bundle:
git archive of the pinned commit, then full checksum validation.

`report` judges the output files, not the exit status. The worker hard-codes the
scope text "robot-only", which is wrong for this bundle: it holds two floating
hands and an object, without a G1. The worker's file stays as written and the
correct label goes beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from package_b05_arctic_replay import BUNDLE_NAME, NUMBERS, ROOT, STATUS, read, require, sha, validate_checksums

ACTUAL_SCOPE = ("Native Isaac kinematic replay of two floating Sharpa Wave hands and the ARCTIC object. No G1 body and "
                "no table. Three frames per link read back, three frames rendered. No physics, contact, task or persona "
                "evaluation.")
MINIMUM_CAPTURE_BYTES = 10_000


def prepare(args):
    target = args.input_root.resolve()
    require(not target.exists(), "Use a fresh input root; earlier attempts are retained")
    bundle = target / "motion_player/bundles" / BUNDLE_NAME
    bundle.parent.mkdir(parents=True)
    prefix = f"examples/real_human/{BUNDLE_NAME}"
    if args.from_dir:
        require(args.index is not None, "--from-dir needs --index")
        shutil.copytree(args.from_dir, bundle)
        shutil.copyfile(args.index, target / "motion_player/index.json")
        source = str(args.from_dir)
    else:
        registered = json.loads(subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{args.commit}:motion_player/index.json"],
            check=True, capture_output=True, text=True).stdout)
        rows = {row["number"]: row for row in registered["samples"]}
        pins = {rows[n]["playback"]["commit"] for n in NUMBERS}
        require(len(pins) == 1, "Rows must pin one package commit")
        pin = pins.pop()
        archive = target / "bundle.tar"
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", str(ROOT), "archive",
                        "--format=tar", "--output=" + str(archive), pin, prefix], check=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isdir():
                    continue
                require(member.isfile() and member.name.startswith(prefix + "/"), "Unexpected archive member")
                destination = bundle / member.name[len(prefix) + 1:]
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as stream, destination.open("wb") as sink:
                    shutil.copyfileobj(stream, sink)
        archive.unlink()
        (target / "motion_player/index.json").write_text(json.dumps(registered), encoding="utf-8")
        source = f"git archive {pin} {prefix}; index from {args.commit}"
    files = validate_checksums(bundle)
    (target / "scripts").mkdir()
    shutil.copyfile(ROOT / "scripts/standalone_motion_reader.py", target / "scripts/standalone_motion_reader.py")
    print(json.dumps({"input_root": str(target), "source": source, "checksum_files_verified": files}))


def report(args):
    index = {r["number"]: r for r in read(args.input_root / "motion_player/index.json")["samples"]}
    bundle = args.input_root / "motion_player/bundles" / BUNDLE_NAME
    rows = []
    for number in NUMBERS:
        row = {"number": number, "sample_id": index[number]["sample_id"], "user_id": index[number]["user_id"],
               "actual_scope": ACTUAL_SCOPE}
        path = args.output / f"{number:03d}/verification.json"
        problems = []
        if not path.is_file():
            row.update(status="MISSING_VERIFICATION", problems=["no verification.json"])
            rows.append(row)
            continue
        found = read(path)
        meta = read(bundle / index[number]["playback"]["metadata"])
        if found.get("status") != "PASS_ISAAC_RENDER":
            problems.append("worker status " + str(found.get("status")))
        if found.get("key") != index[number]["key"] or found.get("number") != number:
            problems.append("identity differs")
        if found.get("frames") != meta["frames"] or found.get("source_timestamps_updated") != meta["frames"]:
            problems.append("frame count differs")
        if found.get("motion_sha256") != sha(bundle / meta["motion"]):
            problems.append("motion hash differs")
        if found.get("bundle_checksums_sha256") != sha(bundle / "checksums.json"):
            problems.append("checksum inventory hash differs")
        captures = []
        for capture in found.get("captures", []):
            image = path.parent / capture["path"]
            size = image.stat().st_size if image.is_file() else 0
            if size < MINIMUM_CAPTURE_BYTES or hashlib.sha256(image.read_bytes()).hexdigest() != capture["sha256"]:
                problems.append("bad capture " + capture["path"])
            captures.append({"frame": capture["frame"], "path": capture["path"], "bytes": size,
                             "image_std": capture["image_std"], "sha256": capture["sha256"]})
        if len(captures) != 3:
            problems.append("expected three captures")
        scene = path.parent / "replay.usdc"
        row.update(status="PASS_ISAAC_RENDER" if not problems else "FAIL", problems=problems,
                   worker_status=found.get("status"), worker_scope_as_written=found.get("scope"),
                   worker_scope_is_wrong_for_this_bundle=True, bundle_status=STATUS,
                   frames=found.get("frames"), timestamps_updated=found.get("source_timestamps_updated"),
                   animation_readback=found.get("animation_readback"), max_matrix_error=found.get("max_matrix_error"),
                   mesh_count=found.get("mesh_count"), host=found.get("host"), elapsed_s=found.get("elapsed_s"),
                   isaac_version=found.get("isaac_version"), worker_error=found.get("error"),
                   scene_bytes=scene.stat().st_size if scene.is_file() else 0, captures=captures,
                   physics_evaluated=False, task_success="NOT_EVALUATED", persona_success="NOT_EVALUATED")
        rows.append(row)
    result = {"status": "PASS" if all(r["status"] == "PASS_ISAAC_RENDER" for r in rows) else "FAIL",
              "worker": "scripts/recheck700_native_worker.py", "worker_sha256": sha(ROOT / "scripts/recheck700_native_worker.py"),
              "samples": rows}
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "samples": [
        {k: r.get(k) for k in ("number", "status", "problems", "frames", "max_matrix_error", "mesh_count", "elapsed_s")}
        for r in rows]}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare")
    first.add_argument("--input-root", type=Path, required=True)
    first.add_argument("--commit", default="HEAD", help="Commit holding the registered index rows")
    first.add_argument("--from-dir", type=Path, help="Trial only: an unregistered build directory")
    first.add_argument("--index", type=Path, help="Trial only: index file with the rows")
    first.set_defaults(run=prepare)
    second = commands.add_parser("report")
    second.add_argument("--input-root", type=Path, required=True)
    second.add_argument("--output", type=Path, required=True)
    second.add_argument("--report", type=Path, required=True)
    second.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
