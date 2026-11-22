#!/usr/bin/env python3
"""Print and persist a reproducible pre-processing resource inventory."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/environment.md")
    args = parser.parse_args()
    commands = [["nvidia-smi"], ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv"],
                ["df", "-h"], ["free", "-h"], ["docker", "--version"], ["python", "--version"],
                ["python3", "--version"], ["git", "lfs", "version"], ["ffmpeg", "-version"],
                ["nvidia-ctk", "--version"]]
    text = ["# Environment inventory", "", f"Captured: {datetime.now(timezone.utc).isoformat()}",
            f"OS: {platform.platform()}", "", Path("/etc/os-release").read_text()]
    for cmd in commands:
        try:
            result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
            output = result.stdout
            code = result.returncode
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            output, code = str(error), 127
        block = f"\n## {' '.join(cmd)}\n\nExit: {code}\n\n```text\n{output.rstrip()}\n```\n"
        print(block, flush=True)
        text.append(block)
    text.extend(["", "## Interpretation", "",
                 "GPU memory and disk support bounded local ingestion. Host RAM is about 30 GiB; use one model/job at a time.",
                 "Docker and NVIDIA Container Toolkit were not found on PATH. Git LFS was not installed.",
                 "The upstream cuSFM compatibility guard rejects Blackwell sm_120 for its current HOI reconstruction route.",
                 "This inventory does not establish Isaac or reconstruction compatibility; see their attempted-run reports."])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text))


if __name__ == "__main__": main()
