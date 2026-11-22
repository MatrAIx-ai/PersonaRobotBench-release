"""Download NVIDIA's public G1 and dependency files for offline loading/preview.

This stores the vendor files unmodified and writes an explicit provenance record.
Requires usd-core (or Isaac Sim Python), curl and network access.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
from urllib.parse import urljoin, urlparse, unquote
from pxr import Sdf
from task_logic import ROOT, read_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-variants", action="store_true", help="Also fetch Inspire, sensors and backpack assets")
    args = parser.parse_args()
    asset = read_config("robot.json")["public_asset_url"]
    base = asset.split("/Isaac/Robots/")[0] + "/"
    cache = ROOT / "assets" / "vendor"
    visited, records = set(), []
    def fetch(url):
        if url in visited:
            return
        visited.add(url)
        if not url.startswith(base):
            raise ValueError(f"Dependency outside expected asset tree: {url}")
        relative = unquote(url[len(base):])
        local = cache / relative
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2", url, "--output", str(local)], check=True)
        records.append({"url": url, "path": str(local.relative_to(ROOT)), "sha256": hashlib.sha256(local.read_bytes()).hexdigest()})
        if local.suffix.lower() in (".usd", ".usda", ".usdc"):
            layer = Sdf.Layer.FindOrOpen(str(local))
            if not layer:
                raise RuntimeError(f"Invalid USD layer: {local}")
            usd_text = re.sub(r"delete\s+(?:references|payload)\s*=\s*\[[^\]]*\]", "", layer.ExportToString(), flags=re.S)
            usd_text = re.sub(r"delete\s+(?:references|payload)\s*=\s*@[^@]+@", "", usd_text)
            dependencies = re.findall(r"@([^@]+)@", usd_text)
            for dependency in sorted(set(dependencies)):
                if not dependency or dependency.startswith("anon:"):
                    continue
                if dependency.endswith(".mdl") and "/" not in dependency:
                    continue  # Built-in Kit material module, not an asset-relative file.
                if not args.all_variants and any(s in dependency.lower() for s in ("inspire", "backpack", "_sensor", "thor")):
                    continue
                fetch(urljoin(url, dependency))
        print(f"Cached {relative}", flush=True)
    fetch(asset)
    (cache / "provenance.json").write_text(json.dumps({"source": "NVIDIA Isaac Sim 6.0 public asset server",
        "note": "Vendor files are unmodified. ThreeFinger and SimplifiedPhysX dependencies are cached; optional variants may require network.", "files": records}, indent=2)+"\n")
    print(f"Robot: {cache / unquote(asset[len(base):])}")

if __name__ == "__main__":
    main()
