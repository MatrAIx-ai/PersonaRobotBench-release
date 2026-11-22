"""Fetch public NVIDIA H1 USD dependencies into the B09 local asset tree."""
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
from pxr import Sdf

BASE = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/'
OUT = Path(__file__).resolve().parents[1] / 'outputs/claims/B09_full_20261019/h1_assets/tree'
queue = ['Isaac/Robots/Unitree/H1/h1.usd']
seen = set()
records = []
while queue:
    rel = queue.pop(0)
    if rel in seen:
        continue
    if len(seen) >= 200:
        raise RuntimeError('Dependency budget exceeded')
    seen.add(rel)
    url = urllib.parse.urljoin(BASE, rel)
    if not url.startswith(BASE):
        raise ValueError('Dependency outside official versioned asset root')
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(url, timeout=40).read()
    dest.write_bytes(data)
    records.append(dict(url=url, path=str(dest), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    if dest.suffix in ('.usd', '.usda', '.usdc'):
        layer = Sdf.Layer.FindOrOpen(str(dest))
        dependencies = layer.GetExternalReferences()
        for dep in dependencies:
            if not dep or dep.startswith('anon:'):
                continue
            resolved = urllib.parse.urljoin(url, dep)
            if not resolved.startswith(BASE):
                raise ValueError('External dependency outside root: ' + resolved)
            queue.append(resolved[len(BASE):])
    (OUT.parent / 'dependency_acquisition.json').write_text(json.dumps(records, indent=2))
    print(rel, len(data), flush=True)
