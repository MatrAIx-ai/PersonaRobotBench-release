"""Fetch the public NVIDIA G1 USD closure and pretrained flat-velocity policy.

The checkpoint is Isaac Lab's public `Isaac-Velocity-Flat-G1-v0` rsl_rl policy.
That task spawns `G1_MINIMAL_CFG`, whose USD is
`{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1_minimal.usd`, so that asset is the
one the driver runs. `Isaac/Robots/Unitree/G1/g1.usd` is a different, 29-DoF
model and is fetched only so its joint layout can be compared in the manifest.

Files land in <out>/tree/<version>/Isaac/... with every URL, byte count and
sha256 in <out>/manifest.json. Nothing downloaded is executed here: USD layers
are parsed for external references and the checkpoint is only hashed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/'
USD_VERSION = '6.0'
POLICY_VERSION = '5.1'
POLICY_REL = 'Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt'
# (version, root usd). The first entry is the asset the driver loads.
USD_ROOTS = [(USD_VERSION, 'Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd'),
             (POLICY_VERSION, 'Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd'),
             (USD_VERSION, 'Isaac/Robots/Unitree/G1/g1.usd')]
POLICY_VERSIONS = [POLICY_VERSION, '6.0', '5.0', '4.5']
MAX_FILES = 400


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
        headers = {k: response.headers.get(k) for k in ('ETag', 'Last-Modified')}
    dest.write_bytes(data)
    return dict(url=url, path=str(dest), bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(), **headers)


def fetch_closure(out, version, root):
    from pxr import Sdf
    base = BUCKET + version + '/'
    tree = out / 'tree' / version
    queue, seen, records, missing = [root], set(), [], []
    while queue:
        rel = queue.pop(0)
        if rel in seen:
            continue
        if len(seen) >= MAX_FILES:
            raise RuntimeError('Dependency budget exceeded')
        seen.add(rel)
        url = urllib.parse.urljoin(base, rel)
        if not url.startswith(base):
            raise ValueError('Dependency outside official versioned asset root: ' + url)
        dest = tree / rel
        try:
            records.append(download(url, dest))
        except urllib.error.HTTPError as error:
            missing.append(dict(url=url, status=error.code))
            print('MISSING', error.code, rel, flush=True)
            continue
        print(version, rel, records[-1]['bytes'], flush=True)
        if dest.suffix in ('.usd', '.usda', '.usdc'):
            layer = Sdf.Layer.FindOrOpen(str(dest))
            for dep in layer.GetExternalReferences():
                if not dep or dep.startswith('anon:'):
                    continue
                resolved = urllib.parse.urljoin(url, dep)
                if resolved.startswith(base):
                    queue.append(resolved[len(base):])
                else:
                    missing.append(dict(url=resolved, status='outside_versioned_root'))
    return records, missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'outputs/v2d_tasks/_g1_walk_dev/assets')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(bucket=BUCKET, driver_usd=str(a.out/'tree'/USD_VERSION/USD_ROOTS[0][1]),
                    policy=str(a.out/'policy'/POLICY_VERSION/'checkpoint.pt'),
                    usd_roots=[], policies=[])
    for version in POLICY_VERSIONS:
        record = download(BUCKET+version+'/'+POLICY_REL, a.out/'policy'/version/'checkpoint.pt')
        manifest['policies'].append(dict(version=version, **record))
        print('policy', version, record['sha256'], flush=True)
    for version, root in USD_ROOTS:
        records, missing = fetch_closure(a.out, version, root)
        manifest['usd_roots'].append(dict(version=version, root=root, files=records, missing=missing))
    (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(policies=[(r['version'], r['sha256']) for r in manifest['policies']],
                          usd_roots=[(r['version'], r['root'], len(r['files']), sum(f['bytes'] for f in r['files']), len(r['missing']))
                                     for r in manifest['usd_roots']]), indent=2))


if __name__ == '__main__':
    main()
