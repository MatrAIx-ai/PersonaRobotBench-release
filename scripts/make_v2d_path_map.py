"""Generate byte-preserving V2D aliases from retained copies and pinned producers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
from v2d_path_map import sha, load, LEGACY


def refs(value):
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            yield value
        for child in value.values():
            yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


def producer_mount(repo, commit, target):
    """A frozen producer at its exact commit, or its bound claude_code descendant; never another checkout."""
    target = Path(target).resolve(strict=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=target, text=True).strip()
    if head == commit:
        return dict(target=str(target), commit=commit, role='frozen_producer')
    binding = Path(repo) / 'configs/persona_run/v2d_claude_code_producers.json'
    bound = json.loads(binding.read_text())['producers'].get(commit) if binding.is_file() else None
    if bound is None or head != bound['commit']:
        raise ValueError(f'Producer checkout {target} is at {head}: neither frozen producer {commit} '
                         'nor its bound claude_code producer')
    # Usable only with --backend claude_code: the dispatcher keeps the exact frozen commit for codex/api.
    return dict(target=str(target), commit=head, frozen_commit=commit, role='claude_code_producer')


def generate(repo, clips, producers, runtime, asset_root=None):
    repo = Path(repo).resolve(strict=True)
    config = json.loads((repo/'configs/persona_run/v2d_official.json').read_text())
    manifest = repo/config['manifest']
    if sha(manifest) != config['manifest_sha256']:
        raise ValueError('Official manifest hash mismatch')
    release = json.loads(manifest.read_text())
    rows = [r for r in release['rows'] if clips is None or r['clip_id'] in clips]
    if clips is not None and {r['clip_id'] for r in rows} != set(clips):
        raise ValueError('Select only official cohort IDs')
    mounts = {str(LEGACY/'PersonaRobotBench-source-adapter-repair-20261113'):
              dict(target=str(repo), role='release_checkout')}
    missing_producers = []
    for row in rows:
        spec = row['producer']
        origin = spec.get('path') or spec.get('root')
        if spec.get('kind') == 'release_checkout':
            mounts[origin] = dict(target=str(repo), role='release_checkout')
        else:
            commit = spec['commit']; target = producers.get(commit)
            if target is None:
                missing_producers.append(dict(source=origin, commit=commit))
            else:
                mounts[origin] = producer_mount(repo, commit, target)
    if runtime:
        mounts[str(LEGACY/'PersonaRobotBench')] = dict(target=str(Path(runtime).resolve(strict=True)), role='runtime_layout')
    # Index retained, versioned input bytes. Filenames alone never authorize a
    # replacement. Candidate copies must match the frozen original SHA-256.
    wanted = {r['sha256'] for row in rows for r in refs(row)}
    copies = {}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=repo).decode().split('\0')
    paths = [repo/name for name in tracked if name and name.startswith(('reports/','configs/','manifests/','results/'))]
    # Newly retained cases are included before the first publication commit too.
    paths += list((repo/'reports/v2d_persona20_20261114/wlasl/frozen_inputs01').glob('clip*/cases.json'))
    for path in sorted(set(paths)):
        if path.is_file() and path.stat().st_size < 16*1024*1024:
            digest = sha(path)
            if digest in wanted:
                copies.setdefault(digest, path)
    if asset_root:
        asset_root = Path(asset_root).resolve(strict=True)
        inventory = json.loads((asset_root/'ASSET_MANIFEST.json').read_text())
        verified=set()
        for row in inventory['files']:
            path = asset_root/row['archive_path']
            if row['sha256'] not in verified:
                if not path.is_file() or sha(path) != row['sha256']:
                    raise ValueError('Packaged asset hash mismatch: '+row['source_path'])
                verified.add(row['sha256'])
            if row['sha256'] in wanted:copies.setdefault(row['sha256'],path)
        view=asset_root/'mapped'
        if not view.is_dir():raise ValueError('Run restore_v2d_runtime_assets.py first to create the verified asset view')
        for directory in view.iterdir():
            source=str(LEGACY/directory.name)
            if directory.is_dir() and source not in mounts:
                mounts[source]=dict(target=str(directory),role='packaged_asset_tree')
    unresolved = {}
    for row in rows:
        for ref in refs(row):
            origin = Path(ref['path'])
            if not origin.is_absolute() or not origin.is_relative_to(LEGACY):
                continue
            path = copies.get(ref['sha256'])
            if path is not None:
                mounts[str(origin)] = dict(target=str(path), sha256=ref['sha256'], role='verified_retained_copy')
                continue
            matching = [k for k in mounts if origin == Path(k) or origin.is_relative_to(k)]
            if matching:
                parent = max(matching, key=len)
                item = mounts[parent]; candidate = Path(item['target'])/origin.relative_to(parent)
                if candidate.is_file() and sha(candidate) == ref['sha256']:
                    continue
            unresolved[(str(origin), ref['sha256'])] = dict(path=str(origin), sha256=ref['sha256'])
    return dict(schema='v2d.path_map/1', source_version=release['version'],
                manifest_sha256=config['manifest_sha256'], clip_ids=[r['clip_id'] for r in rows],
                mounts=[dict(source=source, **value) for source,value in sorted(mounts.items())],
                missing_producers=list({r['source']:r for r in missing_producers}.values()),
                unresolved_bound_references=list(unresolved.values()),
                original_bytes_modified=False,
                scope='Exact-byte aliases; unresolved references may be historical or execution dependencies. Inventory/prepare distinguish them; not a scene-readiness certificate.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--clips',type=int,nargs='+')
    p.add_argument('--producer',action='append',default=[],metavar='COMMIT=CHECKOUT')
    p.add_argument('--runtime-root',type=Path)
    p.add_argument('--asset-root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); producers={}
    for value in a.producer:
        key,path=value.split('=',1)
        if key in producers:raise ValueError('Duplicate producer commit')
        producers[key]=path
    data=generate(a.repo,a.clips,producers,a.runtime_root,a.asset_root)
    with a.out.open('x') as f:json.dump(data,f,indent=2);f.write('\n')
    load(a.out)
    print(json.dumps(dict(path_map=str(a.out.resolve()),samples=len(data['clip_ids']),mounts=len(data['mounts']),missing_producers=len(data['missing_producers']),unresolved_bound_references=len(data['unresolved_bound_references']),new_model_calls=0),indent=2))


if __name__=='__main__':main()
