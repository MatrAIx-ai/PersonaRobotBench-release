"""Verify an extracted asset supplement and restore missing native assets.

Existing different files are never overwritten. Historical inputs remain in
content-addressed storage and are exposed through the generated path map.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
from make_v2d_path_map import generate, LEGACY
from v2d_path_map import sha, load


def restore(asset_root, repo, producers):
    asset_root=Path(asset_root).resolve(strict=True);repo=Path(repo).resolve(strict=True)
    manifest=json.loads((asset_root/'ASSET_MANIFEST.json').read_text())
    if manifest.get('schema')!='v2d.runtime_asset_supplement/1':raise ValueError('Unknown asset manifest')
    config=json.loads((repo/'configs/persona_run/v2d_official.json').read_text())
    if manifest['manifest_sha256']!=config['manifest_sha256']:raise ValueError('Asset pack belongs to another official manifest')
    release=json.loads((repo/config['manifest']).read_text())
    roots={str(LEGACY/'PersonaRobotBench-source-adapter-repair-20261113'):repo}
    for row in release['rows']:
        spec=row['producer'];origin=spec.get('root') or spec.get('path')
        if spec.get('kind')=='release_checkout':roots[origin]=repo
        elif spec.get('commit') in producers:roots[origin]=Path(producers[spec['commit']]).resolve(strict=True)
    checked={};installed=[];existing=0;conflicts=[]
    for row in manifest['files']:
        relative=Path(row['archive_path'])
        if relative.parts!=('blobs',row['sha256']):raise ValueError('Unexpected blob path')
        source=asset_root/relative
        if row['sha256'] not in checked:
            if source.is_symlink() or source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:
                raise ValueError('Asset checksum mismatch: '+row['source_path'])
            checked[row['sha256']]=True
        origin=Path(row['source_path'])
        if not origin.is_relative_to(LEGACY) or '..' in origin.parts:raise ValueError('Invalid legacy asset path')
        view=asset_root/'mapped'/origin.relative_to(LEGACY)
        view.parent.mkdir(parents=True,exist_ok=True)
        if not view.exists():
            try:os.link(source,view)
            except OSError:shutil.copyfile(source,view)
        elif sha(view)!=row['sha256']:raise ValueError('Mapped asset view was changed')
        for prefix,target_root in roots.items():
            if not origin.is_relative_to(prefix):continue
            relative=origin.relative_to(prefix)
            if not relative.parts or any(p in {'.git','.ssh','.config','.codex'} for p in relative.parts):
                continue
            target=target_root/relative
            if target.exists():
                if not target.is_file() or sha(target)!=row['sha256']:
                    conflicts.append(str(target));continue
                existing+=1;continue
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.parent.resolve().is_relative_to(target_root):raise ValueError('Asset target escapes checkout')
            try:os.link(source,target)
            except OSError:shutil.copyfile(source,target)
            installed.append(str(target))
    return dict(verified_blobs=len(checked),restored_files=len(installed),matching_existing_files=existing,
                existing_different_files_preserved=conflicts)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset-root',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--clips',nargs='+',type=int)
    p.add_argument('--producer',action='append',default=[],metavar='COMMIT=CHECKOUT');p.add_argument('--runtime-root',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError('Use a fresh path-map output')
    producers=dict(value.split('=',1) for value in a.producer)
    result=restore(a.asset_root,a.repo,producers)
    config=generate(a.repo,a.clips,producers,a.runtime_root,a.asset_root)
    with a.out.open('x') as f:json.dump(config,f,indent=2);f.write('\n')
    load(a.out)
    print(json.dumps(dict(status='ASSETS_VERIFIED_PATH_MAP_WRITTEN',**result,path_map=str(a.out.resolve()),
        missing_producers=config['missing_producers'],unresolved_bound_reference_count=len(config['unresolved_bound_references']),
        new_model_calls=0,new_simulations=0,scope='Asset integrity and alias creation; run inventory/prepare before inference'),indent=2))

if __name__=='__main__':main()
