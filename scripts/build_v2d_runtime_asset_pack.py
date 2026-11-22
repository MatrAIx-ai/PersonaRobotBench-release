"""Collect existing V2D assets and hash-bound inputs, without changing bytes.

The supplement is not an Isaac installation and does not certify clean-machine
physics execution. Original paths become namespace aliases via make_v2d_path_map.
"""
from __future__ import annotations
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PREFIX=Path('/home/haichao/code')
SUFFIXES={'.usd','.usda','.usdc','.usdz','.obj','.stl','.mtl','.png','.jpg','.jpeg',
          '.exr','.hdr','.json','.yaml','.yml','.txt','.csv','.py','.sh','.kit',
          '.npz','.npy','.pt','.pth','.onnx','.gz','.urdf','.xml','.md','.toml'}
TEXT={'.json','.yaml','.yml','.txt','.csv','.py','.sh','.kit','.md','.toml','.usda','.urdf','.xml','.mtl'}
SECRET=re.compile(rb'\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,})\b')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def references(value):
    if isinstance(value,dict):
        if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str):
            yield value['path'],value['sha256']
        for k,v in value.items():
            if isinstance(k,str) and k.startswith(str(PREFIX)+'/') and isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v):
                yield k,v
            yield from references(v)
    elif isinstance(value,list):
        for v in value:yield from references(v)
    elif isinstance(value,str) and value.startswith(str(PREFIX)+'/'):
        yield value,None

def build(out,pack=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'configs/persona_run/v2d_official.json').read_text())
    release=json.loads((ROOT/config['manifest']).read_text())
    queue=deque();files={};skips={};mismatches=[];parsed=set();seeds=[]
    def add(path,expected=None,reason='bound_input',depth=0):
        path=Path(path)
        if not path.is_absolute():path=ROOT/path
        name=str(path)
        if not path.is_relative_to(PREFIX):return
        if any(part in {'.git','.ssh','.codex','.config','__pycache__','site-packages','python_deps','renderer_recovery'} or part.startswith(('.venv','.env')) for part in path.parts):
            skips[name]='external_runtime_or_private_configuration';return
        if path.suffix.lower() not in SUFFIXES:
            if path.is_file():skips[name]='outside_runtime_asset_allowlist'
            return
        if (path.name.startswith(('trace.', 'measured_state', 'raw_contact', 'raw_flow'))
                and any(part in {'actual','results','archives','episode','evidence'} for part in path.parts)
                and not any(part in {'positive','negative','controls','native_controls_run01'} for part in path.parts)):
            skips[name]='historical_execution_measurement_not_scene_asset';return
        if not path.is_file():
            if expected:skips[name]='missing_bound_file'
            return
        if path.stat().st_size>512*1024*1024:
            skips[name]='larger_than_512MiB_external_dependency';return
        if name in files:
            if expected and files[name]['sha256']!=expected:mismatches.append(dict(path=name,expected=expected,actual=files[name]['sha256']))
            return
        digest=sha(path)
        if expected and expected!=digest:
            mismatches.append(dict(path=name,expected=expected,actual=digest));return
        if path.suffix.lower() in TEXT and SECRET.search(path.read_bytes()):
            raise ValueError('Credential-like token detected; file excluded before packaging: '+name)
        files[name]=dict(source_path=name,sha256=digest,bytes=path.stat().st_size,
                         archive_path='blobs/'+digest,reason=reason)
        if path.suffix.lower()=='.json' and path.stat().st_size<16*1024*1024 and depth<2:queue.append((path,depth))
    for row in release['rows']:
        # Reference action metrics remain in the existing handoff. Seed only
        # the executable binding, public input and criterion for this supplement.
        for name in ['public_input','private_criterion','execution_binding_source','execution_binding']:
            for path,expected in references(row[name]):add(path,expected)
        binding=row['execution_binding']
        if row['dataset']=='arctic':
            scene=binding['prepared_scene']['path'];directory=Path(scene).parent
            for p in directory.rglob('*'):
                if p.is_file():add(p,reason='source_specific_prepared_scene')
    # Complete original robot asset directories; relative USD sublayers and
    # textures must travel together, not just their entrypoints.
    origins={PREFIX/'PersonaRobotBench-source-adapter-repair-20261113',ROOT}
    for row in release['rows']:
        spec=row['producer'];origins.add(Path(spec.get('path') or spec.get('root')))
    for origin in origins:
        for relative in ['data/isaac/gait3d_b10_stepping/assets/G1',
                         'examples/real_human/signing_humanoid_cohort24/shared/assets',
                         'examples/real_human/signing_humanoid_cohort38/shared/assets']:
            directory=origin/relative
            if directory.is_dir():
                seeds.append(str(directory))
                for path in directory.rglob('*'):
                    if path.is_file():add(path,reason='complete_native_robot_asset_directory')
    while queue:
        path,depth=queue.popleft()
        if str(path) in parsed:continue
        parsed.add(str(path))
        try:value=json.loads(path.read_bytes())
        except (ValueError,UnicodeDecodeError):continue
        child_refs=list(references(value))
        # A frozen producer manifest can inventory the entire multi-dataset
        # repository. Retain its bytes; restore that code using its pinned Git
        # commit rather than copying tens of thousands of unrelated artifacts.
        if len(child_refs)>1000:
            skips[str(path)+'#expansion']='large_repository_inventory_requires_pinned_git_checkout'
            continue
        for child,expected in child_refs:add(child,expected,reason='transitive_recorded_dependency',depth=depth+1)
        if len(files)>60000:raise ValueError('Unexpectedly broad dependency graph; inspect before packaging')
    # USD assets may refer to other binary layers or textures with no JSON entry.
    # Extract their dependency closure using USD without initializing Isaac.
    try:
        from pxr import UsdUtils
    except ImportError:
        raise RuntimeError('Use the existing USD Python (pxr) for asset closure') from None
    usd_unresolved={};usd_seen=set()
    for name in list(files):
        path=Path(name)
        if path.suffix.lower() not in {'.usd','.usda','.usdc'} or name in usd_seen:continue
        try:layers,assets,unresolved=UsdUtils.ComputeAllDependencies(name)
        except Exception as exc:usd_unresolved[name]=[type(exc).__name__];continue
        for layer in layers:
            if layer.realPath:usd_seen.add(layer.realPath);add(layer.realPath,reason='usd_layer_dependency')
        for asset in assets:add(asset,reason='usd_asset_dependency')
        if unresolved:usd_unresolved[name]=list(map(str,unresolved))
    unique={r['sha256']:r for r in files.values()}
    manifest=dict(schema='v2d.runtime_asset_supplement/1',version=release['version'],
        manifest_sha256=sha(ROOT/config['manifest']),sample_count=release['sample_count'],
        files=list(files.values()),asset_directory_seeds=seeds,omitted=skips,hash_mismatches=mismatches,
        unresolved_usd=usd_unresolved,unique_blobs=len(unique),unique_bytes=sum(r['bytes'] for r in unique.values()),
        original_bytes_modified=False,new_model_calls=0,new_simulations=0,
        json_dependency_expansion_depth=2,
        scope='Existing assets plus bound inputs and two JSON dependency levels; complete USD closure is attempted independently. External Isaac/runtime dependencies and unresolved files are explicit; not clean-machine execution certification.')
    (out/'ASSET_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if pack:
        with zipfile.ZipFile(out/'PersonaRobotBench_V2D_Runtime_Assets_20261114.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            z.write(out/'ASSET_MANIFEST.json','ASSET_MANIFEST.json')
            for digest,row in sorted(unique.items()):
                if sha(row['source_path'])!=digest:raise ValueError('Input changed during packaging')
                z.write(row['source_path'],'blobs/'+digest)
    print(json.dumps({k:manifest[k] for k in ['version','sample_count','unique_blobs','unique_bytes']}|dict(logical_paths=len(files),omitted=len(skips),hash_mismatches=len(mismatches),unresolved_usd=len(usd_unresolved)),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--pack',action='store_true');a=p.parse_args();build(a.out,a.pack)
