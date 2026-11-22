"""Adapt released standalone scenes to the existing local replay verifier."""
import hashlib,json
from pathlib import Path
ACTORS=('g1','left','right')
META_NAME='sample.json'
def safe_path(base,name):
    path=(Path(base)/name).resolve(strict=True)
    if not path.is_relative_to(Path(base).resolve()) or Path(base,name).is_symlink():
        raise ValueError('Unsafe standalone asset path')
    return path
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_inventory(base):
    base=Path(base)
    items=json.loads(safe_path(base,'checksums.json').read_text(encoding='utf-8'))['files']
    names=set()
    for item in items:
        if item['path'] in names:raise ValueError('Duplicate inventory entry')
        names.add(item['path']);path=safe_path(base,item['path'])
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Standalone checksum mismatch: '+item['path'])
    actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() and p.name!='checksums.json'}
    if actual!=names:raise ValueError('Unexpected standalone files')
    return json.loads(safe_path(base,META_NAME).read_text(encoding='utf-8'))
def matrices(positions,quaternions):
    import numpy as np
    from scipy.spatial.transform import Rotation
    q=np.asarray(quaternions)
    out=np.zeros(q.shape[:-1]+(4,4))
    out[...,:3,:3]=Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(q.shape[:-1]+(3,3))
    out[...,:3,3]=positions;out[...,3,3]=1
    return out
def compose_sample(base,key):
    global ACTORS
    import numpy as np
    from pxr import Usd,Sdf,UsdUtils
    meta=validate_inventory(base)
    ACTORS=tuple(meta.get('actors',('g1','left','right')))
    if meta['dataset']+'/'+meta['sample_id']!=key:raise ValueError('Standalone sample identity mismatch')
    with np.load(safe_path(base,meta['motion']),allow_pickle=False) as source:
        arrays={k:source[k].copy() for k in source.files}
    times=arrays['target_times_seconds']
    if len(times)!=meta['frames'] or not np.isfinite(times).all() or not np.all(np.diff(times)>0):
        raise ValueError('Invalid standalone source clock')
    filename=safe_path(base,meta['animated_scene'])
    original=Usd.Stage.Open(str(filename))
    if not original:raise ValueError('Cannot open standalone scene')
    layer=Sdf.Layer.CreateAnonymous('standalone.usda');layer.TransferContent(original.GetRootLayer())
    UsdUtils.ModifyAssetPaths(layer,lambda ref:str((filename.parent/ref).resolve()) if ref else ref)
    return Usd.Stage.Open(layer),meta,arrays
