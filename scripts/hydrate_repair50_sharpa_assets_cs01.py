"""Hydrate only Sharpa robot assets, verifying each official Git-LFS object.

Does not scan/fetch the rest of the monorepo. Signed transfer URLs/headers are
used only in memory and are never included in receipts or logs.
"""
from pathlib import Path
import hashlib
import json
import re
import urllib.request

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
repo=root/'work/v2d_runtime_8c778f9';base=repo/'robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
files=[];report=[]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


for relative in ('meshes/sharpa_wave','xmls/sharpawave','urdfs/sharpawave'):
    for path in (base/relative).rglob('*'):
        if not path.is_file() or path.is_symlink():continue
        with path.open('rb') as f:head=f.read(1024)
        if not head.startswith(b'version https://git-lfs.github.com/spec/v1'):continue
        oid=re.search(rb'oid sha256:([a-f0-9]{64})',head)[1].decode()
        size=int(re.search(rb'size (\d+)',head)[1])
        assert path.resolve().is_relative_to(repo.resolve()) and 0<size<100*1024*1024
        cached=repo/f'.git/lfs/objects/{oid[:2]}/{oid[2:4]}/{oid}'
        files.append({'path':path,'oid':oid,'size':size,'cache':cached,'pointer':path.read_bytes()})
missing={f['oid']:f for f in files if not f['cache'].exists()}
actions={}
if missing:
    body={'operation':'download','transfers':['basic'],
          'objects':[{'oid':oid,'size':f['size']} for oid,f in missing.items()]}
    request=urllib.request.Request('https://github.com/nvidia-isaac/video_to_data.git/info/lfs/objects/batch',
        data=json.dumps(body).encode(),headers={'Accept':'application/vnd.git-lfs+json','Content-Type':'application/vnd.git-lfs+json'})
    with urllib.request.urlopen(request,timeout=30) as response:
        result=json.load(response)
    for item in result['objects']:
        assert 'error' not in item,'Official LFS did not provide the requested public asset'
        actions[item['oid']]=item['actions']['download']
for entry in files:
    path=entry['path'];cached=entry['cache'];origin='VERIFIED_LFS_CACHE'
    if cached.exists():
        assert cached.stat().st_size==entry['size'] and sha(cached)==entry['oid']
        data=cached.read_bytes()
    else:
        action=actions[entry['oid']];assert action['href'].startswith('https://')
        request=urllib.request.Request(action['href'],headers=action.get('header',{}))
        with urllib.request.urlopen(request,timeout=60) as response:data=response.read()
        origin='OFFICIAL_PUBLIC_LFS_BATCH'
    assert len(data)==entry['size'] and hashlib.sha256(data).hexdigest()==entry['oid']
    assert path.read_bytes()==entry['pointer'],'Do not overwrite a changed source file'
    temporary=path.with_name(path.name+'.hydrating')
    with temporary.open('xb') as f:f.write(data)
    assert sha(temporary)==entry['oid'];temporary.replace(path)
    report.append({'path':path.relative_to(repo).as_posix(),'sha256':entry['oid'],'bytes':len(data),'origin':origin})
output=root/'outputs/repair50_20261019/sharpa_asset_hydration.json'
output.write_text(json.dumps({'source_revision':'8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef','assets':report,
    'robot_meshes_modified':False,'source_motion_modified':False,'credentials_or_signed_urls_recorded':False},indent=2))
print(json.dumps({'verified_hydrated_files':len(report),'bytes':sum(f['bytes'] for f in report)}))
