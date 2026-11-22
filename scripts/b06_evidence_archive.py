"""Streaming, credential-checked evidence archives with regular-file allowlists.

Adapted from the verified clip-412 delivery builder. Source datasets, mesh
files and authentication state are rejected. Large archives retain every
member and are split into 32 MiB parts for repository publication.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tarfile

MIB=1024**2
FORBIDDEN_PARTS={'.codex','.git','.venv','__pycache__','node_modules'}
AUTH_NAMES={'auth.json','credentials.json','cookies.sqlite','cookies.sqlite3','.env','.netrc','.npmrc'}
RAW_SUFFIXES={'.obj','.ply','.stl','.parquet','.npy','.npz','.hdf5','.h5','.fbx','.glb','.gltf','.bvh','.pkl','.pickle','.urdf','.usd','.usdc','.usdz'}
MEDIA={'.png','.gif','.mp4'}
SECRET_PATTERNS={
 'github_classic_token':rb'gh[pousr]_[A-Za-z0-9]{20,}',
 'github_fine_grained_token':rb'github_pat_[A-Za-z0-9_]{20,}',
 'api_secret_key':rb'sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}',
 'aws_access_key':rb'AKIA[0-9A-Z]{16}',
 'private_key':rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',
 'authorization_bearer':rb'(?i:bearer)\s+[A-Za-z0-9._~+/-]{24,}',
 'literal_credential_assignment':rb'''(?i:api[_-]?key|access[_-]?token|password|secret)["']?\s*[:=]\s*["'][A-Za-z0-9_+/=-]{24,}["']''',
}
SECRET=re.compile(b'|'.join(b'(?:'+value+b')'for value in SECRET_PATTERNS.values()))


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as stream:
  for block in iter(lambda:stream.read(MIB),b''):h.update(block)
 return h.hexdigest()


def artifact(path):
 path=Path(path);return{'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}


def scan(path):
 path=Path(path)
 if path.suffix.lower()in MEDIA:return 0
 total,overlap=0,b'';opener=gzip.open if path.suffix=='.gz'else open
 with opener(path,'rb')as stream:
  for block in iter(lambda:stream.read(256*1024),b''):
   if SECRET.search(overlap+block):raise ValueError('Credential scan failed; matched values are withheld')
   overlap=block[-512:];total+=len(block)
 return total


def safe_file(path):
 path=Path(path)
 if path.is_symlink()or not stat.S_ISREG(path.lstat().st_mode):raise ValueError('Evidence must be a regular non-symlink file')
 if any(part in FORBIDDEN_PARTS for part in path.parts)or path.name in AUTH_NAMES or path.name.startswith('.env.'):
  raise ValueError('Authentication/cache path is excluded')
 if path.suffix.lower()in RAW_SUFFIXES:raise ValueError('Raw licensed dataset/mesh extension is excluded')


def collect(root,directories,additional=()):
 root=Path(root).resolve(strict=True);files={};excluded=[]
 for directory in directories:
  directory=Path(directory);directory.resolve(strict=True).relative_to(root)
  if directory.is_symlink()or not directory.is_dir():raise ValueError('Use explicit real evidence directories')
  for path in directory.rglob('*'):
   name=path.relative_to(root).as_posix()
   if any(part in FORBIDDEN_PARTS for part in path.relative_to(directory).parts)or path.name in AUTH_NAMES or path.name.startswith('.env.'):
    if path.is_file():excluded.append(name)
    continue
   if path.is_dir()and not path.is_symlink():continue
   safe_file(path);path.resolve(strict=True).relative_to(directory.resolve());files[name]=path
 for path in additional:
  path=Path(path);safe_file(path);files[path.resolve(strict=True).relative_to(root).as_posix()]=path
 return files,excluded


def build(directory,name,members,*,single_limit=90*MIB,part_size=32*MIB):
 if not 0<single_limit<=90*MIB or not 0<part_size<=32*MIB:raise ValueError('Archive/part publication bounds exceed the declared limits')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
 entries=[];scanned=0
 for member,path in sorted(members.items()):
  require_name=Path(member)
  if require_name.is_absolute()or'..'in require_name.parts or'\\'in member:raise ValueError('Unsafe tar member name')
  safe_file(path);scanned+=scan(path);item=artifact(path)
  entries.append({'path':member,'bytes':item['bytes'],'sha256':item['sha256']})
 if not entries:raise ValueError('Empty evidence archive')
 archive=directory/name
 with archive.open('xb')as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=3,mtime=0)as zipped:
   with tarfile.open(fileobj=zipped,mode='w|',format=tarfile.PAX_FORMAT)as tar:
    for item in entries:
     info=tarfile.TarInfo(item['path']);info.size=item['bytes'];info.mode=0o644
     info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
     with Path(members[item['path']]).open('rb')as stream:tar.addfile(info,stream)
  raw.flush();os.fsync(raw.fileno())
 expected={row['path']:row for row in entries};observed=set()
 with tarfile.open(archive,'r|gz')as tar:
  for member in tar:
   if not member.isfile()or member.name not in expected or member.name in observed or member.uid or member.gid:
    raise ValueError('Unexpected/nonregular/duplicate archive member')
   h=hashlib.sha256();size=0
   with tar.extractfile(member)as stream:
    for block in iter(lambda:stream.read(MIB),b''):h.update(block);size+=len(block)
   if size!=expected[member.name]['bytes']or h.hexdigest()!=expected[member.name]['sha256']:raise ValueError('Archived bytes differ')
   observed.add(member.name)
 if observed!=set(expected):raise ValueError('Incomplete evidence archive')
 for item in entries:
  path=Path(members[item['path']])
  if path.stat().st_size!=item['bytes']or sha(path)!=item['sha256']:raise ValueError('Evidence changed during publication')
 whole=artifact(archive);parts=[]
 if whole['bytes']>single_limit:
  with archive.open('rb')as stream:
   for index in range(1,100000):
    block=stream.read(part_size)
    if not block:break
    part=directory/(name+f'.part{index:03d}')
    with part.open('xb')as target:target.write(block)
    parts.append(artifact(part))
  # Verify full byte identity through the published part order as well.
  h=hashlib.sha256();size=0
  for part in parts:
   with Path(part['path']).open('rb')as stream:
    for block in iter(lambda:stream.read(MIB),b''):h.update(block);size+=len(block)
  if size!=whole['bytes']or h.hexdigest()!=whole['sha256']:raise ValueError('Split archive differs from the full stream')
 return{'archive':whole,'parts':parts,'files':entries,'file_count':len(entries),
  'total_uncompressed_file_bytes':sum(row['bytes']for row in entries),
  'credential_scan':{'status':'PASS','matched_tokens':0,'text_and_decompressed_trace_bytes_scanned':scanned,
                     'patterns':list(SECRET_PATTERNS),'binary_media_not_text_scanned':sorted(MEDIA)},
  'archive_verification':{'all_members_stream_read':True,'all_member_hashes_match':True,'all_source_hashes_rechecked':True,
                        'regular_files_only':True,'split_stream_verified':bool(parts),'uid':0,'gid':0},
  'licensed_raw_motion_or_mesh_datasets_included':False,'auth_state_included':False,
  'native_scene_reference_files_included':True}


def reassembly_argv(name,parts,expected_sha):
 code="import hashlib,pathlib,sys; out=pathlib.Path(sys.argv[1]); h=hashlib.sha256(); f=out.open('xb');\nfor name in sys.argv[3:]:\n with pathlib.Path(name).open('rb') as s:\n  for b in iter(lambda:s.read(1048576),b''): f.write(b); h.update(b)\nf.close(); assert h.hexdigest()==sys.argv[2], 'Reassembled SHA256 differs'; print(h.hexdigest(),out)"
 return['python3','-c',code,name,expected_sha,*[Path(part['path']).name for part in parts]]
