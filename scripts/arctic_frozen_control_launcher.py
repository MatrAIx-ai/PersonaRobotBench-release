"""Execute an explicit native control from a hash-bound producer checkout.

This adds import provenance only. Native mechanics, reset, source binding,
measurements and scoring are supplied by the unchanged frozen worker.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path, PurePosixPath
import sys


def artifact(path):
    path=Path(path).resolve(strict=True)
    data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def read_manifest(path, expected_sha):
    path=Path(path).resolve(strict=True)
    if artifact(path)['sha256']!=expected_sha:raise ValueError('Producer manifest hash changed')
    value=json.loads(path.read_text())
    if value.get('schema_version')!='arctic.frozen_control_producer/1':raise ValueError('Unknown producer manifest')
    root=Path(value['producer_root']).resolve(strict=True)
    for relative, expected in value['files'].items():
        logical=PurePosixPath(relative)
        if logical.is_absolute() or '..' in logical.parts or not logical.parts:raise ValueError('Unconfined producer path')
        target=root/relative
        if not target.resolve(strict=True).is_relative_to(root):raise ValueError('Producer file escapes immutable checkout')
        if artifact(target)!=expected:raise ValueError('Frozen producer bytes changed: '+relative)
    for record in value['runtime_files']:
        if artifact(record['path'])!=record:raise ValueError('Selected runtime executable/wrapper changed')
    return value


def module_paths(manifest):
    root=Path(manifest['producer_root'])
    result={}
    for relative in manifest['files']:
        if not relative.endswith('.py'):continue
        parts=list(PurePosixPath(relative).with_suffix('').parts)
        if parts[-1]=='__init__':parts.pop()
        if not parts:continue
        result['.'.join(parts)]=root/relative
        if parts[0]=='scripts' and len(parts)>1:result['.'.join(parts[1:])]=root/relative
    return result


class OriginRecorder:
    def __init__(self, manifest, receipt):
        self.manifest=manifest
        self.root=Path(manifest['producer_root']).resolve()
        self.paths=module_paths(manifest)
        self.receipt=Path(receipt)
        if self.receipt.exists():raise FileExistsError(self.receipt)
        self.data=dict(schema_version='arctic.executed_module_origins/1',status='IMPORTS_OBSERVED',
            producer_root=str(self.root),modules={},executed_source_sha256={},
            bytecode_policy='compile_verified_source_bytes_no_pyc',source_persona_outcome='NOT_VALIDATED',model_calls=0)

    def check(self, name, origin):
        expected=self.paths[name].resolve(strict=True)
        if Path(origin).resolve(strict=True)!=expected:raise ImportError('Repository module loaded from another origin: '+name)
        record=artifact(expected)
        if record!=self.manifest['files'][str(expected.relative_to(self.root))]:raise ImportError('Imported producer bytes changed: '+name)
        return record

    def record(self, name, origin, source):
        record=self.check(name,origin)
        executed=hashlib.sha256(source).hexdigest()
        if executed!=record['sha256']:raise ImportError('Executed source bytes differ: '+name)
        self.data['modules'][name]=record
        self.data['executed_source_sha256'][name]=executed
        temporary=self.receipt.with_suffix(self.receipt.suffix+'.tmp')
        temporary.write_text(json.dumps(self.data,indent=2)+'\n');temporary.replace(self.receipt)


class OriginLoader(importlib.abc.Loader):
    def __init__(self, loader, recorder, name, origin):
        self.loader,self.recorder,self.name,self.origin=loader,recorder,name,origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        expected=self.recorder.check(self.name,self.origin)
        source=Path(self.origin).read_bytes()
        if hashlib.sha256(source).hexdigest()!=expected['sha256']:raise ImportError('Producer changed before compilation')
        # PYTHONDONTWRITEBYTECODE does not prevent reading a stale/adversarial
        # .pyc. Compile exactly the bytes that were checked, without cache use.
        exec(compile(source,self.origin,'exec',dont_inherit=True),module.__dict__)
        self.recorder.record(self.name,module.__file__,source)


class OriginFinder(importlib.abc.MetaPathFinder):
    def __init__(self, recorder):self.recorder=recorder

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.recorder.paths:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.origin is None:raise ImportError('Frozen repository module is unavailable: '+fullname)
        self.recorder.check(fullname,spec.origin)
        spec.loader=OriginLoader(spec.loader,self.recorder,fullname,spec.origin)
        return spec


def verify_receipt(manifest, receipt, job):
    root=Path(manifest['producer_root']).resolve()
    value=json.loads(Path(receipt).read_text())
    if value.get('producer_root')!=str(root):raise ValueError('Import receipt belongs to another producer')
    if (value.get('bytecode_policy')!='compile_verified_source_bytes_no_pyc' or
            set(value.get('executed_source_sha256',{}))!=set(value['modules'])):
        raise ValueError('Executed source-byte proof is incomplete')
    required={'arctic_g1_grasp_run','arctic_g1_grasp_sensors','arctic_g1_reset',
              'arctic_grasp_physx','prepare_arctic_g1_candidate'}
    if not required.issubset(value['modules']):raise ValueError('Native worker import origins are incomplete')
    paths=module_paths(manifest)
    for name,record in value['modules'].items():
        if name not in paths or artifact(paths[name])!=record:raise ValueError('Observed module origin/hash differs')
        if manifest['files'][str(paths[name].relative_to(root))]!=record:raise ValueError('Observed module was not frozen')
        if value['executed_source_sha256'][name]!=record['sha256']:raise ValueError('Observed source bytes were not executed')
    for record in job['worker_sources']:
        path=Path(record['path'])
        if not path.is_relative_to(root) or manifest['files'].get(str(path.relative_to(root)))!=record:
            raise ValueError('Native job depends on a mutable/outside producer')
    return value


def reject_preloaded(recorder):
    for name in sys.modules:
        if name in recorder.paths:raise ImportError('Preloaded repository module has no executed-byte proof: '+name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--worker',type=Path,required=True)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--origin-receipt',type=Path,required=True)
    parser.add_argument('--wall-seconds',type=float,default=120.)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    manifest=read_manifest(args.manifest,args.manifest_sha256)
    root=Path(manifest['producer_root']).resolve()
    if args.worker.resolve()!=root/'scripts/arctic_g1_grasp_run.py':raise ValueError('Wrong frozen native worker')
    if Path(__file__).resolve()!=root/'scripts/arctic_frozen_control_launcher.py':raise ValueError('Launcher must execute from the frozen checkout')
    if (str(Path(sys.executable).absolute())!=manifest['runtime']['python'] or
            artifact(sys.executable)!=manifest['runtime_files'][0]):raise ValueError('Interpreter differs from frozen runtime')
    mutable=Path(manifest['original_mutable_root']).resolve()
    sys.path[:]=[str(root/'scripts'),str(root),*[p for p in sys.path if p and not Path(p).resolve().is_relative_to(mutable)]]
    recorder=OriginRecorder(manifest,args.origin_receipt)
    reject_preloaded(recorder)
    sys.meta_path.insert(0,OriginFinder(recorder))
    worker=importlib.import_module('arctic_g1_grasp_run')
    job,_=worker.load_job(args.job)
    verify_receipt(manifest,args.origin_receipt,job)
    if args.preflight_only:
        print(json.dumps({'status':'FROZEN_IMPORTS_AND_JOB_PREFLIGHT_VERIFIED','model_calls':0}))
        return 0
    sys.argv=[str(args.worker),'run','--job',str(args.job),'--out',str(args.out),'--wall-seconds',str(args.wall_seconds)]
    return worker.main()


if __name__=='__main__':raise SystemExit(main())
