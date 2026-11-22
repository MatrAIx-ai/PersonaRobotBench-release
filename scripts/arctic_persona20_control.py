#!/usr/bin/env python3
"""Run an existing, never-executed exact-source control package in a fresh root.

The package/job/scene bytes and producer stay fixed. Only execution output paths
are new. The original executor stops before negatives when the positive fails.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import arctic_persona_pilot as common


def prepare(source,out):
    common.require(not out.exists(),'Fresh control output root required')
    original=json.loads(source.read_text());manifest=common.verify(original['producer_manifest'])
    m=json.loads(manifest.read_text());root=Path(m['producer_root']);python=Path(m['runtime']['python'])
    common.require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==m['producer_commit'],'Producer revision changed')
    helper=root/'scripts/prepare_arctic_frozen_controls.py'
    common.verify(m['files']['scripts/prepare_arctic_frozen_controls.py'])
    out.mkdir(parents=True);package=out/'package.json';package.write_bytes(source.read_bytes())
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    env.pop('PRB_ISAAC_LOCK_HELD',None)
    check=[str(python),'-B','-c',
        'import sys;sys.path.insert(0,sys.argv[1]);from prepare_arctic_frozen_controls import verify_package;verify_package(sys.argv[2],sys.argv[3]);print("PASS_EXACT_EXISTING_PACKAGE")',
        str(root/'scripts'),str(package),common.sha(package)]
    with (out/'preflight.log').open('x') as log:
        done=subprocess.run(check,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    common.require(done.returncode==0,'Frozen control preflight failed; retained output')
    command=[str(python),'-B',str(helper),'run','--package',str(package),'--package-sha256',common.sha(package),'--queue-seconds','3600']
    receipt={'status':'READY_EXACT_SOURCE_CONTROLS','source_package':common.artifact(source),'package':common.artifact(package),
        'producer_manifest':common.artifact(manifest),'source_number':original['exact_source']['identity']['number'],
        'command':command,'cwd':str(root),'shared_lock':m['runtime']['lock_path'],'new_model_calls':0,
        'max_physics_workers':3,'positive_first_stop_on_unexpected':True,'native_seconds_per_worker':120,'guard_seconds_per_worker':180}
    common.write(out/'control_handoff.json',receipt);print(json.dumps({'handoff':str(out/'control_handoff.json'),'source':receipt['source_number']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-package',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.source_package.resolve(),a.out.resolve())
