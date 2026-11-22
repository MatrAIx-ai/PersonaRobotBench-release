"""Control-only BED386 worker with byte-verified native mechanics and explicit path adapter."""
import hashlib,json,sys,types
from pathlib import Path


def main():
    job=Path(__file__).resolve().parents[1]
    manifest=json.loads((job/'prepared.json').read_text());pin=manifest['bed_placement_adapter']
    if manifest['clip_id']!=386 or manifest['mode']not in pin['modes']or manifest['broker_command']is not None:
        raise ValueError('Only exact386 original controls are admitted')
    if '--planner-spool'in sys.argv or '--profile-handoff'in sys.argv or sys.argv[sys.argv.index('--mode')+1]!=manifest['mode']:
        raise ValueError('No model/profile execution or mode substitution')
    for name,digest in manifest['frozen_source_hashes'].items():
        if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen worker input changed: '+name)
    def load(name):
        path=job/'scripts'/name;raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=manifest['frozen_source_hashes']['scripts/'+name]:raise ValueError('Verified source changed')
        module=types.ModuleType('_verified_'+path.stem);module.__file__=str(path)
        exec(compile(raw,str(path),'exec'),module.__dict__);return module
    native=load('sign_cry_equivalence_probe.py').load_native(job,pin['native_modules'])
    adapter=load('sign_bed_placement_adapter.py')
    contract=Path(sys.argv[sys.argv.index('--contract')+1]);adapter.validate_contract(json.loads(contract.read_text()))
    native.SignHumanoidEnvironment=adapter.environment_class(native)
    receipt=dict(schema='bed386_placement_worker_source.v1',clip_id=386,mode=manifest['mode'],
        native_modules=pin['native_modules'],adapter=pin['files'],worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        control_action_sequence_modified=False,source_persona='N/A',model_calls=0,
        scope='Explicit placement path adapter only; unchanged original source/control actions/native scorer. No physical outcome inferred from this receipt.')
    if '--preflight'in sys.argv:
        print(json.dumps(dict(status='VERIFIED_BED_PLACEMENT_WORKER_NO_SDK',native_modules=pin['native_modules'],adapter=pin['files'],model_calls=0,simulator_calls=0)))
        return 0
    with(job.parent/'placement_worker_receipt.json').open('x')as f:json.dump(receipt,f,indent=2);f.write('\n')
    return native.main()
if __name__=='__main__':raise SystemExit(main())
