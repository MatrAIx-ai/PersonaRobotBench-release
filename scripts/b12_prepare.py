"""Validate inventories and run fresh serialized physical controls before inference."""
import json, subprocess, sys
from pathlib import Path
from b12_queue import BASE, ROOT, atomic, sha, utc
from b12_signing_ids import B12_IDS
from components_runtime import resolve_runtime
from motion_player import ensure_bundle

def main():
    raise RuntimeError("Owner-waiver workflow retired: see outputs/claims/B12_B13_semantic_20261019/progress.json")
    index=json.loads((ROOT/'motion_player/index.json').read_text()); records=[]
    for identity in B12_IDS:
        row=next(r for r in index['samples'] if r['number']==identity)
        bundle=ensure_bundle(row,index['commit'])
        records.append(dict(id=identity,source=row,bundle=str(bundle),inventory_sha256=sha(bundle/'checksums.json'),status='VALIDATED_PUBLISHED_INVENTORY'))
    atomic(BASE/'source_inventory.json',dict(utc=utc(),records=records,source_fidelity_not_promoted=True))
    runtime=resolve_runtime(ROOT)
    for mode,name in [('control','positive_attempt01'),('no_action','negative_attempt01')]:
        with (BASE/(name+'.log')).open('x') as log:
            subprocess.run(['flock',str(runtime.lock_path),*runtime.command([str(ROOT/'scripts/components_signing_diagnostic.py'),'--clip','201','--mode',mode,'--assets',str(ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'),'--out',str(BASE/name)])],env=runtime.environment(ROOT),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=450)
    positive=json.loads((BASE/'positive_attempt01/verification.json').read_text()); negative=json.loads((BASE/'negative_attempt01/verification.json').read_text())
    assert positive['status']==negative['status']=='EXECUTED'
    assert positive['implementation_sha256']==negative['implementation_sha256']==sha(ROOT/'scripts/components_signing_diagnostic.py')
    assert positive['actuation_control']['measured_delta_rad']>=.1
    assert positive['actuation_control']['max_joint_error_rad']<=.2
    assert negative['no_action_max_drift_rad']<=.03
    atomic(BASE/'controls_gate.json',dict(status='PASS',positive=positive['actuation_control'],noop_drift=negative['no_action_max_drift_rad'],implementation_sha256=positive['implementation_sha256']))
if __name__=='__main__':main()
