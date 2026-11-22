"""Prove only exact410's duplicate released recording, not a general ID rule."""
import argparse
import json
from pathlib import Path
import numpy as np
import arctic_persona_pilot as common


def prove(out):
    root=Path(__file__).resolve().parents[1];staging=common.STAGING
    acquisition=Path('/home/haichao/code/PersonaRobotBench/outputs/scale100/arctic/ready_manifest_attempt01_before_duplicate_exclusion.json')
    author=staging/'data/raw/arctic_artigrasp/provenance.json'
    official=next(r for r in json.loads(acquisition.read_text())['samples'] if r['sample_id']=='s07/box_grab_01')
    a=json.loads(author.read_text());common.require(a['sample_id']=='s7/box_grab_01','Foreign author sample')
    pairs=[];arrays={}
    for field,suffix in [('motion','mano'),('articulated_object_motion','object')]:
        recorded=next(r for r in official['provenance']['source_files'] if r['archive_member']==f'raw_seqs/s07/box_grab_01.{suffix}.npy')
        common.require(recorded['reused_original'] is False and recorded['acquisition']=='Exact authorized HTTP 206 ZIP member; CRC verified','Not independent official archive provenance')
        prior=next(r for r in a['artifacts'] if r['source_path'].endswith(f'/s7/box_grab_01.{suffix}.npy'))
        x=common.verify({'path':prior['local_path'],'sha256':prior['sha256']})
        y=common.verify({'path':str(staging/recorded['local_path']),'sha256':recorded['sha256']})
        common.require(x.resolve()!=y.resolve() and prior['sha256']==recorded['sha256'],'Recording bytes differ or official file aliases author file')
        common.require(x.read_bytes()==y.read_bytes(),'Original payloads differ')
        pairs.append({'field':field,'author_artifact':common.artifact(x),'official_artifact':common.artifact(y),
                      'official_archive_record':recorded,'author_distribution_record':prior})
        arrays[suffix]=(np.load(x,allow_pickle=suffix=='mano'),np.load(y,allow_pickle=suffix=='mano'))
    x,y=arrays['object'];common.require(np.array_equal(x,y) and x.shape==(725,7),'Object array differs')
    checks=[]
    for side in ('left','right'):
        x,y=arrays['mano'][0].item()[side],arrays['mano'][1].item()[side]
        common.require(set(x)==set(y),'MANO fields differ')
        for key in x:
            common.require(np.array_equal(x[key],y[key]),'MANO measurement differs')
            checks.append({'side':side,'field':key,'shape':list(np.asarray(x[key]).shape),'exact_equal':True})
    common.write(out,{'schema':'arctic.persona20.exact_recording_identity/1','clip_id':410,
        'status':'PROVEN_SAME_RELEASED_HAND_OBJECT_RECORDING_ONLY','retained_catalog_id':'s7/box_grab_01',
        'official_recording_id':'s07/box_grab_01','official_source_subject_id':official['source_subject_id'],
        'frames':725,'original_payloads_byte_identical':True,'mano_fields':checks,'pairs':pairs,
        'general_s7_to_s07_rule_asserted':False,'demographic_behaviour_inferred':False,
        'existing_manifest_or_original_source_modified':False,'new_model_calls':0,'new_simulations':0,
        'support_eligibility_scope':'A separately versioned contract may use official s07 other-object recordings for this byte-identical recording. Query recording must remain excluded from its own calibration. No original catalog identity is rewritten.',
        'native_qualification':'NOT_INHERITED; own box geometry/reset/controls and source-path closure still required',
        'cohort_replacement':'NOT_PERFORMED; original frozen20 including blocked433 retained pending own-source readiness',
        'inputs':[common.artifact(p) for p in (acquisition,author,root/'manifests/arctic.json',root/'scripts/scale100_ntu_arctic.py',Path(__file__))]})
    print('PROVEN_SAME_RELEASED_HAND_OBJECT_RECORDING_ONLY')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prove(a.out.resolve())
