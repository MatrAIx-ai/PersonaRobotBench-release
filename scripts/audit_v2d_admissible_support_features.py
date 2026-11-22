"""Recompute descriptive hand-motion shares from admitted independent sources.

Only ARCTIC support records outside all47 assigned queries are loaded. These
native-sample descriptors are not calibrated persona rules or preferences.
Raw trajectories and actual feature values remain private on CS01.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

BASELINE_SHA='ab009df9d8a3524c7562359a2a9149f02bca7cae66931e2f0902ec7f6a762567'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def rotation_path(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():raise ValueError('Nonfinite source rotations')
    matrices=Rotation.from_rotvec(values.reshape(-1,3)).as_matrix().reshape(len(values),-1,3,3)
    delta=np.swapaxes(matrices[:-1],-1,-2)@matrices[1:]
    return float(Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude().sum())


def audit(project,licensed,baseline,output):
    if sha(baseline)!=BASELINE_SHA:raise ValueError('Unapproved historical feature baseline')
    historical=json.loads(baseline.read_text());catalog=json.loads((project/'motion_player/index.json').read_text())['samples']
    forbidden={r['sample_id'] for r in catalog if 454<=r['number']<=500};assert len(forbidden)==47
    query_hashes={r['source_sha256'] for r in historical['profiles'].values() if r.get('role')=='EVALUATION_TARGET'}
    output.mkdir(parents=True,exist_ok=False);cache={};rows=[];private=[];missing=[]
    for number in range(454,501):
        handoff_path=project/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{number}/policy_input.json'
        handoff=json.loads(handoff_path.read_text());user=handoff['binding']['user_id'];admitted=[]
        for record in handoff['support']:
            sid=record['support_id'];old=historical['profiles'].get(sid)
            if sid in forbidden or (old and old.get('role')=='EVALUATION_TARGET'):continue
            if sid.split('/')[0]!=user or (old and old['subject_id']!=user):raise ValueError('Foreign support identity')
            file=(licensed/'human_motion_data/raw_seqs'/(sid+'.mano.npy')).resolve()
            if not file.is_relative_to((licensed/'human_motion_data/raw_seqs').resolve()):raise ValueError('Support path escapes licensed source root')
            if not file.is_file():missing.append({'id':number,'support_id':sid,'reason':'Licensed raw source file not available'});continue
            if sid not in cache:
                before=sha(file)
                if before in query_hashes:raise ValueError('Admitted support aliases an assigned query trajectory')
                if old and before!=old['source_sha256']:raise ValueError('Original support motion changed')
                # Licensed local ARCTIC archives are trusted serialized dicts.
                raw=np.load(file,allow_pickle=True).item();features={}
                for side in ['left','right']:
                    trans=np.asarray(raw[side]['trans'],dtype=float)
                    if (trans.ndim!=2 or trans.shape[1]!=3 or len(trans)<2 or not np.isfinite(trans).all()
                        or (old and len(trans)!=old['frames']) or len(trans)!=len(raw[side]['rot']) or len(trans)!=len(raw[side]['pose'])):raise ValueError('Invalid source hand translation')
                    shape=np.asarray(raw[side]['shape'],dtype=float)
                    if shape.size!=10 or not np.isfinite(shape).all():raise ValueError('Constant source MANO shape required for translation-path correspondence')
                    if side=='right' and len(trans)!=len(raw['left']['trans']):raise ValueError('Mismatched source hand clocks')
                    features[side]=[float(np.linalg.norm(np.diff(trans,axis=0),axis=-1).sum()),rotation_path(raw[side]['rot']),rotation_path(raw[side]['pose'])]
                left,right=np.asarray(features['left']),np.asarray(features['right'])
                if np.any(left+right<=1e-8):raise ValueError('Undefined source hand-motion share')
                vector=left/(left+right);difference=float(np.max(abs(vector-np.asarray(old['dimensionless_style_vector'])))) if old else None
                assert sha(file)==before
                descriptor={'support_id':sid,'user_id':user,'frames':len(raw['left']['trans']),'raw_motion_sha256':before,
                    'left_share_order':['native_MANO_translation_path','global_hand_rotation_path','finger_articulation_path'],
                    'left_shares':vector.tolist(),'source_native_samples_preserved':True,
                    'historical_MANO_FK_feature_max_difference':difference,'historical_features_match':difference<1e-5 if old else None,
                    'source_verification':('Historical raw-file hash and MANO-FK descriptor match' if difference<1e-5 else 'Historical raw-file hash checked; MANO-FK mismatch') if old else 'Current licensed record hashed and format checked; no historical per-record FK baseline',
                    'scope':'Observed source behavior only; not preference, identity specificity or a calibrated cross-embodiment criterion'}
                serialized=json.dumps(descriptor,sort_keys=True,separators=(',',':'),allow_nan=False).encode();descriptor['descriptor_sha256']=hashlib.sha256(serialized).hexdigest();cache[sid]=descriptor
            descriptor=cache[sid];admitted.append({'support_id':sid,'source_record_sha256':record['source_record_sha256'],'raw_motion_sha256':descriptor['raw_motion_sha256'],'descriptor_sha256':descriptor['descriptor_sha256'],'historical_features_match':descriptor['historical_features_match']})
        private.append({'id':number,'query_id':handoff['binding']['query_id'],'independent_descriptors':[cache[r['support_id']] for r in admitted]})
        rows.append({'id':number,'admissible_support_inventory_count':len(handoff['support']),'independent_measured_descriptor_count':len(admitted),'supports':admitted,'query_trajectories_loaded':False,'persona_criterion_validated':False})
    result={'schema':'b07_admissible_source_behavior_audit.v1','historical_baseline_sha256':BASELINE_SHA,
        'unique_independent_source_records':len(cache),'ids_with_actual_behavior_descriptors':sum(r['independent_measured_descriptor_count']>0 for r in rows),
        'ids_with_two_or_more_descriptors':sum(r['independent_measured_descriptor_count']>=2 for r in rows),
        'historical_descriptor_matches':sum(d['historical_features_match'] is True for d in cache.values()),
        'records_without_historical_FK_baseline':sum(d['historical_features_match'] is None for d in cache.values()),'missing_source_records':missing,
        'source_motion_modified':False,'retiming':False,'persona_success_claim':False,'policy_conditioning_augmented':False,
        'limits':['Native-sample path shares depend on task, duration and sampling.','No validated source-to-G1 measured feature adapter or preference label.','The admissible support protocol is unchanged; all47 assigned queries are excluded.'], 'rows':rows}
    (output/'descriptors.private.json').write_text(json.dumps(private,indent=2))
    (output/'audit.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['project','licensed','baseline','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=audit(a.project,a.licensed,a.baseline,a.output);print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
