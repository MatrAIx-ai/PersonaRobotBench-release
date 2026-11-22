"""Audit identity and independent support; exploratory source-style contrast.

No demographic success rules, fabricated preferences, or target leakage.
Style ranks are diagnostics, never physical/task/persona-success certificates.
"""
from pathlib import Path
import argparse,json,hashlib,traceback,numpy as np,torch,smplx
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
root=Path('/home/myid/zl00705/RoboBench_interaction_20261010');licensed=root/'data/private/arctic47_authorized_20261019'
plan=json.loads((licensed/'acquisition_plan.json').read_text());targets={r['sample_id'] for r in plan['samples']}
supports={s for r in plan['samples'] for s in r['independent_same_object_action_support']};assert not targets&supports
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
torch.set_num_threads(2)
models={};model_hashes={}
expected={'left':'c4022f7083f2ca7c78b2b3d595abbab52debd32b09d372b16923a801f0ea6a30',
          'right':'45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767'}
for side in ('left','right'):
    file=licensed/f'body_models/mano_v1_2/models/MANO_{side.upper()}.pkl';assert sha(file)==expected[side]
    model_hashes[side]=expected[side];models[side]=smplx.MANO(str(file),is_rhand=side=='right',use_pca=False,flat_hand_mean=False,batch_size=1).cpu().eval()
def rotational_path(v):
    rot=Rotation.from_rotvec(np.asarray(v).reshape(-1,3));shape=np.asarray(v).shape
    matrices=rot.as_matrix().reshape(shape[0],-1,3,3)
    delta=np.swapaxes(matrices[:-1],-1,-2)@matrices[1:]
    return float(Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude().sum())
profiles={};failures=[]
for sid in sorted(targets|supports):
    file=licensed/'human_motion_data/raw_seqs'/(sid+'.mano.npy');before=sha(file)
    try:
        raw=np.load(file,allow_pickle=True).item();features={};points={};n=len(raw['left']['rot'])
        for side,model in models.items():
            frames=[]
            with torch.inference_mode():
                for begin in range(0,n,64):
                    end=min(n,begin+64);batch=end-begin
                    output=model(global_orient=torch.as_tensor(raw[side]['rot'][begin:end],dtype=torch.float32),
                        hand_pose=torch.as_tensor(raw[side]['pose'][begin:end],dtype=torch.float32),
                        transl=torch.as_tensor(raw[side]['trans'][begin:end],dtype=torch.float32),
                        betas=torch.as_tensor(raw[side]['shape'],dtype=torch.float32).reshape(1,10).expand(batch,10),return_verts=True)
                    frames.append(output.joints[:,0].cpu().numpy().copy())
            wrist=np.concatenate(frames);assert wrist.shape==(n,3) and np.isfinite(wrist).all();points[side]=wrist
            features[side]={'wrist_path_m':float(np.linalg.norm(np.diff(wrist,axis=0),axis=-1).sum()),
                            'global_rotation_path_rad':rotational_path(raw[side]['rot']),
                            'finger_articulation_path_rad':rotational_path(raw[side]['pose'])}
        values=[]
        for name in ('wrist_path_m','global_rotation_path_rad','finger_articulation_path_rad'):
            left,right=features['left'][name],features['right'][name];assert left+right>1e-8;values.append(left/(left+right))
        assert sha(file)==before
        profiles[sid]={'subject_id':sid.split('/')[0],'object_action':'_'.join(sid.split('/')[1].split('_')[:2]),
                       'role':'EVALUATION_TARGET' if sid in targets else 'INDEPENDENT_SUPPORT',
                       'frames':n,'source_sha256':before,'dimensionless_style_vector':values,
                       'left_share_feature_order':['wrist_translation_path','global_hand_rotation_path','finger_articulation_path'],
                       'source_modified':False}
        print('SOURCE_STYLE',sid,n,flush=True)
    except Exception:failures.append({'sample_id':sid,'error':traceback.format_exc()})
    (a.output/'progress.json').write_text(json.dumps({'decoded':len(profiles),'failures':failures},indent=2))
samples=[]
for row in plan['samples']:
    sid=row['sample_id'];matched=row['independent_same_object_action_support'];item={'id':row['id'],'sample_id':sid,'source_subject_id':row['user_id'],
        'evidence_link':row['evidence_link'],'independent_support_ids':matched,'demographic_fields_used_for_scoring':False,
        'target_in_support_set':bool(sid in supports),'source_persona_success':'NOT_VALIDATED','task_success':'NOT_VALIDATED'}
    assert sid.split('/')[0]==row['user_id'];assert all(s.split('/')[0]==row['user_id'] and s not in targets for s in matched)
    item['identity_and_split_audit']='PASS' if sid in profiles and all(s in profiles for s in matched) else 'MISSING_PROFILE'
    if not matched:item['behavioral_evidence_status']='NO_INDEPENDENT_MATCHED_SUPPORT'
    elif sid in profiles and all(s in profiles for s in matched):
        query=np.array(profiles[sid]['dimensionless_style_vector']);label=profiles[sid]['object_action'];pool={}
        for s in supports:
            if s in profiles and profiles[s]['object_action']==label:pool.setdefault(profiles[s]['subject_id'],[]).append(profiles[s]['dimensionless_style_vector'])
        contrasts=sorted([{'subject_id':subject,'distance':float(np.linalg.norm(query-np.mean(values,axis=0))),'support_count':len(values)} for subject,values in pool.items()],key=lambda x:x['distance'])
        item.update(behavioral_evidence_status='EXPLORATORY_SOURCE_STYLE_CONTRAST_ONLY',
                    same_identity_support_count=len(matched),source_identity_rank=next((i+1 for i,x in enumerate(contrasts) if x['subject_id']==row['user_id']),None),
                    candidate_identities=len(contrasts),contrasts=contrasts,
                    limitations=['No validated individual preference labels; nearest profile is not persona success.',
                                 'Single-session supports do not establish stable preferences or causal identity effects.',
                                 'Equal-weight, dimensionless motion shares; fixed before evaluation; no threshold tuned to force a rank.'])
    samples.append(item)
report={'scope':'SOURCE_PERSONA_IDENTITY_SUPPORT_AND_EXPLORATORY_STYLE_AUDIT',
        'status':'PASS_SOURCE_IDENTITY_AND_SUPPORT_AUDIT' if not failures and len(profiles)==len(targets|supports) else 'FAIL_SOURCE_PROFILE_AUDIT',
        'samples':samples,'profiles':profiles,
        'failures':failures,'source_identity_audits_passed':sum(x['identity_and_split_audit']=='PASS' for x in samples),
        'no_matched_support_count':sum(not x['independent_support_ids'] for x in samples),
        'unique_independent_support_clips':len(supports),'evaluated_target_clips':len(targets),
        'all_original_frames_retained':not failures and len(profiles)==len(targets|supports),'retiming':False,'model_sha256':model_hashes,
        'source_persona_success_claim':False,'physical_success_claim':False,'astra_validation':'NOT_RUN'}
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('samples','profiles','failures')}),flush=True)
