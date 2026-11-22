#!/usr/bin/env python3
"""Freeze 20 source-only developmental geometry contracts before new Astra trials.

No task outcome or robot trajectory participates in calibration. Native scene
qualification and new model execution are distinct subsequent gates.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import arctic_persona_pilot as geometry

ROOT=Path(__file__).resolve().parents[1]
STAGING=geometry.STAGING
IDS=(401,406,411,412,413,414,416,418,421,425,426,432,433,439,440,447,448,456,457,465)
VERSION='arctic.persona20.history_geometry/1'


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def select(records, index):
    ids={r['sample_id']:r['number'] for r in index if r['dataset']=='arctic'}
    queries=sorted((r for r in records if r['action'].startswith('grab ') and r['source_subject_id']!='s7'),key=lambda r:ids[r['sample_id']])
    geometry.require(tuple(ids[r['sample_id']] for r in queries)==IDS,'Frozen official-grab selection changed')
    rows=[]
    for q in queries:
        object_name=q['action'].split(' ',1)[1]
        others=[r for r in records if r['user_id']==q['user_id'] and r['sample_id']!=q['sample_id'] and r['action'].split(' ',1)[1]!=object_name]
        grabs=[r for r in others if r['action'].startswith('grab ')]
        chosen=grabs if len(grabs)>=3 else others
        geometry.require(len(chosen)>=3,'Insufficient independent support for '+q['sample_id'])
        rows.append({'clip_id':ids[q['sample_id']],'sample_id':q['sample_id'],'user_id':q['user_id'],'semantic_action':q['action'],
            'support_scope':'MATCHED_GRAB' if len(grabs)>=3 else 'MIXED_INTENT_OTHER_OBJECT_MANIPULATION',
            'support_ids':sorted(r['sample_id'] for r in chosen),'criterion_status':'PLANNED',
            'new_model_status':'NOT_RUN','new_task_success':None,'new_physical_quality':None,'persona_constraints_pass':None})
    return rows


def extract(record, models, out, inputs):
    import torch
    sid=record['sample_id'];paths={k:STAGING/record['files'][k] for k in ('motion','articulated_object_motion')}
    for p in paths.values():
        source=next(x for x in record['provenance']['source_files'] if x['local_path']==str(p.relative_to(STAGING)))
        geometry.require(geometry.sha(p)==source['sha256'],'Released source changed')
        inputs[str(p)]=geometry.artifact(p)
    hands=np.load(paths['motion'],allow_pickle=True).item();obj=np.load(paths['articulated_object_motion'],allow_pickle=False)
    geo=geometry.source_geometry(record,inputs);center=geometry.source_centers(obj,geo);wrist={}
    for side,model in models.items():
        h=hands[side]
        with torch.no_grad():
            decoded=model(global_orient=torch.as_tensor(h['rot']).float(),hand_pose=torch.as_tensor(h['pose']).float(),
                betas=torch.as_tensor(h['shape']).float()[None].expand(len(obj),-1),transl=torch.as_tensor(h['trans']).float())
        wrist[side]=decoded.joints[:,0].numpy()
    f,dl,dr=geometry.balance(wrist['left'],wrist['right'],center)
    cached=STAGING/f'data/processed/humanoid_source/arctic_scale100/{sid.replace("/","__")}/body_decode_run01/source_decode.json'
    receipt=json.loads(cached.read_text());geometry.require(receipt['sample_id']==sid and receipt['user_id']==record['user_id'],'Body check source differs')
    bodypath=geometry.verify(receipt['motion']);inputs[str(cached)]=geometry.artifact(cached);inputs[str(bodypath)]=geometry.artifact(bodypath)
    for entry in receipt['source_artifacts']:
        if Path(entry['path']).name.endswith(('.mano.npy','.object.npy','.smplx.npy')):
            p=geometry.verify(entry);inputs[str(p)]=geometry.artifact(p)
    body=np.load(bodypath,allow_pickle=False)['smplx_joints_world_m'];bf,_,_=geometry.balance(body[:,20],body[:,21],center)
    fit=max(float(np.linalg.norm(wrist[side]-body[:,j],axis=1).max()) for side,j in [('left',20),('right',21)])
    name=sid.replace('/','__');p=out/(name+'.npz')
    np.savez_compressed(p,frame_index=np.arange(len(obj)),left_wrist_m=wrist['left'],right_wrist_m=wrist['right'],
        object_surface_centroid_m=center,right_proximity_share=f,left_distance_m=dl,right_distance_m=dr)
    result={'sample_id':sid,'user_id':record['user_id'],'semantic_action':record['action'],'frames':len(obj),
        'median_right_proximity_share':float(np.median(f)),'smplx_crosscheck_median':float(np.median(bf)),
        'fit_crosscheck_max_wrist_difference_m':fit,'geometry':geo,'measurements':geometry.artifact(p),'source_record_sha256':canonical_sha(record)}
    geometry.write(out/(name+'.json'),result);return result


def prepare(out,snapshot):
    import smplx,torch
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/'manifests/arctic.json';index=ROOT/'motion_player/index.json'
    records=json.loads(manifest.read_text())['samples'];byid={r['sample_id']:r for r in records}
    selected=select(records,json.loads(index.read_text())['samples'])
    snapshot_rows={int(r['clip_id']):r for r in csv.DictReader(snapshot.open())}
    protocol={'schema':VERSION,'selection':'All 20 official released grab sources; legacy s7 alias410 excluded, no score-based selection',
        'query_ids':list(IDS),'feature':'median(d_left/(d_left+d_right))','reference':'MANO joint0 wrist to full articulated visual surface-area centroid',
        'bounds':'inclusive min/max of independent same-user support medians',
        'supports':'All different-object grab histories if >=3; otherwise all different-object manipulations, with mixed intent separately labelled',
        'frame_policy':'All original source rows and all actual robot trace rows including settling; no outcome/contact/phase filtering',
        'actor_input':'Released profile plus descriptive independent measured histories; no private bounds or query trajectory',
        'original_source_persona_claimed':False,'query_motion_used_for_criterion':False,'robot_feature_used_to_choose_criterion':False,
        'prior_task_outcomes_known_but_not_used_for_calibration':True,'new_model_calls':0,'simulations':0,'rows':selected}
    geometry.write(out/'selection.json',protocol)
    inputs={str(p):geometry.artifact(p) for p in (manifest,index,snapshot,Path(__file__),Path(geometry.__file__))}
    modeldir=STAGING/'data/raw/licensed_models/mano_v1_2/models';models={}
    for side in ('left','right'):
        p=modeldir/f'MANO_{side.upper()}.pkl';geometry.require(geometry.sha(p)==geometry.MANO_SHA[side],'Licensed model differs')
        inputs[str(p)]=geometry.artifact(p);models[side]=smplx.MANO(str(modeldir),is_rhand=side=='right',use_pca=False,flat_hand_mean=False)
    for module in ('smplx.body_models','smplx.lbs'):
        p=Path(sys.modules[module].__file__);inputs[str(p)]=geometry.artifact(p)
    feature_dir=out/'independent_features';feature_dir.mkdir()
    support_ids=sorted({sid for row in selected for sid in row['support_ids']})
    features={sid:extract(byid[sid],models,feature_dir,inputs) for sid in support_ids}
    sys.path.insert(0,str(ROOT))
    from v2d_profile_handoff import load_public_handoff
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    for row in selected:
        number=row['clip_id'];directory=out/f'clip{number}';directory.mkdir();supports=[features[s] for s in row['support_ids']]
        bounds=[min(x['median_right_proximity_share'] for x in supports),max(x['median_right_proximity_share'] for x in supports)]
        q=byid[row['sample_id']];query_geo=geometry.source_geometry(q,inputs)
        criterion={'schema':VERSION,'clip_id':number,'query_id':row['sample_id'],'user_id':row['user_id'],'support_scope':row['support_scope'],
            'feature':protocol['feature'],'frozen_bounds_inclusive':bounds,'supports':supports,'query_object_geometry':query_geo,
            'fit_crosscheck_max_wrist_difference_m':max(x['fit_crosscheck_max_wrist_difference_m'] for x in supports),
            'original_criteria_changed':False,'scope':'DEVELOPMENT_HISTORY_GEOMETRY_CONSISTENCY',
            'limitations':['Small support set; object affordance, recording duration, and morphology can influence this proxy.',
                'Geometric proximity is not contact force, load-bearing role, grasp quality, or stable personality.',
                'Mixed-intent support, where marked, is manipulation-context consistency, not an empirically established grab-specific preference.',
                'Native left/right wrist-axis landmarks are a declared homologous geometry adapter; source model differences are reported, not used to widen bounds.']}
        geometry.write(directory/'criterion.private.json',criterion)
        template=ROOT/f'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip{number}/public_input.json'
        public=copy.deepcopy(json.loads(template.read_text()));inputs[str(template)]=geometry.artifact(template)
        descriptions=[]
        for i,x in enumerate(supports):
            text=(f"Independent history {x['sample_id']} ({x['semantic_action']}), {x['frames']} frames: median right proximity share "
                f"{x['median_right_proximity_share']:.6f}. This is left-wrist distance to articulated-object surface centroid divided by the sum "
                'of both wrist distances; a measured geometric descriptor, not an explicit preference or contact-load measurement.')
            descriptions.append(text)
            public['user_evidence']['memories'].append({'evidence_id':f'geometry20-{i}','user_id':'arctic:'+row['user_id'],
                'event':text,'source_kind':'verified_user_record','source_ref':'sha256:'+x['measurements']['sha256'],'task_scope':'dataset:arctic','event_time':None})
        scope=('The histories below are other-object grab recordings.' if row['support_scope']=='MATCHED_GRAB' else
            'Other-object grab histories are insufficient; the descriptive evidence below mixes manipulation intents and is not a demonstrated grab preference.')
        public['personalized_instruction']+='\nIndependent measured user history. '+scope+'\n'+'\n'.join(descriptions)
        geometry.write(directory/'public_input.json',public)
        load_public_handoff(directory/'public_input.json',number,ROOT);validate_user_evidence(public['user_evidence']);normalize_profile(public['profile'])
        (directory/'prompt.txt').write_text(public['raw_instruction']+'\n\n'+public['personalized_instruction']+'\n')
        prior=snapshot_rows[number]
        row.update(criterion_status='READY_DEVELOPMENTAL',criterion=geometry.artifact(directory/'criterion.private.json'),
            public_input=geometry.artifact(directory/'public_input.json'),public_three_validations='PASS',
            prior_valid=prior['valid']=='True',prior_task=prior['task'],prior_physical=prior['physical'],
            environment_status='AWAITING_FRESH_QUALIFICATION_RECHECK',model_outcome=None)
    for ref in inputs.values():geometry.verify(ref)
    geometry.write(out/'input_closure.json',{'inputs':list(inputs.values()),'verified':True})
    geometry.write(out/'summary.json',{'schema':VERSION,'rows':selected,'candidate_count':20,'criteria_ready':20,
        'matched_grab':sum(r['support_scope']=='MATCHED_GRAB' for r in selected),'mixed_intent':sum(r['support_scope']!='MATCHED_GRAB' for r in selected),
        'independent_source_decodes':len(features),'new_model_calls':0,'new_simulations':0,'models_executed':0,
        'selection':geometry.artifact(out/'selection.json'),'input_closure':geometry.artifact(out/'input_closure.json')})
    print(json.dumps({'status':'SOURCE_ONLY_20_CONTRACTS_FROZEN','rows':20,'source_features':len(features),'out':str(out.resolve())}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,default=ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv');a=p.parse_args();prepare(a.out,a.snapshot)
