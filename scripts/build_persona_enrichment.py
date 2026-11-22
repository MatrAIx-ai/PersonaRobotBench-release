#!/usr/bin/env python3
"""Build additive, hash-bound persona sidecars from actual local released files.

Never rewrites a manifest. Dedicated morphology assets contain only allowed
shape parameters, not the source trajectory. New output files are required.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from persona_robot_bench.persona.conditioning import file_sha256, record_sha256, source_context
from persona_robot_bench.persona.profile import pointer, set_leaf
from persona_robot_bench.persona.schema import PersonaSample
from persona_robot_bench.datasets.registry import ADAPTERS

SURVEY = 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_survey_data.xlsx'
BODY = 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_body_measurements.xlsx'


def relative(path):
    path=Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def bind(result,path,expected=None):
    path=Path(path)
    h=file_sha256(path)
    if expected and h!=expected:
        raise ValueError(f'Changed source file: {path}')
    result['source_files'][relative(path)]=h
    return h


def xlsx_subject(wb, sheet, subject, header_row):
    # Some worksheets contain multiple participant tables (NASA-TLX ratings
    # and pairwise workload contributions). Bind to the stated header block.
    end=next((row[1].row for row in wb[sheet] if row[1].row>header_row and row[1].value=='Subject'),wb[sheet].max_row+1)
    candidates=[row for row in wb[sheet] if header_row<row[1].row<end and row[1].value==subject]
    if len(candidates)!=1:
        raise ValueError(f'Expected one exact subject row in {sheet}: {subject}')
    return candidates[0][1].row


def actionsense(result,rows):
    import openpyxl
    survey=ROOT/'data/raw/actionsense/survey.xlsx'
    physical=ROOT/'data/raw/actionsense/body_measurements.xlsx'
    wb=openpyxl.load_workbook(survey,data_only=True)
    measurements=openpyxl.load_workbook(physical,data_only=True)
    hashes={survey:bind(result,survey),physical:bind(result,physical)}
    for uid in sorted({r['user_id']for r in rows}):
        subject={'source_subject_id':uid,'explicit_persona':{},'persona_evidence':{},'static_representations':[]}
        conditions={'session_sensor_experience':{},'session_workload':{},'session_comments':{}}
        condition_evidence={}
        def leaf(sheet,column,header_row,path,*,book=wb,file=survey,url=SURVEY,kind='persona',scale=None,missing_na='no_response'):
            row=xlsx_subject(book,sheet,uid,header_row)
            cell=book[sheet].cell(row,column)
            label=book[sheet].cell(header_row,column).value
            raw=cell.value
            value=None if raw=='#N/A' else raw
            evidence={'mapping':'participant_id','scope':'participant' if kind=='persona' else 'session',
                'source_subject_id':uid,'source_file':relative(file),'source_sha256':hashes[file],
                'source_url':url,'locator':{'worksheet':sheet,'cell':cell.coordinate,
                    'subject_cell':f'B{row}','subject_value':uid,'header_cell':book[sheet].cell(header_row,column).coordinate},
                'source_label':label,'source_value':raw,'excel_data_type':cell.data_type,
                'missing_reason':missing_na if raw=='#N/A' else ('not_reported' if raw is None else None)}
            if scale:evidence['scale']=deepcopy(scale)
            if file==physical:evidence['units']='cm'
            if kind=='persona':
                set_leaf(subject['explicit_persona'],path,value)
                subject['persona_evidence'][pointer(path)]=evidence
            else:
                set_leaf(conditions,path,value)
                condition_evidence[pointer(path)]=evidence
        for col,key in [(3,'handedness'),(4,'eye_dominance')]:leaf('Subject Information',col,3,(key,))
        for col in range(5,9):
            label=wb['Subject Information'].cell(3,col).value
            leaf('Subject Information',col,3,('demographics',label))
        for col in range(3,15):
            label=measurements['Measurements'].cell(2,col).value
            leaf('Measurements',col,2,('physical',label),book=measurements,file=physical,url=BODY)
        for col in range(3,8):
            label=wb['Subject Expertise'].cell(9,col).value
            leaf('Subject Expertise',col,9,('expertise',label),scale={'minimum':0,'minimum_label':'Novice','maximum':10,'maximum_label':'Expert','source_cells':['C6','D6','C7','D7']})
        for col in range(3,21,2):
            label=wb['Robot Assistants'].cell(8,col).value
            for delta,mode in [(0,'autonomous'),(1,'collaborative')]:
                leaf('Robot Assistants',col+delta,8,('preferences','robot_assistant',label,mode),scale={'minimum':0,'minimum_label':'Not at all','maximum':10,'maximum_label':'Definitely','source_cells':['C5','D5','C6','D6']})
                ev=subject['persona_evidence'][pointer(('preferences','robot_assistant',label,mode))]
                ev['source_label']=label
                ev['locator']['header_cell']=wb['Robot Assistants'].cell(8,col).coordinate
                ev['locator']['mode_cell']=wb['Robot Assistants'].cell(9,col+delta).coordinate
                ev['source_mode_label']=wb['Robot Assistants'].cell(9,col+delta).value
        for col,mode in [(21,'autonomous'),(22,'collaborative')]:
            leaf('Robot Assistants',col,8,('preferences','additional_robot_tasks',mode))
        leaf('Robot Assistants',23,8,('preferences','robot_assistant_comments'))
        leaf('General Notes',3,5,('general_notes',))
        for col in range(3,8):
            label=wb['Wearable Sensors'].cell(9,col).value
            leaf('Wearable Sensors',col,9,('session_sensor_experience',label),kind='condition',missing_na='sensor_not_worn',
                 scale={'minimum':0,'minimum_label':"Didn't notice it",'neutral':5,'maximum':10,'maximum_label':'Very obtrusive','missing_label':'#N/A indicates subject did not wear sensor','source_cells':['C5','D5','C6','D6','C7','D7','E5']})
        leaf('Wearable Sensors',8,9,('session_comments','wearable_sensors'),kind='condition')
        for col in range(3,9):
            label=wb['NASA TLX Workload'].cell(8,col).value
            leaf('NASA TLX Workload',col,8,('session_workload',label),kind='condition',scale={
                'minimum_label':wb['NASA TLX Workload'].cell(5,col).value,
                'maximum_label':wb['NASA TLX Workload'].cell(6,col).value})
        leaf('NASA TLX Workload',9,8,('session_comments','workload'),kind='condition')
        for col in range(3,18):
            label=wb['NASA TLX Workload'].cell(23,col).value
            leaf('NASA TLX Workload',col,23,('session_workload_pairwise_contributions',label),kind='condition')
        subject['condition_evidence']=condition_evidence
        subject['missingness_policy']='Empty cells remain null; #N/A remains in source evidence and normalizes to null with the documented reason; never zero.'
        result['subjects'][uid]=subject
        for row in rows:
            if row['user_id']==uid:
                result['samples'][row['sample_id']]['condition']=deepcopy(conditions)
                result['samples'][row['sample_id']]['condition_scope']='whole recorded experiment/session, not stable persona or per-action labels'


def arctic(result,rows,out):
    import numpy as np
    for row in rows:
        uid=row['user_id'];sid=row['sample_id'];subject=result['subjects'][uid]
        evidence=row.get('persona_evidence',{}).get('demographics')
        if evidence:
            source=ROOT/evidence['source_file'];h=bind(result,source,evidence['sha256'])
            data=json.loads(source.read_text())
            if data[uid]['gender']!=row['explicit_persona']['demographics']['gender']:
                raise ValueError('ARCTIC participant gender mapping differs')
            subject['explicit_persona']=deepcopy(row['explicit_persona'])
            subject['persona_evidence']['/demographics/gender']={
                'mapping':'participant_id','scope':'participant','source_subject_id':uid,
                'source_file':relative(source),'source_sha256':h,'source_url':evidence['source_url'],
                'locator':{'json_pointer':'/'+uid+'/gender'},'source_value':data[uid]['gender'],
                'source_label':'gender','missing_reason':None}
        files=row.get('files',{})
        template=files.get('personalized_body_template')
        if template and not subject['static_representations']:
            h=bind(result,ROOT/template)
            subject['static_representations'].append({'kind':'subject_body_template','model':'released_ARCTIC_personalized_body_template',
                'origin':'released','scope':'released_subject_template','source_subject_id':uid,
                'units':'native released OBJ coordinates; no unverified unit conversion',
                'asset':{'file':template,'sha256':h},
                'quality':'Released subject template, explicitly enabled static-profile channel; not inferred demographics.'})
        motion=ROOT/files['motion'];expected=next(x['sha256'] for x in row['provenance']['source_files'] if x['local_path']==files['motion'])
        bind(result,motion,expected)
        raw=np.load(motion,allow_pickle=True).item()
        target=out/'assets'/'arctic'/(sid.replace('/','__')+'_mano_shape.npz')
        target.parent.mkdir(parents=True,exist_ok=True)
        arrays={}
        for side in ('left','right'):
            arrays[side+'_shape']=np.asarray(raw[side]['shape'])
            arrays[side+'_fitting_err']=np.asarray(raw[side]['fitting_err'])
            if not np.isfinite(arrays[side+'_shape']).all():raise ValueError('Nonfinite source MANO shape')
        np.savez_compressed(target,**arrays)
        item={'kind':'mano_shape_and_fit_quality','model':'MANO','origin':'released','scope':'support_observation',
            'source_subject_id':uid,'source_sample_id':sid,'source_sample_sha256':record_sha256(row),
            'derivation_sample_ids':[sid],'units':'dimensionless MANO shape coefficients; fitting errors retain source units',
            'asset':{'file':relative(target),'sha256':file_sha256(target)},
            'quality':'Exact released left/right shape and fitting_err arrays; pose/rotation/translation deliberately absent from morphology asset.',
            'source':{'file':files['motion'],'sha256':expected,'selectors':['left.shape','right.shape','left.fitting_err','right.fitting_err']}}
        result['samples'][sid]['history_representations'].append(item)


def predicted_morphology(result,rows,out,dataset):
    import numpy as np
    for row in rows:
        sid=row['sample_id']
        if dataset=='actionsense':directory=ROOT/'data/v2d/rgb_first'/sid/'body_clip_run01'
        else:directory=ROOT/'data/v2d/signing_first'/dataset/sid/'body_clip_run01'
        report=directory/'result.json'
        if not report.is_file():continue
        body=json.loads(report.read_text())
        if body['sample_id']!=sid or body['user_id']!=row['user_id']:
            raise ValueError('Predicted morphology subject/sample mismatch')
        bind(result,report)
        missing=[entry['frame_file'] for entry in body['frames'] if not (directory/entry['frame_file']).is_file()]
        if missing:
            # Reports are delivered without their per-frame arrays in some checkouts. Name the gap; invent nothing.
            result['unavailable_representations'].append({'sample_id':sid,'kind':'framewise_predicted_mhr_shape_and_scale','report':relative(report),'missing_frame_files':len(missing),'first_missing':relative(directory/missing[0])})
            continue
        collected={key:[] for key in ('shape_params','scale_params','source_frame_index')}
        prediction_hashes=[]
        for entry in body['frames']:
            path=directory/entry['frame_file']
            if file_sha256(path)!=entry['sha256']:raise ValueError('Changed body prediction')
            prediction_hashes.append(entry['sha256'])
            with np.load(path) as p:
                for key in collected:collected[key].append(p[key])
        arrays={k:np.stack(v)for k,v in collected.items()}
        if any(not np.isfinite(v).all()for v in arrays.values()):raise ValueError('Nonfinite predicted morphology')
        target=out/'assets'/dataset/(sid.replace('/','__')+'_mhr_morphology.npz')
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,**arrays)
        result['samples'][sid]['history_representations'].append({
            'kind':'framewise_predicted_mhr_shape_and_scale','model':body['model'],
            'origin':'predicted','scope':'support_observation','source_subject_id':row.get('source_subject_id',row['user_id']),
            'source_sample_id':sid,'source_sample_sha256':record_sha256(row),'derivation_sample_ids':[sid],
            'units':'native MHR parameter units; not calibrated body measurements',
            'asset':{'file':relative(target),'sha256':file_sha256(target)},
            'quality':'Framewise RGB model estimates; identity/action/occlusion effects not disentangled. No pose, camera, mesh or target trajectory in this morphology asset.',
            'source':{'report':relative(report),'sha256':file_sha256(report),'frame_prediction_sha256':prediction_hashes}})


def main(args):
    out=args.output.resolve()
    names=args.datasets or list(ADAPTERS)
    if any((out/(name+'.json')).exists()for name in names):
        raise FileExistsError('Enrichment output exists; choose a new directory, never overwrite')
    if (out/'assets').exists():raise FileExistsError('Morphology assets already exist; choose new output')
    out.mkdir(parents=True,exist_ok=True)
    before={name:file_sha256(ROOT/'manifests'/f'{name}.json')for name in names}
    for name in names:
        path=ROOT/'manifests'/f'{name}.json';manifest=json.loads(path.read_text());rows=manifest['samples']
        result={'format':'persona_robot_bench.persona_enrichment.v1','source_dataset':name,
            'source_manifest_file':relative(path),'source_manifest_sha256':before[name],
            'source_files':{},'subjects':{},'samples':{},'unavailable_representations':[],
            'policy':'Additive source-bound metadata; original index unchanged; no demographic inference; query-derived morphology remains evaluator-only unless its sample is permitted support.',
            'producer':{'file':relative(Path(__file__)),'sha256':file_sha256(__file__)}}
        for row in rows:
            uid=row['user_id'];sid=row['sample_id']
            result['subjects'].setdefault(uid,{'source_subject_id':row.get('source_subject_id',uid),
                'explicit_persona':{},'persona_evidence':{},'static_representations':[]})
            sample=PersonaSample.from_index(name,row,manifest.get('license'))
            result['samples'][sid]={'source_subject_id':row.get('source_subject_id',uid),
                'source_sample_sha256':record_sha256(row),'history_representations':[],
                'source_context':source_context(sample),'condition':{}}
        if name=='actionsense':actionsense(result,rows)
        if name=='arctic':arctic(result,rows,out)
        if name in ('actionsense','autsl','wlasl'):predicted_morphology(result,rows,out,name)
        (out/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'dataset':name,'samples':len(rows),'subjects':len(result['subjects']),
            'explicit_leaves':sum(len(x['persona_evidence'])for x in result['subjects'].values()),
            'static_representations':sum(len(x['static_representations'])for x in result['subjects'].values()),
            'history_representations':sum(len(x['history_representations'])for x in result['samples'].values())}))
    after={name:file_sha256(ROOT/'manifests'/f'{name}.json')for name in names}
    if after!=before:raise ValueError('Original manifest bytes changed during enrichment')
    (out/'manifest_preservation.json').write_text(json.dumps({'unchanged':True,'manifest_sha256':before},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'data/enrichment')
    p.add_argument('--datasets',nargs='+',choices=list(ADAPTERS))
    main(p.parse_args())
