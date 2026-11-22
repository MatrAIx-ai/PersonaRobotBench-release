#!/usr/bin/env python3
"""Fetch ten public clips or build provenance-complete manifests from local evidence.

Install requests numpy h5py fsspec aiohttp openpyxl; ffmpeg must be on PATH.
Use --fetch actionsense / autsl explicitly to transfer the selected media.
Default rebuilds manifests only, preserving raw and generated data.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SURVEY = 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_survey_data.xlsx'
BODY = 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_body_measurements.xlsx'
ARCTIC_INDEX = 'https://raw.githubusercontent.com/zc-alexfan/arctic/master/bash/assets/urls/images.txt'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(dataset, status, samples, notes, license_note):
    assert len(samples) in (0, 10), (dataset, len(samples))
    value = dict(dataset=dataset, status=status, samples=samples, access_notes=notes,
                 license=license_note, pilot_limit=10, indexed_count=len(samples),
                 media_verified_count=sum(x.get('media_status')=='media_verified' for x in samples))
    path=ROOT/'manifests'/f'{dataset}.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    print(dataset,status,len(samples))


def actionsense():
    import openpyxl
    raw=ROOT/'data/raw/actionsense'
    if not (raw/'selected_clips.json').exists():
        store('actionsense','not_downloaded',[],['Run scripts/fetch_group_a.py --fetch actionsense.'], 'CC BY-NC-SA 4.0')
        return
    rows=json.loads((raw/'selected_clips.json').read_text())
    wb=openpyxl.load_workbook(raw/'survey.xlsx',data_only=True)
    physical=openpyxl.load_workbook(raw/'body_measurements.xlsx',data_only=True)['Measurements']
    headers=list(physical.values)[1]
    for row in rows:
        uid=row['user_id']
        def lookup(sheet):
            return next((i,r) for i,r in enumerate(wb[sheet].values,1) if r[1]==uid)
        info_i,info=lookup('Subject Information')
        exp_i,exp=lookup('Subject Expertise')
        pref_i,pref=lookup('Robot Assistants')
        phy_i,phy=next((i,r) for i,r in enumerate(physical.values,1) if r[1]==uid)
        expertise_headers=list(wb['Subject Expertise'].values)[8]
        preferences_headers=list(wb['Robot Assistants'].values)[7]
        persona={'handedness':info[2], 'eye_dominance':info[3],
            'physical':{headers[i]:phy[i] for i in range(2,14) if phy[i] is not None},
            'expertise':{expertise_headers[i]:exp[i] for i in range(2,7) if isinstance(exp[i],(int,float))},
            'preferences':{'robot_assistant':{preferences_headers[i]:{'autonomous':pref[i], 'collaborative':pref[i+1]} for i in range(2,20,2)}}}
        row['explicit_persona']=persona
        row['persona_evidence']={}
        for key,sheet,i,col,url,file in [
            ('handedness','Subject Information',info_i,'C',SURVEY,'survey.xlsx'),
            ('eye_dominance','Subject Information',info_i,'D',SURVEY,'survey.xlsx'),
            ('expertise','Subject Expertise',exp_i,'C:G',SURVEY,'survey.xlsx'),
            ('preferences','Robot Assistants',pref_i,'C:T',SURVEY,'survey.xlsx'),
            ('physical','Measurements',phy_i,'C:N',BODY,'body_measurements.xlsx')]:
            row['persona_evidence'][key]={'source_url':url,'mapping':'participant_id','source_subject_id':uid,'worksheet':sheet,'row':i,'columns':col,'subject_column':'B','source_file':f'data/raw/actionsense/{file}','source_sha256':sha(raw/file)}
        row['persona_evidence']['expertise']['scale']={'minimum':0,'minimum_label':'Novice','maximum':10,'maximum_label':'Expert'}
        row['persona_evidence']['preferences']['scale']={'minimum':0,'minimum_label':'Not at all','maximum':10,'maximum_label':'Definitely'}
        workload_i,workload=lookup('NASA TLX Workload')
        workload_headers=list(wb['NASA TLX Workload'].values)[7]
        row['condition']={'session_workload':{workload_headers[i]:workload[i] for i in range(2,8)},'source':{'source_url':SURVEY,'worksheet':'NASA TLX Workload','row':workload_i,'mapping':'participant_id'},'note':'Reported whole-session workload; not persistent persona or per-action annotation.'}
        row['provenance']['source_start_time']=row['start_time']
        row['provenance']['source_end_time']=row['end_time']
        row['source_video_id']=row['provenance']['source_url']
        row['start_time']=0.0
        row['end_time']=row['provenance']['local_end_time']
        row['license']='CC BY-NC-SA 4.0'
        row['available_modalities']=list(dict.fromkeys(row['available_modalities']))
        row['available_user_metadata']=list(persona)
        row['local_path']=row['source_file']
        row['files']=row.get('files',{'video':row['source_file']})
        row['provenance']['source_dataset_citation']='DelPreto et al., ActionSense, NeurIPS 2022 Datasets and Benchmarks'
        row['provenance']['selection_limitations']='Two users, five shared actions, one recording per user. Same-session disjoint-interval smoke only; no cross-session claim.'
    store('actionsense','media_verified',rows,[
        'Ten eight-second interior clips: first Good annotated interval for five shared kitchen actions in S00/S02.',
        'Videos fetched using HTTP seeking; HDF5 subsets accessed using HTTP range requests. Full recordings not downloaded.',
        'Subject-level XLSX mappings verified. Demographic fields exist in released Subject Information but are not used in this pilot.',
        'Whole-session workload is condition data, not stable persona. Original and transformed media attribution/license retained.',
        'RGB clips scaled to 640 pixels wide. Xsens exports are first23 body segments in meters, without finger segments.',
        'Video PTS spans were verified against first/last HDF5 video timestamps; local clips use zero-based timestamps.'
    ],'CC BY-NC-SA 4.0; https://action-sense.csail.mit.edu/index.html#usage')


def autsl():
    raw=ROOT/'data/raw/autsl'
    if not (raw/'selected_clips.json').exists():
        store('autsl','not_downloaded',[],['Run scripts/fetch_group_a.py --fetch autsl.'],'Academic/research only; no commercial use')
        return
    rows=json.loads((raw/'selected_clips.json').read_text())
    for row in rows:
        row['explicit_persona']={}
        row['local_path']=row['source_file']
        row['files']={'video':row['source_file']}
        row['source_video_id']=row['sample_id']
        row['split']='train'
        row['license']='AUTSL academic/research use only; commercial use prohibited'
        row['provenance']['label_source_sha256']=sha(raw/'train_labels.csv')
        row['provenance']['gloss_source_sha256']=sha(raw/'SignList_ClassId_TR_EN.csv')
        row['provenance']['source_subject_id']=row['user_id']
    store('autsl','media_verified',rows,[
        'Five shared class IDs 0-4 x signer0 and signer2, first CSV-listed instance for each combination.',
        'Only selected RGB members extracted using HTTP ranges from public multipart ZIP; no complete archive retained.',
        'Official challenge page publishes the archive key; no account registration or click-through was performed.',
        'The university examples.zip link returned HTTP404; public challenge distribution succeeded.',
        'Population age/gender/handedness/signing-background variation is population_statistics_only here; no signer-level attribute mapping retrieved.',
        'Depth companions exist in official archive, but this pilot fetched only RGB.'
    ],'Academic/research only; commercial use prohibited; https://cvml.ankara.edu.tr/datasets/')


def arctic():
    import requests
    raw=ROOT/'data/raw/arctic';raw.mkdir(parents=True,exist_ok=True)
    path=raw/'images.txt'
    if not path.exists():
        r=requests.get(ARCTIC_INDEX,timeout=30);r.raise_for_status();path.write_text(r.text)
    lines=path.read_text().splitlines();rows=[]
    for uid in ['s01','s02']:
        for seq in ['box_grab_01','box_use_01','capsulemachine_use_01','ketchup_use_01','laptop_use_01']:
            url=next(u for u in lines if u.endswith(f'/{uid}/{seq}.zip'))
            obj,action,_=seq.rsplit('_',2)
            rows.append({'sample_id':f'{uid}/{seq}','user_id':uid,'action':f'{action} {obj}','source_file':url,'start_time':None,'end_time':None,'available_modalities':[], 'available_user_metadata':[],'explicit_persona':{},'media_status':'metadata_only','provenance':{'source_url':ARCTIC_INDEX,'source_sha256':sha(path),'source_file':'data/raw/arctic/images.txt','source_line':lines.index(url)+1,'source_subject_id':uid,'source_sequence_name':seq,'download_url':url,'semantic_label_basis':'Official sequence filename object_intent_repetition; retain coarse grab/use label, no invented fine-grained action.','documented_dataset_modalities':['multi_view_rgb','mano','smplx','articulated_object_motion'],'expected_raw_motion':f'raw_seqs/{uid}/{seq}.mano.npy','selection':'Two subjects x five common object/intent sequence names explicitly present in official download list.'}})
    store('arctic','metadata_only',rows,[
        'Ten sequence catalog entries verified in public official download list; zero local motion files.',
        'ARCTIC_USERNAME/ARCTIC_PASSWORD and MANO/SMPL-X model credentials absent from this environment.',
        'Official setup requires dataset/model account registrations; no registration or license acceptance performed.',
        'Documented per-subject gender lives in meta/misc.json, not retrieved; explicit_persona remains empty.',
        'Direct existing-3D V2D loader is correct route when licensed raw_seqs/meta and model assets become available.'
    ],'ARCTIC research license and separate MANO/SMPL-X licenses; https://arctic.is.tue.mpg.de/')


def blocked():
    store('grab','blocked_access',[],[
        'Official https://grab.is.tue.mpg.de/download.php returned the Sign in page without existing credentials.',
        'GRAB dataset and object meshes require licensed access; no participant motion catalog was retrieved, so no sample IDs are invented.',
        'Direct 3D route additionally needs the licensed SMPL-X/MANO assets. No reconstruction is indicated.',
        'Released per-sequence schema documents sbj_id, gender and motion_intent; absent files provide no participant-level values.'
    ],'GRAB noncommercial scientific research license; https://grab.is.tue.mpg.de/license.html')
    store('egoexo4d','blocked_access',[],[
        'Official downloader requires Ego-Exo4D license agreement and AWS access credentials.',
        'AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY absent; no configured dataset AWS profile discovered in this attempt.',
        'No takes.json/participants.json or trimmed action annotations retrieved. Documentation examples are not indexed as pilot records.',
        'Released schema documents participant_uid and participant metadata, but actual participant values remain unavailable.',
        'After authorized access, choose ten annotated trimmed clips rather than ten full takes; never run unfiltered default CLI download.'
    ],'Ego-Exo4D license agreement; https://docs.ego-exo4d-data.org/download/')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',choices=['actionsense','autsl'],help='Explicitly transfer the selected ten public clips before writing manifests')
    args=parser.parse_args()
    if args.fetch:
        subprocess.run([sys.executable,str(ROOT/'scripts'/f'fetch_{args.fetch}_pilot.py')],check=True)
    actionsense();autsl();arctic();blocked()
    path=ROOT/'reports/disk_usage_group_a.csv';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['dataset','path','logical_bytes','du_human'])
        for dataset in ['actionsense','egoexo4d','autsl','grab','arctic']:
            for kind in ['raw','pilot']:
                p=ROOT/'data'/kind/dataset
                if p.exists():
                    size=sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
                    disk=subprocess.run(['du','-sh',str(p)],capture_output=True,text=True,check=True).stdout.split()[0]
                    writer.writerow([dataset,str(p.relative_to(ROOT)),size,disk])

if __name__=='__main__':
    main()
