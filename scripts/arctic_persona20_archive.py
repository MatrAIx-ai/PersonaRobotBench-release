#!/usr/bin/env python3
"""Immutable same-episode criterion supplement; never rewrite a base archive."""
import argparse
import json
from pathlib import Path
import shutil
import arctic_persona_pilot as common


def verify_geometry(prelaunch,derived):
    a=json.loads(common.verify(prelaunch).read_text());b=json.loads(common.verify(derived).read_text())
    for key in ('spec','world_from_base','joints','object_geometry'):
        common.require(a[key]==b[key],'Derived geometry changes prelaunch mechanics: '+key)


def verify_supplement(path,archive,criterion):
    s=json.loads(Path(path).read_text())
    common.require(s['schema']=='arctic.persona20.criterion_supplement/1','Unknown criterion supplement')
    common.require(s['base_archive']['path']==str(Path(archive).resolve()) and s['criterion']['path']==str(Path(criterion).resolve()),'Foreign supplement binding')
    common.verify(s['base_archive']);common.verify(s['criterion']);common.verify(s['prelaunch_plan'])
    plan=json.loads(Path(s['prelaunch_plan']['path']).read_text())
    common.require(plan['persona_criterion']==s['criterion'] and plan['source']==s['clip_id'],'Criterion differs from prelaunch freeze')
    common.require(plan['geometry']==s['prelaunch_geometry'],'Geometry differs from prelaunch freeze')
    verify_geometry(s['prelaunch_geometry'],s['geometry'])
    for row in s['files']:
        p=Path(path).parent/row['stored_relative']
        common.require(p.stat().st_size==row['bytes'] and common.sha(p)==row['sha256'],'Criterion supplement bytes changed')
    return s


def create(plan_path,archive_path,geometry_path,out):
    common.require(not out.exists(),'Fresh supplement required')
    plan=json.loads(plan_path.read_text());archive=json.loads(archive_path.read_text());criterion=common.verify(plan['persona_criterion'])
    c=json.loads(criterion.read_text());number=c['clip_id']
    verify_geometry(plan['geometry'],common.artifact(geometry_path))
    common.require(number==plan['source']==archive['clip_id'] and c['query_id']==plan['source_id'],'Source criterion identity differs')
    common.require(archive['status'] in ('ARCHIVED','PARTIAL') and set(archive['missing_evidence']) <= {'criteria'},'Base archive has unrelated missing evidence')
    common.require(Path(archive['source_run_dir']).parent.resolve()==Path(plan['output_root']).resolve(),'Base archive belongs to another run')
    launch=plan_path.parent/'launch_receipt.json';l=json.loads(launch.read_text());common.require(l['plan']==common.artifact(plan_path),'Actual launch does not bind this prelaunch plan')
    out.mkdir(parents=True);files=[]
    def copy(src,name,kind):
        src=Path(src);dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True)
        before=common.sha(src);shutil.copyfile(src,dest);common.require(common.sha(src)==common.sha(dest)==before,'Source changed while retaining')
        files.append({'source_path':str(src.resolve()),'stored_relative':name,'sha256':before,'bytes':dest.stat().st_size,'kind':kind})
    copy(archive_path,'base_archive_manifest.json','original_partial_archive_unchanged')
    copy(criterion,'criterion.private.json','prospective_persona_contract')
    copy(geometry_path,'native_geometry.json','homologous_geometry_adapter')
    copy(plan_path,'model_plan.json','prelaunch_criterion_and_source_binding')
    copy(launch,'launch_receipt.json','actual_launch')
    root=Path(__file__).resolve().parents[1]
    copy(root/'scripts/arctic_persona20_measure.py','code/arctic_persona20_measure.py','exact_offline_scorer')
    copy(root/'scripts/arctic_persona_pilot.py','code/arctic_persona_pilot.py','exact_geometry_math')
    copy(plan['source_input_closure']['path'],'source_input_closure.json','independent_source_provenance')
    copy(plan['selection']['path'],'source_selection.json','prospective_twenty_selection')
    copy(Path(archive['source_run_dir'])/'arctic/job/profile_policy_input.json','actual_public_input.json','consumed_public_profile')
    for i,row in enumerate(c['supports']):
        p=common.verify(row['measurements']);copy(p,f'support/{i:02d}_{row["sample_id"].replace("/","__")}.npz','measured_independent_history')
    result={'schema':'arctic.persona20.criterion_supplement/1','status':'COMPLETE_SAME_EPISODE_CRITERION_SUPPLEMENT',
        'clip_id':number,'source_id':c['query_id'],'base_archive':common.artifact(archive_path),'base_archive_status_preserved':archive['status'],
        'base_archive_missing_evidence_preserved':archive['missing_evidence'],'criterion':plan['persona_criterion'],
        'geometry':common.artifact(geometry_path),'prelaunch_geometry':plan['geometry'],
        'geometry_rebinding':'New criterion/source ID metadata only; spec, world transform, every native joint frame and object area/centroid exactly equal prelaunch geometry',
        'prelaunch_plan':common.artifact(plan_path),'files':files,'original_archive_rewritten':False,
        'original_source_persona_criterion_claimed':False,'new_model_calls':0,'new_simulations':0}
    common.write(out/'manifest.json',result);verify_supplement(out/'manifest.json',archive_path,criterion)
    print(json.dumps({'supplement':str(out/'manifest.json'),'files':len(files),'base_status':archive['status']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    create(a.plan.resolve(),a.archive.resolve(),a.geometry.resolve(),a.out.resolve())
