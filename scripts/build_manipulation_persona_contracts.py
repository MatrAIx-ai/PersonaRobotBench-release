"""CPU-only source evidence, prospective persona contracts and public handoffs.

No original rule or execution is changed. No model, simulator, video decoder or
motion reconstruction is invoked. Missing controllable measurements stay null.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_bridge.v2d import DATASET_CONTRACTS
from persona_bridge.memory import validate_user_evidence
from persona_bridge.profiles import normalize_profile
from v2d_profile_handoff import load_public_handoff, json_hash

DATASETS = ('actionsense', 'arctic', 'epic_kitchens')
SNAPSHOT = ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv'
STAGING = Path('/home/haichao/code/persona_pilot_staging')
SURVEY_QUESTION = 'How likely would you be to want a robot assistant for the following tasks? Please circle the most appropriate vertical lines.'
CATEGORIES = ('Prepare an entire meal', 'Cut (vegetables/fruit, bread, etc.)', 'Fetch ingredients',
              'Load the dishwasher', 'Unload the dishwasher', 'Manually wash/dry plates etc.',
              'Put away plates, utensils, etc.', 'Set/clear the table', 'General cleaning')
MOTION_GAPS = {
    'actionsense': [
        'Independent support is a middle-eight-second action crop; native executions span complete task phases of different duration.',
        'Xsens hand segment origins and native mounted-tool/fixture or G1 wrist origins have no validated task-phase and morphology calibration.',
        'Handedness or expertise does not specify robot hand, tool choice, speed, amplitude or object order.',
        'No measured autonomous-versus-human-collaboration choice with both options available is recorded in current runs.'],
    'arctic': [
        'Raw MANO/SMPL-X and object arrays exist; no independent support contact-role/phase annotation or calibrated MANO-root-to-native-wrist mapping is supplied.',
        'Other-object histories change object geometry and grab/use phases; whole-clip ranges would confound task with user style.',
        'ARCTIC 30Hz here is nominal loader playback timing, not independently released capture timestamps; no speed predicate is inferred.',
        'Released gender and body/hand shape are excluded from behavioral preference inference.'],
    'epic_kitchens': [
        'Released records provide wearer identity, RGB, action narration and segment times, but no handedness or explicit behavioral preference.',
        'No cached independently annotated hand/contact/tool-choice history with observable alternatives is available.',
        'Repeated labels or segment duration alone confound task/object/segmentation and do not establish a stable preference.',
        'Current object-outcome measurements have no matched source behavioral-choice detector.']}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Evidence:
    def __init__(self):
        self.hashes = {}

    def capture(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        require(expected is None or digest == expected, 'Source hash mismatch: '+str(path))
        require(str(path) not in self.hashes or self.hashes[str(path)] == digest, 'Source changed: '+str(path))
        self.hashes[str(path)] = digest
        return raw

    def read(self, path, expected=None):
        return json.loads(self.capture(path, expected))

    def reference(self, path):
        path = str(Path(path).resolve())
        return dict(path=path, sha256=self.hashes[path])

    def verify(self):
        for name, expected in self.hashes.items():
            require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, 'Input changed after audit: '+name)


def workbook_cells(raw):
    """Read actual XLSX cells, not the manifest's copied survey claims alone."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    strings = [''.join(si.itertext()) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
    relations = {r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    result = {}
    for sheet in ET.fromstring(z.read('xl/workbook.xml')).findall('s:sheets/s:sheet', ns):
        target = relations[sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
        target = target.lstrip('/') if target.startswith('/') else 'xl/'+target
        cells = {}
        for cell in ET.fromstring(z.read(target)).findall('.//s:c', ns):
            value = cell.find('s:v', ns)
            if value is not None:
                cells[cell.attrib['r']] = strings[int(value.text)] if cell.attrib.get('t') == 's' else value.text
        result[sheet.attrib['name']] = cells
    return result


def survey_facts(record, cells, body_cells, evidence, staging):
    provenance = record['persona_evidence']
    info, ratings = cells['Subject Information'], cells['Robot Assistants']
    require(ratings['C3'] == SURVEY_QUESTION and ratings['D5'] == 'Not at all' and ratings['D6'] == 'Definitely'
            and ratings['O5'] == 'The robot does it on its own' and ratings['O6'] == 'The robot assists you',
            'Released survey semantics differ')
    facts = []
    hand = provenance['handedness']
    path = staging/hand['source_file']
    require(info['B'+str(hand['row'])] == record['user_id'], 'Handedness worksheet user mismatch')
    handedness = info['C'+str(hand['row'])]
    require(handedness == record['explicit_persona']['handedness'], 'Released handedness differs from manifest')
    facts.append(dict(key='/handedness', value=handedness, source={**evidence.reference(path),
        'worksheet':'Subject Information','cell':'C'+str(hand['row'])},
        interpretation='User-reported hand dominance; not a required robot hand or motion target.'))
    eye=provenance['eye_dominance'];eye_row=str(eye['row'])
    require(info['B'+eye_row]==record['user_id'] and info['D'+eye_row]==record['explicit_persona']['eye_dominance'],
            'Released eye-dominance binding differs')
    facts.append(dict(key='/eye_dominance',value=info['D'+eye_row],source={**evidence.reference(staging/eye['source_file']),
        'worksheet':'Subject Information','cell':'D'+eye_row},
        interpretation='Released self-reported eye dominance; descriptive context, not a gaze or robot-control requirement.'))
    for section,table,header_row,columns in (
            ('expertise',cells['Subject Expertise'],9,'CDEFG'),
            ('physical',body_cells['Measurements'],2,'CDEFGHIJKLMN')):
        source=provenance[section];line=str(source['row'])
        require(table['B'+line]==record['user_id'], 'Body/expertise worksheet subject differs')
        for column in columns:
            name=table[column+str(header_row)];value=float(table[column+line])
            require(name in record['explicit_persona'][section] and np.isclose(value,
                record['explicit_persona'][section][name],rtol=0,atol=1e-9), 'Body/expertise cell differs from manifest')
            facts.append(dict(key='/'+section+'/'+name.replace('~','~0').replace('/','~1'),value=value,
                source={**evidence.reference(staging/source['source_file']),'worksheet':source['worksheet'],
                        'cell':column+line,'header_cell':column+str(header_row)},
                interpretation=('Released body measurement in centimeters; descriptive morphology, not a robot target.' if section=='physical'
                    else 'Released self-assessed expertise: 0 Novice, 10 Expert; does not prescribe robot speed, skill or assistance mode.')))
    p = provenance['preferences'];row = str(p['row'])
    require(ratings['B'+row] == record['user_id'], 'Preference worksheet user mismatch')
    for index, category in enumerate(CATEGORIES):
        columns = (chr(ord('C')+index*2), chr(ord('D')+index*2))
        require(ratings[columns[0]+'8'] == category, 'Survey category mapping changed')
        for mode, column in zip(('autonomous','collaborative'), columns):
            value = float(ratings[column+row])
            require(value == record['explicit_persona']['preferences']['robot_assistant'][category][mode]
                    and 0 <= value <= 10, 'Original survey cell differs from source profile')
            facts.append(dict(key='/preferences/robot_assistant/'+category.replace('~','~0').replace('/','~1')+'/'+mode,
                category=category, mode=mode, value=value,
                source={**evidence.reference(staging/p['source_file']), 'worksheet':'Robot Assistants','cell':column+row},
                interpretation='Released desire rating: 0 Not at all, 10 Definitely; separate questions for robot-alone and robot-assisting-human.'))
    return facts


def arctic_facts(record, evidence, staging):
    expected=record.get('explicit_persona',{}).get('demographics',{}).get('gender')
    if expected is None:
        return []
    source=record['persona_evidence']['demographics'];subject=source['source_subject_id']
    require(subject==record.get('source_subject_id',record['user_id']), 'ARCTIC metadata subject mapping differs')
    path=staging/source['source_file'];metadata=evidence.read(path,source['sha256'])
    require(metadata[subject]['gender']==expected==source['released_value'], 'Released ARCTIC metadata differs')
    return [dict(key='/demographics/gender',value=expected,source={**evidence.reference(path),
        'json_path':'$.'+subject+'.gender','source_subject_id':subject},display_in_prompt=False,
        interpretation='Released participant metadata, retained in the profile for provenance only; not used to infer behavior or preferences.')]


def task_category(action):
    """Explicit semantic subset only; broad food/cleaning labels are not guesses."""
    if action in ('Slice a cucumber','Slice a potato','Slice bread'):
        return CATEGORIES[1]
    if action in ('Clean a plate with a sponge','Clean a plate with a towel',
                  'Clean a pan with a sponge','Clean a pan with a towel'):
        return CATEGORIES[5]
    for prefix, category in [('Set table:',CATEGORIES[7]),('Load dishwasher:',CATEGORIES[3]),
                             ('Unload dishwasher:',CATEGORIES[4])]:
        if action.startswith(prefix):
            return category
    return None


def motion_inventory(dataset, record, evidence, staging):
    """Inspect cached numeric source observations without reconstructing or scoring."""
    if dataset == 'epic_kitchens':
        annotation = staging/'data/raw/epic_kitchens/EPIC_100_validation.csv'
        evidence.capture(annotation, record['provenance']['annotation_sha256'])
        return dict(status='RGB_AND_NARRATION_ONLY', observed_modalities=record['available_modalities'],
            source_annotation=evidence.reference(annotation), raw_video_content_read=False,
            explicit_persona_fields=list(record.get('explicit_persona',{})), behavioral_choice_annotations=False)
    if dataset == 'actionsense':
        path = staging/record['files']['motion'];spec = record['provenance']['xsens']
        raw = evidence.capture(path, spec['sha256'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            times, joints = data['timestamps'], data['joints']
            require(times.ndim == 1 and joints.shape == (len(times),23,3) and len(times)>3
                    and np.isfinite(times).all() and np.isfinite(joints).all() and np.all(np.diff(times)>0),
                    'Invalid released Xsens numeric observation')
            width = np.linalg.norm(joints[:,7]-joints[:,11],axis=1)
            require(np.all(width>1e-6) and spec['export_units']=='m', 'Invalid Xsens shoulder scale or units')
            root_relative = joints[:,[10,14]]-joints[:,0,None,:]
            spans = np.linalg.norm(np.ptp(root_relative,axis=0),axis=1)
            return dict(status='NUMERIC_SOURCE_VERIFIED', source=evidence.reference(path),frames=len(times),
                timestamp_span_s=float(times[-1]-times[0]), median_step_s=float(np.median(np.diff(times))),
                units='m', frame=spec['coordinate_frame'], observed_hands=['right','left'],
                pelvis_relative_xyz_span_norm_m=dict(zip(('right','left'),map(float,spans))),
                semantic_window='middle8 seconds of Good-rated source action; not a complete aligned task phase',
                diagnostic_only=True, usable_as_cross_morphology_persona_target=False)
    source_files = {f['local_path']: f for f in record['provenance'].get('source_files',[]) if 'local_path' in f}
    loaded, refs = {}, []
    for key in ('motion','articulated_object_motion','smplx_body_motion'):
        relative = record['files'][key];spec = source_files[relative]
        path = staging/relative;raw = evidence.capture(path,spec['sha256'])
        # Official release arrays contain dicts. Only verified release bytes are
        # decoded; no MANO/SMPL-X model reconstruction or simulator is invoked.
        value = np.load(io.BytesIO(raw),allow_pickle=True)
        loaded[key] = value.item() if value.dtype == object else value
        refs.append(evidence.reference(path))
    hands, obj, body = (loaded[k] for k in ('motion','articulated_object_motion','smplx_body_motion'))
    n = len(obj)
    require(obj.shape==(n,7) and np.isfinite(obj).all(), 'Invalid released articulated object array')
    for side in ('left','right'):
        for key, dimensions in (('trans',3),('rot',3),('pose',45)):
            value=np.asarray(hands[side][key]);require(value.shape==(n,dimensions) and np.isfinite(value).all(),
                'Invalid synchronized MANO observation')
    for key,dimensions in (('transl',3),('global_orient',3),('body_pose',63)):
        value=np.asarray(body[key]);require(value.shape==(n,dimensions) and np.isfinite(value).all(),
            'Invalid synchronized SMPL-X observation')
    return dict(status='NUMERIC_SOURCE_VERIFIED',sources=refs,frames=n,
        observed_hands=['left','right'],mano_translation_parameters_shape=[n,3],body_pose_parameters_shape=[n,63],
        object_parameters_shape=[n,7],source_timing=record['provenance'].get('timing'),
        source_units=record['provenance'].get('units'),explicit_contact_role_labels=False,
        parameters_are_not_reconstructed_wrist_origins=True,diagnostic_only=True,
        usable_as_cross_morphology_persona_target=False)


def independent_support(record, records):
    def hashes(r):
        provenance=r.get('provenance',{});motion=r.get('files',{}).get('motion')
        values={provenance.get('sha256'),provenance.get('video_sha256'),provenance.get('xsens',{}).get('sha256')}
        values.update(f.get('sha256') for f in provenance.get('source_files',[])
                      if isinstance(f,dict) and f.get('local_path')==motion)
        return values-{None}
    query_motion = record.get('files',{}).get('motion', record.get('source_file'))
    query_hashes=hashes(record)
    out = []
    for r in records:
        if (r['sample_id'] == record['sample_id'] or str(r['user_id']) != str(record['user_id'])
                or r['action']==record['action'] or r.get('files',{}).get('motion',r.get('source_file'))==query_motion
                or query_hashes.intersection(hashes(r))):
            continue
        out.append(r)
    return out


def make_contract(dataset, record, binding, facts):
    contract=dict(schema='manipulation.source_persona_development/1',binding=binding,
        status='BLOCKED_NO_DEFENSIBLE_CALIBRATED_PREDICATE',constraints=[],
        criteria_mode='PROSPECTIVE_DEVELOPMENTAL',original_criteria_changed=False,
        task_outcome_used_to_choose_rule=False,query_motion_used_to_choose_rule=False,
        missing_components=list(MOTION_GAPS[dataset]))
    if dataset != 'actionsense':
        return contract
    category=task_category(record['action'])
    contract['survey_category']=category
    if category is None:
        contract['status']='NO_UNAMBIGUOUS_SURVEY_TASK_CATEGORY'
        contract['missing_components'].append('No direct released survey category for this task; no rule inferred from broad meal preparation.')
        return contract
    pair={f['mode']:f for f in facts if f.get('category')==category}
    require(set(pair)=={'autonomous','collaborative'}, 'Missing original survey pair')
    if pair['autonomous']['value']==pair['collaborative']['value']:
        contract['status']='NO_DISTINGUISHING_SURVEY_PREFERENCE'
        contract['missing_components'].append('Equal desire ratings do not select a unique preferred assistance mode.')
        return contract
    expected=max(pair,key=lambda mode:pair[mode]['value'])
    contract.update(status='PROSPECTIVE_NOT_CONTROL_APPLICABLE',constraints=[dict(
        feature='observed_assistance_mode_choice',kind='ordinal_preference',expected=expected,
        derivation='Choose the more desired of two otherwise available assistance modes, ordered by the exact released survey responses. This is a new task-specific operationalization, not an original benchmark rule.',
        survey_category=category,evidence=[pair[k] for k in ('autonomous','collaborative')],
        applicability=['Both autonomous and collaborative modes must genuinely be available.',
                       'A human participant and collaborative action interface must be present.',
                       'An audited measured mode-selection event must be recorded; fixed robot-only execution is not a choice.'])])
    return contract


def score_assistance_choice(contract, measurement):
    """No task conjunction; only a genuinely observed, applicable future choice."""
    if not contract['constraints']:
        return dict(status='NOT_APPLICABLE',persona_constraints_pass=None)
    if measurement is None:
        return dict(status='NOT_EVALUATED',persona_constraints_pass=None,reason='No measured assistance-mode choice')
    require(measurement.get('binding')==contract['binding'], 'Foreign measured choice')
    applicable=(measurement.get('kind')=='measured_interaction_event'
        and measurement.get('available_modes')==['autonomous','collaborative']
        and measurement.get('human_participant_present') is True
        and measurement.get('both_modes_executable') is True
        and measurement.get('event')=='assistance_mode_selected')
    if not applicable:
        return dict(status='NOT_EVALUATED',persona_constraints_pass=None,reason='Current control does not expose both assistance modes')
    actual=measurement.get('selected_mode');require(actual in ('autonomous','collaborative'), 'Unknown measured assistance mode')
    passed=actual==contract['constraints'][0]['expected']
    return dict(status='PASS' if passed else 'FAIL',persona_constraints_pass=passed,observed=actual)


def public_handoff(dataset, record, binding, support, facts):
    identity=dataset+':'+str(record['user_id'])
    public_support=[dict(evidence_id='support-'+str(i),support_id=r['sample_id'],semantic_action=r['action'],
        source_record_sha256=json_hash(r),modalities=r.get('available_modalities',[])) for i,r in enumerate(support)]
    profile=[dict(evidence_id='profile-'+str(i),key=f['key'],value=f['value'],
        source_kind='verified_user_record',source_ref='sha256:'+f['source']['sha256'],task_scope='dataset:'+dataset)
        for i,f in enumerate(facts)]
    memories=[dict(evidence_id=s['evidence_id'],user_id=identity,event='Released other-action observation: '+s['semantic_action'],
        source_kind='verified_user_record',source_ref='sha256:'+s['source_record_sha256'],
        task_scope='dataset:'+dataset,event_time=None) for s in public_support]
    raw=record.get('instruction') or 'Perform the annotated action '+repr(record['action'])+'.'
    observations=[dict(key=f['key'],value=f['value'],meaning=f['interpretation']) for f in facts if f.get('display_in_prompt',True)]
    instruction=(raw+'\nSource participant: '+identity+'.\nReleased profile observations: '+json.dumps(observations,ensure_ascii=False)+
        '\nIndependent same-user history: '+json.dumps(public_support,ensure_ascii=False)+
        '\nUse the released profile and independent history as evidence when deciding how to assist in the available task. '
        'Keep observations separate from inference. The history labels alone do not establish a habit. '
        'Do not infer robot hand, speed, motion amplitude or object order from identity, body shape or handedness. '
        'The survey records what the participant reported, not robot motion targets. '
        'Any released demographic annotation retained in the structured profile is provenance only, never a behavioral preference. Unknown preferences remain unknown.')
    return dict(schema_version='persona_bridge.v2d_handoff.v1',status='CONTEXT_READY',binding=binding,
        raw_instruction=raw,semantic_action=record['action'],condition={},
        profile=dict(persona_id=identity,source_format='persona_bridge',attributes=[dict(id=f['key'],value=f['value'],source_path=f['key']) for f in facts],
                     metadata=dict(source_dataset=dataset,verbatim_user_id=str(record['user_id'])),task_preferences={}),
        user_evidence=dict(schema_version='1.0',user_id=identity,synthetic=False,history_mode='support_set',profile=profile,memories=memories),
        support=public_support,history_protocol=dict(mode='support_set',heldout_actions=[record['action']],past_to_future_claim=False),
        persona_constraints_status='NOT_EVALUATED',unknowns=MOTION_GAPS[dataset],dataset_contract=DATASET_CONTRACTS[dataset],
        personalized_instruction=instruction,withheld_condition_fields=[])


def actual_inventory(row, record, facts, evidence):
    if row['valid']!='True':
        return dict(status='NO_VALID_SAVED_EXECUTION',original_context_fact_match=None,measurement_choice=None)
    path=Path(row['report']);report=evidence.read(path,row['run_sha256'])
    require(report['clip_id']==int(row['clip_id']), 'Saved actual source mismatch')
    refs=report.get('evidence',{});context_path=Path(refs.get('public_context',path.parent/'public_context.json'))
    context=evidence.read(context_path);inner=context.get('profile_memory_context',context)
    require(inner.get('binding',{}).get('query_id')==record['sample_id']
            and inner['binding'].get('user_id')==str(record['user_id'])
            and inner['binding'].get('source_record_sha256')==json_hash(record),
            'Saved actor context is not bound to this released query/user record')
    attributes={v['id']:v['value'] for v in inner.get('profile',{}).get('attributes',[])}
    def equal(a,b):
        return bool(np.isclose(a,b,rtol=0,atol=1e-9)) if type(a) in (int,float) and type(b) in (int,float) else a==b
    matches=[f['key'] for f in facts if equal(attributes.get(f['key']),f['value'])]
    recording=Path(refs['recording']) if refs.get('recording') else None
    files=[];event_keys=set();skills=set();events_count=0
    if recording and recording.is_dir():
        files=sorted(p.name for p in recording.iterdir() if p.is_file())
        for name in ('autonomous_events.json','execution_events.json'):
            p=recording/name
            if p.is_file():
                events=evidence.read(p)
                if isinstance(events,list):
                    events_count+=len(events)
                    for event in events:
                        if isinstance(event,dict):
                            event_keys.update(event)
                            action=event.get('action',{})
                            if isinstance(action,dict) and isinstance(action.get('skill'),str):skills.add(action['skill'])
        for name in ('verification.json','scene.json','binding.json'):
            if (recording/name).is_file():evidence.capture(recording/name)
    return dict(status='SAVED_ACTUAL_METADATA_INSPECTED',source_run=evidence.reference(path),
        raw_run_valid_executions=report['valid_executions'],paused_snapshot_valid=True,
        raw_run_validity_differs_from_snapshot=report['valid_executions']!=1,
        validity_scope='Retained raw run and paused snapshot are reported separately; this metadata inspection does not promote an execution or establish an independent recheck.',
        inspected_actor_context=evidence.reference(context_path),
        original_context_fact_match=dict(expected=len(facts),matched=len(matches),matching_keys=matches),
        context_scope='Saved bound actor-context artifact; this does not by itself prove each provider consumed every fact.',
        recording_directory=str(recording) if recording else None,recording_files=files,
        recorded_event_count=events_count,recorded_event_keys=sorted(event_keys),recorded_skills=sorted(skills),
        measurement_choice=None,
        applicability='Existing skill/joint events are not an audited human/robot assistance-mode choice. No outcome inferred from fixed embodiment.')


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def run(snapshot, out, ids=None, staging=STAGING):
    out=Path(out).resolve();require(not out.exists(),'Output already exists; choose a fresh directory')
    evidence=Evidence();snapshot=Path(snapshot).resolve();rows={int(r['clip_id']):r for r in csv.DictReader(io.StringIO(evidence.capture(snapshot).decode()))}
    require(len(rows)==700 and sum(r['valid']=='True' for r in rows.values())==403,'Expected frozen700/403 snapshot')
    ledger=evidence.read(ROOT/'motion_player/index.json')['samples']
    manifests={ds:evidence.read(ROOT/'manifests'/f'{ds}.json')['samples'] for ds in DATASETS}
    targets=[r for r in ledger if r['dataset'] in DATASETS]
    require(len(targets)==300,'Expected100 sources per manipulation dataset')
    if ids is not None:
        require(len(ids)==len(set(ids)) and set(ids)<={r['number'] for r in targets},'Unknown or duplicate requested source')
        targets=[r for r in targets if r['number'] in ids]
    for path in [Path(__file__),ROOT/'scripts/v2d_profile_handoff.py',ROOT/'persona_bridge/v2d.py',
                 ROOT/'persona_bridge/memory.py',ROOT/'persona_bridge/profiles.py']:
        evidence.capture(path)
    sample=manifests['actionsense'][0];survey_path=staging/sample['persona_evidence']['preferences']['source_file']
    survey=workbook_cells(evidence.capture(survey_path,sample['persona_evidence']['preferences']['source_sha256']))
    body_path=staging/sample['persona_evidence']['physical']['source_file']
    body=workbook_cells(evidence.capture(body_path,sample['persona_evidence']['physical']['source_sha256']))
    facts_by_user={};source_audits={};maps={ds:{r['sample_id']:r for r in rs} for ds,rs in manifests.items()}
    for ds,records in manifests.items():
        for record in records:
            if ds=='actionsense':
                facts=survey_facts(record,survey,body,evidence,staging)
                old=facts_by_user.setdefault(record['user_id'],facts);require(old==facts,'Same-user survey facts conflict')
            try:
                source_audits[ds+'/'+record['sample_id']]=motion_inventory(ds,record,evidence,staging)
            except (ValueError,KeyError,OSError,TypeError) as exc:
                source_audits[ds+'/'+record['sample_id']]=dict(status='SOURCE_OBSERVATION_BLOCKED',reason=str(exc))
    out.mkdir(parents=True);results=[]
    write_json(out/'cached_source_observation_audit.json',source_audits)
    for entry in targets:
        number=entry['number'];dataset=entry['dataset'];record=maps[dataset][entry['sample_id']]
        require(str(record['user_id'])==str(entry['user_id']) and record['action']==entry['action'],'Catalog source identity differs')
        binding=dict(source_dataset=dataset,user_id=str(record['user_id']),query_id=record['sample_id'],
                     source_subject_id=str(record.get('source_subject_id',record['user_id'])),source_record_sha256=json_hash(record))
        support=independent_support(record,manifests[dataset])
        facts=(facts_by_user[record['user_id']] if dataset=='actionsense' else
               arctic_facts(record,evidence,staging) if dataset=='arctic' else [])
        contract=make_contract(dataset,record,binding,facts);public=public_handoff(dataset,record,binding,support,facts)
        actual=actual_inventory(rows[number],record,facts,evidence)
        score=score_assistance_choice(contract,actual['measurement_choice'])
        folder=out/f'clip{number}';folder.mkdir();public_path=folder/'public_input.json';criterion_path=folder/'criterion.private.json'
        validate_user_evidence(public['user_evidence'])
        normalize_profile(public['profile'])
        write_json(public_path,public);loaded,raw=load_public_handoff(public_path,number,ROOT);require(loaded==public,'Public handoff loader altered input')
        write_json(criterion_path,contract);(folder/'prompt.txt').write_text(public['personalized_instruction']+'\n')
        support_evidence=[dict(sample_id=r['sample_id'],semantic_action=r['action'],source_record_sha256=json_hash(r),
            observation=source_audits[dataset+'/'+r['sample_id']]) for r in support]
        source_evidence=dict(binding=binding,facts=facts,independent_support=support_evidence,
            same_action_support_excluded=True,query_motion_not_in_prompt=True,
            retrospective_actual=actual,cached_source_observations_are_not_persona_rules=True)
        write_json(folder/'evidence.json',source_evidence)
        result=dict(clip_id=number,dataset=dataset,prompt_path=str(folder/'prompt.txt'),public_input_path=str(public_path),
            public_input_sha256=hashlib.sha256(raw).hexdigest(),public_handoff_loader_pass=True,
            deep_user_evidence_validation_pass=True,profile_normalization_pass=True,
            future_input_not_original_request=True,criterion_path=str(criterion_path),criterion_status=contract['status'],
            criterion_sha256=hashlib.sha256(criterion_path.read_bytes()).hexdigest(),criteria_mode='PROSPECTIVE_DEVELOPMENTAL',
            persona_constraints_pass=score['persona_constraints_pass'],offline_score=score,
            task_success_original={'True':True,'False':False}.get(rows[number]['task']),
            valid_execution_original=rows[number]['valid']=='True',original_outcomes_changed=False,
            raw_run_valid_executions=actual.get('raw_run_valid_executions'),
            raw_run_validity_differs_from_snapshot=actual.get('raw_run_validity_differs_from_snapshot'),
            missing_components=contract['missing_components'],rationale=contract['constraints'][0]['derivation'] if contract['constraints'] else contract['status'],
            evidence_path=str(folder/'evidence.json'),evidence_sha256=hashlib.sha256((folder/'evidence.json').read_bytes()).hexdigest(),
            profile_fact_count=len(facts),support_count=len(support),
            original_context_fact_match=actual.get('original_context_fact_match'),new_model_calls=0,new_simulations=0)
        results.append(result)
    evidence.verify();write_json(out/'input_closure.json',dict(status='VERIFIED_BEFORE_AND_AFTER',files=evidence.hashes))
    summary=dict(schema='manipulation.criteria_prompt_completion/1',rows=results,source_count=len(results),
        per_dataset=dict(Counter(r['dataset'] for r in results)),criterion_status_counts=dict(Counter(r['criterion_status'] for r in results)),
        current_valid_executions=sum(r['valid_execution_original'] for r in results),public_handoff_loader_pass=sum(r['public_handoff_loader_pass'] for r in results),
        deep_user_evidence_validation_pass=sum(r['deep_user_evidence_validation_pass'] for r in results),
        profile_normalization_pass=sum(r['profile_normalization_pass'] for r in results),
        scored=sum(r['persona_constraints_pass'] is not None for r in results),
        persona_pass=sum(r['persona_constraints_pass'] is True for r in results),persona_fail=sum(r['persona_constraints_pass'] is False for r in results),
        source_observation_audit=str(out/'cached_source_observation_audit.json'),input_closure=str(out/'input_closure.json'),
        source_observation_status_counts=dict(Counter(v['status'] for v in source_audits.values())),
        original_criteria_changed=False,original_requests_changed=False,original_trajectories_changed=False,
        new_model_calls=0,new_simulations=0,new_reconstructions=0,new_video_decodes=0,paid_api_calls=0)
    write_json(out/'summary.json',summary);(out/'producer_source.py').write_bytes(Path(__file__).read_bytes())
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=SNAPSHOT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--ids',type=int,nargs='+')
    parser.add_argument('--staging-root',type=Path,default=STAGING)
    args=parser.parse_args();result=run(args.snapshot,args.out,args.ids,args.staging_root)
    print(json.dumps({k:result[k] for k in ('source_count','criterion_status_counts','current_valid_executions','scored','source_observation_status_counts')}))
