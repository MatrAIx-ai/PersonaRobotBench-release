"""CPU-only external persona scoring for the 130 retained source criteria.

A supplied manifest hash anchors a *new* actual run and its measured evidence.
This module never imports a runner main(), launches a simulator, or calls a model.
Original outcomes are immutable; standalone persona and task conjunction differ.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT/'reports/v2d_persona20_20261114/wlasl/early130_runnable_case_recipe01.json'
RECIPE_SHA = '8ef73f3b48e4245ba2a762231277edf48ef072937dbc1d02b25b3180e76db66f'
MAX_BYTES = 512 * 1024 * 1024
# Original pure feature/checker modules; compiled from these captured bytes,
# bypassing timestamp-valid pyc files. No frozen producer is modified.
SCORER_SOURCES = {'v2d_source_motion_features': 'fb664dfdb2edb39e507176ff42f600dbf97e329373a05d5896db4294727d05ca', 'v2d_persona_validity': 'ef6dae57f7c20a59dfd843120065720801925f6ecc51e1c20310cb98539b995b', 'v2d_robot_motion_features': '1ab88d5a5d5d533bf5c7535ab346ab008bd5c66a5e4f2e3b3238956204087a0d', 'v2d_persona_contract': '2bb75106ec84d3f413dac5d5341c9806e05f187bb929e4fa59809a2da3799467', 'rescore_saved_sign_persona': '841d09836d5ae3098033d6b4dcb3c7d38dfb6ec91a14b5f725841ba7bea40db4', 'rescore_saved_ntu_persona': '82a14d46fa18a9459af36df83ed7cd62e1412d630bab37ddffcb064bfd9a5a0b', 'gait3d_source_persona': '7f7fa08e7df83651494d4f831c0afbbe709cad693742631b81eeaa0d7c70b709', 'components_gait': 'b923e1d3a64753ac2d09c920c0581b4ae03fd5f79780f0442602c321750362e2', 'interaction_geometry': '6a531d61c09770f4d849bdfc2e4f24f87b4c40ae130bea91761f69122facf57c'}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Inputs:
    def __init__(self):
        self.files = {}

    def capture(self, path, expected=None):
        path = Path(path).resolve()
        require(path.stat().st_size <= MAX_BYTES, 'Input exceeds bounded size')
        raw = path.read_bytes()
        value = digest(raw)
        require(expected is None or value == expected, 'Changed bound input: '+str(path))
        require(str(path) not in self.files or self.files[str(path)] == value, 'Input changed between reads')
        self.files[str(path)] = value
        return raw

    def read(self, path, expected=None):
        return json.loads(self.capture(path, expected))

    def bind(self, path, expected=None):
        self.capture(path, expected)
        return dict(path=str(Path(path).resolve()), sha256=self.files[str(Path(path).resolve())])

    def verify(self):
        for path, expected in list(self.files.items()):
            self.capture(path, expected)


def bounded_gzip(raw):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        result = f.read(MAX_BYTES+1)
    require(len(result) <= MAX_BYTES, 'Decoded evidence exceeds bounded size')
    return result


def safe_child(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts, 'Unsafe evidence relative path')
    result = (Path(root)/path).resolve()
    require(result.is_relative_to(Path(root).resolve()), 'Evidence escapes root')
    return result


class Evidence:
    """Read one authenticated archive or its byte-identical original run files."""
    def __init__(self, manifest_path, manifest_sha, run_path, run_sha, inputs, *, row):
        require(isinstance(manifest_sha, str) and len(manifest_sha) == 64,
                'An independently supplied archive manifest SHA is mandatory')
        self.path = Path(manifest_path).resolve()
        self.inputs = inputs
        self.git_reads = {}
        raw = self._stored(self.path, manifest_sha)
        self.manifest = json.loads(raw)
        m = self.manifest
        require(m.get('schema_version') == 'v2d-action-archive/1', 'Unsupported archive schema')
        require(m.get('clip_id') == row['clip_id'] and m.get('valid_executions') == 1
                and m.get('run_status') == 'COMPLETED', 'Archive is foreign or not a completed valid run')
        missing=set(m.get('missing_evidence', []))
        gait_criteria = row.get('dataset') == 'gait3d' and 'criteria' in missing
        allowed={'persona_checker'}
        if row.get('dataset')=='wlasl' or gait_criteria:
            allowed.add('criteria')
        require(m.get('status') in ('ARCHIVED', 'PARTIAL') and missing <= allowed,
                'Missing non-persona evidence')
        self.original_root = Path(m['source_run_dir']).resolve()
        require(m['original_attempt'] == self.original_root.name
                and m['run_id'] == self.original_root.parent.name, 'Archive episode identity differs')
        self.run_path = Path(run_path).resolve() if run_path else None
        if self.run_path:
            if self.run_path.is_dir():
                self.run_path /= 'run.json'
            require(self.run_path == self.original_root/'run.json', 'Supplied run differs from archive episode')
        self.entries = {}
        for entry in m['files']:
            name = entry['source_relative']
            require(name not in self.entries, 'Duplicate archived source path')
            original = safe_child(self.original_root, name)
            stored = safe_child(self.path.parent, entry['archive_relative'])
            require(Path(entry['archive_relative']).parts[0] == 'files', 'Payload is outside files/')
            require(entry['encoding'] in ('identity', 'gzip_added', 'gzip_original'), 'Unknown archive encoding')
            self.entries[name] = entry
        require('run.json' in self.entries and self.entries['run.json']['source_sha256'] == run_sha,
                'Archive does not bind the expected new run SHA')
        self.verified = {}
        self.run_sha = run_sha
        self.run = self.read('run.json')
        run = self.run
        require(run.get('clip_id') == row['clip_id'] and run.get('status') == 'COMPLETED'
                and run.get('valid_executions') == 1 and type(run.get('task_success')) is bool,
                'Run is foreign, incomplete or unscorable')
        require(run['task_success'] is m['task_success'], 'Archive/run task mismatch')
        for binding in (m.get('source_binding'), run.get('source_binding')):
            if binding is not None:
                require(binding == row['source_binding'], 'Foreign archive/run source binding')
        self.archive_role_resolutions=[]
        if gait_criteria:
            self.verify_gait_criteria(row)

    def verify_gait_criteria(self, row):
        """Resolve the old archiver's omitted role without changing its manifest.

        Verify the original criterion against the saved preparation hash, then
        verify bound_config.json against its fixed scene-binding transformation.
        No threshold, task rule, sample, or time-window change is permitted.
        """
        name='gait/run/episode/bound_config.json'
        raw=self.data(name)
        config=json.loads(raw)
        query=row['source_binding']['query_id']
        require(isinstance(query,str) and Path(query).name==query and query not in ('.','..'),
                'Unsafe Gait source identity')
        require(config.get('sample')==dict(dataset='gait3d',sample_id=query)
                and config.get('task_group_id')=='step_in_place', 'Gait criterion belongs to another source')
        prepared=self.read('gait/prepared.json')
        require(prepared.get('source_sample',{}).get('number')==row['clip_id']
                and prepared.get('source_sample',{}).get('sample_id')==query,
                'Gait criterion preparation source differs')
        relative='success_check/configs/task_configs/gait3d/'+query+'.json'
        commit='f58b4a7bf185c5c76f1a6adb6073928496b7ca46'
        released=subprocess.run(['git','show',commit+':'+relative],cwd=ROOT,
                                check=True,capture_output=True).stdout
        require(prepared.get('input_sha256',{}).get(prepared.get('task_config'))==digest(released),
                'Gait criterion differs from its prepared hash')
        expected=json.loads(released)
        # The unchanged interaction_scoring.bound_config binds the anonymous
        # target to scene_relation. Gait has no variant sample or object goals.
        targets=expected.get('target_rules',{})
        require(set(targets)=={'_unassigned'}, 'Unexpected released Gait target binding')
        expected['target_rules']={'scene_relation':targets['_unassigned']}
        require(json.dumps(config,sort_keys=True,allow_nan=False)==
                json.dumps(expected,sort_keys=True,allow_nan=False),
                'Gait bound criterion differs from original released rules')
        self.archive_role_resolutions.append(dict(role='criteria',source_relative=name,
            sha256=digest(raw),release_commit=commit,release_path=relative,
            released_sha256=digest(released),prepared_hash_verified=True,
            verified_transform='target_rules._unassigned -> target_rules.scene_relation',
            original_archive_modified=False,
            scope='Retained bound criterion was classified only as supporting evidence by the old archiver'))

    def _stored(self, path, expected):
        if path.is_file():
            return self.inputs.capture(path, expected)
        require(path.is_relative_to(ROOT), 'Archived payload is unavailable')
        relative = str(path.relative_to(ROOT))
        raw = subprocess.run(['git', '-C', str(ROOT), 'show', 'HEAD:'+relative],
                             check=True, capture_output=True).stdout
        require(len(raw) <= MAX_BYTES and digest(raw) == expected, 'Git archive bytes differ')
        self.git_reads[relative] = expected
        return raw

    def relative(self, absolute):
        path = Path(absolute)
        require(path.is_absolute() and path.is_relative_to(self.original_root), 'Foreign episode pointer')
        return str(path.relative_to(self.original_root))

    def data(self, name):
        require(name in self.entries, 'Required evidence missing: '+name)
        entry = self.entries[name]
        source = safe_child(self.original_root, name)
        require(Path(entry['original_path']).resolve() == source, 'Archive original pointer differs')
        if self.run_path and source.is_file():
            raw = self.inputs.capture(source, entry['source_sha256'])
        else:
            stored = self._stored(safe_child(self.path.parent, entry['archive_relative']), entry['stored_sha256'])
            require(len(stored) == entry['stored_bytes'], 'Stored evidence size differs')
            raw = bounded_gzip(stored) if entry['encoding'] == 'gzip_added' else stored
            require(digest(raw) == entry['source_sha256'], 'Archived source checksum differs')
        require(len(raw) == entry['source_bytes'], 'Original evidence size differs')
        decoded = bounded_gzip(raw) if entry['encoding'] == 'gzip_original' else raw
        require(len(decoded) == entry['decoded_bytes'] and digest(decoded) == entry['decoded_sha256'],
                'Decoded evidence checksum differs')
        self.verified[name] = dict(source_sha256=entry['source_sha256'], decoded_sha256=entry['decoded_sha256'],
                                   stored_sha256=entry['stored_sha256'])
        return decoded

    def read(self, name):
        return json.loads(self.data(name))

    def copy(self, name, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data(name))
        return target

    def json_at(self, absolute):
        return self.read(self.relative(absolute))


def checked_module(name, inputs):
    path = ROOT/'scripts'/f'{name}.py'
    raw = inputs.capture(path, SCORER_SOURCES[name])
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def load_scorers(inputs):
    sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
    return {name: checked_module(name, inputs) for name in SCORER_SOURCES}


def registered_row(row, inputs):
    row = row.get('execution_binding', row)
    require(isinstance(row, dict), 'Official execution binding must be an object')
    registry = inputs.read(RECIPE, RECIPE_SHA)
    matches = [r for r in registry['rows'] if r['clip_id'] == row.get('clip_id')]
    require(len(matches) == 1, 'Source is outside the fixed early130 registry')
    expected = matches[0]
    for key in ('dataset', 'user_id', 'source_binding', 'criteria_mode'):
        require(row.get(key) == expected[key], 'Official '+key+' differs from registered source')
    # Reject a changed scene guard before touching any external evidence paths.
    if 'mandatory_scene_guard' in row:
        require(row['mandatory_scene_guard'] == expected['mandatory_scene_guard'], 'Scene guard changed')
    for key in ('private_criterion', 'public_input'):
        actual = row.get(key, row.get('criterion') if key == 'private_criterion' else None)
        require(actual is not None and actual['sha256'] == expected[key]['sha256'],
                'Official '+key+' differs from frozen registry')
        inputs.capture(actual['path'], actual['sha256'])
    result = copy.deepcopy(expected)
    result['public_input'] = row['public_input']
    result['private_criterion'] = row.get('private_criterion', row.get('criterion'))
    return result


def public_and_requests(row, evidence, inputs, materialized, allow_historical_profile):
    from v2d_profile_handoff import load_public_handoff
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    raw = evidence.data('public_context.json')
    actual_sha = digest(raw)
    expected = row['public_input']['sha256']
    if allow_historical_profile:
        require(evidence.run_sha == row['source_run']['sha256']
                and evidence.original_root/'run.json' == Path(row['source_run']['path']).resolve(),
                'Historical profile exception only applies to the exact retained original episode')
    else:
        require(actual_sha == expected, 'New episode did not use the exact official public input')
    path = materialized/'public_context.json'
    path.write_bytes(raw)
    public, checked = load_public_handoff(path, row['clip_id'], ROOT)
    require(checked == raw and public['binding'] == row['source_binding'], 'Public source binding differs')
    validate_user_evidence(public['user_evidence'])
    normalize_profile(public['profile'])
    requests = sorted(n for n in evidence.entries if '/requests/' in n and n.endswith('.json'))
    require(requests, 'No retained model requests')
    gait = row['dataset'] == 'gait3d'
    native_context = evidence.read('native/public_context.json') if row['dataset'] == 'ntu120' and row['clip_id'] not in (602,617,618) else None
    if native_context:
        require(native_context['profile_memory_context'] == public, 'Native projection does not retain exact public input')
    for name in requests:
        request = evidence.read(name)
        task = request['task']
        require(task['clip_id'] == row['clip_id'], 'Model request belongs to another source')
        if native_context:
            require(task['source_user_context'] == native_context, 'A request substitutes native source context')
        elif not gait:
            require(task['profile_memory_context'] == public
                    and task['source_conditioning_instruction'] == public['personalized_instruction'],
                    'A request substitutes source profile/instruction')
    if gait:
        projection = evidence.read('gait/actor_projection.json')
        require(projection['source_user']['number'] == row['clip_id']
                and projection['source_user']['sample_id'] == row['source_binding']['query_id']
                and str(projection['source_user']['user_id']) == row['user_id'], 'Gait projection source differs')
        for name in requests:
            task = evidence.read(name)['task']
            require(task['persona'] == projection['persona'] and task['source_user'] == projection['source_user'],
                    'Gait request projection differs')
    # Native audits remain a separate mandatory execution/provenance gate.
    refs = evidence.run['evidence']
    audit_name = refs.get('inference_audit', refs.get('execution_integrity'))
    if audit_name:
        audit = evidence.json_at(audit_name)
    elif 'execution_integrity.json' in evidence.entries:
        audit = evidence.read('execution_integrity.json')
    else:
        raise ValueError('No original inference/execution integrity audit')
    require(audit.get('status') in ('PASS_INFERENCE_AND_ACTION_PROVENANCE','PASS_EVIDENCE_INTEGRITY',
                                   'PASS_EXECUTION_INTEGRITY_NO_VIDEO','PASS_EXECUTION_INTEGRITY'),
            'Original inference/execution audit did not pass')
    require(audit.get('accepted_model_decisions',audit.get('model_calls')) == len(requests),
            'Retained request count differs from the native provenance audit')
    for absolute, expected_sha in audit.get('evidence_sha256', {}).items():
        relative = evidence.relative(absolute)
        require(relative in evidence.entries and evidence.entries[relative]['source_sha256'] == expected_sha,
                'Native audit/archive input hash differs')
        evidence.data(relative)
    return public, dict(actual_public_sha256=actual_sha, official_public_sha256=expected,
        historical_profile_exception=allow_historical_profile, exact_official_public=actual_sha==expected,
        requests_verified=len(requests), descriptive_input_reaches_actor=not gait,
        limitation='Legacy native Gait projection ignores descriptive handoff prose and retains numerical actor-profile target instructions.' if gait else None)


def measurable_verdict(raw, task):
    if type(raw.get('constraint_pass')) is bool:
        value = raw['constraint_pass']
    else:
        checks = raw.get('checks', [])
        require(checks and all(c.get('status') in ('PASS','FAIL') for c in checks),
                'Persona feature checks are not completely measurable')
        value = all(c['status'] == 'PASS' for c in checks)
    require(type(task) is bool, 'Unknown task outcome cannot become PASS')
    return value, bool(value and task)


def score_gait(row, ev, inputs, work, modules):
    native = modules['components_gait']
    episode = ev.relative(ev.run['evidence']['recording'])
    verification = ev.read(episode+'/verification.json')
    trace = ev.read(episode+'/trace.json')
    require(verification['clip_id'] == row['clip_id']
            and verification['subtask'] == 'stepping_in_place'
            and verification['scope'] == 'AUTHORED_G1_HARNESS_STEPPING_IN_PLACE_PHYSX_EXECUTION'
            and verification['source_motion_played'] is False, 'Gait source/measurement convention differs')
    times = [f['t'] for f in trace]
    require(len(times)>=4 and all(math.isfinite(t) for t in times)
            and all(a<b for a,b in zip(times,times[1:])), 'Invalid measured gait times')
    frozen = native.profile('S', row['clip_id'])
    require(frozen.get('is_source_persona') is True and frozen.get('query_motion_used') is False,
            'Gait is not the frozen source-history profile')
    require(verification['persona']['profile'] == json.loads(json.dumps(frozen)), 'Gait profile/calibration differs')
    raw = native.persona_score(verification['measured_steps'], 'S', frozen, ev.run['task_success'], trace)
    return raw, dict(kind='ORIGINAL_FINAL_CONTIGUOUS_WALK', frames=len(native.last_walk(trace)),
                    scope='Fixed-pelvis stepping calibration only; no free-walking transfer'), raw.get('all_measured_features')


def score_sign(row, ev, inputs, work, modules, criteria):
    helper = modules['rescore_saved_sign_persona']
    calref = row['offline_persona_scoring']['calibration']
    calibration = inputs.read(calref['path'], calref['sha256'])
    require(row['criteria_mode']=='VERSIONED_NATIVE_ADAPTER' and criteria['constraints'], 'Wrong sign criterion mode')
    protocol = ev.read('sign/protocol.json');verification=ev.read('sign/episode/verification.json')
    b = row['source_binding'];condition=verification['source_condition']
    require(protocol['clip_id']==row['clip_id']==verification['clip_id']
            and condition['dataset']==b['source_dataset'] and condition['sample_id']==b['query_id']
            and str(condition['user_id'])==b['user_id'], 'Sign native source identity differs')
    # Protocol hashes are authenticated by archive and native provenance audit.
    sig = dict(physical_modules={n:protocol['frozen_source_hashes']['scripts/'+n]for n in helper.PHYSICAL_MODULES},
               assets={label:{k:protocol[label][k]for k in('entrypoint_sha256','directory_file_hashes')}
                       for label in('external_hand_asset','robot_body_asset')},runtime=protocol['runtime'])
    require(sig==calibration['native_signature'], 'Sign native physical/runtime signature differs')
    contract_name='sign/job/configs/tasks/'+Path(protocol['contract_source_path']).name
    contract=ev.read(contract_name)
    require(ev.entries[contract_name]['source_sha256']==protocol['contract_sha256']
            and contract['source_condition']==condition, 'Sign task/source contract differs')
    require({k:contract.get(k)for k in helper.MECHANICS}==calibration['mechanics'], 'Sign mechanics differ from calibration')
    episode=work/'sign/episode'
    for name in('trace.json','scene.json','autonomous_events.json','verification.json'):
        ev.copy('sign/episode/'+name,episode/name)
    scene=json.loads((episode/'scene.json').read_bytes())
    require(helper.digest(helper.canonical_scene(scene))==calibration['scene_sha256'], 'Sign measured scene differs')
    trace=json.loads((episode/'trace.json').read_bytes());events=json.loads((episode/'autonomous_events.json').read_bytes())
    window=helper.native_window(trace,events);measured=helper.measured_features(episode,trace,window)
    require(criteria['binding']==b, 'Sign criterion source binding differs')
    for rule in criteria['constraints']:
        expected=calibration['features']['right'][rule['feature']]
        require(rule['neutral_value']==expected and expected>=modules['v2d_persona_contract'].MIN_AXIS_MOTION,
                'Sign frozen neutral changed or degenerate')
    raw=modules['v2d_persona_contract'].score(criteria,episode,{'metrics':{'ready_s':window['start_s']}},ev.run['task_success'])
    require(all(abs(c['measured']-measured['right'][c['feature']])<1e-12 for c in raw['checks']), 'Sign feature equation mismatch')
    return raw,window,measured


def score_ntu(row, ev, inputs, work, modules, criteria):
    helper=modules['rescore_saved_ntu_persona'];motion=modules['v2d_robot_motion_features'];scorer=modules['v2d_persona_contract'];n=row['clip_id']
    require(row['criteria_mode']=='ORIGINAL_FROZEN'and criteria['binding']==row['source_binding'], 'NTU criterion binding/mode differs')
    if n in(602,617,618):
        protocol=ev.read('protocol.json');episode_rel=ev.relative(ev.run['evidence']['recording']);episode=work/'contact_evidence'
        for name in('trace.json','verification.json','autonomous_events.json'):
            ev.copy(episode_rel+'/'+name,episode/name)
        verification=json.loads((episode/'verification.json').read_bytes());trace=json.loads((episode/'trace.json').read_bytes())
        scene=ROOT/protocol['source']['scene']
        if n in(617,618):
            guards=row['mandatory_scene_guard']['assets'];require(set(guards)=={'initial.usda','scene.json'},'Contact scene guard missing')
        else:
            criterion_dir=Path(row['private_criterion']['path']).parent
            calibration=inputs.read(criterion_dir/'final_evidence_audit.json')
            scene_dir=ROOT/protocol['source']['scene']
            guards={name:dict(path=str(scene_dir/name),sha256=calibration[key])for name,key in [('initial.usda','scene_sha256'),('scene.json','scene_json_sha256')]}
        for name,key in [('initial.usda','scene_sha256'),('scene.json','scene_json_sha256')]:
            require(verification[key]==guards[name]['sha256'], 'Measured contact scene hash differs')
            current=Path(guards[name]['path']);relative=str(current.relative_to(ROOT))
            require(protocol['scene_assets'][relative]==guards[name]['sha256'], 'Prepared contact scene differs')
            require(current.resolve() == (scene/name).resolve(), 'Contact scene path differs')
            inputs.capture(current,guards[name]['sha256'])
        require(all(c['timing']=='whole episode'for c in criteria['constraints']), 'Unknown contact timing')
        names=verification['joint_names'];require(len(names)==len(set(names)), 'Duplicate contact joint names')
        require(all(len(f['joint_positions_rad'])==len(names)and all(math.isfinite(v)for v in f['joint_positions_rad'])for f in trace), 'Incomplete measured contact joints')
        from pxr import Usd
        stage = Usd.Stage.Open(str(scene/'initial.usda'))
        require(stage is not None, 'Original composed contact scene unavailable')
        # Only composed kinematic layers are needed by the original FK scorer.
        # Inactive hand/backpack variants and render MDLs are not measurement inputs.
        for layer in stage.GetUsedLayers():
            if layer.realPath: inputs.capture(layer.realPath)
        tracks=motion.contact_tracks(episode,scene);helper.validate_tracks(*tracks)
        raw=scorer.score_contact(criteria,episode,scene,ev.run['task_success'])
        window=dict(kind='ORIGINAL_MEASURED_JOINT_FK_WHOLE_EPISODE',start_s=0.,stride=4,scene_guard=guards)
    else:
        episode=work/'native/run/job/evidence';ep='native/run/job/evidence'
        for name in('trace.json','verification.json','events.json'):
            ev.copy(ep+'/'+name,episode/name)
        verification=json.loads((episode/'verification.json').read_bytes());trace=json.loads((episode/'trace.json').read_bytes())
        prepared=ev.read('native/prepared.json')
        interface=inputs.read(Path(row['private_criterion']['path']).parent/'task_interface.json')
        producer_paths=[p for p in prepared['input_sha256']if p.endswith('/scripts/v2d_g1_gesture_run.py')]
        require(len(producer_paths)==1,'Ambiguous original gesture producer')
        producer=inputs.capture(producer_paths[0],prepared['input_sha256'][producer_paths[0]]).decode()
        helper.check_gesture_convention(criteria,interface,producer)
        require(verification['clip']==n and verification['gesture']==interface['gesture']
                and verification['status']=='EXECUTED','Gesture source/measurement scope differs')
        helper.validate_measured_link_storage(trace,verification['link_paths']);tracks=motion.link_tracks(episode);helper.validate_tracks(*tracks)
        raw=scorer.score(criteria,episode,{'metrics':{'ready_s':0.}},ev.run['task_success'])
        window=dict(kind='ORIGINAL_EXPLICIT_GESTURE_READY_ZERO',start_s=0.,timing_authority=dict(path=producer_paths[0],sha256=prepared['input_sha256'][producer_paths[0]]))
    return raw,window,motion.episode_features(episode,0.,tracks=tracks)


def score(row, run_or_archive, out, *, expected_run_sha256, archive_manifest=None,
          expected_archive_sha256=None, allow_historical_profile=False):
    out=Path(out).resolve();require(not out.exists(),'Fresh result directory required');out.mkdir(parents=True)
    inputs=Inputs();inputs.bind(__file__);result=None
    try:
        official=registered_row(row,inputs)
        criterion=inputs.read(official['private_criterion']['path'],official['private_criterion']['sha256'])
        if archive_manifest is None:
            path=Path(run_or_archive);archive_manifest=path/'manifest.json'if path.is_dir()else path;run_path=None
        else:
            run_path=run_or_archive
        ev=Evidence(archive_manifest,expected_archive_sha256,run_path,expected_run_sha256,inputs,row=official)
        with tempfile.TemporaryDirectory(prefix='official-persona-cpu-')as tmp:
            work=Path(tmp);public,conditioning=public_and_requests(official,ev,inputs,work,allow_historical_profile)
            modules=load_scorers(inputs)
            if official['dataset']=='gait3d':raw,window,measured=score_gait(official,ev,inputs,work,modules)
            elif official['dataset']=='autsl':raw,window,measured=score_sign(official,ev,inputs,work,modules,criterion)
            else:raw,window,measured=score_ntu(official,ev,inputs,work,modules,criterion)
        persona,joint=measurable_verdict(raw,ev.run['task_success'])
        inputs.verify()
        result=dict(schema='v2d.official_external_persona.v1',status='SCORED',clip_id=official['clip_id'],dataset=official['dataset'],user_id=official['user_id'],source_binding=official['source_binding'],source_run=dict(path=str(ev.original_root/'run.json'),sha256=expected_run_sha256),source_run_sha256=expected_run_sha256,archive=dict(path=str(ev.path),sha256=expected_archive_sha256,status=ev.manifest['status'],missing_evidence=ev.manifest['missing_evidence']),criteria_mode=official['criteria_mode'],criterion=official['private_criterion'],task_success_original=ev.run['task_success'],persona_constraints_pass=persona,joint_task_persona_success=joint,physical_quality=ev.run.get('physical_quality'),original_native_persona_success=ev.run.get('persona_success'),raw_persona_score=raw,measured_features=measured,window=window,conditioning=conditioning,evidence_verified=ev.verified,archive_role_resolutions=ev.archive_role_resolutions,git_archive_reads=ev.git_reads,input_hashes=inputs.files,scorer_sources=SCORER_SOURCES,original_outputs_modified=False,new_api_calls=0,new_models=0,new_simulations=0,new_actions=0,new_executions=0,scope='External frozen-criterion CPU evaluation of this exact episode. Standalone persona is separate from original task and physical quality; source-history consistency is not identity recognition or causal evidence.')
    except (ValueError,KeyError,TypeError,OSError,IndexError,StopIteration,subprocess.CalledProcessError)as exc:
        result=dict(schema='v2d.official_external_persona.v1',status='BLOCKED',reason=str(exc),clip_id=row.get('clip_id',row.get('execution_binding',{}).get('clip_id')),source_run_sha256=expected_run_sha256,persona_constraints_pass=None,joint_task_persona_success=None,task_success_original=None,input_hashes=inputs.files,new_api_calls=0,new_models=0,new_simulations=0,new_actions=0,new_executions=0)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def score_wlasl(binding, batch_path, out, *, adaptation=None):
    """CPU-only new-episode wrapper around the exact original frozen score entry."""
    inputs=Inputs();inputs.bind(__file__)
    registry_path=ROOT/'reports/v2d_persona20_20261114/wlasl/execution_bindings_final10.json'
    registry=inputs.read(registry_path,'35342b104e0fb62046d2268940726f2bf46930614b28312f9a83eb0b74bd2638')
    matches=[r for r in registry['rows']if r['clip_id']==binding.get('clip_id')]
    require(len(matches)==1,'WLASL source is outside the exact official ten')
    expected=matches[0]
    for key in ('source_condition','original_plan','profile_handoff','source_persona_criteria','private_calibration'):
        require(binding.get(key)==expected[key],'WLASL '+key+' differs from fixed binding')
    batch_path=Path(batch_path).resolve();batch=inputs.read(batch_path)
    rows=[r for r in batch.get('runs',[])if r.get('clip_id')==expected['clip_id']]
    require(len(rows)==1 and rows[0].get('report_sha256'),'Batch does not bind exactly one expected run')
    item=rows[0];run_path=Path(item['report'])
    if not run_path.is_absolute():run_path=batch_path.parent/run_path
    run_path=run_path.resolve();require(run_path.is_relative_to(batch_path.parent),'Run escapes new batch root')
    run=inputs.read(run_path,item['report_sha256'])
    archive=item.get('archive')or{};manifest=archive.get('manifest_path')
    require(manifest,'New WLASL run lacks an immutable archive manifest')
    manifest=Path(manifest)
    if not manifest.is_absolute():manifest=ROOT/manifest
    manifest_ref=inputs.bind(manifest)
    criterion=inputs.read(expected['source_persona_criteria']['path'],expected['source_persona_criteria']['sha256'])
    ev=Evidence(manifest,manifest_ref['sha256'],run_path,item['report_sha256'],inputs,
                row=dict(clip_id=expected['clip_id'],dataset='wlasl',source_binding=criterion['binding']))
    for relative in ('public_context.json','sign/protocol.json','sign/episode/trace.json',
                     'sign/episode/scene.json','sign/episode/autonomous_events.json',
                     'sign/episode/verification.json','sign/episode/measurements.json'):
        ev.data(relative)
    require(ev.entries['public_context.json']['source_sha256']==expected['profile_handoff']['sha256'],
            'New WLASL run did not use the exact public profile')
    original=inputs.read(expected['original_plan']['path'],expected['original_plan']['sha256'])
    worker=expected['future_scoring']['original_worker'];inputs.bind(worker['path'],worker['sha256'])
    out=Path(out).resolve();require(not out.exists(),'Fresh external WLASL score directory required');out.mkdir(parents=True)
    if adaptation is not None:
        from v2d_wlasl_adapted_score import score_validated
        return score_validated(expected,ev,inputs,out,original,worker,adaptation)
    derived=copy.deepcopy(original);derived['actual_directory']=str(run_path.parent)
    derived['derived_plan_provenance']=dict(original_plan=expected['original_plan'],batch=inputs.bind(batch_path),
        scope='new_action_path_interface; only actual_directory changes, no actor or simulation')
    plan=out/'derived_plan.json';plan.write_text(json.dumps(derived,indent=2)+'\n')
    interpreter=expected['future_scoring']['score_command_template'][0]
    command=[interpreter,'-B',worker['path'],'score','--plan',str(plan)]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(['/tmp/prb-arctic-audit-testdeps',str(ROOT),str(ROOT/'scripts')]),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (out/'cpu_score.log').open('x')as log:
        code=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    require(code==0,'Frozen WLASL CPU score failed; preserve cpu_score.log and partial outputs')
    raw_path=out/'score/result.json';raw=inputs.read(raw_path)
    require(raw['clip_id']==expected['clip_id'] and raw['source_run']['sha256']==item['report_sha256']
            and Path(raw['source_run']['path']).resolve()==run_path,'Frozen scorer returned foreign run')
    require(type(raw.get('persona_constraints_pass'))is bool and raw['task_success']is run['task_success'],
            'Frozen scorer did not produce measured independent outcomes')
    inputs.verify()
    value=dict(schema='v2d.official_external_persona.v1',status='SCORED',clip_id=expected['clip_id'],
        dataset='wlasl',user_id='4',source_run=raw['source_run'],source_run_sha256=item['report_sha256'],
        task_success_original=raw['task_success'],persona_constraints_pass=raw['persona_constraints_pass'],
        joint_task_persona_success=bool(raw['task_success']and raw['persona_constraints_pass']),
        physical_quality=raw['physical_quality'],criteria_mode='PROSPECTIVE_DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY',
        raw_persona_result=inputs.bind(raw_path),criterion=expected['source_persona_criteria'],
        derived_plan=inputs.bind(plan),frozen_worker=worker,command=command,input_hashes=inputs.files,
        new_api_calls=0,new_models=0,new_simulations=0,new_actions=0,new_executions=0,
        scope='CPU sidecar for this exact new batch episode; original frozen result and run remain unchanged.')
    (out/'result.json').write_text(json.dumps(value,indent=2)+'\n')
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--row',type=Path,required=True)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--run-sha256',required=True)
    parser.add_argument('--archive-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--allow-historical-profile',action='store_true')
    args=parser.parse_args();row=json.loads(args.row.read_bytes())
    result=score(row,args.run or args.archive,args.out,expected_run_sha256=args.run_sha256,
        archive_manifest=args.archive if args.run else None,expected_archive_sha256=args.archive_sha256,
        allow_historical_profile=args.allow_historical_profile)
    print(json.dumps({k:result.get(k)for k in('status','clip_id','persona_constraints_pass','joint_task_persona_success','reason')},indent=2))
    return 0 if result['status']=='SCORED'else 2


if __name__=='__main__':
    raise SystemExit(main())
