"""Fixed V2D precision policy over saved, authenticated measurements.

This module never changes original checkers or their module globals. Native
execution still uses its recorded original termination. Full-V2D reporting
keeps non-applicable task contracts unchanged and exposes precision coverage.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import types

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v2d_task_precision16_v1'
HALF_DISTANCE_VERSION = 'v2d_task_precision32_v1'
POLICY_FACTORS = {VERSION: 1 / 16, HALF_DISTANCE_VERSION: 1 / 32,
                  'v2d_task_precision32_v2': 1 / 32,
                  'v2d_task_precision512_v1': 1 / 512}
POLICY_PATH = ROOT / 'configs/evaluation' / (VERSION + '.json')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def policy_path(version=VERSION):
    if version not in POLICY_FACTORS:
        raise ValueError('Unknown task precision policy version')
    return ROOT / 'configs/evaluation' / (version + '.json')


def load_policy(version=VERSION):
    raw = policy_path(version).read_bytes()
    policy = json.loads(raw)
    if policy['version'] != version or policy['distance_multiplier'] != POLICY_FACTORS[version]:
        raise ValueError('A changed precision policy needs a new version')
    source = ROOT / policy['helper_path']
    source_raw = source.read_bytes()
    if digest(source_raw) != policy['helper_sha256']:
        raise ValueError('Frozen precision implementation changed')
    # Isolated namespace: old half-distance analysis and running jobs are intact.
    helper = types.ModuleType('_' + version + '_frozen_helper')
    helper.__file__ = str(source)
    exec(compile(source_raw,str(source),'exec'),helper.__dict__)
    helper.FACTOR = policy['distance_multiplier']
    helper.POLICY_VERSION = version
    helper.EXTRA_MODULES = []
    for binding in policy.get('extra_helpers', []):
        if version == VERSION or binding.get('distance_multiplier') != policy['distance_multiplier'] / (1 / 16):
            raise ValueError('Extra distance helpers must share the relative-to-previous task factor')
        relative = Path(binding['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe extra distance helper path')
        extra_path = ROOT / relative; extra_raw = extra_path.read_bytes()
        if digest(extra_raw) != binding['sha256']:
            raise ValueError('Frozen extra distance implementation changed')
        extra = types.ModuleType('_' + version + '_' + relative.stem)
        extra.__file__ = str(extra_path)
        exec(compile(extra_raw, str(extra_path), 'exec'), extra.__dict__)
        if hasattr(extra, 'configure'):
            extra.configure(helper, binding['distance_multiplier'])
        for name in binding['adapters']:
            if hasattr(helper, name):
                raise ValueError('Duplicate extra distance adapter')
            setattr(helper, name, getattr(extra, name))
        helper.EXTRA_MODULES.append(extra)
    return policy, digest(raw), helper


class ArchiveInputs:
    """Resolve old absolute references ONLY through this archive's manifest."""
    def __init__(self, archive, helper):
        self.archive, self.helper = archive, helper
        self.paths = {}
        self.hashes = {}
        self.cache = {}
        self.code_bindings = {}
        for entry in archive.manifest['files']:
            aliases = [entry['original_path'], str(Path(archive.manifest['source_run_dir']) / entry['source_relative'])]
            if entry['source_relative'].startswith('supplemental/'):
                aliases.append(str(Path(archive.manifest['source_run_dir']) / entry['source_relative'].removeprefix('supplemental/')))
            for alias in aliases:
                name = self.name(alias)
                if name in self.paths and self.paths[name]['source_sha256'] != entry['source_sha256']:
                    raise ValueError('Conflicting archived original-path binding')
                self.paths[name] = entry
        self.historical = {k: v['source_sha256'] for k, v in self.paths.items()}

    @staticmethod
    def name(path):
        # Do not depend on another machine's symlinks or an existing checkout.
        return os.path.abspath(os.path.normpath(str(path)))

    def code_bytes(self, name, expected):
        commit = self.archive.manifest.get('code', {}).get('commit', '')
        if not expected or not re.fullmatch('[0-9a-f]{40}', commit):
            raise self.helper.Unsupported('Missing frozen code identity: ' + name)
        relative = next((prefix + name.split('/' + prefix, 1)[1]
                         for prefix in ('scripts/', 'success_check/') if '/' + prefix in name), None)
        if not relative or Path(relative).suffix != '.py' or '..' in Path(relative).parts:
            raise self.helper.Unsupported('Required measurement is not archived: ' + name)
        try:
            raw = subprocess.check_output(['git','show',commit + ':' + relative], cwd=ROOT, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError as exc:
            raise self.helper.Unsupported('Restore frozen checker Git commit ' + commit) from exc
        if digest(raw) != expected:
            raise self.helper.Unsupported('Frozen Git checker differs from job hash: ' + relative)
        self.code_bindings[name] = dict(commit=commit, path=relative, sha256=expected)
        return raw

    def raw(self, path, expected=None, historical=False):
        name = self.name(path)
        if name not in self.paths:
            self.cache[name] = self.code_bytes(name, expected)
            wanted = expected
        else:
            entry = self.paths[name]
            wanted = entry['source_sha256']
            if name not in self.cache:
                self.cache[name] = self.archive.read_bytes(entry['source_relative'], decoded=False)
        raw = self.cache[name]
        found = digest(raw)
        if found != wanted or (expected is not None and found != expected):
            raise self.helper.Unsupported('Archived input hash mismatch: ' + name)
        self.hashes[name] = found
        return raw

    def read(self, path, expected=None, historical=False):
        return json.loads(self.raw(path, expected, historical))

    def verify(self):
        for name, expected in self.hashes.items():
            raw = (self.archive.read_bytes(self.paths[name]['source_relative'], decoded=False)
                   if name in self.paths else self.code_bytes(name, expected))
            if digest(raw) != expected:
                raise self.helper.Unsupported('Archive changed during precision scoring')


def attach_persona(row, paths):
    """Join independent scores by exact run hash, never by clip ID alone."""
    found = []
    for path in paths:
        raw = Path(path).read_bytes()
        score = json.loads(raw)
        binding = score.get('source_run', score.get('run'))
        run_hash = binding.get('sha256') if isinstance(binding, dict) else score.get('source_run_sha256')
        if run_hash != row.get('source_run_sha256'):
            continue
        if score.get('clip_id') != row['clip_id']:
            raise ValueError('Persona score has a foreign source ID')
        value = score.get('persona_constraints_pass')
        if value is not None and type(value) is not bool:
            raise ValueError('Standalone persona score must be boolean or null')
        found.append((value, {'path': str(Path(path).resolve()), 'sha256': digest(raw)}))
    if len(found) > 1:
        raise ValueError('Select one persona criterion version for each exact episode')
    if found:
        row['persona_constraints_pass'], row['persona_score_evidence'] = found[0]
    value = row.get('persona_constraints_pass')
    row['joint_success_original'] = row['task_success_original'] and value if type(value) is bool and type(row.get('task_success_original')) is bool else None
    row['joint_success_official'] = row['task_success'] and value if type(value) is bool and type(row.get('task_success')) is bool else None
    return row


def score(row, run, inputs, adapter, helper):
    """Keep the original semantic task AND the changed geometric predicate."""
    result = dict(row, task_version=getattr(helper, 'POLICY_VERSION', VERSION), execution_termination_version='original',
                  task_success=None, task_success_precision=None,
                  persona_constraints_pass=None, joint_success_original=None,
                  joint_success_official=None, adapter=adapter, precision_checks=None)
    original = result.get('task_success_original')
    if row.get('valid_executions', run.get('valid_executions')) != 1 or type(original) is not bool:
        result.update(status='NO_VALID_EXECUTION', reason='No completed valid execution')
        return result
    if adapter is None:
        result.update(status='ORIGINAL_UNCHANGED', task_success=original,
                      reason='This task contract is outside the four declared precision adapters')
        return result
    try:
        detail = getattr(helper, adapter)(run, inputs)
        changed = helper.strict_joint(original, detail['modified_checker_success'])
        inputs.verify()
        result.update(status='PRECISION_EVALUATED', task_success=changed,
                      task_success_precision=changed, precision_checks=detail, reason=None)
    except (helper.Unsupported, OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
        # An already verified original failure remains a failure under AND.
        # Original PASS with missing precision evidence cannot become a PASS.
        result.update(status='PRECISION_UNAVAILABLE', reason=str(exc),
                      task_success=False if original is False else None)
    result['precision_input_sha256'] = dict(inputs.hashes)
    return result


def _base_archive_adapter(run, inputs, dataset, helper):
    if dataset == 'gait3d':
        return 'fixed_step' if 49 <= run['clip_id'] <= 98 else 'free_walk'
    if dataset in ('autsl', 'wlasl'):
        protocol_path = run.get('evidence', {}).get('protocol')
        if not protocol_path:
            raise helper.Unsupported('SIGN protocol is missing; non-applicability is not established')
        protocol = inputs.read(protocol_path, historical=True)
        if protocol.get('clip_id') != run['clip_id']:
            raise helper.Unsupported('SIGN protocol source ID differs from original run')
        if 'contract_source_path' not in protocol or 'frozen_source_hashes' not in protocol:
            raise helper.Unsupported('SIGN contract/code binding is missing')
        job = Path(protocol_path).parent / 'job'
        contract = inputs.read(job / 'configs/tasks' / Path(protocol['contract_source_path']).name,
                               protocol['contract_sha256'])
        if not (helper.SIGN_KEYS.keys() & contract['criteria'].keys()):
            return None
        driver = inputs.raw(job / 'scripts/components_sign_humanoid.py',
                            protocol['frozen_source_hashes']['scripts/components_sign_humanoid.py'])
        return 'sign' if contract.get('family') in helper.dispatch_map(driver) else None
    if dataset == 'epic_kitchens':
        evidence = run.get('evidence', {})
        if 'recording' in evidence:
            folder = Path(evidence['recording'])
        elif 'protocol' in evidence:
            folder = Path(evidence['protocol']).parent / 'job/evidence'
        else:
            raise helper.Unsupported('EPIC task protocol/recording is missing')
        path = folder / 'checker_config.json'
        # No drawer protocol is inferred from actor actions or successful outcome.
        if inputs.name(path) not in inputs.paths:
            raise helper.Unsupported('EPIC task configuration is missing; cannot infer non-applicability')
        config = inputs.read(path, historical=True)
        return 'drawer' if config.get('task_group_id') == 'open_drawer' else None
    return None


def archive_adapter(run, inputs, dataset, helper):
    adapter = _base_archive_adapter(run, inputs, dataset, helper)
    if adapter is not None:
        return adapter
    for extra in getattr(helper, 'EXTRA_MODULES', []):
        adapter = extra.extra_adapter(run, inputs, dataset)
        if adapter is not None:
            return adapter
    return None


def archive_source_binding(archive, run):
    """Legacy native records bind the context in their immutable job instead."""
    declared, recorded = archive.manifest.get('source_binding'), run.get('source_binding')
    if declared is not None or recorded is not None:
        if not isinstance(declared,dict) or declared != recorded:
            raise ValueError('Archive source binding differs from its original run')
        return declared, 'run_and_archive'
    candidates = [name for name in archive.files if name.endswith('/profile_policy_input.json')]
    if len(candidates)!=1:
        raise ValueError('Legacy archive requires one frozen job profile')
    name=candidates[0]; raw=archive.read_bytes(name);profile=json.loads(raw);folder=Path(name).parent
    prepared=str(folder/'prepared.json');contract=str(folder/'contract.json')
    if prepared in archive.files:
        job=archive.read_json(prepared);binding=job.get('profile_handoff',{})
        valid=(job.get('clip_id')==run['clip_id'] and binding.get('file')=='profile_policy_input.json'
               and binding.get('sha256')==digest(raw))
    elif contract in archive.files:
        job=archive.read_json(contract);binding=job.get('profile',{})
        valid=(job.get('number')==run['clip_id'] and binding.get('sha256')==digest(raw)
               and binding.get('path')==archive.files[name]['original_path'])
    else:
        valid=False
    if not valid or profile.get('schema_version')!='persona_bridge.v2d_handoff.v1':
        raise ValueError('Legacy job does not authenticate its source context')
    return profile['binding'], 'frozen_job_profile_sha256'


def score_archive(path, policy, helper, persona_paths=()):
    from v2d_action_archive import load_archive
    archive = load_archive(path)
    manifest = archive.manifest
    run_raw = archive.read_bytes('run.json')
    run = json.loads(run_raw)
    if run.get('clip_id') != manifest['clip_id']:
        raise ValueError('Foreign run in archive')
    if run.get('task_success') != manifest.get('task_success') or run.get('valid_executions') != manifest.get('valid_executions'):
        raise ValueError('Archive outcome does not match its original run')
    source_binding, binding_mode = archive_source_binding(archive,run)
    dataset = source_binding.get('source_dataset')
    if dataset not in {'gait3d','autsl','wlasl','epic_kitchens','actionsense','arctic','ntu120'}:
        raise ValueError('Archive lacks a supported source dataset binding')
    index = json.loads((ROOT/'motion_player/index.json').read_bytes())['samples']
    source = next((r for r in index if r['number']==run['clip_id']), None)
    if not source or source['dataset']!=dataset or str(source['sample_id'])!=str(source_binding.get('query_id')) or str(source['user_id'])!=str(source_binding.get('user_id')):
        raise ValueError('Archive source ID/dataset/user/query differs from source catalog')
    dataset_raw=(ROOT/'manifests'/f'{dataset}.json').read_bytes()
    released=next(r for r in json.loads(dataset_raw)['samples'] if str(r['sample_id'])==str(source['sample_id']))
    record_hash=digest(json.dumps(released,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
    if source_binding.get('source_record_sha256') != record_hash:
        raise ValueError('Archived context source-record hash differs from the released dataset manifest')
    base = dict(clip_id=run['clip_id'], dataset=dataset, condition=manifest.get('condition'),
                source_run_sha256=digest(run_raw), archive=str(Path(path).resolve()),
                archive_manifest_sha256=digest((Path(path) / 'manifest.json').read_bytes()),
                source_binding=source_binding,source_binding_mode=binding_mode,
                source_manifest_sha256=digest(dataset_raw),
                task_success_original=run.get('task_success'), physical_quality=run.get('physical_quality'))
    inputs = ArchiveInputs(archive, helper)
    try:
        adapter = archive_adapter(run, inputs, dataset, helper)
        result = score(base, run, inputs, adapter, helper)
    except (helper.Unsupported, KeyError, ValueError, OSError) as exc:
        result = dict(base, task_version=policy['version'], task_success=None, task_success_precision=None,
                      persona_constraints_pass=None, status='PRECISION_UNAVAILABLE', reason=str(exc),
                      execution_termination_version='original')
    result['frozen_code_dependencies'] = inputs.code_bindings
    return attach_persona(result, persona_paths)


def metric(rows, field):
    known = [r[field] for r in rows if type(r.get(field)) is bool]
    return dict(passed=sum(known), evaluated=len(known), unknown=len(rows)-len(known),
                rate_percent=100*sum(known)/len(known) if known else None)


def summarize(rows, scope='full_v2d', version=None):
    if scope not in ('full_v2d', 'precision_only'):
        raise ValueError('Unknown scope')
    names = ('task_success_original','task_success_precision','task_success','persona_constraints_pass',
             'joint_success_original','joint_success_official','physical_quality')
    metrics = {name: metric(rows, name) for name in names}
    primary = 'task_success' if scope == 'full_v2d' else 'task_success_precision'
    versions = {r['task_version'] for r in rows if r.get('task_version')}
    if len(versions) > 1 or (version is not None and versions and versions != {version}):
        raise ValueError('Cannot combine different task criterion versions')
    version = version or next(iter(versions), VERSION)
    return dict(task_version=version, scope=scope, total_rows=len(rows), primary_metric=primary,
                metrics=metrics, primary=metrics[primary],
                by_dataset={ds: {name: metric([r for r in rows if r['dataset']==ds], name) for name in names}
                            for ds in sorted({r['dataset'] for r in rows})})
