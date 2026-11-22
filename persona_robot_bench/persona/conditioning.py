"""Versioned, source-bound persona inputs with explicit episode exclusions.

Archival records can contain targets. ``ConditioningBundle.model_input`` never
serializes those records: it constructs the permitted channels independently.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from .history import recording_keys, same_recording, overlaps_or_unverifiable
from .profile import leaf_items, pointer, set_leaf, verified_leaf_profile, verify_source_leaf
from .schema import PersonaSample

HISTORY_MEDIA_KEYS = frozenset(('video','video_preview','motion','skeleton','rgb','depth','audio',
    'imu','gaze','emg','tactile','hand_motion','body_motion','smplx_body_motion',
    'articulated_object_motion','ego_camera_calibration'))


def history_observation(observation):
    # Subject metadata/independent templates are explicit/static channels, not
    # automatic additions just because they share a source row with a motion.
    return {'modalities':deepcopy(observation.get('modalities', [])),
            'files':{k:deepcopy(v)for k,v in observation.get('files', {}).items()if k in HISTORY_MEDIA_KEYS}}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def record_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass
class EpisodeSpec:
    source_dataset: str
    user_id: str
    query_id: str
    candidate_ids: tuple[str, ...] = ()
    heldout_actions: tuple[str, ...] = ()
    history_mode: str = 'support_set'
    allow_same_recording: bool = False
    action_aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in (self.source_dataset, self.user_id, self.query_id)):
            raise ValueError('Episode dataset, verbatim user ID and query ID are required strings')
        if self.history_mode not in ('support_set', 'past_only'):
            raise ValueError('history_mode must be support_set or past_only')
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError('Duplicate episode candidates')


@dataclass
class ConditioningChannels:
    identity: bool = True
    explicit_persona: bool = True
    explicit_fields: tuple[str, ...] | None = None
    static_representations: bool = False
    history: bool = True
    history_representations: bool = False
    latent_style: bool = False


@dataclass
class ConditioningBundle:
    episode: dict[str, Any]
    channels: dict[str, Any]
    persona: dict[str, Any]
    task_context: dict[str, Any]
    audit: dict[str, Any]
    provenance: dict[str, Any]
    format: str = 'persona_robot_bench.conditioning.v1'

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if value.get('format') != 'persona_robot_bench.conditioning.v1':
            raise ValueError('Unsupported persona conditioning format')
        return cls(**deepcopy(value))

    def model_input(self):
        # Persona was constructed from enabled, validated channels. Archival
        # profiles, original source rows, target IDs and exclusion provenance
        # are deliberately outside this independent model-facing object.
        persona = {key:deepcopy(self.persona.get(key)) for key in
                   ('identity','explicit_persona','static_representations','latent_style')}
        forbidden = {self.episode['query_id'], *self.episode.get('candidate_ids', [])}
        history = []
        for item in self.persona.get('history', []):
            if item['support_id'] in forbidden or item['support_id'] not in self.audit['support_ids']:
                raise ValueError('Serialized bundle contains excluded target as history')
            row = {key:deepcopy(item.get(key)) for key in
                   ('support_id','semantic_action','condition','split','representations')}
            row['observation'] = history_observation(item['observation'])
            history.append(row)
        persona['history'] = history
        return {'persona': persona, 'task_context': {key:deepcopy(self.task_context.get(key))
                for key in ('instruction','semantic_action','condition')}}


def source_context(sample):
    """Canonical source context from released fields, without invented clocks."""
    m = sample.metadata
    p = m.get('provenance', {})
    original = m.get('source_index_record', {})
    record = p.get('source_record', {})
    record = record if isinstance(record, dict) else {}
    groups = set()
    for value in (m.get('source_video_id'), p.get('source_video_id')):
        if value:
            groups.add(str(value))
    dataset = sample.source_dataset
    condition = deepcopy(m.get('condition', {}))
    if dataset == 'actionsense':
        if p.get('source_url'):
            groups.add(p['source_url'])
        if p.get('xsens', {}).get('source_url'):
            groups.add(p['xsens']['source_url'])
    elif dataset == 'ntu120':
        match = re.fullmatch(r'(S\d{3})C\d{3}(P\d{3}R\d{3}A\d{3})', sample.sample_id)
        if match:
            # Synchronized camera views of the same setup/performer/repetition/action.
            groups.add('ntu_take:' + match[1] + match[2])
        condition['action_class'] = p.get('source_action_class')
    elif dataset == 'arctic':
        sequence = p.get('source_sequence_name')
        if sequence:
            groups.add('arctic_take:' + str(m['source_subject_id']) + '/' + sequence)
            object_name, intent, repetition = sequence.rsplit('_', 2)
            condition.update(object=object_name, intent=intent, repetition=repetition)
    elif dataset == 'autsl':
        groups.add('autsl_take:' + sample.sample_id)
        condition.update({k:p[k] for k in ('class_id', 'turkish_gloss') if k in p})
    elif dataset == 'wlasl':
        if record.get('url'):
            groups.add(record['url'])
        condition.update({k:record[k] for k in ('variation_id', 'source') if k in record})
    elif dataset == 'epic_kitchens':
        if record.get('video_id'):
            groups.add(record['video_id'])
        condition.update({k:record[k] for k in ('verb', 'verb_class', 'noun', 'noun_class', 'all_nouns', 'all_noun_classes') if k in record})
        condition['annotation_split']=m.get('split')
        condition['media_storage_split']=m.get('media_storage_split')
    if not groups and m.get('source_file'):
        groups.add(str(m['source_file']))
    trajectory_hashes = [p[k] for k in ('sha256', 'video_sha256', 'skeleton_sha256') if p.get(k)]
    if p.get('xsens', {}).get('sha256'):
        trajectory_hashes.append(p['xsens']['sha256'])
    trajectory_files = {sample.observation.get('files', {}).get(k) for k in ('motion', 'skeleton', 'video')}
    for item in p.get('source_files', []):
        if item.get('local_path') in trajectory_files and item.get('sha256'):
            trajectory_hashes.append(item['sha256'])
    interval = [m.get('source_start_time'), m.get('source_end_time')]
    clock = None
    epoch = p.get('xsens', {}).get('source_epoch_range_half_open')
    if valid_interval(epoch):
        clock = {'id':'actionsense:unix_epoch_seconds', 'interval':epoch,
                 'evidence':'released timestamp interval retained in provenance.xsens'}
    elif valid_interval(interval) and (m.get('source_video_id') or p.get('source_video_id')):
        clock = {'id':dataset+':recording:'+str(m.get('source_video_id') or p['source_video_id']),
                 'interval':interval, 'evidence':'original recording-relative source interval'}
    result = {'recording_groups':sorted(groups), 'trajectory_hashes':sorted(set(trajectory_hashes)),
              'clock':clock, 'condition':condition, 'split':m.get('split', record.get('split')),
              'raw_user_id':deepcopy(original.get('user_id', sample.user_id)),
              'raw_source_subject_id':deepcopy(original.get('source_subject_id', m.get('source_subject_id')))}
    declared = m.get('source_context', {})
    if declared:
        result['recording_groups'] = sorted(set(result['recording_groups']) | set(declared.get('recording_groups', [])))
        result['trajectory_hashes'] = sorted(set(result['trajectory_hashes']) | set(declared.get('trajectory_hashes', [])))
        if declared.get('clock') is not None:
            result['clock'] = deepcopy(declared['clock'])
    return result


def valid_interval(value):
    return (isinstance(value, (list, tuple)) and len(value)==2 and
            all(isinstance(x, (int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0 for x in value)
            and value[1]>value[0])


def canonical_action(action, aliases):
    seen = set()
    while action in aliases:
        if action in seen:
            raise ValueError('Cyclic semantic action aliases')
        seen.add(action)
        action = aliases[action]
    return action


def _representation(item, subject, allowed_samples, sample_hashes, root, *, static):
    item = deepcopy(item)
    if str(item.get('source_subject_id')) != str(subject):
        raise ValueError('Representation belongs to another subject')
    if not item.get('kind') or not item.get('model') or not item.get('origin'):
        raise ValueError('Representation kind, model and origin are required')
    if static:
        if item.get('scope') != 'released_subject_template' or item.get('origin') != 'released':
            raise ValueError('Only independently released subject templates are static inputs')
        if item.get('source_sample_id') or item.get('derivation_sample_ids'):
            raise ValueError('Target/sequence-derived shape cannot be promoted to static persona')
    else:
        sid = item.get('source_sample_id')
        if sid not in allowed_samples or item.get('source_sample_sha256') != sample_hashes[sid]:
            raise ValueError('Morphology must derive from a permitted, hash-bound support sample')
        if set(item.get('derivation_sample_ids', [sid])) - set(allowed_samples):
            raise ValueError('Morphology derivation includes excluded samples')
    asset = item.get('asset', {})
    if not asset.get('file') or len(asset.get('sha256', '')) != 64:
        raise ValueError('Representation needs a hash-bound dedicated morphology asset')
    path = Path(asset['file'])
    path = path if path.is_absolute() else root/path
    if file_sha256(path) != asset['sha256']:
        raise ValueError('Representation asset changed')
    # Source trajectories and source-record provenance stay evaluator-only.
    return {k:deepcopy(item[k]) for k in ('kind','model','origin','units','asset','quality') if k in item}


def build_conditioning(samples, episode, channels=None, enrichment=None, manifest_sha256=None, root='.'):
    if isinstance(episode, dict):
        episode = EpisodeSpec(**episode)
    channels = channels or ConditioningChannels()
    if isinstance(channels, dict):
        channels = ConditioningChannels(**channels)
    root = Path(root).resolve()
    chosen = [deepcopy(s) for s in samples if s.source_dataset == episode.source_dataset]
    by_id = {s.sample_id:s for s in chosen}
    if len(by_id) != len(chosen):
        raise ValueError('Duplicate dataset-scoped sample identities')
    required = {episode.query_id, *episode.candidate_ids}
    if required - set(by_id):
        raise ValueError('Query/candidates must exist in the declared dataset')
    query = by_id[episode.query_id]
    if query.user_id != episode.user_id:
        raise ValueError('Query identity differs from the episode persona identity')
    enrichment_hash = None
    if enrichment is not None:
        if isinstance(enrichment, (str, Path)):
            path = Path(enrichment)
            enrichment_hash = file_sha256(path)
            enrichment = json.loads(path.read_text())
        else:
            enrichment = deepcopy(enrichment)
            enrichment_hash = record_sha256(enrichment)
        if enrichment.get('format') != 'persona_robot_bench.persona_enrichment.v1':
            raise ValueError('Unsupported enrichment format')
        if enrichment.get('source_dataset') != episode.source_dataset:
            raise ValueError('Enrichment belongs to another dataset')
        if not manifest_sha256 or enrichment.get('source_manifest_sha256') != manifest_sha256:
            raise ValueError('Enrichment is not bound to this immutable manifest')
        for name, expected in enrichment.get('source_files', {}).items():
            path = Path(name)
            if file_sha256(path if path.is_absolute() else root/path) != expected:
                raise ValueError(f'Enrichment source changed: {name}')
    enrichment = enrichment or {}
    subjects = enrichment.get('subjects', {})
    entries = enrichment.get('samples', {})
    source_records, sample_hashes = {}, {}
    for sample in chosen:
        record = sample.metadata.get('source_index_record', sample.to_dict())
        sample_hashes[sample.sample_id] = record_sha256(record)
        source_records[sample.sample_id] = deepcopy(record)
        item = entries.get(sample.sample_id, {})
        if item:
            if str(item.get('source_subject_id')) != str(sample.metadata.get('source_subject_id')) or item.get('source_sample_sha256') != sample_hashes[sample.sample_id]:
                raise ValueError('Enrichment sample identity or original index hash mismatch')
            for path, value in leaf_items(item.get('condition', {})):
                if path:
                    set_leaf(sample.metadata.setdefault('condition', {}), path, value)
        sample.metadata['source_context'] = source_context(sample)
    subject = query.metadata.get('source_subject_id', query.user_id)
    declared_profile = deepcopy(query.user['explicit_persona'])
    extra = subjects.get(episode.user_id, {})
    if extra and str(extra.get('source_subject_id')) != str(subject):
        raise ValueError('Enrichment subject identity mismatch')
    for path,value in leaf_items(extra.get('explicit_persona', {})):
        if path:
            set_leaf(declared_profile, path, value)
    if query.metadata.get('persona_scope') == 'population_statistics_only' and declared_profile:
        raise ValueError('Population-only metadata cannot become participant supervision')
    evidence = extra.get('persona_evidence', query.metadata.get('persona_leaf_evidence', {}))
    if channels.explicit_persona:
        profile, evidence_used = verified_leaf_profile(declared_profile, evidence, subject,
            synthetic=query.metadata.get('source_kind') == 'synthetic', allowed=channels.explicit_fields)
        for leaf_path, leaf_value in leaf_items(profile):
            if not leaf_path or leaf_value=={}:
                continue
            item=evidence_used[pointer(leaf_path)]
            path = Path(item['source_file'])
            path=path if path.is_absolute() else root/path
            if file_sha256(path) != item['source_sha256']:
                raise ValueError('Explicit persona source file changed')
            verify_source_leaf(leaf_value,item,path)
    else:
        profile, evidence_used = {}, {}
    excluded, support = [], []
    heldout = {canonical_action(x,episode.action_aliases) for x in episode.heldout_actions}
    targets = [by_id[x] for x in sorted(required)]
    for sample in chosen:
        reason = None
        if sample.user_id != episode.user_id:
            reason = 'different_user'
        elif sample.sample_id in required:
            reason = 'query_or_candidate_target'
        elif canonical_action(sample.semantic_action,episode.action_aliases) in heldout:
            reason = 'heldout_semantic_action'
        elif not recording_keys(sample) or any(not recording_keys(t) for t in targets):
            reason = 'recording_overlap_unverifiable'
        else:
            for target in targets:
                if same_recording(sample,target):
                    # Identical trajectory bytes are never admissible, even if
                    # corrupted interval metadata claims disjoint source times.
                    shared_hash = set(sample.metadata['source_context']['trajectory_hashes']) & set(target.metadata['source_context']['trajectory_hashes'])
                    if shared_hash or not episode.allow_same_recording or overlaps_or_unverifiable(sample,target):
                        reason = 'same_recording_or_overlapping_target'
                        break
                    a=sample.metadata['source_context'].get('clock')
                    b=target.metadata['source_context'].get('clock')
                    if not a or not b or a.get('id')!=b.get('id') or not valid_interval(a.get('interval')) or not valid_interval(b.get('interval')):
                        reason='same_recording_time_origin_unverifiable'
                        break
                    if max(a['interval'][0],b['interval'][0])<min(a['interval'][1],b['interval'][1]):
                        reason='same_recording_or_overlapping_target'
                        break
        if reason is None and episode.history_mode == 'past_only':
            a = sample.metadata['source_context'].get('clock')
            b = query.metadata['source_context'].get('clock')
            if not a or not b or a.get('id') != b.get('id') or not valid_interval(a.get('interval')) or not valid_interval(b.get('interval')):
                reason = 'chronology_unverifiable'
            elif a['interval'][1] > b['interval'][0]:
                reason = 'not_strictly_previous'
        if reason:
            excluded.append({'sample_id':sample.sample_id,'reason':reason})
        else:
            support.append(sample)
    support.sort(key=lambda s:s.sample_id)
    allowed = {s.sample_id for s in support}
    history = []
    if channels.history:
        for sample in support:
            representations = []
            if channels.history_representations:
                for item in entries.get(sample.sample_id, {}).get('history_representations', []):
                    representations.append(_representation(item,subject,allowed,sample_hashes,root,static=False))
            history.append({'support_id':sample.sample_id,'semantic_action':sample.semantic_action,
                'observation':history_observation(sample.observation),'condition':deepcopy(sample.metadata['source_context']['condition']),
                'split':sample.metadata['source_context']['split'],'representations':representations})
    static = []
    if channels.static_representations:
        for item in extra.get('static_representations', []):
            static.append(_representation(item,subject,allowed,sample_hashes,root,static=True))
    latent = None
    if channels.latent_style and query.user.get('latent_style') is not None:
        latent = deepcopy(query.user['latent_style'])
        if not isinstance(latent, dict) or latent.get('fit_scope') != 'support_only':
            raise ValueError('Latent style requires declared support-only derivation provenance')
        ids = set(latent.get('support_ids', []))
        if not ids or ids - allowed or not latent.get('encoder') or not channels.history:
            raise ValueError('Latent style must be fit only on permitted, enabled support histories')
        if latent.get('support_hashes') != {sid:sample_hashes[sid] for sid in sorted(ids)}:
            raise ValueError('Latent style support hashes do not match allowed histories')
        latent = {'embedding':deepcopy(latent['embedding']),'encoder':deepcopy(latent['encoder'])}
    identity = {'source_dataset':episode.source_dataset,'user_id':episode.user_id,'source_subject_id':deepcopy(subject)} if channels.identity else None
    persona = {'identity':identity,'explicit_persona':profile,'static_representations':static,
               'history':history,'latent_style':latent}
    context = query.metadata['source_context']
    task_context = {'instruction':query.task.get('instruction'),'semantic_action':query.semantic_action,
                    'condition':deepcopy(context['condition'])}
    audit = {'support_ids':[s.sample_id for s in support], 'excluded':excluded,
        'history_mode':episode.history_mode, 'past_to_future_claim':episode.history_mode=='past_only' and bool(support),
        'chronology_scope':'Support trajectory ordering only; no prediction was evaluated. Pre-query availability of released profile/session survey answers is not established.',
        'history_channel_enabled':channels.history,'target_trajectories_in_model_input':False,
        'identity_channel_limit':'Disabling explicit identity does not anonymize support filenames/IDs or remove dataset appearance/site confounds.',
        'history_morphology_limit':'Disabling dedicated morphology assets does not strip morphology already bundled in an allowed native historical motion file.',
        'candidate_identity_labels_in_model_input':False,
        'condition_confounds':{s.sample_id:deepcopy(s.metadata['source_context']['condition']) for s in [query,*support]},
        'explicit_leaf_evidence':deepcopy(evidence_used),
        'unavailable':[] if support else ['No permitted support histories; no latent style inferred'],
        'not_a_research_evaluation':True}
    provenance = {'source_manifest_sha256':manifest_sha256,'enrichment_sha256':enrichment_hash,
        'source_sample_hashes':sample_hashes, 'source_index_records':source_records,
        'archival_explicit_persona':declared_profile,'archival_persona_evidence':deepcopy(evidence),
        'source_contexts':{s.sample_id:deepcopy(s.metadata['source_context']) for s in chosen}}
    return ConditioningBundle(asdict(episode),asdict(channels),persona,task_context,audit,provenance)
