#!/usr/bin/env python3
"""Build (never deploy) a frozen progress update and robot-only signing gallery.

Existing allowlisted media are copied byte-for-byte from verified descriptors.
Only the bounded progress section is replaced; the new signing section is
appended before </main>. No raw media, source texture, model, NPZ or directory
is added to the public snapshot. Counts are deduplicated reviewed lower bounds,
not counts of completed source environments or successful personalized tasks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve_public_preview import Snapshot, open_without_symlinks

PROGRESS_BEGIN, PROGRESS_END = '<!-- pilot-progress:start -->', '<!-- pilot-progress:end -->'
BEGIN, END = '<!-- signing-cohort:start -->', '<!-- signing-cohort:end -->'
BUNDLE = ROOT / 'examples/real_human/signing_humanoid_cohort17'
CHECKSUMS = '3d2ba7a7eed281c1fbb9f64f7e74091b6320b0fdedbffbccd6ba54b0f9657638'
NAMES = {'gait3d': 'Gait3D', 'actionsense': 'ActionSense', 'autsl': 'AUTSL',
         'wlasl': 'WLASL', 'arctic': 'ARCTIC', 'ntu120': 'NTU RGB+D 120',
         'epic_kitchens': 'EPIC-KITCHENS-100'}
NOTES = {
    'gait3d': ('已发布 SMPL → G1；100 条实际回放并抽帧检查。原背景 RGB 不可用，展示地面不是原场景恢复。', '匿名 subject ID、同用户动作历史；无推测人口属性。'),
    'ntu120': ('已发布骨架 → G1；100 条实际回放并抽帧检查。尚无经校准的原场景重建或动态平衡验证。', 'performer ID、跨动作历史；动作、视角条件分开保留。'),
    'actionsense': ('100 条原生身体/手部传感器与短 C01 视频已取样；3 条人形回放已审核。仅切菜示例有局部原场景及标明假设的补全；握持/切割未验证成功。', 'subject ID、已映射惯用手、身体测量、经验与偏好；临时 workload 单列。'),
    'autsl': ('累计下界包含原双手 pilot 与新 G1+Sharpa 回放；2 条新原场景仅恢复可见局部表面，遮挡仍有灰洞。', 'signer ID、同 signer 历史；class / sign 标签与身份分开。'),
    'wlasl': ('累计下界包含双手与人形回放；部分上肢在源画面外，模型补全明确标为 PARTIAL。未恢复原房间。', 'signer ID、历史、gloss；variation ID 是动作条件，非人口属性。'),
    'arctic': ('累计下界主要是发布的 MANO/物体 → 双手与物体回放，不能当作同数量完整人形。部分 H1_2 示例单独验证；握持物理仍未通过。', '原始 subject ID、已发布的个体元数据；人体/物体/动作条件保留。'),
    'epic_kitchens': ('100 条短原视频已整理；没有已通过的完整机器人回放或厨房重建。', 'participant ID、narration、verb/noun 与行为历史；无推测人口标签。'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def checked_path(base, relative):
    p = PurePosixPath(relative)
    if (not isinstance(relative, str) or p.is_absolute() or str(p) != relative
            or any(x in ('', '.', '..') or x.startswith('.') for x in p.parts)):
        raise ValueError('Noncanonical bundle path')
    out = Path(base) / relative
    if out.is_symlink() or not out.resolve().is_relative_to(Path(base).resolve()):
        raise ValueError('Bundle path escapes its reviewed root')
    return out


def assert_robot_only(row):
    if (row.get('dataset') not in ('autsl', 'wlasl')
            or row.get('source_video_included') is not False
            or row.get('source_texture_included') is not False
            or row.get('source_environment_reconstructed') is not False
            or row.get('physics_evaluated') is not False
            or row.get('environment_kind') != 'neutral_robot_display'
            or row.get('primary_metric') != 'NOT_EVALUATED'
            or row.get('kinematic_target_fit', {}).get('passed') is not True):
        raise ValueError('Only reviewed robot-only neutral kinematic videos are allowed')


def collect_catalog():
    """Capture exact report hashes and IDs once; running jobs do not enter counts."""
    refs = []
    def evidence(relative):
        p = ROOT / relative
        refs.append(reference(p))
        return read(p)
    manifests = {ds: evidence(f'manifests/{ds}.json')['samples'] for ds in NAMES}
    reviewed = {ds: set() for ds in NAMES}
    for ds in ('gait3d', 'ntu120'):
        doc = evidence(f'reports/{ds}_expansion100_visual_review.json')
        if doc['complete_replay_plus_sampled_visual_review_samples'] != 100:
            raise ValueError('Expected frozen 100-sample review')
        reviewed[ds].update(r['sample_id'] for r in doc['samples'])
    for ds, file in [('autsl', 'autsl_pilot10.json'), ('wlasl', 'wlasl_pilot10_isaac.json'), ('arctic', 'arctic_pilot10_grounding.json')]:
        reviewed[ds].update(r['sample_id'] for r in evidence('reports/' + file)['samples'])
    for row in evidence('reports/signing100_first4_independent_audit.json')['samples']:
        reviewed[row['dataset']].add(row['sample_id'])
    for row in evidence('reports/signing100_first11_cohort_visual_review.json')['samples']:
        if not read(row['visual_review']['path']).get('actual_visual_inspection', False):
            raise ValueError('Actual signing visual review missing')
        if sha(row['visual_review']['path']) != row['visual_review']['sha256']:
            raise ValueError('Signing visual review changed')
        reviewed[row['dataset']].add(row['sample_id'])
    evidence('reports/humanoid_pilot.json')
    reviewed['actionsense'].add('S00_split2_label008')
    reviewed['actionsense'].update(r['sample_id'] for r in evidence('reports/actionsense_native_humanoid_first2.json')['samples'])
    for key in ('s05', 's08'):
        doc = evidence(f'outputs/arctic100_grounding/{key}_independent_visual_review01.json')
        if doc['status'] != 'PASS_SCOPED_REPLAY_VISUAL_QC':
            raise ValueError('ARCTIC reviewed baseline changed')
        reviewed['arctic'].add(doc['sample_id'])
    reviewed['arctic'].update(r['sample_id'] for r in evidence('reports/arctic100_first5_expansion_visual_review.json')['samples'])
    run03 = evidence('reports/arctic100_grounding_run03_visual.json')
    if sha(ROOT / 'reports/arctic100_grounding_run03_visual.json') != '619232ff28a1dab3a4d4864787b7cf125e56a78e3f14adf68e6627a694c3d034':
        raise ValueError('ARCTIC run03 frozen review changed')
    for row in run03['samples']:
        review = row['visual_review']
        if (row['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                or sha(ROOT / review['path']) != review['sha256']
                or len(row['reviewed_source_offsets']) < 3):
            raise ValueError('ARCTIC sample has no bound sampled visual review')
        reviewed['arctic'].add(row['sample_id'])
    evidence('reports/expansion100_signing_source_scene_render_first2.json')
    rows = []
    expected = {'gait3d': 100, 'ntu120': 100, 'actionsense': 3, 'autsl': 23, 'wlasl': 12, 'arctic': 31, 'epic_kitchens': 0}
    for ds in NAMES:
        source = manifests[ds]
        ids = {r['sample_id'] for r in source}
        if len(source) != 100 or len(ids) != 100 or not reviewed[ds].issubset(ids) or len(reviewed[ds]) != expected[ds]:
            raise ValueError(f'Reviewed/source unique sample count mismatch: {ds}')
        rows.append({'dataset': ds, 'name': NAMES[ds], 'indexed_local_source_samples': len(source),
                     'released_user_ids': len({r['user_id'] for r in source}),
                     'reviewed_replay_lower_bound': len(reviewed[ds]),
                     'reviewed_sample_ids': sorted(reviewed[ds]), 'processing_note': NOTES[ds][0], 'persona_note': NOTES[ds][1]})
    if sha(BUNDLE / 'checksums.json') != CHECKSUMS:
        raise ValueError('The reviewed, pushed package checksum snapshot changed')
    inventory = {r['path']: r for r in read(BUNDLE / 'checksums.json')['files']}
    refs.extend([reference(BUNDLE / 'checksums.json'), reference(BUNDLE / 'catalog.json')])
    evidence('reports/signing_humanoid_cohort17_bundle.json')
    evidence('outputs/signing100/cohort17_independent_content_audit.json')
    samples = []
    for item in read(BUNDLE / 'catalog.json')['samples']:
        path = checked_path(BUNDLE, item['metadata'])
        if sha(path) != inventory[item['metadata']]['sha256']:
            raise ValueError('Sample metadata differs from the reviewed bundle')
        r = read(path)
        assert_robot_only(r)
        source = next(x for x in manifests[r['dataset']] if x['sample_id'] == r['sample_id'])
        if r['user_id'] != source['user_id'] or r['semantic_action'] != source['action']:
            raise ValueError('Source identity/action mismatch')
        video = checked_path(BUNDLE, r['video'])
        if video.suffix != '.mp4' or sha(video) != r['video_sha256'] or sha(video) != inventory[r['video']]['sha256']:
            raise ValueError('Video is not the reviewed bundle MP4')
        sample = {k: r[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'released_labels', 'explicit_persona',
                                   'latent_style', 'action_condition', 'user_history', 'history_scope', 'frames', 'fps',
                                   'timing_kind', 'overall_status', 'requires_model_inference_label', 'offscreen_upper_target_frame_counts')}
        sample['media'] = {'source_file': str(video), 'public_path': f"signing-cohort17/{r['dataset']}/{r['sample_id']}.mp4",
                           'sha256': r['video_sha256'], 'bytes': video.stat().st_size}
        sample['metadata_evidence'] = reference(path)
        samples.append(sample)
    if len(samples) != 17 or len({(r['dataset'], r['sample_id']) for r in samples}) != 17:
        raise ValueError('Expected exactly 17 distinct reviewed signing examples')
    return {'schema_version': 1, 'captured_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'publication_scope': 'robot_only_neutral_mp4_and_released_identity_action_metadata',
            'primary_metric': 'NOT_EVALUATED', 'datasets': rows, 'samples': samples, 'evidence': refs,
            'counts_scope': 'Deduplicated reviewed lower bounds, including historical hand-only and new humanoid replays; not full-scene, physics or task success.',
            'source_artifacts_served': False, 'bundle_revision': 'e4752fb'}


def collect_additional_catalog(bundle, audit_path, signing_review, arctic_review=None):
    """Add an independently audited cohort; preserve the original seventeen API."""
    from scripts.signing_bundle_runtime import validate_inventory
    c = collect_catalog()
    bundle = Path(bundle).resolve()
    audit = read(audit_path)
    if (audit.get('status') != 'PASS_INDEPENDENT_ROBOT_ONLY_CONTENT_AUDIT'
            or Path(audit['bundle']).resolve() != bundle
            or sha(bundle / 'checksums.json') != audit['bundle_checksums']['sha256']
            or audit.get('source_human_media_or_targets_found') is not False
            or audit.get('human_models_or_weights_found') is not False
            or audit.get('private_paths_found') is not False):
        raise ValueError('Require exact independently audited robot-only cohort')
    package = validate_inventory(bundle)
    c['evidence'].extend(reference(p) for p in (audit_path, bundle / 'checksums.json', bundle / 'catalog.json', signing_review))
    progress = {r['dataset']: r for r in c['datasets']}
    extra = read(signing_review)
    if extra.get('status') != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY' or not extra.get('actual_visual_inspection'):
        raise ValueError('New signing counts require actual visual review')
    for row in extra['samples']:
        review = read(row['visual_review']['path'])
        if (sha(row['visual_review']['path']) != row['visual_review']['sha256']
                or review.get('actual_visual_inspection') is not True
                or review['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'):
            raise ValueError('New signing review is missing or changed')
        ds = row['dataset']
        progress[ds]['reviewed_sample_ids'] = sorted(set(progress[ds]['reviewed_sample_ids']) | {row['sample_id']})
    if arctic_review is not None:
        arctic = read(arctic_review)
        if arctic.get('status') != 'PASS_8_SAMPLED_REPLAY_VISUAL_REVIEWS' or arctic.get('source_samples') != 8:
            raise ValueError('Expected the frozen eight-sample ARCTIC review')
        c['evidence'].append(reference(arctic_review))
        for row in arctic['samples']:
            review_path = ROOT / row['visual_review']['path']
            if (sha(review_path) != row['visual_review']['sha256']
                    or row['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                    or len(row['reviewed_source_offsets']) < 3):
                raise ValueError('ARCTIC row lacks bound sampled review')
            progress['arctic']['reviewed_sample_ids'] = sorted(set(progress['arctic']['reviewed_sample_ids']) | {row['sample_id']})
    manifests = {ds: read(ROOT / f'manifests/{ds}.json')['samples'] for ds in NAMES}
    for ds, row in progress.items():
        ids = set(row['reviewed_sample_ids'])
        if not ids.issubset({s['sample_id'] for s in manifests[ds]}):
            raise ValueError('Reviewed identity is absent from the original manifest')
        row['reviewed_replay_lower_bound'] = len(ids)
    expected = {'gait3d': 100, 'ntu120': 100, 'actionsense': 3, 'autsl': 47,
                'wlasl': 12, 'arctic': 39 if arctic_review else 31, 'epic_kitchens': 0}
    if {ds: row['reviewed_replay_lower_bound'] for ds, row in progress.items()} != expected:
        raise ValueError('Frozen reviewed lower bounds differ from the intended cohort')
    old_keys = {(r['dataset'], r['sample_id']) for r in c['samples']}
    samples = []
    inventory = {r['path']: r for r in read(bundle / 'checksums.json')['files']}
    for item in package['samples']:
        path = checked_path(bundle, item['metadata']); r = read(path)
        if sha(path) != inventory[item['metadata']]['sha256']:
            raise ValueError('Bundle metadata changed')
        assert_robot_only(r)
        key = (r['dataset'], r['sample_id'])
        if key in old_keys or r['sample_id'] not in progress[r['dataset']]['reviewed_sample_ids']:
            raise ValueError('Previously published or not reviewed sample')
        source = next(x for x in manifests[r['dataset']] if x['sample_id'] == r['sample_id'])
        if (r['user_id'] != source['user_id'] or r['semantic_action'] != source['action']
                or r['explicit_persona'] != source['explicit_persona']):
            raise ValueError('Released identity/action/persona mismatch')
        video = checked_path(bundle, r['video'])
        if video.suffix != '.mp4' or sha(video) != r['video_sha256'] or sha(video) != inventory[r['video']]['sha256']:
            raise ValueError('Video is not the reviewed robot-only MP4')
        sample = {k: r[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'released_labels',
                  'explicit_persona', 'latent_style', 'action_condition', 'user_history', 'history_scope', 'frames',
                  'fps', 'timing_kind', 'overall_status', 'requires_model_inference_label', 'offscreen_upper_target_frame_counts')}
        sample['media'] = {'source_file': str(video), 'public_path': f"signing-cohort35/{r['dataset']}/{r['sample_id']}.mp4",
                           'sha256': r['video_sha256'], 'bytes': video.stat().st_size}
        sample['metadata_evidence'] = reference(path); samples.append(sample)
    if (len(samples) != 35 or len({(r['dataset'], r['sample_id']) for r in samples}) != 35
            or audit['samples'] != 35 or any(r['dataset'] != 'autsl' for r in samples)):
        raise ValueError('Expected the separately reviewed thirty-five sample cohort')
    c.update(samples=samples, captured_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
             bundle_revision=None, bundle_checksums_sha256=sha(bundle / 'checksums.json'),
             cohort={'size': 35, 'prefix': 'signing-cohort35', 'section_id': 'signing-cohort35',
                     'card_id_prefix': 'cohort35', 'bundle_root': str(bundle),
                     'markers': ['<!-- signing-cohort35:start -->', '<!-- signing-cohort35:end -->']})
    return c


def cohort_settings(c):
    return c.get('cohort', {'size': 17, 'prefix': 'signing-cohort17', 'section_id': 'signing-cohort',
                          'card_id_prefix': 'cohort', 'bundle_root': str(BUNDLE), 'markers': [BEGIN, END]})


def merge_reviewed_ids(progress, dataset, sample_ids, manifests):
    """Retain the previous frozen lower bound and deduplicate new evidence."""
    row = progress[dataset]
    before = set(row['reviewed_sample_ids'])
    if len(before) != row['reviewed_replay_lower_bound']:
        raise ValueError('Previous reviewed lower bound disagrees with its IDs')
    combined = before | set(sample_ids)
    if not combined.issubset({s['sample_id'] for s in manifests[dataset]}):
        raise ValueError('Reviewed identity absent from original source manifest')
    row['reviewed_sample_ids'] = sorted(combined)
    row['reviewed_replay_lower_bound'] = len(combined)


def collect_incremental_catalog(base_catalog, base_build, bundle, audit_path,
                                signing_review, arctic_review=None, revision=None):
    """Append a new audited cohort to an exact prior build, without rebasing counts.

    The original seventeen/thirty-five collectors remain unchanged. This route
    starts from the supplied frozen catalog and unions only hash-bound reviews.
    """
    from scripts.signing_bundle_runtime import validate_inventory
    prior = read(base_build)
    if (Path(prior['catalog']['path']).resolve() != Path(base_catalog).resolve()
            or sha(base_catalog) != prior['catalog']['sha256']
            or sha(Path(prior['public_root']) / 'pilot_preview.html') != prior['page_sha256']
            or sha(prior['manifest']) != prior['manifest_sha256']):
        raise ValueError('Previous public catalog/build snapshot changed')
    c = read(base_catalog)
    for r in c['evidence']:
        if sha(r['path']) != r['sha256']:
            raise ValueError('Previous frozen progress evidence changed')
    bundle = Path(bundle).resolve(); audit = read(audit_path)
    if (audit.get('status') != 'PASS_INDEPENDENT_ROBOT_ONLY_CONTENT_AUDIT'
            or Path(audit['bundle']).resolve() != bundle
            or sha(bundle / 'checksums.json') != audit['bundle_checksums']['sha256']
            or any(audit.get(k) is not False for k in ('source_human_media_or_targets_found',
                                                       'human_models_or_weights_found', 'private_paths_found'))):
        raise ValueError('Require exact independently audited robot-only cohort')
    package = validate_inventory(bundle)
    size = len(package['samples'])
    if size != audit['samples'] or not 1 <= size <= 200:
        raise ValueError('Audited cohort size differs from package')
    c['evidence'].extend(reference(p) for p in (base_catalog, base_build, audit_path,
                                               bundle / 'checksums.json', bundle / 'catalog.json', signing_review))
    progress = {r['dataset']: r for r in c['datasets']}
    manifests = {ds: read(ROOT / f'manifests/{ds}.json')['samples'] for ds in NAMES}
    old_ids = {(ds, sid) for ds, r in progress.items() for sid in r['reviewed_sample_ids']}
    extra = read(signing_review)
    if extra.get('status') != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY' or not extra.get('actual_visual_inspection'):
        raise ValueError('New signing counts require actual visual review')
    reviewed = {}
    for row in extra['samples']:
        p = Path(row['visual_review']['path']); review = read(p)
        key = (row['dataset'], row['sample_id'])
        if (key in reviewed or key[0] not in ('autsl', 'wlasl')
                or sha(p) != row['visual_review']['sha256']
                or review.get('actual_visual_inspection') is not True
                or review['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                or (review['dataset'], review['sample_id']) != key):
            raise ValueError('New signing review is missing, duplicated or changed')
        reviewed[key] = review
        c['evidence'].append(reference(p))
        merge_reviewed_ids(progress, key[0], [key[1]], manifests)
    package_keys = {tuple(r['key'].split('/', 1)) for r in package['samples']}
    if package_keys != set(reviewed) or package_keys & old_ids:
        raise ValueError('Cohort must exactly match new reviewed identities, without prior duplicates')
    if arctic_review:
        doc = read(arctic_review)
        if (doc.get('status') != f"PASS_{len(doc['samples'])}_SAMPLED_REPLAY_VISUAL_REVIEWS"
                or doc.get('source_samples') != len(doc['samples'])):
            raise ValueError('ARCTIC cohort lacks frozen sampled reviews')
        c['evidence'].append(reference(arctic_review))
        for row in doc['samples']:
            p = ROOT / row['visual_review']['path']; review = read(p)
            if (sha(p) != row['visual_review']['sha256']
                    or row['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                    or not review.get('actual_visual_inspection')
                    or review['sample_id'] != row['sample_id']
                    or len(row['reviewed_source_offsets']) < 3):
                raise ValueError('ARCTIC row lacks actual hash-bound review')
            c['evidence'].append(reference(p))
            merge_reviewed_ids(progress, 'arctic', [row['sample_id']], manifests)
    samples = []; inventory = {r['path']: r for r in read(bundle / 'checksums.json')['files']}
    for item in package['samples']:
        path = checked_path(bundle, item['metadata']); r = read(path)
        assert_robot_only(r)
        source = next(x for x in manifests[r['dataset']] if x['sample_id'] == r['sample_id'])
        labels = ({'class_id': source['provenance']['class_id'],
                   'turkish_gloss': source['provenance']['turkish_gloss'], 'split': source.get('split')}
                  if r['dataset'] == 'autsl' else {'gloss': source['action'],
                   'variation_id': source.get('condition', {}).get('variation_id'),
                   'split': source['provenance'].get('source_record', {}).get('split')})
        history = [{'sample_id': s['sample_id'], 'semantic_action': s['action']}
                   for s in manifests[r['dataset']] if s['user_id'] == source['user_id']
                   and s['sample_id'] != source['sample_id']]
        if (sha(path) != inventory[item['metadata']]['sha256']
                or r['user_id'] != source['user_id'] or r['semantic_action'] != source['action']
                or r['explicit_persona'] != source['explicit_persona'] or r['latent_style'] is not None
                or r['released_labels'] != labels or r['action_condition'] != source.get('condition', {})
                or r['user_history'] != history):
            raise ValueError('Released identity/action/persona/history differs from source')
        video = checked_path(bundle, r['video']); review = reviewed[(r['dataset'], r['sample_id'])]
        if (video.suffix != '.mp4' or sha(video) != r['video_sha256']
                or sha(video) != inventory[r['video']]['sha256']
                or review['video']['sha256'] != r['video_sha256']):
            raise ValueError('Video differs from the actual reviewed robot-only MP4')
        sample = {k: r[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'released_labels',
                  'explicit_persona', 'latent_style', 'action_condition', 'user_history', 'history_scope', 'frames',
                  'fps', 'timing_kind', 'overall_status', 'requires_model_inference_label', 'offscreen_upper_target_frame_counts')}
        sample['media'] = {'source_file': str(video),
                           'public_path': f"signing-cohort{size}/{r['dataset']}/{r['sample_id']}.mp4",
                           'sha256': r['video_sha256'], 'bytes': video.stat().st_size}
        sample['metadata_evidence'] = reference(path); samples.append(sample)
    # This warning is specific to the currently rerun ActionSense finger solver.
    progress['actionsense']['processing_note'] += (' 新版手指求解器正在重跑；已展示旧版本保留作历史对照。'
        '运动平滑或腕部拟合通过，不代表手指动作正确或抓握成功。')
    counts = {ds: sum(r['dataset'] == ds for r in samples) for ds in ('autsl', 'wlasl')}
    frames = sum(r['frames'] for r in samples)
    summary = (f"{counts['autsl']} 条 AUTSL + {counts['wlasl']} 条 WLASL，合计 {frames:,} 帧；"
        '与此前公开批次没有重复。全部视频已完整解码，每条首、中、末帧已实际检查，来源与机器人轨迹已绑定。'
        '整体仍为 PARTIAL：人体动作来自 RGB 预测，未观测下肢用中性姿态，原场景和物理未验证。'
        '这些检查不等于签语、风格或个性化任务成功；personalized goal-state task success：NOT_EVALUATED。')
    c.update(samples=samples, captured_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
             base_public_catalog=reference(base_catalog), base_public_build=reference(base_build),
             bundle_revision=revision, bundle_checksums_sha256=sha(bundle / 'checksums.json'),
             cohort={'size': size, 'prefix': f'signing-cohort{size}', 'section_id': f'signing-cohort{size}',
                     'card_id_prefix': f'cohort{size}', 'bundle_root': str(bundle), 'summary_text': summary,
                     'markers': [f'<!-- signing-cohort{size}:start -->', f'<!-- signing-cohort{size}:end -->']})
    return c


def progress_html(c):
    cohort = cohort_settings(c)
    total = sum(r['reviewed_replay_lower_bound'] for r in c['datasets'])
    rows = ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in
          (r['name'], r['indexed_local_source_samples'], r['released_user_ids'], '≥' + str(r['reviewed_replay_lower_bound']), r['processing_note'], r['persona_note'])) + '</tr>' for r in c['datasets'])
    return PROGRESS_BEGIN + f'''
<style>.progress{{margin-bottom:32px;line-height:1.65}}.progress .stats{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}.progress .stats div{{padding:16px;background:#fff;border:1px solid #d8dfe8;border-radius:8px}}.progress .stats strong{{display:block;font-size:28px}}.progress .table-scroll{{overflow-x:auto}}.progress table{{border-collapse:collapse;width:100%;min-width:900px;font-size:13px}}.progress th,.progress td{{padding:12px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}}.progress .pending{{background:#fff3de;padding:14px;border-left:3px solid #b27722}}.progress .links{{display:flex;flex-wrap:wrap;gap:18px;margin:18px 0}}@media(max-width:640px){{.progress .stats{{grid-template-columns:1fr}}}}</style>
<section class="progress" id="progress"><h1>数据进度与视频预览</h1>
<p>7 个可访问数据集各整理 100 条本地源样本，保留发布的匿名用户 ID、动作与可核实的 persona 信息。</p>
<p>核验快照：{escape(c['captured_utc'])}。下表是实际回放与抽帧审核的保守下界；正在运行的作业未计入。</p>
<div class="stats"><div><strong>700</strong>本地源样本</div><div><strong>≥{total}</strong>已回放并抽帧审核的样本</div><div><strong>{cohort['size']}</strong>本次新增公开人形签语视频</div></div>
<p class="pending">每库 100 条源数据 ≠ 每库 100 条完整场景。回放计数包括旧双手与新全身机器人，不能全部理解为完整人形。<b>personalized goal-state task success：NOT_EVALUATED</b>；未验证签语语义、接触、动态平衡或 persona 执行约束成功。</p>
<div class="links"><a href="#{cohort['section_id']}">新增 {cohort['size']} 条人形签语回放 ↓</a><a href="#humanoid-scenes-actionsense">ActionSense 局部原场景与推测补全 ↓</a><a href="https://papermachine.zhanghaichao.xyz/proxy/8765/pilot100_preview.html" rel="noreferrer">全部 700 条源数据目录 · 需登录 ↗</a></div>
<div class="table-scroll" role="region" aria-label="各数据集已核验进度，可横向滚动" tabindex="0"><table><thead><tr><th>数据集</th><th>本地源样本</th><th>用户 ID 数</th><th>已审核回放下界</th><th>当前阶段与限制</th><th>Persona 输入</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>Gait3D / NTU 背景为展示环境；AUTSL 两条源场景仍有遮挡空洞。ActionSense 已展示的遮挡补全明确属于几何假设，不是恢复的实测背景。Ego-Exo4D 尚无本地完成样本，GRAB 暂缓。</p>
<p>原有公开视频与截图保留在下方历史分区；其中旧 pilot 数字是各次实验快照。新增区只公开机器人渲染，不含人体原片、源纹理、模型权重或数据集参数；GitHub 便携包也不等于整套原数据。</p></section>{PROGRESS_END}'''


def cohort_html(c):
    cohort = cohort_settings(c)
    cards = []
    for r in c['samples']:
        media = r['media']; inferred = r['requires_model_inference_label']
        conditioning = {k: r[k] for k in ('user_id', 'explicit_persona', 'latent_style', 'released_labels', 'action_condition', 'user_history', 'history_scope')}
        note = ('PARTIAL：有上肢目标在源画面外，显示模型推断补全；不是全部可见的真实动作。' if inferred else '运动学目标拟合通过；源人体仍来自 RGB 模型预测，未验证签语语义。')
        cards.append(f'''<article class="cohort-card" id="{cohort['card_id_prefix']}-{escape(r['dataset'])}-{escape(r['sample_id'])}"><h3>{escape(NAMES[r['dataset']])} · {escape(r['semantic_action'])}</h3><p>Sample：<code>{escape(r['sample_id'])}</code> · Signer：<code>{escape(str(r['user_id']))}</code></p><video controls playsinline preload="metadata" src="{escape(media['public_path'], quote=True)}"></video><p>{r['frames']} 帧 · {r['fps']:.3f} fps · <a href="{escape(media['public_path'], quote=True)}">打开视频</a></p><p class="cohort-note">{note}</p><p>自定义 G1 + 双 Sharpa，检查用中性背景；没有原场景或受力抓握验证。未观测的下肢保持声明的中性姿态。</p><details><summary>用户信息与动作条件</summary><pre>{escape(json.dumps(conditioning, indent=2, ensure_ascii=False))}</pre></details></article>''')
    result = BEGIN + '''
<style>.cohort-section{margin:36px 0;line-height:1.6}.cohort-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:18px}.cohort-card{min-width:0;padding:16px;background:#fff;border:1px solid #d8dfe8;border-radius:10px}.cohort-card video{width:100%;aspect-ratio:4/3;background:#161c25;object-fit:contain}.cohort-card pre{overflow:auto;max-height:260px;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}.cohort-note{background:#fff3de;padding:10px}.cohort-card code{overflow-wrap:anywhere}</style>
<section class="cohort-section" id="signing-cohort"><h2>新增：17 条人形签语回放</h2><p>8 条 AUTSL + 9 条 WLASL，合计 1,091 帧。每条视频均已完整解码并抽帧检查，来源与机器人轨迹已绑定。9 条 WLASL 含源画面外的模型推断目标，整体保持 PARTIAL；这些检查不等于签语、风格或个性化任务成功。</p>
<p>本区只包含机器人中性渲染，不含真人画面或原场景纹理。匿名 signer ID 和同用户历史来自发布标注；gloss / variation 与 persona 分开，缺失属性保持缺失。</p>
<p><a href="https://github.com/HHD000EXE/PersonaRobotBench/tree/pilot/real-human-persona/examples/real_human/signing_humanoid_cohort17" rel="noreferrer">GitHub：共享机器人资产与 17 条便携运动示例 · 需仓库权限 ↗</a></p>
<div class="cohort-grid">''' + ''.join(cards) + '''</div><p>数据来源：<a href="https://chalearnlap.cvc.uab.cat/dataset/40/description/" rel="noreferrer">AUTSL</a>；<a href="https://dxli94.github.io/WLASL/" rel="noreferrer">WLASL</a>。人体预测、机器人 IK 与渲染由本项目生成。使用须遵守来源的研究/非商业或 C-UDA 条款；本页不授予原数据集再分发许可。机器人资产来源与许可见便携包 THIRD_PARTY_NOTICES。</p></section>''' + END
    if 'cohort' in c:
        frames = sum(row['frames'] for row in c['samples'])
        result = result.replace(BEGIN, cohort['markers'][0]).replace(END, cohort['markers'][1])
        result = result.replace('id="signing-cohort"', f'id="{cohort["section_id"]}"')
        result = result.replace('新增：17 条人形签语回放', f'新增：{cohort["size"]} 条人形签语回放')
        previous = '8 条 AUTSL + 9 条 WLASL，合计 1,091 帧。每条视频均已完整解码并抽帧检查，来源与机器人轨迹已绑定。9 条 WLASL 含源画面外的模型推断目标，整体保持 PARTIAL；这些检查不等于签语、风格或个性化任务成功。'
        replacement = f'{cohort["size"]} 条 AUTSL，合计 {frames:,} 帧；与前一批 17 条没有重复。全部视频已完整解码，每条首、中、末帧已实际检查，来源与机器人轨迹已绑定。整体仍为 PARTIAL：人体动作来自 RGB 预测，未观测下肢用中性姿态，原场景和物理未验证。这些检查不等于签语、风格或个性化任务成功；personalized goal-state task success：NOT_EVALUATED。'
        replacement = cohort.get('summary_text', replacement)
        if previous not in result:
            raise ValueError('Original summary template changed; review the additional cohort wording')
        result = result.replace(previous, replacement)
        result = result.replace('signing_humanoid_cohort17', Path(cohort['bundle_root']).name)
        result = result.replace('共享机器人资产与 17 条便携运动示例', f'共享机器人资产与 {cohort["size"]} 条便携运动示例')
    return result


def replace_sections(old, catalog):
    begin, end = cohort_settings(catalog)['markers']
    if any(old.count(x) != 1 for x in (PROGRESS_BEGIN, PROGRESS_END, '</main>')) or begin in old or end in old:
        raise ValueError('Ambiguous or already updated gallery section')
    a, rest = old.split(PROGRESS_BEGIN); _, b = rest.split(PROGRESS_END)
    return (a + progress_html(catalog) + b).replace('</main>', cohort_html(catalog) + '</main>', 1)


def preserved_html(html, new=False, catalog=None):
    if new:
        begin, end = cohort_settings(catalog or {})['markers']
        a, rest = html.split(begin); _, b = rest.split(end); html = a + b
    a, rest = html.split(PROGRESS_BEGIN); _, b = rest.split(PROGRESS_END)
    return a + b


def build(source_root, source_manifest, output, manifest, catalog):
    cohort = cohort_settings(catalog)
    source_root, source_manifest, output, manifest = map(lambda p: Path(os.path.abspath(p)), (source_root, source_manifest, output, manifest))
    if output.exists() or manifest.exists() or output.is_relative_to(source_root) or manifest.is_relative_to(output):
        raise ValueError('Use a fresh isolated release and an external manifest')
    for row in catalog['evidence']:
        if sha(row['path']) != row['sha256']:
            raise ValueError('Frozen progress/bundle evidence changed')
    old = read(source_manifest)
    snapshot = Snapshot(source_root, source_manifest)
    try:
        asset = snapshot.assets['/pilot_preview.html']
        before = os.pread(asset.fd, asset.size, 0).decode('utf-8')
        after = replace_sections(before, catalog)
        if preserved_html(before) != preserved_html(after, new=True, catalog=catalog):
            raise ValueError('Unrelated HTML changed')
        additions = []
        for sample in catalog['samples']:
            row = sample['media']; url = '/' + row['public_path']
            if (not re.fullmatch('/' + re.escape(cohort['prefix']) + r'/(?:autsl|wlasl)/[A-Za-z0-9_]+\.mp4', url)
                    or url in snapshot.assets or url in {x['url'] for x in additions}):
                raise ValueError('Unexpected or duplicate public media URL')
            source = Path(row['source_file'])
            if not source.resolve().is_relative_to(Path(cohort['bundle_root']).resolve()) or source.suffix != '.mp4':
                raise ValueError('New media must come from the reviewed robot package')
            additions.append(dict(url=url, path=row['public_path'], sha256=row['sha256'], bytes=row['bytes'], source_file=str(source)))
        output.mkdir(parents=True)
        media = [r for r in old['files'] if r['url'] != '/pilot_preview.html']
        for row in media + additions:
            source = snapshot.assets.get(row['url']); owned = source is None
            fd = open_without_symlinks(Path(row['source_file'])) if owned else source.fd
            try:
                target = output / row['path']; target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    offset = 0
                    while chunk := os.pread(fd, 1024 * 1024, offset):
                        stream.write(chunk); offset += len(chunk)
                if target.is_symlink() or offset != row['bytes'] or sha(target) != row['sha256']:
                    raise ValueError('Copied media differs from reviewed input')
            finally:
                if owned: os.close(fd)
        page = output / 'pilot_preview.html'; page.write_text(after, encoding='utf-8')
        files = [dict(url='/pilot_preview.html', path=page.name, sha256=sha(page), bytes=page.stat().st_size), *media,
                 *[{k: v for k, v in r.items() if k != 'source_file'} for r in additions]]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open('x') as stream: json.dump({'format': old['format'], 'files': files}, stream, indent=2); stream.write('\n')
        final = Snapshot(output, manifest); final.close()
        return {'status': 'BUILT_NOT_DEPLOYED', 'old_public_root': str(source_root), 'old_manifest': str(source_manifest),
                'old_manifest_sha256': sha(source_manifest), 'public_root': str(output), 'manifest': str(manifest),
                'manifest_sha256': sha(manifest), 'original_page_sha256': sha(source_root/'pilot_preview.html'), 'page_sha256': sha(page),
                'old_files': len(old['files']), 'old_media_preserved': len(media), 'new_files': len(files), 'added_media': additions,
                'bytes': sum(r['bytes'] for r in files), 'preserved_all_old_media_bytes': True,
                'preserved_html_outside_progress_and_appended_section': True,
                'progress_markers': [PROGRESS_BEGIN, PROGRESS_END], 'new_section_markers': cohort['markers'],
                'new_section_id': cohort['section_id'], 'new_card_id_prefix': cohort['card_id_prefix'],
                'new_video_samples': len(additions), 'primary_metric': 'NOT_EVALUATED',
                'browser_and_media_qa': 'REQUIRED_SEPARATELY_BEFORE_DEPLOYMENT'}
    finally:
        snapshot.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'source-manifest', 'output', 'manifest', 'catalog', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('bundle', 'bundle-audit', 'signing-review', 'arctic-review', 'base-catalog', 'base-build'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--bundle-revision', help='Published Git revision for the appended audited bundle')
    a = p.parse_args()
    if a.catalog.exists() or a.report.exists(): raise FileExistsError('Use fresh reports; frozen reports are not overwritten')
    if a.base_catalog or a.base_build:
        if not all((a.base_catalog, a.base_build, a.bundle, a.bundle_audit, a.signing_review)):
            p.error('Incremental publication requires both base reports and the audited reviewed bundle')
        previous = read(a.base_build)
        if (a.source_root.resolve() != Path(previous['public_root']).resolve()
                or a.source_manifest.resolve() != Path(previous['manifest']).resolve()):
            p.error('Incremental source root/manifest must be the exact supplied prior build')
        catalog = collect_incremental_catalog(a.base_catalog, a.base_build, a.bundle,
                                              a.bundle_audit, a.signing_review, a.arctic_review,
                                              a.bundle_revision)
    elif any((a.bundle, a.bundle_audit, a.signing_review)):
        if not all((a.bundle, a.bundle_audit, a.signing_review)):
            p.error('An additional cohort requires --bundle, --bundle-audit and --signing-review')
        catalog = collect_additional_catalog(a.bundle, a.bundle_audit, a.signing_review, a.arctic_review)
    else:
        if a.arctic_review:
            p.error('--arctic-review accompanies an additional cohort')
        catalog = collect_catalog()
    a.catalog.parent.mkdir(parents=True, exist_ok=True)
    with a.catalog.open('x') as stream: json.dump(catalog, stream, indent=2, ensure_ascii=False); stream.write('\n')
    result = build(a.source_root, a.source_manifest, a.output, a.manifest, catalog)
    result['catalog'] = reference(a.catalog)
    with a.report.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status','page_sha256','old_media_preserved','new_video_samples','new_files','bytes')}))


if __name__ == '__main__': main()
