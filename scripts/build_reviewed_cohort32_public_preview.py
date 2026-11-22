#!/usr/bin/env python3
"""Stage an isolated 30-signing + 2-ActionSense robot-only gallery; never deploy.

Only the existing progress marker and one appended section may change. The
external manifest enumerates every file; no source image, annotation or model
is copied. The existing public server and all prior builders stay unchanged.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_signing_cohort_public_preview as prior
from scripts.serve_public_preview import Snapshot, open_without_symlinks

BEGIN, END = '<!-- reviewed-cohort32:start -->', '<!-- reviewed-cohort32:end -->'
SECTION = 'reviewed-cohort32'
BUNDLES = {'autsl': ROOT/'examples/real_human/signing_humanoid_cohort30',
           'wlasl': ROOT/'examples/real_human/signing_humanoid_cohort30',
           'actionsense': ROOT/'examples/real_human/actionsense_robust_cohort2'}
BASE_BUILD = ROOT/'reports/signing_cohort24_public_build01.json'
sha, read, ref = prior.sha, prior.read, prior.reference


def checked(reference):
    path = Path(reference['path'])
    if not path.is_absolute(): path = ROOT/path
    if sha(path) != reference['sha256']: raise ValueError('Evidence hash changed: '+str(path))
    return path


def reviewed_robot(row, source):
    """The source identity and scope are mandatory, never inferred from a name."""
    if (row.get('dataset') not in BUNDLES or row.get('environment_kind') != 'neutral_robot_display'
            or any(row.get(k) is not False for k in ('source_video_included', 'source_texture_included',
                'source_environment_reconstructed', 'physics_evaluated'))
            or row.get('primary_metric') != 'NOT_EVALUATED'
            or row.get('kinematic_target_fit', {}).get('passed') is not True
            or row.get('overall_status') not in ('PASS_KINEMATIC_TARGET_FIT_ONLY',
                'PARTIAL_MODEL_INFERRED_COMPLETION', 'PARTIAL_NATIVE_SENSOR_AND_ROBOT_MORPHOLOGY_FIDELITY')
            or row['user_id'] != source['user_id'] or row['semantic_action'] != source['action']
            or row['explicit_persona'] != source['explicit_persona']
            or row['action_condition'] != source.get('condition', {}) or row['latent_style'] is not None):
        raise ValueError('Only source-bound reviewed neutral robot motion is permitted')


def bundle_media(row):
    ds, sid = row['dataset'], row['sample_id']
    if ds not in BUNDLES or not re.fullmatch(r'[A-Za-z0-9_]+', sid):
        raise ValueError('Unexpected dataset or sample ID')
    media = row['media']
    relative = media['public_path']
    if relative != f'reviewed-cohort32/{ds}/{sid}.mp4':
        raise ValueError('Unexpected public media path')
    source = Path(media['source_file'])
    bundle = BUNDLES[ds].absolute()
    try: local = source.absolute().relative_to(bundle).as_posix()
    except ValueError: raise ValueError('Media must be inside the exact reviewed bundle') from None
    # Reject symlink components, including links back into an otherwise allowed root.
    fd = open_without_symlinks(source)
    try:
        if not source.is_file() or source.suffix != '.mp4': raise ValueError('Only regular MP4 files')
        inventory = {r['path']: r for r in read(bundle/'checksums.json')['files']}
        if local not in inventory or inventory[local]['sha256'] != media['sha256']:
            raise ValueError('Media absent from exact bundle inventory')
        if sha(source) != media['sha256'] or os.fstat(fd).st_size != media['bytes']:
            raise ValueError('Media hash or size changed')
    finally: os.close(fd)
    return {'url': '/'+relative, 'path': relative, 'sha256': media['sha256'],
            'bytes': media['bytes'], 'source_file': str(source)}


def collect_catalog(signing_snapshot):
    previous = read(BASE_BUILD); base_catalog = checked(previous['catalog'])
    if sha(previous['manifest']) != previous['manifest_sha256'] or sha(Path(previous['public_root'])/'pilot_preview.html') != previous['page_sha256']:
        raise ValueError('Current baseline release changed')
    c = copy.deepcopy(read(base_catalog))
    for r in c['evidence']: checked(r)
    c['evidence'].extend([ref(BASE_BUILD), ref(base_catalog)])
    def evidence(relative):
        path = ROOT/relative; c['evidence'].append(ref(path)); return read(path)
    manifests = {ds: evidence(f'manifests/{ds}.json')['samples'] for ds in prior.NAMES}
    progress = {r['dataset']: r for r in c['datasets']}
    signing_audit = evidence('reports/signing_humanoid_cohort30_content_audit.json')
    as_audit = evidence('reports/actionsense_robust_cohort2_content_audit.json')
    if (signing_audit.get('status') != 'PASS_INDEPENDENT_ROBOT_ONLY_CONTENT_AUDIT'
            or signing_audit.get('samples') != 30
            or any(signing_audit.get(k) is not False for k in ('source_human_media_or_targets_found', 'human_models_or_weights_found', 'private_paths_found'))
            or as_audit.get('status') != 'PASS_INDEPENDENT_CONTENT_SOURCE_CLOCK_AND_PORTABLE_CPU_AUDIT'
            or as_audit.get('no_source_media_texture_human_targets_survey_model_or_private_paths') is not True):
        raise ValueError('Require exact independent content audits')
    from scripts.signing_bundle_runtime import validate_inventory as signing_inventory
    from scripts.actionsense_bundle_runtime import validate_inventory as as_inventory
    packages = {}
    for ds, validate, audit, key in [('autsl', signing_inventory, signing_audit, 'bundle_checksums'),
                                   ('actionsense', as_inventory, as_audit, 'checksums')]:
        bundle = BUNDLES[ds]
        if Path(audit['bundle']).resolve() != bundle.resolve() or checked(audit[key]).resolve() != (bundle/'checksums.json').resolve():
            raise ValueError('Content audit belongs to another bundle')
        packages[ds] = validate(bundle)
        c['evidence'].extend([ref(bundle/'checksums.json'), ref(bundle/'catalog.json')])
    for ds, filename, status in [
            ('autsl', 'signing_humanoid_cohort30_isaac_smoke_visual.json', 'PASS_TWO_REPRESENTATIVE_LOADS_AND_SAMPLED_VISIBILITY_ONLY'),
            ('actionsense', 'actionsense_robust_cohort2_isaac_smoke_visual.json', 'PASS_TWO_PORTABLE_LOADS_AND_SAMPLED_VISIBILITY_ONLY')]:
        smoke = evidence('reports/'+filename)
        if (smoke.get('status') != status or smoke.get('actual_images_viewed_by_root') != 6
                or checked(smoke['bundle_checksums']).resolve() != (BUNDLES[ds]/'checksums.json').resolve()):
            raise ValueError('Portable smoke is missing or bound to another package')
        checked(smoke['content_audit']); checked(smoke['cpu_validation'])
        for row in smoke['samples']:
            checked(row['load_evidence']); checked(row['package_metadata'])
            if row.get('actual_visual_inspection') is not True: raise ValueError('No actual portable smoke review')
            for image in row['images']: checked(image)
    review_manifest = read(checked(signing_audit['review_manifest']))
    c['evidence'].append(signing_audit['review_manifest'])
    reviews = {}
    for item in review_manifest['samples']:
        review = read(checked(item['visual_review'])); render = read(checked(item['render_evidence']))
        key = (review['dataset'], review['sample_id'])
        if (key in reviews or not review.get('actual_visual_inspection') or review.get('status') != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                or review.get('full_video_decode') != 'PASS' or review['render_evidence'] != item['render_evidence']
                or checked(review['video']) != Path(render['video']).resolve()
                or review['video']['sha256'] != render['video_sha256']):
            raise ValueError('Signing visual review is missing or duplicated')
        c['evidence'].append(item['render_evidence'])
        reviews[key] = (review, render, item['visual_review'])
    for item in as_audit['samples']:
        review = read(checked(item['source_visual_review'])); render = read(checked(item['source_render']))
        if (not review.get('actual_visual_inspection') or not review.get('status', '').startswith('PASS_SAMPLED')
                or review.get('full_video_decode') != 'PASS' or review['render_evidence'] != item['source_render']
                or review['sample_id'] != item['key'].split('/')[1]):
            raise ValueError('ActionSense actual visual review is missing')
        c['evidence'].append(item['source_render'])
        reviews[tuple(item['key'].split('/'))] = (review, render, item['source_visual_review'])
    samples = []
    for group, package in packages.items():
        bundle = BUNDLES[group]
        for entry in package['samples']:
            metadata = prior.checked_path(bundle, entry['metadata']); r = read(metadata)
            ds, sid = r['dataset'], r['sample_id']; source = next(s for s in manifests[ds] if s['sample_id'] == sid)
            reviewed_robot(r, source)
            expected_history = [{'sample_id': s['sample_id'], 'semantic_action': s['action']}
                for s in manifests[ds] if s['user_id'] == r['user_id'] and s['sample_id'] != sid]
            if r['user_history'] != expected_history: raise ValueError('Released history differs from source')
            review, render, review_ref = reviews[(ds, sid)]
            if render['video_sha256'] != r['video_sha256'] or render.get('source_frames') != r['frames']:
                raise ValueError('Package video is not the actually reviewed full render')
            c['evidence'].extend([ref(metadata), review_ref])
            sample = {k: r[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'explicit_persona',
                'latent_style', 'action_condition', 'user_history', 'history_scope', 'frames', 'fps', 'timing_kind',
                'overall_status', 'requires_model_inference_label')}
            sample['released_labels'] = r.get('released_labels', {'action': source['action']})
            sample['offscreen_upper_target_frame_counts'] = r.get('offscreen_upper_target_frame_counts')
            if ds == 'actionsense':
                sample['persona_evidence'] = r['persona_evidence']
                sample['nominal_mp4_max_capture_time_error_s'] = r['nominal_mp4_max_capture_time_error_s']
            sample['metadata_evidence'] = ref(metadata)
            video = prior.checked_path(bundle, r['video'])
            sample['media'] = {'source_file': str(video), 'public_path': f'reviewed-cohort32/{ds}/{sid}.mp4',
                'sha256': r['video_sha256'], 'bytes': video.stat().st_size}
            bundle_media(sample); samples.append(sample)
            prior.merge_reviewed_ids(progress, ds, [sid], manifests)
    if len(samples) != 32 or len({(r['dataset'], r['sample_id']) for r in samples}) != 32 or sum(r['requires_model_inference_label'] for r in samples) != 13:
        raise ValueError('Expected 30 signing + 2 native clips with exactly 13 inferred signing samples')
    # Final signing counts are frozen actual-review IDs, never running job counts.
    snap = evidence(str(Path(signing_snapshot)))
    if snap.get('primary_metric') != 'NOT_EVALUATED': raise ValueError('Unexpected signing metric scope')
    for row in snap['datasets']:
        ds = row['dataset']; ids = row['actual_reviewed_humanoid_ids']
        if len(set(ids)) != row['actual_reviewed_humanoid_unique']: raise ValueError('Review IDs/count mismatch')
        checked(row['manifest']); prior.merge_reviewed_ids(progress, ds, ids, manifests)
        if progress[ds]['reviewed_replay_lower_bound'] != row['mixed_hand_or_humanoid_actual_review_lower_bound']:
            raise ValueError('Mixed historical and final signing review counts do not agree')
        progress[ds]['processing_note'] = (f"100 条源/手部回放；{row['actual_reviewed_humanoid_unique']} 条人形拟合、回放并实际抽帧审核，"
            f"{row['final_humanoid_fail_count']} 条人形拟合失败。表内下界含旧双手回放，不能全当人形。"
            + ('源画面外的模型推断明确为 PARTIAL；未恢复原房间。' if ds == 'wlasl' else '下肢不可见时用声明的中性姿态；既有公开源场景示例仅为局部表面。'))
    arctic = evidence('reports/arctic_expansion100_visual_review.json')
    if arctic['status'] != 'PASS_100_HASH_BOUND_HAND_OBJECT_REPLAYS_WITH_SAMPLED_VISUAL_REVIEW' or arctic['source_samples'] != 100 or not arctic['exact_manifest_sample_set_match']:
        raise ValueError('ARCTIC100 actual source review missing')
    for row in arctic['samples']: checked(row['visual_review'])
    prior.merge_reviewed_ids(progress, 'arctic', [r['sample_id'] for r in arctic['samples']], manifests)
    progress['arctic']['processing_note'] = '100 条发布的 MANO/物体 → 双手与物体回放已实际抽帧审核；不是 100 条完整人形或原房间。个别人形另有示例；握持物理未通过。'
    robust = evidence('reports/actionsense_robust_cpu_final.json')
    if robust['counts']['PASS_REPAIRED_HAND_ENGINEERING_GATES'] != 46: raise ValueError('Robust CPU snapshot changed')
    first2 = evidence('reports/actionsense_robust_downstream_first2.json')
    first1 = evidence('reports/actionsense_robust_vfr_first1.json')
    for doc in (first2, first1):
        if not doc['status'].startswith('PASS_'): raise ValueError('Robust replay proof incomplete')
        for row in doc.get('samples', doc.get('routes', [])):
            review = read(checked(row['visual_review']))
            if not review.get('actual_visual_inspection'): raise ValueError('Robust source was not actually reviewed')
            prior.merge_reviewed_ids(progress, 'actionsense', [review['sample_id']], manifests)
    progress['actionsense']['processing_note'] = ('100 条源样本；手指修复 CPU 46 条工程 PASS、46 条修复 FAIL、8 条原输入/拟合 FAIL。'
        '46 不是已完成回放数；当前5个修复样例已实际回放审核，本区新增2个。旧版本保留历史对照。'
        '这些新视频只有机器人，无厨房、刀或食物；切割/握持未通过验证。')
    c.pop('bundle_revision', None); c.pop('bundle_checksums_sha256', None)
    c.update(schema_version=1, captured_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        publication_scope='reviewed_30_signing_plus_2_native_robot_only_mp4', samples=samples,
        base_public_catalog=ref(base_catalog), base_public_build=ref(BASE_BUILD),
        source_artifacts_served=False, primary_metric='NOT_EVALUATED',
        cohort={'size':32, 'section_id':SECTION, 'markers':[BEGIN, END]},
        bundle_revisions={'signing':'4ea9948', 'actionsense':'6a9d65a'},
        bundle_checksums={'signing':signing_audit['bundle_checksums'], 'actionsense':as_audit['checksums']})
    return c


def progress_html(c):
    result = prior.progress_html(c)
    return (result.replace('本次新增公开人形签语视频', '本次新增公开机器人视频')
        .replace('新增 32 条人形签语回放 ↓', '新增 30 条签语 + 2 条修复 ActionSense ↓')
        .replace('AUTSL 两条源场景仍有遮挡空洞', '已展示的 AUTSL 局部源场景仍有遮挡空洞'))


def section_html(c):
    signing = copy.deepcopy(c); signing['samples'] = [r for r in c['samples'] if r['dataset'] != 'actionsense']
    signing['cohort'] = {'size':30, 'prefix':'reviewed-cohort32', 'section_id':'signing-cohort30', 'card_id_prefix':'cohort32',
        'bundle_root':str(BUNDLES['autsl']), 'markers':['<!-- signing-cohort30:start -->','<!-- signing-cohort30:end -->'],
        'summary_text': '15 条 AUTSL + 15 条 WLASL，合计 1,853 帧；其中 13 条 WLASL 明确包含画面外模型推断补全（PARTIAL）。全部视频完整解码并实际检查首、中、末帧。原场景、签语语义、物理与 persona 任务成功未验证；主指标 NOT_EVALUATED。'}
    cards = []
    for r in c['samples']:
        if r['dataset'] != 'actionsense': continue
        conditioning = {k:r[k] for k in ('user_id','explicit_persona','persona_evidence','latent_style','released_labels','action_condition','user_history','history_scope')}
        url = escape(r['media']['public_path'], quote=True)
        cards.append(f'<article class="cohort-card" id="cohort32-actionsense-{escape(r["sample_id"])}"><h3>ActionSense · {escape(r["semantic_action"])}</h3>'
            f'<p>Sample：<code>{escape(r["sample_id"])}</code> · User：<code>{escape(r["user_id"])}</code></p>'
            f'<video controls playsinline preload="metadata" src="{url}"></video><p>{r["frames"]} 帧 · {r["fps"]:.3f} fps · <a href="{url}">打开视频</a></p>'
            '<p class="cohort-note">PARTIAL_NATIVE_SENSOR_AND_ROBOT_MORPHOLOGY_FIDELITY：原生传感器驱动的机器人手指通过方向/连续性工程门限，人体与机器人形态仍不同；手指保真、接触及切割成功未验证。</p>'
            '<p>G1 + 双 Sharpa，中性展示背景。没有厨房、刀、食物或环境重建；不宣称握持、物理或个性化任务成功。</p>'
            f'<p>便携 NPZ / USD 保留原整数采样时间；视频为名义 22 fps，与源时间最大差 {r["nominal_mp4_max_capture_time_error_s"]*1000:.3f} ms。</p>'
            f'<details><summary>用户信息与动作条件</summary><pre>{escape(json.dumps(conditioning,ensure_ascii=False,indent=2))}</pre></details></article>')
    return BEGIN+f'<style>#{SECTION} .cohort-note{{overflow-wrap:anywhere}}</style><section id="{SECTION}">'+prior.cohort_html(signing)+'''<section class="cohort-section" id="actionsense-robust-cohort2"><h2>新增：2 条修复手指后的 ActionSense 人形回放</h2><p>同一匿名用户 S00，保留发布并映射的惯用手、身体测量、经验、偏好和同用户行为历史；session workload 作为临时条件。只有机器人渲染，既有原场景与旧版本留在历史分区。主指标 personalized goal-state task success：NOT_EVALUATED。</p><p><a href="https://github.com/HHD000EXE/PersonaRobotBench/tree/pilot/real-human-persona/examples/real_human/actionsense_robust_cohort2" rel="noreferrer">GitHub：2 条机器人运动便携包 · 需仓库权限 ↗</a></p><div class="cohort-grid">'''+''.join(cards)+'''</div><p>来源：<a href="https://action-sense.csail.mit.edu/index.html#usage" rel="noreferrer">ActionSense</a>；机器人重定向、手指修复与渲染由本项目生成，属于衍生结果。数据许可 <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" rel="noreferrer">CC BY-NC-SA 4.0</a>：署名、非商业、相同方式共享。G1 / Sharpa 资产许可分别见包内 THIRD_PARTY_NOTICES。本页不提供原片、传感器数组、问卷原表或模型权重。</p></section></section>'''+END


def replace_sections(old, c):
    if any(old.count(x) != 1 for x in (prior.PROGRESS_BEGIN, prior.PROGRESS_END, '</main>')) or BEGIN in old or END in old:
        raise ValueError('Ambiguous or duplicate gallery section')
    a, rest = old.split(prior.PROGRESS_BEGIN); _, b = rest.split(prior.PROGRESS_END)
    return (a+progress_html(c)+b).replace('</main>',section_html(c)+'</main>',1)


def preserved(html, new=False):
    if new:
        a, rest = html.split(BEGIN); _, b = rest.split(END); html = a+b
    return prior.preserved_html(html)


def build(c, output, manifest):
    previous = read(BASE_BUILD); source_root = Path(previous['public_root']); source_manifest = Path(previous['manifest'])
    output, manifest = Path(os.path.abspath(output)), Path(os.path.abspath(manifest))
    if output.exists() or manifest.exists() or output.is_relative_to(source_root) or manifest.is_relative_to(output):
        raise ValueError('Use a fresh isolated release and external manifest')
    for r in c['evidence']: checked(r)
    additions = [bundle_media(r) for r in c['samples']]
    if len(additions) != 32 or len({r['url'] for r in additions}) != 32: raise ValueError('Require exactly32 distinct MP4s')
    snapshot = Snapshot(source_root, source_manifest)
    try:
        if len(snapshot.assets) != 204 or any(r['url'] in snapshot.assets for r in additions): raise ValueError('Baseline or media membership changed')
        asset = snapshot.assets['/pilot_preview.html']; before = os.pread(asset.fd,asset.size,0).decode('utf-8'); after = replace_sections(before,c)
        if preserved(before) != preserved(after,True): raise ValueError('Unrelated HTML changed')
        output.mkdir(parents=True); old = read(source_manifest)
        media = [r for r in old['files'] if r['url'] != '/pilot_preview.html']
        for row in media+additions:
            source = snapshot.assets.get(row['url']); fd = source.fd if source else open_without_symlinks(Path(row['source_file']))
            try:
                target = output/row['path']; target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as stream:
                    offset=0
                    while chunk:=os.pread(fd,1024*1024,offset): stream.write(chunk);offset+=len(chunk)
                if offset != row['bytes'] or sha(target) != row['sha256']: raise ValueError('Copied media differs')
            finally:
                if source is None: os.close(fd)
        page=output/'pilot_preview.html';page.write_text(after,encoding='utf-8')
        files=[{'url':'/pilot_preview.html','path':page.name,'sha256':sha(page),'bytes':page.stat().st_size},*media,
            *[{k:v for k,v in r.items() if k!='source_file'}for r in additions]]
        manifest.parent.mkdir(parents=True,exist_ok=True)
        with manifest.open('x') as f: json.dump({'format':old['format'],'files':files},f,indent=2);f.write('\n')
        check=Snapshot(output,manifest);check.close()
        return {'status':'BUILT_NOT_DEPLOYED','old_public_root':str(source_root),'old_manifest':str(source_manifest),
            'old_manifest_sha256':sha(source_manifest),'public_root':str(output),'manifest':str(manifest),'manifest_sha256':sha(manifest),
            'original_page_sha256':sha(source_root/'pilot_preview.html'),'page_sha256':sha(page),'old_files':204,'old_media_preserved':203,
            'new_files':len(files),'added_media':additions,'bytes':sum(r['bytes']for r in files),
            'preserved_all_old_media_bytes':True,'preserved_html_outside_progress_and_appended_section':True,
            'progress_markers':[prior.PROGRESS_BEGIN,prior.PROGRESS_END],'new_section_markers':[BEGIN,END],
            'new_section_id':SECTION,'new_card_id_prefix':'cohort32','new_video_samples':32,'primary_metric':'NOT_EVALUATED',
            'browser_and_media_qa':'REQUIRED_SEPARATELY_BEFORE_DEPLOYMENT'}
    finally: snapshot.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('signing-snapshot','output','manifest','catalog','report'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.catalog.exists() or a.report.exists(): raise FileExistsError('Keep frozen reports; use fresh names')
    c=collect_catalog(a.signing_snapshot)
    a.catalog.parent.mkdir(parents=True,exist_ok=True)
    with a.catalog.open('x')as f:json.dump(c,f,indent=2,ensure_ascii=False);f.write('\n')
    result=build(c,a.output,a.manifest);result['catalog']=ref(a.catalog);result['builder']=ref(Path(__file__))
    with a.report.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k]for k in ('status','page_sha256','new_files','new_video_samples','bytes')}))


if __name__=='__main__':main()
