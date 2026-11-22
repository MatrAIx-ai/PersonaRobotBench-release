#!/usr/bin/env python3
"""Build a fresh source / Isaac / persona comparison snapshot; never deploy it.

Reuse explicitly published media or reviewed robot bundles. The two existing
AUTSL browser transcodes must bind back to the already published original clips.
No directory is recursively published, and no numerical source artifact is served.
"""
from pathlib import Path
from html import escape
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve_public_preview import Snapshot, FORMAT, open_without_symlinks

DATASETS = ['actionsense', 'autsl', 'wlasl', 'arctic', 'ntu120', 'gait3d', 'epic_kitchens']
NAMES = dict(zip(DATASETS, ['ActionSense', 'AUTSL', 'WLASL', 'ARCTIC', 'NTU RGB+D 120', 'Gait3D', 'EPIC-KITCHENS-100']))
BASE = ROOT/'reports/reviewed_cohort32_public_build02.json'
CSS = ROOT/'scripts/templates/persona_showcase.css'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def e(value):
    return escape(str(value), quote=True)


def text(value):
    return '；'.join(map(str, value)) if isinstance(value, list) else str(value or '')


def badge(label, kind='pending'):
    return f'<span class="badge {kind}">{e(label)}</span>'


def probe(path):
    p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,nb_frames:format=duration',
        '-of', 'json', str(path)], capture_output=True, text=True, check=True, timeout=60)
    r = json.loads(p.stdout)
    return dict(r['streams'][0], duration_seconds=float(r['format']['duration']))


def approved_media(media, sample, role, old_root, old_rows):
    """A flag alone cannot authorize a newly discovered local file."""
    if not media or media.get('public_allowed') is not True:
        return None
    path = Path(media['path']).absolute()
    # Resolve the known data-root symlink only for the two source-bound proxies.
    if media.get('public_scope') == 'same_source_browser_transcode':
        if role != 'source' or sample['dataset'] != 'autsl':
            raise ValueError('Only reviewed AUTSL source transcodes are supported')
        summary = read(ROOT/'data/processed/autsl/browser100/summary.json')
        rows = [r for r in summary['samples'] if r['sample_id'] == sample['sample_id']]
        if len(rows) != 1:
            raise ValueError('Unbound browser transcode')
        r = rows[0]
        expected_original = old_rows['pilot/autsl/'+sample['sample_id']+'_color.mp4']
        if (r['source_sha256'] != expected_original['sha256'] or
                r['video_sha256'] != media['sha256'] or
                path.resolve() != (ROOT/r['video']).resolve() or
                r['source_timing']['actual_pts_seconds'] != r['output_timing']['actual_pts_seconds'] or
                r['source_timing']['frame_count'] != r['output_timing']['frame_count'] or
                r['full_decode_check'] != 'PASS'):
            raise ValueError('Browser transcode lost its original source binding')
        path = path.resolve(strict=True)
    elif path.is_relative_to(old_root):
        relative = path.relative_to(old_root).as_posix()
        ds, sid = sample['dataset'], sample['sample_id']
        expected = None
        if role == 'source':
            patterns = {'actionsense': 'pilot/actionsense/{}.mp4',
                'wlasl': 'raw/wlasl/videos/{}.mp4',
                'ntu120': 'pilot/ntu120/videos/{}.mp4',
                'epic_kitchens': 'raw/epic_kitchens/clips/{}.mp4'}
            if ds in patterns:
                expected = patterns[ds].format(sid)
            elif ds == 'arctic' and sid == 's02/box_use_01':
                expected = 'scenes/humanoid/arctic/source_annotation_frame000346.png'
                if media.get('kind') != 'annotation_still':
                    raise ValueError('ARCTIC input is an annotation still, not source RGB')
        elif role == 'output':
            if ds == 'actionsense' and sid == 'S00_split2_label008':
                expected = 'scenes/humanoid/actionsense/inferred_completion_replay.mp4'
                if media.get('kind') != 'isaac_partial_source_scene_video':
                    raise ValueError('Restored ActionSense scene must retain its partial-scene label')
            elif ds == 'ntu120':
                expected = f'isaac/ntu120_g1_pilot10/{sid}/replay.mp4'
            elif ds == 'arctic' and sid == 's01/box_use_01':
                expected = 'isaac/arctic_authorized_pilot10/s01__box_use_01/replay.mp4'
            elif ds == 'arctic' and sid == 's02/box_use_01':
                expected = 'scenes/humanoid/arctic/replay.mp4'
        if relative != expected:
            raise ValueError('Published media belongs to a different sample or role')
        if relative not in old_rows or old_rows[relative]['sha256'] != media['sha256']:
            raise ValueError('Media not present in old public allowlist')
    elif media.get('public_scope') == 'reviewed_robot_research_render':
        # A narrow noncommercial result presentation, not a source-data license.
        if role != 'output' or sample['dataset'] != 'gait3d' or sample['sample_id'] not in {
                '0002-camid33_videoid2-seq0', '0007-camid9_videoid1-seq0'}:
            raise ValueError('Only two specifically reviewed Gait robot result videos')
        report = read(ROOT/'reports/gait3d_expansion100_visual_review.json')
        rows = [r for r in report['samples'] if r['sample_id'] == sample['sample_id']]
        if (len(rows) != 1 or rows[0]['status'] != 'PASS_SAMPLED_RENDER_VISIBILITY' or
                Path(rows[0]['video']['path']).resolve() != path.resolve() or
                rows[0]['video']['sha256'] != media['sha256']):
            raise ValueError('Gait research render lacks exact final review binding')
        for k in ['replay_evidence', 'visual_review']:
            r = rows[0][k]
            if sha(r['path']) != r['sha256']:
                raise ValueError('Gait review changed')
        path = path.resolve(strict=True)
    elif media.get('public_scope') == 'reviewed_robot_bundle':
        if role != 'output':
            raise ValueError('A robot bundle cannot be labelled source video')
        bundle = Path(media['bundle_root']).absolute()
        allowed = ROOT/'examples/real_human'
        if (bundle.parent != allowed or not re.fullmatch(r'(signing_humanoid_cohort\d+|actionsense_robust_cohort\d+|autsl_signer0_sample431_humanoid|wlasl_07069_humanoid)', bundle.name)):
            raise ValueError('Unexpected reviewed robot bundle')
        inventory = {r['path']: r for r in read(bundle/'checksums.json')['files']}
        relative = path.relative_to(bundle).as_posix()
        if relative not in inventory or inventory[relative]['sha256'] != media['sha256']:
            raise ValueError('Robot video differs from its bundle inventory')
        metadata = Path(media['metadata_path']).absolute()
        mrel = metadata.relative_to(bundle).as_posix()
        if mrel not in inventory or sha(metadata) != inventory[mrel]['sha256']:
            raise ValueError('Robot metadata is not inventory bound')
        r = read(metadata)
        if (r['sample_id'] != sample['sample_id'] or r['dataset'] != sample['dataset'] or
                r['user_id'] != sample['user_id'] or r['semantic_action'] != sample['action'] or
                r['explicit_persona'] != sample['explicit_persona'] or
                r['video_sha256'] != media['sha256'] or r['primary_metric'] != 'NOT_EVALUATED' or
                r['requires_model_inference_label'] != media.get('requires_model_inference_label') or
                r['overall_status'] != media.get('overall_status')):
            raise ValueError('Robot video / sample / persona mismatch')
    else:
        raise ValueError('No approved publication path for '+str(path))
    fd = open_without_symlinks(path)
    try:
        if path.suffix not in ('.mp4', '.png') or sha(path) != media['sha256']:
            raise ValueError('Media hash or type differs')
        if os.fstat(fd).st_size != path.stat().st_size:
            raise ValueError('Media changed while opening')
    finally:
        os.close(fd)
    return path


def media_html(media, role):
    number, title = ('01', '视频输入 · Human demonstration') if role == 'source' else ('02', 'Isaac 输出 · Robot replay')
    if media.get('kind') == 'annotation_still':
        title = '01 · 源 3D 标注可视化（非原始 RGB）'
    label = f'<div class="media-label"><span class="step">{number}</span>{e(title)}</div>'
    if media.get('url'):
        if media['url'].endswith('.mp4'):
            content = f'<video controls playsinline preload="none" poster="{e(media["poster"])}" src="{e(media["url"])}" aria-label="{e(title)}"></video>'
            duration = f'{media["probe"]["duration_seconds"]:.2f} 秒 · '
        else:
            content = f'<img loading="lazy" src="{e(media["url"])}" alt="源标注可视化，非原始RGB画面">'
            duration = '静态标注图 · '
        caption = duration + f'<a href="{e(media["url"])}">单独打开</a><br>'+e(media.get('note', ''))
        provider = media.get('original_provider')
        if isinstance(provider, str):
            provider = {'url': provider, 'name': '原提供者'}
        if isinstance(provider, dict) and provider.get('url', '').startswith('https://'):
            caption += f'<br>原视频出处：<a href="{e(provider["url"])}" rel="noreferrer">{e(provider.get("name", provider.get("source", "原提供者")))}</a>'
    else:
        missing = media.get('missing_title') or ('原始视频未展示' if role == 'source' else '暂无可展示的完整输出')
        content = f'<div class="missing"><span class="mark">—</span><strong>{e(missing)}</strong><p>{e(media.get("note", "尚未完成"))}</p></div>'
        caption = e(media.get('status_text', '未用其他样本或生成内容替代。'))
    return f'<figure class="media-panel">{label}<div class="stage">{content}</div><figcaption>{caption}</figcaption></figure>'


def sample_html(s):
    persona = s['explicit_persona']
    history = s.get('history', [])
    condition = s.get('condition', {})
    visible = s['output'].get('url') is not None
    info = {'user_id': s['user_id'], 'explicit_persona': persona,
            'history_examples': history, 'temporary_action_condition': condition,
            'latent_style': None}
    details = e(json.dumps(info, ensure_ascii=False, indent=2))
    fields = '、'.join(persona) if persona else '未发布/未取得逐人属性；仅使用匿名身份与历史。'
    readable = []
    for key, label in [('handedness', '惯用手'), ('eye_dominance', '主视眼')]:
        if key in persona:
            readable.append(label+'：'+str(persona[key]))
    gender = persona.get('demographics', {}).get('gender')
    if gender is not None:
        readable.append('发布的 gender 标签：'+str(gender))
    height = persona.get('physical', {}).get('Body Height [cm]')
    if height is not None:
        readable.append('发布身高：'+str(height)+' cm')
    expertise = persona.get('expertise', {}).get('Cutting / chopping')
    if expertise is not None:
        readable.append('切配自评分原值：'+str(expertise)+'（不换算高低熟练度）')
    if readable:
        fields = '；'.join(readable)
    hist = '；'.join(f'{x["sample_id"]} · {x.get("semantic_action", x.get("action", ""))}' for x in history) if history else '当前未提供可用历史示例。'
    status = s.get('replay_status_text', '回放已核验' if visible else '输出未公开 / 未完成')
    limit = text(s.get('limitations', []))
    return f'''<article class="sample" id="sample-{e(s['dataset'])}-{e(s['sample_id'].replace('/', '__'))}">
<div class="sample-head"><div><h3>{e(s['action'])}</h3><p>Sample <code>{e(s['sample_id'])}</code> · User <code>{e(s['user_id'])}</code></p></div><div class="state">{badge(status, 'partial' if visible else 'pending')}</div></div>
<div class="pair">{media_html(s['source'], 'source')}{media_html(s['output'], 'output')}</div>
<div class="persona"><div><h4>Persona / 用户条件</h4><dl><dt>匿名身份</dt><dd>{e(s['user_id'])}</dd><dt>显式属性</dt><dd>{e(fields)}</dd><dt>潜在风格</dt><dd>尚未学习或验证；不将用户 ID 当作已学会的风格。</dd></dl><details><summary>查看已核实的 persona 值与动作条件</summary><pre>{details}</pre></details></div>
<div><h4>同用户历史 / 可用证据</h4><p>{e(hist)}</p><p class="muted">历史为同用户的已选动作记录；不承诺时间先后关系。</p><p>{e(s.get('persona_note', '缺失的人口学、惯用手和熟练度字段保持缺失。'))}</p><p class="muted">{e(limit)}</p></div></div>
<div class="sample-foot">同一 sample 对照，播放器独立控制；不宣称画面帧级同步。<br><b>个性化任务成功：NOT_EVALUATED</b> · 动作回放通过不代表物体交互或任务终态通过。</div></article>'''


def render(catalog, criteria):
    web = {r['dataset']: r['web_summary'] for r in criteria['datasets']}
    rows, sections = [], []
    for d in catalog['datasets']:
        ds = d['dataset']; w = web[ds]
        rows.append(f'''<tr><td><a href="#{e(ds)}">{e(NAMES[ds])}</a></td><td class="criteria"><p>{e(text(w['persona_fields']))}</p>{badge(w['label_status_text'], 'done')}<p>{e(text(w['persona_label_criteria']))}</p></td><td class="criteria">{e(text(w['success_criteria']))}</td><td class="criteria">{e(text(w['processing_status_text']))}</td><td class="criteria">{badge(w['success_status_text'])}<p>完成状态：未完成主任务验收</p></td></tr>''')
        source_url = d.get('source_url', '')
        if source_url and not source_url.startswith('https://'):
            raise ValueError('Official references must use HTTPS')
        foot = f'<a href="{e(source_url)}" rel="noreferrer">官方数据集与许可</a> · {e(d.get("license_note", "遵守原数据集条款"))}' if source_url else e(d.get('license_note', ''))
        license_url = d['license'].get('license_url') or {'actionsense': 'https://creativecommons.org/licenses/by-nc-sa/4.0/', 'epic_kitchens': 'https://creativecommons.org/licenses/by-nc/4.0/'}.get(ds)
        if license_url:
            if not license_url.startswith('https://'):
                raise ValueError('License reference must be HTTPS')
            foot += f' · <a href="{e(license_url)}" rel="noreferrer">许可条款</a>'
        sections.append(f'''<section class="dataset" id="{e(ds)}"><div class="dataset-head"><div><span class="eyebrow">DATASET {DATASETS.index(ds)+1:02d}</span><h2>{e(NAMES[ds])}</h2><p>{len(d['samples'])} 个真实样例 · 保留匿名用户身份与原动作标签</p></div><p class="counts">{e(text(w['processing_status_text']))}</p></div>{''.join(sample_html(s) for s in d['samples'])}<p class="dataset-foot">{foot}</p><p class="toplink"><a href="#top">返回顶部 ↑</a></p></section>''')
    nav = '<a href="#criteria">标准与进度</a>'+''.join(f'<a href="#{ds}">{e(NAMES[ds])}</a>' for ds in DATASETS)
    sample_count = sum(len(d['samples']) for d in catalog['datasets'])
    html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PersonaRobotBench · Real Human → Isaac</title><style>{CSS.read_text()}</style></head><body id="top"><header><div class="topbar"><a class="brand" href="#top">Persona<span>Robot</span>Bench</a><small>REAL-HUMAN TRACK / EVIDENCE GALLERY</small></div></header><main>
<div class="hero"><div><div class="eyebrow">真实人类数据 · {e(catalog['date'])} 快照</div><h1>从真实演示<span>到机器人动作</span></h1><p>同一个动作，不同的用户。逐个查看原始输入、Isaac 回放和真实可用的用户信息，再核对哪些环节已经完成。</p></div><div class="stats"><div class="stat"><strong>7</strong><span>已接入数据集</span></div><div class="stat"><strong>700</strong><span>本地源样本 · 每库 100 条</span></div><div class="stat"><strong>{sample_count}</strong><span>本页精选对照样例</span></div><div class="stat"><strong class="word">尚未评估</strong><span>真实人类个性化任务成功</span></div></div></div>
<div class="notice">本页展示实际已有结果。源视频缺失、输出失败、许可限制和推断补全均单独标明；700 条源样本不代表 700 个完整场景或成功任务。</div><nav class="nav" aria-label="数据集导航">{nav}</nav>
<section id="criteria"><div class="section-heading"><h2>标注标准与成功标准</h2><p>Persona label criteria / Success criteria / 实际完成状态</p></div><p>主成功指标：<code>personalized_goal_state_task_success</code> = <b>任务终态满足</b> ＋ <b>适用的 persona 执行约束满足</b>。</p><div class="matrix-wrap" tabindex="0" aria-label="可横向滚动的标准表"><table class="matrix"><thead><tr><th>数据集</th><th>Persona label criteria<br>可用标签与验收规则</th><th>Success criteria<br>需要验证什么</th><th>数据 / 回放实际状态</th><th>主任务成功标准状态</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><p class="legend">“标签已核对”仅指来源映射与缺失值规则通过检查；“回放已核验”仅指运动技术检查和抽帧可见性。NOT_EVALUATED 不是成功，也不是观察到的任务失败。Accuracy、ADE/FDE、diversity 和 retrieval 仅为辅助指标。</p></section>
<section class="inactive"><h3>尚未接入本轮展示</h3><p><b>GRAB：</b>按当前范围暂缓；没有已完成样例。</p><p><b>Ego-Exo4D：</b>尚无本地授权媒体；没有已完成样例。</p></section><footer><p>身份、显式 persona、潜在行为风格与临时动作条件分别记录。人群统计不作为逐人标签；不根据画面推断性别、种族、国籍或个性。</p><p>本页只开放明确选择的 HTML、视频和图片。原始数据包、问卷、模型、数值动作、账户信息和工作目录不在公开展示范围。公开的视频可被访问者下载。</p><p>研究展示 · 非商业用途 · 保留各数据集及机器人资产的独立许可。ActionSense 源片与衍生展示依 CC BY-NC-SA 4.0，EPIC 依 CC BY-NC 4.0；其余例子遵循各数据集展示条款，不授予底层数据再分发权。</p></footer></main></body></html>'''
    return html.replace('<section id="criteria">', ''.join(sections)+'<section id="criteria">', 1)


def build(selection, criteria_path, output, manifest, report):
    for p in (output, manifest, report):
        if p.exists():
            raise FileExistsError('Fresh outputs required: '+str(p))
    if output.is_relative_to(ROOT) or manifest.is_relative_to(output):
        raise ValueError('Public release must be separate from repository and manifest')
    old = read(BASE); old_root = Path(old['public_root']).absolute()
    old_rows = {r['path']: r for r in read(old['manifest'])['files']}
    if sha(old['manifest']) != old['manifest_sha256']:
        raise ValueError('Previous approved allowlist changed')
    catalog = read(selection); criteria = read(criteria_path)
    if {d['dataset'] for d in catalog['datasets']} != set(DATASETS):
        raise ValueError('Expected seven actual datasets')
    catalog['datasets'].sort(key=lambda d: DATASETS.index(d['dataset']))
    catalog['date'] = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    prepared = []
    for d in catalog['datasets']:
        ds = d['dataset']; samples = d['samples']
        lic = d['license']
        d['source_url'] = lic['official_url']
        d['license_note'] = lic['name']+' · '+lic['required_attribution']
        allowed_counts = (2, 3) if ds == 'actionsense' else (2,)
        if len(samples) not in allowed_counts or len({s['sample_id'] for s in samples}) != len(samples):
            raise ValueError('Require two unique samples, plus the optional restored ActionSense scene')
        if len(samples) == 3 and 'S00_split2_label008' not in {s['sample_id'] for s in samples}:
            raise ValueError('Only the reviewed cucumber scene is an additional ActionSense sample')
        source_rows = {r['sample_id']: r for r in read(ROOT/f'manifests/{ds}.json')['samples']}
        if len(source_rows) != 100:
            raise ValueError('Manifest source denominator changed')
        for s in samples:
            src = source_rows[s['sample_id']]
            if (s['dataset'] != ds or s['user_id'] != src['user_id'] or s['action'] != src['action'] or
                    s['explicit_persona'] != src['explicit_persona'] or s.get('condition', {}) != src.get('condition', {})):
                raise ValueError('Source identity, semantic action or persona changed')
            if ds == 'autsl':
                s['source'] = s['source']['browser_proxy']
            s['limitations'] = list(s.get('limitations', []))
            if s.get('timing', {}).get('note'):
                s['limitations'].append(s['timing']['note'])
            if s['output'].get('requires_model_inference_label'):
                s['limitations'].append('PARTIAL：含画面外目标的模型推断补全；这些部分不是实际观测。')
            if ds == 'gait3d':
                s['source']['note'] = '本机没有该序列原始RGB。动作来自发布的ROMP/SMPL；另有Parsing，但不用于此G1重定向，也不假设两者逐帧对应。源标注文件不在公开页中。'
                s['limitations'].append('根节点固定；标称30fps播放，原始采集FPS未知。未恢复原场景或验证动态平衡。')
            if ds == 'arctic' and s['sample_id'] == 's01/box_use_01':
                s['replay_status_text'] = '手＋物体回放 · 非完整人形'
                s['limitations'] = ['889帧手与物体运动，按标称30fps播放；没有该样例原始RGB，本页不宣称RGB帧级同步。']
            elif ds == 'actionsense' and s['sample_id'] == 'S00_split2_label008':
                s['replay_status_text'] = '局部原场景回放 · 含推测背景补全'
                s['limitations'].append('背景来自本样例 C01 外部相机：可见表面由单目深度估计，遮挡桌面／地面为单独标记的推测补全。不是完整厨房；握持、切割、平衡和个性化任务成功均未验证。')
            elif ds == 'actionsense':
                s['replay_status_text'] = '动作回放 · 原场景未接入'
            elif ds == 'epic_kitchens':
                s['replay_status_text'] = '未完成 Isaac 回放'
            elif s['output'].get('requires_model_inference_label'):
                s['replay_status_text'] = '回放已核验 · 含推断补全'
            else:
                s['replay_status_text'] = '运动回放已核验 · 任务未验证'
            for h in s.get('history', []):
                hr = source_rows[h['sample_id']]
                if hr['sample_id'] == s['sample_id'] or hr['user_id'] != s['user_id'] or h.get('semantic_action', h.get('action')) != hr['action']:
                    raise ValueError('Invalid same-user history')
            for role in ['source', 'output']:
                media = s[role]
                path = approved_media(media, s, role, old_root, old_rows)
                if path:
                    sid = s['sample_id'].replace('/', '__')
                    if not re.fullmatch(r'[A-Za-z0-9_-]+', sid):
                        raise ValueError('Invalid public sample slug')
                    relative = f'showcase/{ds}/{sid}-{role}{path.suffix}'
                    prepared.append((path, relative, media))
    output.mkdir(parents=True)
    assets = []
    def add(path):
        relative = path.relative_to(output).as_posix()
        assets.append({'url': '/'+relative, 'path': relative, 'sha256': sha(path), 'bytes': path.stat().st_size})
    for path, relative, media in prepared:
        target = output/relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target, follow_symlinks=False)
        if sha(target) != media['sha256']:
            raise ValueError('Media changed during copy')
        media['url'] = relative; add(target)
        if target.suffix == '.mp4':
            media['probe'] = probe(target)
            poster = target.with_suffix('.png')
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-ss',
                str(media['probe']['duration_seconds']/2), '-i', str(target), '-frames:v', '1',
                '-vf', 'scale=640:-2', '-update', '1', str(poster)], check=True, timeout=60)
            media['poster'] = poster.relative_to(output).as_posix(); add(poster)
    page = output/'pilot_preview.html'; content = render(catalog, criteria)
    if any(v in content for v in ['/home/', 'file://', 'localhost:', 'ghp_', 'hf_', 'data/raw/', 'data/processed/', 'service.json']):
        raise ValueError('Private implementation path or credential marker in public HTML')
    page.write_text(content); add(page)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({'format': FORMAT, 'files': assets}, indent=2)+'\n')
    snap = Snapshot(output, manifest); snap.close()
    result = {'status': 'BUILT_NOT_DEPLOYED', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'public_root': str(output), 'manifest': str(manifest), 'manifest_sha256': sha(manifest),
        'page_sha256': sha(page), 'old_public_root': str(old_root), 'old_manifest': old['manifest'],
        'selection': ref(selection), 'criteria': ref(criteria_path), 'builder': ref(__file__), 'style': ref(CSS),
        'datasets': 7, 'samples': sum(len(d['samples']) for d in catalog['datasets']), 'videos': sum(p.suffix == '.mp4' for p,_,_ in prepared),
        'source_annotation_images': sum(p.suffix == '.png' for p,_,_ in prepared),
        'files': len(assets), 'bytes': sum(r['bytes'] for r in assets), 'samples_prepared': catalog['datasets'],
        'primary_metric': 'NOT_EVALUATED', 'gpu_used': False, 'prior_release_modified': False}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'datasets', 'samples', 'videos', 'files', 'bytes', 'page_sha256']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--criteria', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    build(*(v.resolve() for v in [a.selection, a.criteria, a.output, a.manifest, a.report]))
