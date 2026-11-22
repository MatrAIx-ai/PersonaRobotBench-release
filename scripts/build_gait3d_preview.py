#!/usr/bin/env python3
"""Build the private Gait3D visual inspection page from verified local artifacts.

No reconstruction, inference, public snapshot update or dataset publication.
Serve data/gait3d_preview.html using the existing authenticated local proxy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def media_url(path):
    file = (ROOT / path).resolve()
    if not file.is_file():
        raise FileNotFoundError(file)
    return quote(file.relative_to(DATA.resolve()).as_posix())


def main():
    manifest_path = ROOT / "manifests/gait3d.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("pilot_phase") == "expanded_100":
        # This historical synchronized viewer is bound to ten reviewed replays.
        # The expanded source catalog lives at pilot100_preview.html.
        manifest_path = ROOT / "manifests/pilot10/gait3d.json"
        manifest = json.loads(manifest_path.read_text())
    preview_path = DATA / "processed/gait3d/preview/preview_summary.json"
    preview = json.loads(preview_path.read_text())
    if preview.get("manifest_sha256") != digest(manifest_path):
        raise ValueError("Source previews were generated from a different manifest")
    previews = {row["sample_id"]: row for row in preview["samples"]}
    report = json.loads((ROOT / "reports/gait3d_pilot10_isaac.json").read_text())
    replays = {row["sample_id"]: row for row in report["samples"]}
    samples = []
    for row in manifest["samples"]:
        sid, uid = row["sample_id"], row["user_id"]
        source, replay = previews[sid], replays[sid]
        if source["user_id"] != uid or replay["user_id"] != uid:
            raise ValueError("Preview, source and replay user identities disagree")
        if not replay["full_decode"] or not replay["visual_review_complete"] or replay["isaac_status"] != "PASS":
            raise ValueError("Only complete, reviewed Isaac clips enter this preview")
        if source["frames"] != row["num_frames"] or replay["frames"] != row["num_frames"]:
            raise ValueError("Source preview and replay frame counts differ")
        if source["source_frame_ids"] != row["source_frame_indices"]:
            raise ValueError("Source preview frame order differs from the manifest")
        if source["nominal_display_fps"] != 30 or source["capture_fps"] is not None:
            raise ValueError("This viewer uses nominal 30 Hz, not inferred capture FPS")
        if source["parsing_alignment_to_smpl"] != "UNKNOWN_NOT_ASSUMED":
            raise ValueError("Parsing must remain an independent, unaligned stream")
        for key in ("source_video", "source_poster", "parsing_video", "parsing_poster"):
            if digest(ROOT / source[key]) != source["artifacts"][key]["sha256"]:
                raise ValueError(f"Preview source artifact hash mismatch: {key}")
        verified = {}
        for item in replay["artifacts"]:
            if item["path"].endswith(("replay.mp4", "qc_contact_sheet.jpg")):
                if digest(ROOT / item["path"]) != item["sha256"]:
                    raise ValueError("Isaac preview artifact hash mismatch")
                verified[Path(item["path"]).name] = media_url(item["path"])
        robot_path = next(ROOT / item["path"] for item in replay["artifacts"] if item["path"].endswith("replay.mp4"))
        robot_poster = (ROOT / source["source_poster"]).parent / "robot_poster.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(robot_path),
                        "-frames:v", "1", "-q:v", "3", str(robot_poster)], check=True)
        samples.append({
            "id": sid, "user": uid, "action": row["action"], "frames": row["num_frames"],
            "frameNumbers": row["source_frame_indices"], "role": row["condition"]["protocol_role"],
            "camera": row["condition"]["camera_video_id"],
            "source": media_url(source["source_video"]), "sourcePoster": media_url(source["source_poster"]),
            "parsing": media_url(source["parsing_video"]), "parsingPoster": media_url(source["parsing_poster"]),
            "robot": verified["replay.mp4"], "robotPoster": media_url(robot_poster),
            "contactSheet": verified["qc_contact_sheet.jpg"],
            "explicitPersona": row["explicit_persona"], "latentStyle": row["latent_style"],
            "sourceIndex": media_url(row["files"]["smpl_sequence_index"]),
        })
    if len(samples) != 10 or len({sample["user"] for sample in samples}) != 5:
        raise ValueError("This page requires the verified ten-sequence, five-user pilot")
    conditioning = json.loads((ROOT / "docs/examples/gait3d_conditioning.json").read_text())
    content = TEMPLATE.replace("__PAYLOAD__", json.dumps({"samples": samples, "conditioning": conditioning}, ensure_ascii=False).replace("<", "\\u003c"))
    destination = DATA / "gait3d_preview.html"
    destination.write_text(content)
    evidence = {"status": "BUILT_PRIVATE_PREVIEW", "page": "data/gait3d_preview.html",
                "page_sha256": digest(destination), "manifest_sha256": digest(manifest_path),
                "preview_summary_sha256": digest(preview_path), "samples": len(samples),
                "users": len({row["user"] for row in samples}), "frames": sum(row["frames"] for row in samples),
                "public_snapshot_changed": False, "new_inference": False,
                "parsing_alignment_to_smpl": "UNKNOWN_NOT_ASSUMED"}
    (DATA / "processed/gait3d/preview/page_build.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><meta name="referrer" content="same-origin">
<title>Gait3D · 数据与机器人回放 | PersonaRobotBench</title>
<style>
:root{color-scheme:light;--ink:#142b3a;--muted:#586a77;--line:#d9e2e6;--blue:#006b8f;--teal:#087f75;--paper:#f3f6f7}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--blue)}button,select,input{font:inherit}button,select{border:1px solid var(--line);border-radius:8px;background:white;padding:9px 13px;color:var(--ink)}button{cursor:pointer}button:hover{border-color:var(--blue)}button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #eaaf42;outline-offset:3px}button.active{background:var(--ink);color:white;border-color:var(--ink)}button.primary{background:var(--blue);color:white;border-color:var(--blue)}
.topbar{background:#102c3a;color:#c3d5dc;padding:13px max(22px,calc((100% - 1440px)/2));display:flex;justify-content:space-between;gap:18px;font-size:13px}.topbar a{color:#c3eaf2;text-decoration:none}.brand{font-weight:700;letter-spacing:.035em}main{max-width:1484px;margin:auto;padding:32px 22px 52px}.eyebrow{color:var(--teal);font-size:12px;font-weight:750;letter-spacing:.14em;text-transform:uppercase}h1{font-size:clamp(26px,4vw,42px);line-height:1.2;letter-spacing:-.035em;margin:9px 0 13px}h2{font-size:23px;letter-spacing:-.025em;margin:0}h3{font-size:17px;margin:0}.intro{max-width:920px;color:var(--muted);margin:0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.stat{background:white;border:1px solid var(--line);border-radius:12px;padding:15px 18px}.stat strong{display:block;font-size:26px;line-height:1.2}.stat span{font-size:12px;color:var(--muted)}.notice{background:#fff5e5;color:#674b22;border-left:3px solid #c8871c;border-radius:4px;padding:12px 16px;font-size:13px}.section{margin-top:32px}.section-head{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:15px}.quiet{color:var(--muted);font-size:13px}.users{display:flex;gap:8px;flex-wrap:wrap}.users button{min-width:105px}.user-panel{border:1px solid var(--line);border-radius:14px;background:white;padding:20px;margin-top:13px}.samples{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.samples button{font-size:13px;text-align:left;min-width:220px}.samples span{display:block;font-size:11px;opacity:.8}.sample-meta{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap;margin:15px 0}.badge{display:inline-block;background:#e9f3f1;color:#16685e;border-radius:5px;padding:3px 8px;font-size:11px;font-weight:700}.badge.warn{background:#fff0d6;color:#855819}.sample-id{font-family:ui-monospace,monospace;font-size:13px;overflow-wrap:anywhere}.viewer-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.viewer{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:white;min-width:0}.viewer-title{padding:15px 16px 10px}.step{font-size:11px;letter-spacing:.05em;font-weight:700;color:var(--teal);margin-bottom:4px}.viewer video{width:100%;height:auto;aspect-ratio:4/3;display:block;object-fit:contain;background:#121d27}.viewer-foot{padding:12px 16px;color:var(--muted);font-size:12px;min-height:100px}.viewer-foot a{display:inline-block;margin-top:4px}.transport{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:16px;padding:15px 0 0;border-top:1px solid var(--line)}.transport input{flex:1;min-width:150px;accent-color:var(--blue)}#frameCounter{font-variant-numeric:tabular-nums;font-size:12px;min-width:155px}.small-note{font-size:12px;color:var(--muted);margin:9px 0 0}.compare-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.compare-grid .viewer video{aspect-ratio:16/10}.compare-toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:13px 0}.compare-toolbar select{max-width:100%}.info-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.box{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;min-width:0}table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}th,td{text-align:left;vertical-align:top;padding:10px 5px;border-bottom:1px solid #e7ecef}th{width:31%;font-weight:600}td{overflow-wrap:anywhere}.pill{display:inline-block;background:#edf2f4;padding:2px 7px;border-radius:4px;font-size:12px;margin:2px}.code{white-space:pre-wrap;overflow-wrap:anywhere;max-height:420px;overflow:auto;background:#122f3b;color:#d9e9ea;padding:18px;border-radius:9px;font:12px/1.65 ui-monospace,monospace}details{margin-top:16px}summary{cursor:pointer;color:var(--blue);font-weight:600}.flow{display:flex;align-items:stretch;gap:10px;flex-wrap:wrap;margin:18px 0}.flow span{padding:10px 13px;border:1px solid var(--line);border-radius:8px;background:white;font-size:13px}.flow b{align-self:center;font-weight:400;color:var(--muted)}footer{margin-top:30px;padding-top:20px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}.error{background:#fff0ee;color:#923a2e;border:1px solid #efb7af;padding:10px;border-radius:8px;margin:10px 0}.hidden{display:none!important}
@media(max-width:1000px){.viewer-grid{grid-template-columns:1fr 1fr}.viewer:last-child{grid-column:1/-1;max-width:640px;width:100%;justify-self:center}.info-grid{grid-template-columns:1fr}.viewer-foot{min-height:80px}}
@media(max-width:600px){main{padding:23px 14px}.topbar{padding:12px 14px}.topbar .right{display:none}.stats{grid-template-columns:1fr 1fr}.viewer-grid,.compare-grid{grid-template-columns:1fr}.viewer:last-child{grid-column:auto;max-width:none}.user-panel{padding:14px}.section-head{align-items:flex-start;flex-direction:column}.samples button{min-width:0;flex:1}.users button{min-width:0;flex:1}.sample-id{font-size:11px}.compare-toolbar{align-items:flex-start;flex-direction:column}.transport{gap:8px}.transport input{order:3;width:100%;flex-basis:100%}}
</style></head><body>
<header class="topbar"><span class="brand">PERSONA ROBOT BENCH <span style="font-weight:400;opacity:.7"> / DATA INSPECTION</span></span><a class="right" href="pilot_preview.html">其他数据集与回放 ↗</a></header>
<main><div class="eyebrow">Real-human pilot · Gait3D + Gait3D-Parsing</div><h1>从人的步态，到机器人的动作。</h1>
<p class="intro">逐条查看真实发布的数据、匿名用户信息和已生成的机器人回放。这里直接使用数据集发布的 ROMP / SMPL 预测，没有重新从视频重建人体；本次下载中没有原始 RGB 视频。</p>
<div class="stats"><div class="stat"><strong>5</strong><span>原始匿名用户 · 每人两段</span></div><div class="stat"><strong>10</strong><span>已验证序列 · 10 份 Parsing</span></div><div class="stat"><strong>1,198</strong><span>已保存并回放的源帧</span></div><div class="stat"><strong>10 / 10</strong><span>Isaac 技术回放通过</span></div></div>
<p class="notice">源人体预测存在抖动，质量标为 PARTIAL。G1 使用固定根位置、名义 30 Hz 回放；尚未验证物理平衡、真实步行或个性化任务成功。Parsing 与 3D 的逐帧对应未知，单独播放。</p>
<section class="section" aria-labelledby="browse-title"><div class="section-head"><h2 id="browse-title">01 / 看一条数据的前后</h2><span class="quiet">先选用户，再选同一人的另一段录像</span></div>
<div class="users" id="users" aria-label="匿名用户"></div><div class="user-panel"><div id="sampleButtons" class="samples" aria-label="用户序列"></div>
<div class="sample-meta"><span id="selectedId" class="sample-id"></span><span class="badge">walking</span><span id="selectedFrames" class="quiet"></span></div>
<div id="mediaError" class="error hidden" role="alert"></div>
<div class="viewer-grid">
<article class="viewer"><div class="viewer-title"><div class="step">A / RELEASED 3D</div><h3>数据集发布的人体预测</h3></div><video id="sourceVideo" controls playsinline preload="metadata" aria-label="发布的 SMPL 顶点点云及骨架"></video><div class="viewer-foot">原始 SMPL 顶点点云与 24 个关节。姿态来自发布的预测值；这是数据可视化，不是原始 RGB，也不是新生成的重建。<br><a id="sourceLink">单独打开人体视频 ↗</a></div></article>
<article class="viewer"><div class="viewer-title"><div class="step">B / RELEASED 2D</div><h3>身体部位 Parsing 标注</h3></div><video id="parsingVideo" controls playsinline preload="metadata" aria-label="发布的 Parsing 身体部位标签"></video><div class="viewer-foot">原始 64 × 64 标签图，颜色仅区分 label ID，按最近邻放大。没有原始帧编号，<strong>不与两侧同步</strong>。<br><a id="parsingLink">单独打开标注视频 ↗</a></div></article>
<article class="viewer"><div class="viewer-title"><div class="step">C / ROBOT REPLAY</div><h3>Isaac 中的 Unitree G1</h3></div><video id="robotVideo" controls playsinline preload="metadata" aria-label="Isaac G1 机器人回放"></video><div class="viewer-foot">同一条源序列的 3D 关节方向 → G1 身体。完整回放已验证；没有接触、平衡或物理行走控制器。<br><a id="robotLink">单独打开 Isaac 视频 ↗</a></div></article>
</div><div class="transport"><button id="playPair" class="primary" type="button">播放人体 + G1</button><button id="resetPair" type="button">回到第一帧</button><input id="frameSlider" type="range" min="0" value="0" step="1" aria-label="人体和 G1 的对应源帧"><span id="frameCounter"></span></div><p class="small-note">联动只按已验证的源帧顺序连接 A 与 C。播放时长不是原始采集时长，缺失的源帧没有补齐。两种身体的显示视角与尺寸不同。</p>
</div></section>
<section class="section" aria-labelledby="compare-title"><div class="section-head"><h2 id="compare-title">02 / 同样走路，不同用户</h2><span class="quiet">对比观察 · 不代表已证明稳定的个性风格</span></div>
<div class="compare-toolbar"><label for="compareSelect">对比序列</label><select id="compareSelect"></select><button id="playComparison" type="button">从头播放两人</button></div>
<div class="compare-grid"><article class="viewer"><div class="viewer-title"><h3 id="compareATitle"></h3><span id="compareADetail" class="quiet"></span></div><video id="compareA" controls playsinline preload="none" aria-label="当前用户人体预测"></video></article><article class="viewer"><div class="viewer-title"><h3 id="compareBTitle"></h3><span id="compareBDetail" class="quiet"></span></div><video id="compareB" controls playsinline preload="none" aria-label="对比用户人体预测"></video></article></div>
<p class="small-note">不同原始录像没有同步动作相位；相机、身体比例和预测噪声也会影响外观。这里展示源数据差异，不据此推断性格、性别、年龄或熟练度。</p></section>
<section class="section" aria-labelledby="info-title"><div class="section-head"><h2 id="info-title">03 / 模型实际能拿到什么用户信息</h2><span class="badge warn">主指标：NOT_EVALUATED</span></div>
<div class="info-grid"><div class="box"><h3>当前序列的信息</h3><table><tbody id="metadata"></tbody></table><p class="small-note">相机和录像属于采集条件。ROMP 的 betas 属于逐帧估计，不能写成真实体型测量或人口属性。</p><details><summary>查看原始序列索引</summary><p><a id="indexLink">本机 sequence_index.json ↗</a></p></details></div>
<div class="box"><h3>当前使用的个性化条件</h3><p class="quiet">保留原始 user ID；允许使用同一人的另一条历史动作。显式 persona 为空，latent style 尚未学习。查询动作轨迹不能混入历史。</p><div class="flow"><span>用户 ID</span><b>+</b><span>另一条历史动作</span><b>→</b><span>用户表示 / 检索</span></div><p><span class="pill">history: poses</span><span class="pill">betas（预测）</span><span class="pill">3D joints</span><span class="pill">原始帧号</span></p><p class="quiet">只包含 walking，因此本数据集不能在当前 pilot 中验证“历史动作 A → 新动作 B”。人体风格约束尚未建立，回放通过不等于主任务成功。</p><details><summary>实际 conditioning 示例 · 用户 0002</summary><pre id="conditioning" class="code"></pre></details></div></div></section>
<footer>授权研究数据的私有检查页 · 通过 PaperMachine 的已有登录访问 · 没有加入免登录公开站点。<br>数据与索引保留在本机；人体/Parsing 预览仅可视化已有数组，没有新的模型推理。<a href="pilot_preview.html">返回全部数据集预览</a></footer></main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const {samples, conditioning} = JSON.parse(document.getElementById("payload").textContent);
const $ = id => document.getElementById(id);
const users = [...new Set(samples.map(s => s.user))];
let selected=samples[0], paired=false, loading=false, seekFrame=null;
const source=$('sourceVideo'), robot=$('robotVideo'), parsing=$('parsingVideo');
const playerEls=[source,robot,parsing,$('compareA'),$('compareB')];
// The existing private HTTP server has no byte-range support. These bounded
// preview clips are cached as local browser Blobs so every source frame can be
// sought without changing the server or exposing a new public endpoint.
const clipCache=new Map();
function clipURL(url){if(!clipCache.has(url)){clipCache.set(url,fetch(url,{credentials:'same-origin'}).then(r=>{if(!r.ok)throw new Error(`HTTP ${r.status}`);return r.blob();}).then(blob=>URL.createObjectURL(blob)).catch(e=>{clipCache.delete(url);throw e;}));}return clipCache.get(url);}
function updateControls(){const ready=source.readyState>=1&&robot.readyState>=1;for(const id of ['playPair','resetPair','frameSlider'])$(id).disabled=!ready;$('playComparison').disabled=$('compareA').readyState<1||$('compareB').readyState<1;}
function attach(video, url, poster) {video.pause();video.preload='auto';video.dataset.sourceUrl=url;video.removeAttribute('src');video.poster=poster;video.load();updateControls();clipURL(url).then(blobURL=>{if(video.dataset.sourceUrl!==url)return;video.src=blobURL;video.load();}).catch(e=>{if(video.dataset.sourceUrl!==url)return;$('mediaError').textContent='视频加载失败，请确认已登录 PaperMachine 后刷新。';$('mediaError').classList.remove('hidden');});}
function pausePair(){paired=false;source.pause();robot.pause();$('playPair').textContent='播放人体 + G1';}
function counter(){const i=seekFrame===null?Math.min(selected.frames-1,Math.max(0,Math.floor(source.currentTime*30+.01))):seekFrame;$('frameSlider').value=i;$('frameCounter').textContent=`${i+1} / ${selected.frames} · 源帧 ${selected.frameNumbers[i]}`;}
function seekPair(frame){pausePair();seekFrame=Math.min(selected.frames-1,Math.max(0,frame));const time=seekFrame/30;source.currentTime=time;robot.currentTime=time;counter();}
function label(row){return `用户 ${row.user} · ${row.role === 'probe' ? '序列 1' : '序列 2'}`;}
function comparison(){const b=samples.find(s=>s.id===$('compareSelect').value);attach($('compareA'),selected.source,selected.sourcePoster);attach($('compareB'),b.source,b.sourcePoster);$('compareATitle').textContent=label(selected);$('compareBTitle').textContent=label(b);$('compareADetail').textContent=`${selected.camera} · ${selected.frames} 帧`;$('compareBDetail').textContent=`${b.camera} · ${b.frames} 帧`;}
function selectSample(row){
 loading=true;pausePair();seekFrame=null;selected=row;$('mediaError').classList.add('hidden');
 for(const button of $('users').children){const active=button.dataset.user===row.user;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));}
 $('sampleButtons').replaceChildren();samples.filter(s=>s.user===row.user).forEach((s,i)=>{const button=document.createElement('button');button.type='button';button.className=s.id===row.id?'active':'';button.setAttribute('aria-pressed',String(s.id===row.id));button.textContent=`序列 ${i+1} · ${s.frames} 帧`;const sub=document.createElement('span');sub.textContent=s.camera;button.append(sub);button.onclick=()=>selectSample(s);$('sampleButtons').append(button);});
 $('selectedId').textContent=row.id;$('selectedFrames').textContent=`${row.frames} 个有效源帧 · ${row.role.toUpperCase()}`;
 attach(source,row.source,row.sourcePoster);attach(robot,row.robot,row.robotPoster);attach(parsing,row.parsing,row.parsingPoster);
 for(const [name,url] of [['sourceLink',row.source],['parsingLink',row.parsing],['robotLink',row.robot],['indexLink',row.sourceIndex]]){$(name).href=url;}
 $('frameSlider').max=row.frames-1;$('frameSlider').value=0;counter();
 const gaps=row.frameNumbers.at(-1)-row.frameNumbers[0]+1-row.frames;
 const entries=[['原始 user_id',row.user],['动作 / instruction','walking / Walk.'],['已发布显式 persona','{} · 没有个体人口属性映射'],['latent_style','null · 尚未学习'],['同一用户历史',samples.find(s=>s.user===row.user&&s.id!==row.id).id],['源文件','每帧 NPZ：poses[72]、betas[10]、joints[24,3]、verts[6890,3] 等'],['原始帧号',`${row.frameNumbers[0]} → ${row.frameNumbers.at(-1)}；中间缺 ${gaps} 帧`],['捕获 FPS / 时间','未知；30 Hz 仅用于展示'],['Parsing','uint8 [T,64,64]；与 3D 逐帧对应未知']];
 $('metadata').replaceChildren();for(const [key,value] of entries){const tr=document.createElement('tr'),th=document.createElement('th'),td=document.createElement('td');th.textContent=key;td.textContent=value;tr.append(th,td);$('metadata').append(tr);}
 const prior=$('compareSelect').value;$('compareSelect').replaceChildren();for(const s of samples.filter(s=>s.user!==row.user)){const option=document.createElement('option');option.value=s.id;option.textContent=`${label(s)} · ${s.camera}`;$('compareSelect').append(option);}if([...$('compareSelect').options].some(o=>o.value===prior))$('compareSelect').value=prior;comparison();loading=false;
}
users.forEach(user=>{const button=document.createElement('button');button.type='button';button.dataset.user=user;button.textContent=`用户 ${user}`;button.onclick=()=>selectSample(samples.find(s=>s.user===user));$('users').append(button);});
$('conditioning').textContent=JSON.stringify(conditioning,null,2);
$('playPair').onclick=async()=>{if(paired){pausePair();return;}if(source.ended)source.currentTime=0;robot.currentTime=source.currentTime;paired=true;$('playPair').textContent='暂停人体 + G1';try{await Promise.all([source.play(),robot.play()]);}catch(e){pausePair();$('mediaError').textContent='浏览器未能开始播放，请使用各视频的播放按钮。';$('mediaError').classList.remove('hidden');}};
$('resetPair').onclick=()=>seekPair(0);
$('frameSlider').oninput=()=>seekPair(Number($('frameSlider').value));
source.addEventListener('seeked',()=>{if(seekFrame!==null&&Math.abs(source.currentTime-seekFrame/30)<1/60){seekFrame=null;counter();}});
source.addEventListener('loadedmetadata',()=>{if(seekFrame!==null)source.currentTime=seekFrame/30;updateControls();});
robot.addEventListener('loadedmetadata',()=>{if(seekFrame!==null)robot.currentTime=seekFrame/30;updateControls();});
source.addEventListener('timeupdate',()=>{counter();if(paired&&Math.abs(robot.currentTime-source.currentTime)>.12)robot.currentTime=source.currentTime;});
source.addEventListener('ended',pausePair);robot.addEventListener('ended',pausePair);
for(const video of [source,robot])video.addEventListener('pause',()=>{if(paired&&!loading)pausePair();});
$('compareSelect').onchange=comparison;
$('playComparison').onclick=async()=>{const videos=[$('compareA'),$('compareB')];for(const v of videos)v.currentTime=0;try{await Promise.all(videos.map(v=>v.play()));}catch(e){$('mediaError').textContent='对比视频未能播放，请使用下方独立播放按钮。';$('mediaError').classList.remove('hidden');}};
for(const v of playerEls){v.addEventListener('loadedmetadata',updateControls);v.addEventListener('error',()=>{if(loading)return;$('mediaError').textContent='部分视频加载失败。请确认已登录 PaperMachine，或使用单独视频链接。';$('mediaError').classList.remove('hidden');});}
document.addEventListener('visibilitychange',()=>{if(document.hidden){pausePair();for(const v of playerEls)v.pause();}});
selectSample(samples[0]);
</script></body></html>'''


if __name__ == "__main__":
    main()
