#!/usr/bin/env python3
"""Build a private, paginated source-data catalog with separately verified replays.

Only the existing authenticated data server serves this page. This does not
modify the public allowlist, copy source data, run inference or assert task success.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATASETS = ("gait3d", "actionsense", "autsl", "wlasl", "arctic", "ntu120", "epic_kitchens")
NAMES = dict(zip(DATASETS, ("Gait3D", "ActionSense", "AUTSL", "WLASL", "ARCTIC", "NTU RGB+D 120", "EPIC-KITCHENS-100")))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def url(path):
    path = (ROOT / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return quote(path.relative_to(DATA.resolve()).as_posix())


def checked_replay(directory, sample_id=None, user_id=None):
    ev = read(directory / "replay_evidence.json")
    review = read(directory / "visual_review.json")
    video = directory / "replay.mp4"
    if (ev["status"] != "PASS" or ev.get("full_sequence_replayed") is not True
            or ev["source_frames"] != ev["requested_frames"] or ev["source_frames"] != ev["frames_written"]
            or review["status"] != "PASS" or sha(video) != ev["video_sha256"]
            or review["video_sha256"] != ev["video_sha256"]):
        raise ValueError("Replay requires a complete, hash-bound, visually reviewed sequence")
    if sample_id is not None and ev.get("sample_id") != sample_id:
        raise ValueError("Replay sample identity mismatch")
    if user_id is not None and ev.get("user_id") != user_id:
        raise ValueError("Replay user identity mismatch")
    return video


def verified_replays():
    """Use only known report entries, verifying identity and actual video hashes."""
    result = {}
    specs = {"ntu120": "ntu_pilot10_isaac", "autsl": "autsl_pilot10",
             "wlasl": "wlasl_pilot10_isaac", "gait3d": "gait3d_pilot10_isaac"}
    for dataset, stem in specs.items():
        for entry in read(ROOT / f"reports/{stem}.json")["samples"]:
            if dataset == "gait3d":
                artifact = next(a for a in entry["artifacts"] if a["path"].endswith("replay.mp4"))
                video = ROOT / artifact["path"]
                if (entry["isaac_status"] != "PASS" or entry["full_decode"] != "PASS"
                        or not entry["visual_review_complete"] or sha(video) != artifact["sha256"]):
                    raise ValueError("Gait replay does not match reviewed evidence")
            else:
                directory = ROOT / entry["isaac_output"]
                video = checked_replay(directory, entry["sample_id"], entry["user_id"])
            result[dataset, entry["sample_id"]] = url(video)
    arctic_evidence = {r["sample_id"]: r for r in read(ROOT / "reports/arctic_pilot10_grounding.json")["samples"]}
    for row in read(ROOT / "manifests/pilot10/arctic.json")["samples"]:
        directory = DATA / "isaac/arctic_authorized_pilot10" / row["sample_id"].replace("/", "__")
        if row["sample_id"] == "s7/box_grab_01":
            directory = DATA / "isaac/arctic_box_native6_full"
        checked_replay(directory)
        ev = read(directory / "replay_evidence.json")
        review = read(directory / "visual_review.json")
        video = directory / "replay.mp4"
        bound = arctic_evidence[row["sample_id"]]
        if bound["source_subject_id"] != row["user_id"] or bound["isaac"]["video_sha256"] != sha(video):
            raise ValueError("ARCTIC replay is not bound to the source subject")
        if ev["status"] != "PASS" or review["status"] != "PASS" or sha(video) != ev["video_sha256"] or sha(video) != review["video_sha256"]:
            raise ValueError("ARCTIC replay evidence mismatch")
        result["arctic", row["sample_id"]] = url(video)
    directory = DATA / "isaac/rgb_actionsense_native6_full"
    ev = read(directory / "replay_evidence.json")
    video = checked_replay(directory)
    source_root = (DATA / "v2d/rgb_first/S00_split2_label008").resolve()
    for asset in ev["source_files"]:
        path = Path(asset["path"]).resolve()
        if not path.is_relative_to(source_root) or sha(path) != asset["sha256"]:
            raise ValueError("ActionSense reconstructed motion is not bound to the original sample")
    result["actionsense", "S00_split2_label008"] = url(video)
    return result


def main():
    replays = verified_replays()
    publication_path = ROOT / "reports/published_artifacts.json"
    publication = read(publication_path)
    published = {}
    for entry in publication["included"]:
        key = entry["dataset"], entry["sample_id"]
        if entry["publication_status"] != "INCLUDED" or key in published:
            raise ValueError("Published sample inventory must contain unique included results")
        published[key] = entry
    expansion_path = ROOT / "reports/pilot100.json"
    expansion = {row["dataset"]: row for row in read(expansion_path)["datasets"]}
    arctic_index = DATA / "processed/arctic/preview100/preview_summary.json"
    arctic = {r["sample_id"]: r for r in read(arctic_index)["samples"]} if arctic_index.is_file() else {}
    autsl_index = DATA / "processed/autsl/browser100/summary.json"
    autsl = {r["sample_id"]: r for r in read(autsl_index)["samples"]} if autsl_index.is_file() else {}
    gait = {}
    for folder in ("preview", "preview100"):
        index = DATA / f"processed/gait3d/{folder}/preview_summary.json"
        if index.exists():
            gait.update({row["sample_id"]: row for row in read(index)["samples"]})
    payload, counts = [], []
    for dataset in DATASETS:
        manifest_path = ROOT / f"manifests/{dataset}.json"
        manifest = read(manifest_path)
        frozen = {r["sample_id"]: r for r in read(ROOT / f"manifests/pilot10/{dataset}.json")["samples"]}
        new_samples = sum(row["sample_id"] not in frozen for row in manifest["samples"])
        if (expansion[dataset]["manifest_sha256"] != sha(manifest_path)
                or expansion[dataset]["new_rows"] != new_samples):
            raise ValueError("Source expansion status does not match the current manifest")
        enrichment_path = DATA / "enrichment100" / f"{dataset}.json"
        enrichment = read(enrichment_path) if enrichment_path.is_file() else None
        if enrichment and enrichment["source_manifest_sha256"] != sha(manifest_path):
            raise ValueError("Persona sidecar belongs to another manifest")
        local = 0
        for row in manifest["samples"]:
            files = row.get("files", {})
            if not files or any(not (ROOT / path).is_file() for path in files.values()):
                raise ValueError(f"Missing local source: {dataset}/{row['sample_id']}")
            local += 1
            source = files.get("video_preview") or files.get("video")
            if dataset == "autsl" and row["sample_id"] in autsl:
                browser = autsl[row["sample_id"]]
                expected = row["provenance"].get("video_sha256", row["provenance"].get("sha256"))
                if (browser["user_id"] != row["user_id"] or browser["source_sha256"] != expected
                        or sha(ROOT / browser["video"]) != browser["video_sha256"]):
                    raise ValueError("Browser transcode source/output binding mismatch")
                source = browser["video"]
            parameter_image = None
            if dataset == "arctic" and row["sample_id"] in arctic:
                plot = arctic[row["sample_id"]]
                if plot["user_id"] != row["user_id"] or sha(ROOT / plot["image"]) != plot["sha256"]:
                    raise ValueError("Parameter image identity/hash mismatch")
                source_hashes = {a["local_path"]: a["sha256"] for a in row["provenance"]["source_files"]}
                if any(source_hashes.get(a["local_path"]) != a["sha256"] for a in plot["source_files"]):
                    raise ValueError("Parameter plot source binding mismatch")
                parameter_image = url(plot["image"])
            media = []
            if source:
                media.append({"label": "原始演示 · 本地选取片段", "url": url(source)})
            preview = gait.get(row["sample_id"]) if dataset == "gait3d" else None
            if preview:
                if preview["source_index_sha256"] != row["provenance"]["sequence_index_sha256"]:
                    raise ValueError("Gait preview uses different source")
                for key, label in (("source_video", "发布的 SMPL 预测可视化 · 非 RGB"),
                                   ("parsing_video", "发布的 Parsing · 与 SMPL 未对齐")):
                    if sha(ROOT / preview[key]) != preview["artifacts"][key]["sha256"]:
                        raise ValueError("Gait preview changed")
                    media.append({"label": label, "url": url(preview[key])})
            replay = replays.get((dataset, row["sample_id"]))
            released = published.get((dataset, row["sample_id"]))
            if released and (released["user_id"] != row["user_id"] or not replay):
                raise ValueError("Published example must match a verified replay and source user")
            if replay:
                if frozen.get(row["sample_id"]) != row:
                    raise ValueError("Historical replay requires its unchanged original source record")
                media.append({"label": "已验证的 Isaac 运动学回放 · 非任务成功", "url": replay})
            same_user = [r["sample_id"] for r in manifest["samples"]
                         if r["user_id"] == row["user_id"] and r["sample_id"] != row["sample_id"]]
            annotation = {k: row.get(k) for k in ("sample_id", "user_id", "action", "condition", "start_time", "end_time", "num_frames")}
            annotation["source_reference"] = {k: v for k, v in row["provenance"].items()
                                              if k in ("source_url", "source_record", "source_video_id", "annotation_url", "source_label_start_row", "source_label_start_epoch_s", "source_label_end_epoch_s", "source_subject_id")}
            # Raw data links stay behind the authenticated proxy; never embed authorization catalogs.
            links = [{"label": k, "url": url(v)} for k, v in files.items()]
            payload.append({"dataset": dataset, "id": row["sample_id"], "user": row["user_id"],
                            "action": row["action"], "media": media, "files": links,
                            "replay": bool(replay), "githubExample": bool(released),
                            "annotation": annotation,
                            "parameterImage": parameter_image,
                            "persona": row.get("explicit_persona", {}),
                            "personaEvidence": row.get("persona_evidence", {}),
                            "latentStyle": row.get("latent_style"), "sameUserSamples": same_user,
                            "modalities": row.get("available_modalities", []),
                            "license": row.get("license", manifest.get("license"))})
            if enrichment:
                profile = enrichment["subjects"][row["user_id"]]
                if profile["explicit_persona"]:
                    payload[-1]["persona"] = profile["explicit_persona"]
                    payload[-1]["personaEvidence"] = profile["persona_evidence"]
        counts.append({"id": dataset, "name": NAMES[dataset], "samples": local,
                       "users": len({r["user_id"] for r in manifest["samples"]}),
                       "replays": sum((dataset, r["sample_id"]) in replays for r in manifest["samples"]),
                       "github_examples": sum((dataset, r["sample_id"]) in published for r in manifest["samples"]),
                       "new_samples": new_samples,
                       "new_gpu_runs": expansion[dataset]["new_gpu_reconstruction_or_isaac_runs"],
                       "manifest_sha256": sha(manifest_path)})
    if sum(row["githubExample"] for row in payload) != len(published):
        raise ValueError("Every published example must match a current source sample")
    page = DATA / "pilot100_preview.html"
    page.write_text(TEMPLATE.replace("__DATA__", json.dumps({
        "datasets": counts, "samples": payload,
        "publication": {"samples": len(published), "bytes": publication["collection"]["bytes"]},
    }, ensure_ascii=False).replace("<", "\\u003c")))
    report = {"status": "BUILT_PRIVATE_PREVIEW", "page": "data/pilot100_preview.html",
              "page_sha256": sha(page), "datasets": counts, "samples": len(payload),
              "replays": sum(r["replay"] for r in payload),
              "github_examples": len(published), "full_source_data_uploaded_to_github": False,
              "new_source_samples": sum(row["new_samples"] for row in counts),
              "new_gpu_runs": sum(row["new_gpu_runs"] for row in counts),
              "published_inventory_sha256": sha(publication_path),
              "expansion_report_sha256": sha(expansion_path),
              "public_snapshot_changed_by_this_builder": False,
              "primary_personalized_goal_state_success": "NOT_EVALUATED"}
    (ROOT / "reports/pilot100_preview.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


TEMPLATE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow">
<title>PersonaRobotBench · 100 条数据扩容</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#152f3e;font:15px/1.65 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:30px 22px}h1{font-size:32px;margin:5px 0}h2{font-size:21px}p{color:#526977}a{color:#00758c}.top{display:flex;justify-content:space-between;gap:20px}.tag{color:#137b73;letter-spacing:.1em;font-size:12px}.stats{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}.stats div{background:white;border:1px solid #d5e1e5;border-radius:10px;padding:14px 22px}.stats strong{font-size:25px;display:block}.notice{padding:12px 16px;border-left:3px solid #c9902e;background:#fff6e7}.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:22px 0}select,input,button{font:inherit;padding:8px 12px;border:1px solid #bed0d8;border-radius:7px;background:white;color:inherit;max-width:100%}button{cursor:pointer}button.active{background:#006e86;color:white}button:disabled{opacity:.4}.layout{display:grid;grid-template-columns:350px minmax(0,1fr);gap:22px}.list{display:flex;flex-direction:column;gap:8px}.list button{text-align:left;width:100%;overflow-wrap:anywhere}.list small{display:block;opacity:.75}.panel{background:white;border:1px solid #d5e1e5;border-radius:12px;padding:20px;min-width:0}.pager{display:flex;align-items:center;gap:12px;margin:15px 0}.media{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.media article{min-width:0}video{display:block;width:100%;aspect-ratio:4/3;background:#11212d;object-fit:contain}.media h3{font-size:14px;min-height:46px}pre{padding:14px;background:#edf3f5;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 ui-monospace,monospace;max-height:440px;overflow:auto}summary{cursor:pointer;color:#006e86;margin:14px 0}.muted{font-size:13px;color:#58717d}.sampleid{overflow-wrap:anywhere}.filelinks{display:flex;flex-wrap:wrap;gap:12px}.badge{display:inline-block;padding:3px 8px;background:#e4f0ed;border-radius:4px;margin:4px;font-size:12px}.error{color:#a43929}footer{margin-top:30px;font-size:12px;color:#58717d}
.table-wrap{overflow-x:auto;background:white;border:1px solid #d5e1e5;border-radius:10px}table{border-collapse:collapse;width:100%;font-size:14px}caption{text-align:left;padding:14px;font-weight:600}th,td{text-align:left;padding:10px 14px;border-top:1px solid #e1e9ed}thead th{color:#526977}tbody th{font-weight:500}.links{display:flex;flex-direction:column;gap:5px}.storage{margin-top:16px;padding:12px 16px;background:#eaf2f5;border-radius:8px}.storage p{margin:3px 0}
@media(max-width:850px){.layout{grid-template-columns:1fr}.media{grid-template-columns:1fr}.top{flex-direction:column}.list{display:grid;grid-template-columns:1fr 1fr}main{padding:22px 14px}.panel{padding:14px}}@media(max-width:420px){.list{grid-template-columns:1fr}th,td{padding:8px 7px;font-size:12px}}
</style></head><body><main><div class="top"><div><div class="tag">PERSONA ROBOT BENCH / PRIVATE DATA CATALOG</div><h1>真实用户数据 · 每库 100 条</h1></div><nav class="links"><a href="pilot_preview.html">历史重建与回放画廊 · 需 PaperMachine 登录 ↗</a><a href="https://personarobotbench.zhanghaichao.xyz/proxy/8765/pilot_preview.html">公开项目进度与精选视频 · 无需登录 ↗</a></nav></div>
<p>按数据集、原始匿名用户和动作查看样本。源数据、发布标注与机器人回放分别展示；只有现有证据通过校验的回放才显示。</p>
<div class="stats" id="stats"></div><p class="notice">主指标 personalized goal-state task success 仍为 NOT_EVALUATED。51 条 Isaac 视频是已验证的运动学回放，不代表任务成功。ActionSense 手与刀的对齐、EPIC 手部覆盖等问题尚未解决。</p>
<div class="table-wrap"><table id="dataset-status"><caption>数据获取、机器人回放和 GitHub 发布分别计数</caption><thead><tr><th scope="col">数据集</th><th scope="col">本地源样本</th><th scope="col">用户 ID</th><th scope="col">Isaac 回放</th><th scope="col">GitHub 示例</th></tr></thead><tbody id="status-rows"></tbody></table></div>
<div class="storage"><p id="storage-status"></p><p id="new-status"></p><p>本页面从本机读取数据；HTML 可访问不等于已上传到 GitHub 或完成云端备份。<a href="https://github.com/HHD000EXE/PersonaRobotBench/tree/pilot/real-human-persona/examples/real_human" rel="noreferrer">GitHub 小型回放示例 · 需仓库权限 ↗</a></p></div>
<div class="filters"><label>数据集 <select id="dataset"></select></label><label>用户 <select id="user"></select></label><label>Isaac 状态 <select id="replay-filter"><option value="all">全部样本</option><option value="ready">已有回放</option><option value="pending">回放未完成</option></select></label><label>搜索 <input id="search" placeholder="动作或 sample ID"></label><span id="coverage" class="muted"></span></div>
<div class="layout"><aside><div class="list" id="list"></div><div class="pager"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></div></aside><section class="panel" id="detail" aria-live="polite"></section></div>
<footer>完整目录和源文件仅供授权研究检查，沿用 PaperMachine 登录；免登录公开页只提供明确列出的精选视频与项目进度。Gait3D 的 ROMP 预测不是 MoCap；Parsing 不推断帧对齐。ARCTIC 新样本保留发布的 3D 参数，不重复从视频重建。缺失用户属性保持缺失。</footer></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);let page=0,selected=null,urls=[],generation=0;
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
for(const d of data.datasets){const o=el('option',d.name+' · '+d.samples+' 条 / '+d.users+' 用户');o.value=d.id;$('dataset').append(o)}
for(const [n,t] of [[data.samples.length,'本地源样本 / 目标 700'],[data.datasets.length,'可访问数据集'],[data.samples.filter(s=>s.replay).length,'已验证的 Isaac 运动学回放'],[data.publication.samples,'GitHub 小型回放示例'],['未评测','个性化主任务成功']]){const b=el('div');b.append(el('strong',n),el('span',t));$('stats').append(b)}
for(const d of data.datasets){const row=el('tr'),name=el('th',d.name);name.scope='row';row.append(name);for(const value of [d.samples,d.users,d.replays,d.github_examples])row.append(el('td',value));$('status-rows').append(row)}
$('storage-status').textContent='GitHub 已收录 '+data.publication.samples+' 个小型机器人回放示例（约 '+(data.publication.bytes/1000000).toFixed(2)+' MB），以及代码、样本清单和报告。完整 '+data.samples.length+' 条源数据与其余重建文件仍在本地。';
const newSamples=data.datasets.reduce((n,d)=>n+d.new_samples,0),newRuns=data.datasets.reduce((n,d)=>n+d.new_gpu_runs,0);$('new-status').textContent='本次新增 '+newSamples+' 条源样本已获取和校验；'+(newRuns===0?'尚未启动这些新增样本的重建／Isaac 回放。':'扩容报告记录 '+newRuns+' 次新 GPU 运行，请按逐条结果核对完成状态。');
function users(){const ids=[...new Set(data.samples.filter(s=>s.dataset===$('dataset').value).map(s=>s.user))].sort();$('user').replaceChildren(el('option','全部用户'));$('user').firstChild.value='';for(const id of ids){const o=el('option',id);o.value=id;$('user').append(o)}}
function filtered(){const q=$('search').value.trim().toLowerCase(),status=$('replay-filter').value;return data.samples.filter(s=>s.dataset===$('dataset').value&&(!$('user').value||s.user===$('user').value)&&(status==='all'||(status==='ready'?s.replay:!s.replay))&&(!q||(s.id+' '+s.action).toLowerCase().includes(q)))}
function listing(){const rows=filtered();page=Math.min(page,Math.max(0,Math.ceil(rows.length/10)-1));$('list').replaceChildren();for(const s of rows.slice(page*10,page*10+10)){const b=el('button',s.user+' · '+s.action,s===selected?'active':'');b.append(el('small',s.id),el('small',s.replay?'源数据已验证 · Isaac 已有回放':'源数据已验证 · 新回放未完成'));b.onclick=()=>{show(s);listing()};$('list').append(b)}$('page').textContent=(page+1)+' / '+Math.max(1,Math.ceil(rows.length/10));$('prev').disabled=page===0;$('next').disabled=(page+1)*10>=rows.length;const d=data.datasets.find(d=>d.id===$('dataset').value);$('coverage').textContent=rows.length+' 条匹配；本库 '+d.samples+'/100，'+d.users+' 用户';if(rows.length&&!rows.includes(selected))show(rows[0]);if(!rows.length){clearMedia();selected=null;$('detail').replaceChildren(el('p','没有匹配样本。'))}}
function clearMedia(){generation++;for(const v of $('detail').querySelectorAll('video')){v.pause();v.removeAttribute('src');v.load()}for(const u of urls)URL.revokeObjectURL(u);urls=[]}
function block(parent,title,value){const d=el('details');d.append(el('summary',title),el('pre',JSON.stringify(value,null,2)));parent.append(d)}
function show(s){clearMedia();selected=s;const g=generation,box=$('detail');box.replaceChildren(el('h2',s.user+' · '+s.action),el('div',s.id,'sampleid'),el('span','源数据：已验证','badge'),el('span',s.replay?'Isaac：已有回放':'Isaac：尚无完成回放','badge'));const media=el('div',undefined,'media');for(const item of s.media){const a=el('article'),v=el('video');v.controls=true;v.playsInline=true;v.preload='none';v.addEventListener('error',()=>a.append(el('p','浏览器无法解码此视频，请使用可下载的源文件或浏览器预览。','error')));const open=el('a','单独打开 ↗');open.href=item.url;const load=el('button','加载视频');load.onclick=async()=>{load.disabled=true;load.textContent='加载中…';try{const response=await fetch(item.url);if(!response.ok)throw Error('HTTP '+response.status);const blob=await response.blob();if(g!==generation)return;const u=URL.createObjectURL(blob);urls.push(u);v.preload='auto';v.src=u;load.textContent='已加载';}catch(e){if(g===generation){load.textContent='加载失败';a.append(el('p',e.message,'error'));load.disabled=false}}};a.append(el('h3',item.label),v,load,document.createTextNode(' '),open);media.append(a)}box.append(media);if(s.parameterImage){box.append(el('h3','发布的 3D 参数轨迹与物体关节角'));const im=el('img');im.src=s.parameterImage;im.alt='MANO 平移参数和物体平移/关节角；不是重建或 Isaac 回放';im.style.width='100%';im.style.height='auto';box.append(im,el('p','全帧参数可视化。MANO trans 是模型参数原点，不能直接当作解码后的手腕位置；没有进行新的重建。','muted'))}if(!s.media.length&&!s.parameterImage)box.append(el('p','此条保留原始 3D 参数；尚未生成展示视频。可查看下面的标注及本地文件。'));
block(box,'原始标注与来源',s.annotation);block(box,'用户信息 / explicit persona', {user_id:s.user,explicit_persona:s.persona,latent_style:s.latentStyle});block(box,'逐字段来源证据',s.personaEvidence);block(box,'同用户其他样本目录（非已划分的模型历史）',s.sameUserSamples);const f=el('details');f.append(el('summary','本地源文件与模态'));const links=el('div',undefined,'filelinks');for(const item of s.files){const a=el('a',item.label);a.href=item.url;links.append(a)}f.append(el('p',s.modalities.join(' · ')),links);box.append(f)}
$('dataset').onchange=()=>{page=0;selected=null;users();listing()};$('user').onchange=$('replay-filter').onchange=$('search').oninput=()=>{page=0;listing()};$('prev').onclick=()=>{page--;listing()};$('next').onclick=()=>{page++;listing()};users();listing();
</script></body></html>'''


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
