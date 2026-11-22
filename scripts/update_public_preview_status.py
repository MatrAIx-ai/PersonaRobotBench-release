#!/usr/bin/env python3
"""Refresh public progress without adding media to an existing verified snapshot."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_expansion_preview import DATASETS, NAMES, read, sha, verified_replays
from scripts.build_public_preview import MediaLinks
from scripts.serve_public_preview import Snapshot

PRIVATE_CATALOG = "https://papermachine.zhanghaichao.xyz/proxy/8765/pilot100_preview.html"
EXAMPLES = "https://github.com/HHD000EXE/PersonaRobotBench/tree/pilot/real-human-persona/examples/real_human"
BEGIN, END = "<!-- pilot-progress:start -->", "<!-- pilot-progress:end -->"

# These are reviewed descriptions of the current pilot, not inferred user traits.
NOTES = {
    "gait3d": ("发布的 SMPL / Parsing → G1；不做 RGB 重建。", "原始 subject ID、同用户历史；无显式 persona 属性。"),
    "actionsense": ("1 条 RGB 重建与双手回放；手与刀仍错位，约 13 cm。", "subject ID、惯用手、身体测量、任务经验和机器人偏好；附来源证据。"),
    "autsl": ("10 条 RGB → 身体/双手预测 → 双 Sharpa 回放；未验证签语语义。", "原始 signer ID、同 signer 的多个 sign；不推断人口属性。"),
    "wlasl": ("10 条 RGB → 身体/双手预测 → 双 Sharpa 回放；未验证签语语义。", "signer ID、历史；gloss 与 variation ID 单独保留。"),
    "arctic": ("发布的 MANO / 物体参数 → 双 Sharpa；未验证接触物理。", "原始 subject ID、发布的部分 gender 映射；s7 与 s07 不擅自合并。"),
    "ntu120": ("发布的 25 关节骨架 → G1；未验证平衡或接触。", "原始 performer ID、跨动作历史；无已验证的个体人口属性映射。"),
    "epic_kitchens": ("首条仅 PARTIAL 重建，114 帧中 63 帧无手部检测；无完成回放。", "participant ID、行为历史；动作、物体和 narration 独立保留。"),
}


def collect_status():
    expansion = read(ROOT / "reports/pilot100.json")
    published = read(ROOT / "reports/published_artifacts.json")
    if expansion["primary_personalized_goal_state_success"] != "NOT_EVALUATED":
        raise ValueError("Review public task-success wording when evaluation status changes")
    replays = verified_replays()
    included = published["included"]
    published_keys = [(r["dataset"], r["sample_id"]) for r in included]
    if len(set(published_keys)) != len(published_keys):
        raise ValueError("Duplicate published samples")
    counts = Counter(r["dataset"] for r in included)
    for entry in included:
        if entry["publication_status"] != "INCLUDED" or not (ROOT / entry["path"]).is_dir():
            raise ValueError("Published example unavailable")
        if (entry["dataset"], entry["sample_id"]) not in replays:
            raise ValueError("Published example has no verified replay")
    rows = []
    for dataset in DATASETS:
        manifest = ROOT / f"manifests/{dataset}.json"
        samples = read(manifest)["samples"]
        evidence = next(r for r in expansion["datasets"] if r["dataset"] == dataset)
        if sha(manifest) != evidence["manifest_sha256"]:
            raise ValueError("Expansion report needs refreshing")
        for sample in samples:
            if not sample.get("files") or any(not (ROOT / p).is_file() for p in sample["files"].values()):
                raise ValueError("Source file missing")
        row = dict(dataset=dataset, name=NAMES[dataset], samples=len(samples),
                   users=len({r["user_id"] for r in samples}), actions=len({r["action"] for r in samples}),
                   replays=sum((dataset, r["sample_id"]) in replays for r in samples),
                   github=counts[dataset], new_samples=evidence["new_rows"],
                   new_gpu_runs=evidence["new_gpu_reconstruction_or_isaac_runs"],
                   manifest_sha256=sha(manifest))
        if (row["samples"] != evidence["samples"] or row["replays"] != evidence["historical_isaac_replays"]):
            raise ValueError("Reported source/replay counts do not match current files")
        rows.append(row)
    return dict(updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), datasets=rows,
                samples=sum(r["samples"] for r in rows), replays=sum(r["replays"] for r in rows),
                github=sum(r["github"] for r in rows), github_bytes=published["collection"]["bytes"],
                new_samples=sum(r["new_samples"] for r in rows),
                new_gpu_runs=sum(r["new_gpu_runs"] for r in rows), primary_metric="NOT_EVALUATED")


def overview(status):
    rows = []
    for row in status["datasets"]:
        route, persona = NOTES[row["dataset"]]
        values = [row["name"], row["samples"], row["users"], row["replays"], row["github"], route, persona]
        rows.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
    cards = [(status["samples"], "本地源样本"), (len(status["datasets"]), "可访问数据集"),
             (status["replays"], "已有 Isaac 运动学回放"), (status["github"], "GitHub 便携示例")]
    cards = "".join(f"<div><strong>{n}</strong><span>{label}</span></div>" for n, label in cards)
    new_status = (f'新增 {status["new_samples"]} 条的重建／重定向与 Isaac 作业尚未启动。'
                  if status["new_gpu_runs"] == 0 else
                  f'扩容阶段已记录 {status["new_gpu_runs"]} 次 GPU 作业；作业数不等于成功样本数。')
    return BEGIN + f'''
<style>
.progress{{margin:0 0 32px;line-height:1.65}}.progress h1{{margin:8px 0;font-size:32px}}
.progress .eyebrow{{font-size:12px;letter-spacing:.12em;color:#23685f}}
.progress .stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:22px 0}}
.progress .stats div{{padding:16px;background:white;border:1px solid #d8dfe8;border-radius:10px}}
.progress strong{{display:block;font-size:30px}}.progress .links{{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}}
.progress .links a{{border:1px solid #2456a6;border-radius:6px;padding:9px 14px;text-decoration:none}}
.progress .table-scroll{{overflow-x:auto}}.progress table{{border-collapse:collapse;width:100%;min-width:850px;background:white;font-size:13px}}
.progress th,.progress td{{padding:12px 10px;text-align:left;border-bottom:1px solid #d8dfe8;vertical-align:top}}
.progress th{{background:#e9eff8;white-space:nowrap}}.progress td:first-child{{font-weight:600}}
.progress .muted{{font-size:13px;color:#586577}}.progress .pending{{background:#fff3de;border-left:3px solid #b27722;padding:12px 16px}}
@media(max-width:640px){{.progress .stats{{grid-template-columns:repeat(2,minmax(0,1fr))}}.progress h1{{font-size:26px}}}}
</style><section class="progress" id="progress">
<div class="eyebrow">PERSONA ROBOT BENCH / REAL-HUMAN PILOT</div>
<h1>数据进度与视频预览</h1>
<p>7 个可访问数据集已各整理 100 条源样本。按原始匿名用户 ID 保留动作、历史与可核实的用户信息。</p>
<p class="muted">状态核验：{escape(status['updated_at'])} · 本页为公开概览；完整样本目录使用 PaperMachine 登录。</p>
<div class="stats">{cards}</div>
<p class="pending">{new_status}已有回放来自原 10 条 pilot。主指标 <b>personalized goal-state task success：NOT_EVALUATED</b>；技术回放不代表达到任务终态或满足 persona 执行约束。</p>
<div class="links"><a href="{PRIVATE_CATALOG}" rel="noreferrer">查看全部 {status['samples']} 条与 user information · 需登录 ↗</a>
<a href="#results">查看本页视频 ↓</a><a href="{EXAMPLES}" rel="noreferrer">GitHub 示例 · 需仓库权限 ↗</a></div>
<h2>每个数据集做到哪一步</h2>
<div class="table-scroll" role="region" aria-label="数据集进度表，可横向滚动" tabindex="0"><table>
<thead><tr><th>数据集</th><th>本地样本</th><th>用户 ID</th><th>Isaac 回放</th><th>GitHub 示例</th><th>当前处理状态</th><th>Persona 输入</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="muted">Gait3D、ARCTIC、NTU 使用已有 3D／骨架输入。用户 ID 数按原始字符串计数；不凭名称相似度合并身份。Ego-Exo4D 尚无本地完成样本；GRAB 按当前计划暂缓。</p>
<h2>数据存储与展示范围</h2>
<p>完整 {status['samples']} 条源数据及其余生成文件仍保存在本机。GitHub 已包含代码、manifest、报告和 {status['github']} 个便携示例（约 {status['github_bytes']/1e6:.2f} MB），没有上传整套原始数据。本网站也由本机提供服务。</p>
<p>下方保留原 pilot 的 50 个源视频、3 个预测叠加和 42 个 Isaac 视频。42 个中有 1 个 NVIDIA 补充演示，其余覆盖 41 个数据集样本；另 10 个 Gait3D 回放在登录后的目录中。视频条数不等于独立样本数。</p>
</section>{END}'''


def refresh(source_root, source_manifest, output, manifest, status):
    source_root, source_manifest, output, manifest = map(lambda p: Path(os.path.abspath(p)),
                                                        (source_root, source_manifest, output, manifest))
    if output.exists() or manifest.exists():
        raise FileExistsError("Use a fresh release directory and manifest")
    if output.is_relative_to(source_root) or manifest.is_relative_to(output):
        raise ValueError("Keep releases separate and the manifest outside the served folder")
    snapshot = Snapshot(source_root, source_manifest)
    try:
        old = read(source_manifest)
        media = [row for row in old["files"] if row["url"] != "/pilot_preview.html"]
        if not media or any(not row["url"].endswith(".mp4") for row in media):
            raise ValueError("Only the existing HTML and MP4 snapshot can be refreshed")
        page_asset = snapshot.assets["/pilot_preview.html"]
        content = os.pread(page_asset.fd, page_asset.size, 0).decode("utf-8")
        if BEGIN in content:
            if content.count(BEGIN) != 1 or content.count(END) != 1:
                raise ValueError("Ambiguous progress section")
            content = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), "", content, flags=re.S)
        if content.count("<main>") != 1:
            raise ValueError("Expected one gallery main element")
        content = content.replace("<main>", "<main>" + overview(status), 1)
        content = content.replace("<h1>PersonaRobotBench 视频预览</h1>", "<h2>原 10 条 pilot 视频</h2>")
        content = content.replace("<title>PersonaRobotBench 视频预览</title>", "<title>PersonaRobotBench · 数据进度与视频预览</title>")
        parser = MediaLinks()
        parser.feed(content)
        if parser.videos != {r["url"].lstrip("/") for r in media}:
            raise ValueError("Progress update must preserve the exact existing video set")
        output.mkdir(parents=True)
        # Copy from the already-verified descriptors; no neighboring private
        # files or newly supplied paths are opened. Never mutate the old release.
        for row in media:
            asset = snapshot.assets[row["url"]]
            target = output / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                offset = 0
                while chunk := os.pread(asset.fd, 1024 * 1024, offset):
                    stream.write(chunk)
                    offset += len(chunk)
            if sha(target) != row["sha256"]:
                raise ValueError("Media changed during the snapshot update")
        page = output / "pilot_preview.html"
        page.write_text(content, encoding="utf-8")
        page_row = dict(url="/pilot_preview.html", path=page.name, sha256=sha(page), bytes=page.stat().st_size)
        document = dict(format=old["format"], files=[page_row, *media])
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x") as stream:
            json.dump(document, stream, indent=2)
            stream.write("\n")
        verified = Snapshot(output, manifest)
        verified.close()
        return dict(status="BUILT", public_root=str(output), manifest=str(manifest),
                    page_sha256=page_row["sha256"], videos=len(media), files=len(document["files"]),
                    media_allowlist_and_hashes_unchanged=True, progress=status)
    finally:
        snapshot.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = refresh(args.source_root, args.source_manifest, args.output, args.manifest, collect_status())
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
