#!/usr/bin/env python3
"""Write an authenticated scene gallery from explicitly selected local files.

This script creates HTML only. It does not serve files, change authentication,
publish a public snapshot, discover neighboring media or generate fake results.
All media resolve underneath the real data root; links use /proxy/8765/.

Catalog example:
{
  "schema_version": 1, "title": "Scene pilot", "description": "...",
  "entries": [{
    "dataset": "arctic", "sample_id": "s01__box_grab_01", "user_id": "s01",
    "user_info": {"source_subject_id": "s01"},
    "environment_kind": "authored_test_environment",
    "statuses": {"source_input": "PASS", "scene_load": "PASS", "replay": "PARTIAL"},
    "primary_metric_status": "NOT_EVALUATED", "limitations": ["..."],
    "source_video": {"label": "Source RGB", "path": "pilot/.../source.mp4"},
    "renders": [{"label": "Scene replay", "path": "isaac/.../replay.mp4"}],
    "images": [{"label": "Rendered frame", "path": "isaac/.../frame.png"}]
  }]
}

source_video, renders, images and user_info are optional. Entries with no local
media are valid and show only their stated statuses/limitations. Paths can be
absolute or relative to data. A media entry may also supply sha256 and bytes;
when present those expectations must match the file. Only MP4 and PNG are linked.
environment_kind="reference_scene_composition" marks an action composed into an
unrelated reference room. Optional environment_attribution names that room's
source_name, source_url, license, license_url and changes separately from the
human demonstration. Use --output data/motion_scene_preview.html for a separate
private motion page; no existing page is touched unless named as the output.
For original-video partial predicted surfaces, use section_id="source-scenes",
environment_kind="source_visible_predicted_surface", optional dataset attribution
with the same fields as environment_attribution, and a separate output such as
data/source_scene_preview.html. Source texture does not grant public permission.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_scene_preview import (KINDS, STATUSES, _text, _user_info_text,
                                        _validate_attribution, environment_attribution_html, section_id,
                                        source_surface_note)

PREFIX = "/proxy/8765/"


def _asset(value, data_root, media_type):
    if not isinstance(value, dict):
        raise ValueError("Each media item must name its label and path")
    label = _text(value.get("label"), "media label")
    source = Path(_text(value.get("path"), "media path"))
    source = (source if source.is_absolute() else data_root / source).resolve(strict=True)
    if not source.is_relative_to(data_root) or not source.is_file():
        raise ValueError("Media must resolve to a regular file underneath the real data root")
    extension = ".mp4" if media_type == "video" else ".png"
    if source.suffix.lower() != extension:
        raise ValueError("Only MP4 videos and PNG screenshots are supported")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        header = stream.read(12)
        if (media_type == "video" and header[4:8] != b"ftyp"
                or media_type == "image" and header[:8] != b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Media header does not match its declared type")
        digest.update(header)
        size = len(header)
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    sha = digest.hexdigest()
    if "sha256" in value and value["sha256"] != sha:
        raise ValueError("Reviewed media SHA-256 does not match")
    if "bytes" in value and (type(value["bytes"]) is not int or value["bytes"] != size):
        raise ValueError("Reviewed media byte count does not match")
    relative = source.relative_to(data_root).as_posix()
    return dict(label=label, path=relative, url=PREFIX + quote(relative, safe="/"),
                kind=media_type, sha256=sha, bytes=size)


def prepare_catalog(catalog, data_root):
    if (not isinstance(catalog, dict) or type(catalog.get("schema_version")) is not int
            or catalog["schema_version"] != 1):
        raise ValueError("A versioned explicit scene catalog is required")
    _text(catalog.get("title"), "title")
    _text(catalog.get("description"), "description")
    selected = section_id(catalog)
    entries = catalog.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Catalog needs explicit entries")
    prepared, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid catalog entry")
        for name in ("dataset", "sample_id"):
            _text(entry.get(name), name)
        if entry["dataset"] in seen:
            raise ValueError("Select only one scene sample per dataset")
        seen.add(entry["dataset"])
        if entry.get("user_id") is not None:
            _text(entry["user_id"], "user_id")
        if "user_info" in entry:
            _user_info_text(entry["user_info"])
        if "environment_attribution" in entry:
            _validate_attribution(entry["environment_attribution"])
        if "attribution" in entry:
            _validate_attribution(entry["attribution"])
        if entry.get("environment_kind") not in KINDS:
            raise ValueError("Declare whether this is a reconstructed, authored or official environment")
        if (selected == "source-scenes" and entry["environment_kind"] not in
                {"source_visible_predicted_surface", "reconstructed_source_scene"}):
            raise ValueError("Source-scene sections cannot substitute authored or reference environments")
        statuses = entry.get("statuses")
        if not isinstance(statuses, dict) or not statuses:
            raise ValueError("Explicit stage statuses are required")
        for name, status in statuses.items():
            _text(name, "stage name")
            if status not in STATUSES:
                raise ValueError("Unknown pipeline stage status")
        if entry.get("primary_metric_status") != "NOT_EVALUATED":
            raise ValueError("A visual scene gallery cannot claim personalized task success")
        limitations = entry.get("limitations")
        if not isinstance(limitations, list) or not limitations:
            raise ValueError("Every entry must state its actual limitations")
        for limitation in limitations:
            _text(limitation, "limitation")
        result = dict(entry, source_video=None, renders=[], images=[])
        if entry.get("source_video") is not None:
            result["source_video"] = _asset(entry["source_video"], data_root, "video")
        for field, media_type in (("renders", "video"), ("images", "image")):
            values = entry.get(field, [])
            if not isinstance(values, list):
                raise ValueError(f"{field} must be an explicit media list")
            result[field] = [_asset(value, data_root, media_type) for value in values]
        prepared.append(result)
    return prepared


def _media(asset):
    url, label = escape(asset["url"], quote=True), escape(asset["label"])
    element = (f'<video controls playsinline preload="none" src="{url}"></video>' if asset["kind"] == "video"
               else f'<img loading="lazy" src="{url}" alt="{label}">')
    return f'<figure><figcaption>{label}</figcaption>{element}<a href="{url}">单独打开</a></figure>'


def _source_attribution(attribution):
    if attribution is None:
        return ""
    return (f'<p class="scene-environment-source">数据来源：<a href="{escape(attribution["source_url"], quote=True)}" rel="noreferrer">'
            f'{escape(attribution["source_name"])}</a> · '
            f'<a href="{escape(attribution["license_url"], quote=True)}" rel="noreferrer">{escape(attribution["license"])}</a><br>'
            f'处理说明：{escape(attribution["changes"])}</p>')


def render(catalog, entries):
    cards = []
    for entry in entries:
        user = escape(entry["user_id"]) if entry.get("user_id") is not None else "未提供"
        statuses = "".join(f"<tr><th>{escape(stage)}</th><td>{escape(status)}</td></tr>"
                           for stage, status in entry["statuses"].items())
        limitations = "".join(f"<li>{escape(value)}</li>" for value in entry["limitations"])
        user_info = ("<details><summary>已发布的用户信息 / conditioning</summary><pre>"
                     + escape(_user_info_text(entry["user_info"])) + "</pre></details>"
                     if "user_info" in entry else "<p>未提供额外的已核实用户属性；不作推断。</p>")
        source = ("<h4>原始视频</h4>" + _media(entry["source_video"])) if entry["source_video"] else ""
        results = "".join(_media(asset) for asset in [*entry["renders"], *entry["images"]])
        if results:
            results = "<h4>场景加载 / 回放展示</h4>" + results
        cards.append(f'''<article id="{escape(quote(entry['dataset'], safe=''), quote=True)}">
<h2>{escape(entry['dataset'])}</h2><p>Sample：<code>{escape(entry['sample_id'])}</code> · User：<code>{user}</code></p>
<p class="kind">{escape(KINDS[entry['environment_kind']])}</p>{user_info}
<h3>流水线状态（不是任务成功）</h3><table><tbody>{statuses}</tbody></table>
<p class="primary">personalized goal-state task success：NOT_EVALUATED</p>
<ul>{limitations}</ul>{source}{results}{_source_attribution(entry.get('attribution'))}{environment_attribution_html(entry.get('environment_attribution'))}</article>''')
    navigation = "".join(f'<a href="#{escape(quote(entry["dataset"], safe=""), quote=True)}">{escape(entry["dataset"])}</a>'
                         for entry in entries)
    environment_style = ('<style>.scene-environment-source{font-size:13px;color:#586577;overflow-wrap:anywhere}</style>'
                         if any(entry.get('environment_attribution') or entry.get('attribution') for entry in entries) else '')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow,noarchive"><title>{escape(catalog['title'])}</title>
<style>body{{margin:0;background:#f4f6fa;color:#202a3b;font-family:system-ui,sans-serif;line-height:1.65}}main{{max-width:1200px;margin:auto;padding:24px}}h1{{font-size:30px}}nav{{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}}a{{color:#2456a6}}.notice,.primary{{background:#fff3de;border-left:3px solid #b27722;padding:12px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:20px}}article{{min-width:0;background:white;border:1px solid #d8dfe8;border-radius:12px;padding:18px}}.kind{{font-weight:600;color:#23685f}}figure{{margin:16px 0}}figcaption{{font-weight:600}}video,img{{display:block;width:100%;height:auto;margin:8px 0;background:#111}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}code{{overflow-wrap:anywhere}}table{{width:100%;border-collapse:collapse}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #d8dfe8;overflow-wrap:anywhere}}.account{{font-size:13px;color:#586577}}@media(max-width:500px){{main{{padding:14px}}article{{padding:14px}}h1{{font-size:25px}}}}</style>{environment_style}</head>
<body><main><p class="account">已登录私有预览 | 限研究账户 | 真实重建/人工环境分别标记</p><h1>{escape(catalog['title'])}</h1>
<p>{escape(catalog['description'])}</p><p class="notice">本页属于已有 PaperMachine 登录入口。原始数据和受限派生文件仅供授权研究账户查看，未加入免登录公开站点。人工搭建的测试环境不是对原始场景的完整重建；技术加载／回放通过也不代表任务成功。</p>
<p><a href="{PREFIX}pilot100_preview.html">完整样本目录与用户信息</a> · <a href="{PREFIX}pilot_preview.html">原 pilot 展示</a></p>
{source_surface_note(catalog, entries)}<nav>{navigation}</nav><div class="grid">{''.join(cards)}</div></main></body></html>'''


def build(data_root, catalog, output):
    data_root = Path(data_root).resolve(strict=True)
    if not data_root.is_dir():
        raise ValueError("The data root must be a directory")
    output = Path(output).resolve()
    if not output.is_relative_to(data_root) or output.suffix.lower() != ".html":
        raise ValueError("Private HTML output must stay underneath the real data root")
    entries = prepare_catalog(catalog, data_root)
    content = render(catalog, entries).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".scene-preview-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    evidence = []
    for entry in entries:
        assets = ([entry["source_video"]] if entry["source_video"] else []) + entry["renders"] + entry["images"]
        evidence.append({key: entry[key] for key in ("dataset", "sample_id", "user_id", "environment_kind", "statuses") if key in entry}
                        | {"files": assets, "primary_metric_status": "NOT_EVALUATED"})
    return dict(status="BUILT_PRIVATE_HTML", output=str(output), samples=len(entries), section_id=section_id(catalog),
                page_sha256=hashlib.sha256(content).hexdigest(), bytes=len(content),
                datasets=evidence, public_deployment_changed=False,
                server_or_authentication_changed=False,
                video_decoding_and_visual_review="REQUIRED_SEPARATELY")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data/scene_pilot_preview.html")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/private_scene_preview.json")
    args = parser.parse_args()
    report = build(args.data_root, json.loads(args.catalog.read_text()), args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "datasets"}, indent=2))


if __name__ == "__main__":
    main()
