#!/usr/bin/env python3
"""Append reviewed scene MP4s/PNGs to a verified public snapshot; never deploy it.

Catalog format (all paths are explicit; no directory discovery):
{
  "schema_version": 1, "reviewed_for_publication": true,
  "title": "Scene demonstrations", "description": "...",
  "samples": [{
    "dataset": "actionsense", "sample_id": "...", "user_id": "S00",
    "environment_kind": "authored_test_environment", "status": "PARTIAL",
    "primary_metric_status": "NOT_EVALUATED", "limitations": ["..."],
    "user_info": {"released_subject_id": "S00"},
    "publication_scope": "licensed_derived_render",
    "attribution": {"source_name": "ActionSense", "source_url": "https://...",
      "license": "CC BY-NC-SA 4.0", "license_url": "https://...", "changes": "..."},
    "media": [{"label": "Scene replay", "source_file": "/real/absolute/file.mp4",
      "public_path": "scenes/actionsense/replay.mp4", "sha256": "...", "bytes": 123}]
  }]
}

For restricted datasets, use publication_scope="metadata_only", media=[], and
private_preview_url="https://papermachine.zhanghaichao.xyz/proxy/8765/...html".
Only an authenticated-preview link and reviewed metadata are shown; no media is
copied. Optional user_info is a bounded dictionary of reviewed released fields.
Set section_id="motion-scenes", "source-scenes" or "humanoid-scenes" to append an independently
identified section while preserving earlier sections. Other section IDs are
rejected. source_visible_predicted_surface identifies partial model-predicted
geometry from the original image, not a measured or complete source room.
Only ActionSense has a reviewed public source-textured render scope here;
other source-surface cards must remain metadata/status-only until separately
reviewed. Optional environment_attribution uses the same fields as attribution
and credits an independently sourced room separately from the action dataset.

The review flag is an explicit publication decision, not a license grant. Review
dataset/model terms separately. Source-bearing human archives, model assets and
private catalogs are outside this builder's scope. A matching .png source and
public_path renders an image with its label as alt text. MP4 headers, static PNG
structure and hashes are checked here; actual decoding and visual review must
precede publication. SVG, arbitrary HTML media and animation are not supported.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re
import stat
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve_public_preview import Snapshot, canonical_url, open_without_symlinks, verify_png_fd

BEGIN = "<!-- scene-demos:start -->"
END = "<!-- scene-demos:end -->"
SECTION_IDS = {"scene-demos", "motion-scenes", "source-scenes", "humanoid-scenes"}
KINDS = {
    "reconstructed_source_scene": "原始观测场景重建（完成状态见下）",
    "authored_test_environment": "人工搭建的测试环境（不是原场景重建）",
    "official_reference": "官方参考场景",
    "reference_scene_composition": "参考房间中的动作合成（非数据集原场景）",
    "source_visible_predicted_surface": "原视频可见表面的单目预测（局部几何，非完整房间）",
    "source_visible_plus_authored_completion": "原视频可见表面 + 推测遮挡补全（补全部分非实测，非完整房间）",
    "motion_diagnostic_only": "仅动作诊断（没有原场景重建）",
}
SCOPES = {"robot_only_render", "licensed_derived_render", "official_reference_render", "metadata_only", "status_only"}
STATUSES = {"PASS", "PARTIAL", "FAIL", "NOT_APPLICABLE", "NOT_EVALUATED", "NOT_ATTEMPTED"}


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing nonempty text: {name}")
    return value


def _https(value):
    value = _text(value, "attribution URL")
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password
            or any(ord(c) < 33 for c in value)):
        raise ValueError("Attribution links must be HTTPS URLs without credentials")
    return value


def _private_preview(value):
    value = _https(value)
    parsed = urlsplit(value)
    if (parsed.netloc != "papermachine.zhanghaichao.xyz"
            or not parsed.path.startswith("/proxy/8765/")
            or not canonical_url(parsed.path) or not parsed.path.endswith(".html")):
        raise ValueError("Private previews must use the authenticated PaperMachine HTML route")
    return value


def _user_info_text(value):
    if not isinstance(value, dict):
        raise ValueError("user_info must be a dictionary of reviewed released fields")
    try:
        result = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("user_info must contain finite JSON values") from exc
    if len(result.encode("utf-8")) > 4096:
        raise ValueError("user_info exceeds the 4096-byte display limit")
    return result


def section_id(catalog):
    selected = catalog.get("section_id", "scene-demos")
    if not isinstance(selected, str) or selected not in SECTION_IDS:
        raise ValueError("section_id must be scene-demos, motion-scenes, source-scenes or humanoid-scenes")
    return selected


def source_surface_note(catalog, entries):
    if (section_id(catalog) != "source-scenes"
            and not any(row["environment_kind"] == "source_visible_predicted_surface" for row in entries)):
        return ""
    return ('<p class="scene-source-boundary">本区只记录对应原视频的场景输入与重建进度。'
            '单目预测仅恢复可见局部表面；遮挡和视野外区域保持缺失，深度与相机参数未经实测校准。'
            '此前的 NVIDIA 参考办公室仅用于兼容性演示，不能作为数据集原场景重建完成的证据。'
            '动作回放不代表接触、碰撞、完整场景恢复或个性化任务成功。</p>')


def _validate_attribution(attribution):
    if not isinstance(attribution, dict):
        raise ValueError("Source attribution and license are required")
    for key in ("source_name", "license", "changes"):
        _text(attribution.get(key), "attribution." + key)
    for key in ("source_url", "license_url"):
        _https(attribution.get(key))


def environment_attribution_html(attribution):
    if attribution is None:
        return ""
    return (f'<p class="scene-environment-source">环境来源：<a href="{escape(attribution["source_url"], quote=True)}" rel="noreferrer">'
            f'{escape(attribution["source_name"])}</a> · '
            f'<a href="{escape(attribution["license_url"], quote=True)}" rel="noreferrer">{escape(attribution["license"])}</a><br>'
            f'环境处理说明：{escape(attribution["changes"])}</p>')


def validate_catalog(catalog):
    if (not isinstance(catalog, dict) or type(catalog.get("schema_version")) is not int
            or catalog["schema_version"] != 1 or catalog.get("reviewed_for_publication") is not True):
        raise ValueError("A versioned catalog explicitly reviewed for publication is required")
    _text(catalog.get("title"), "title")
    _text(catalog.get("description"), "description")
    selected = section_id(catalog)
    samples = catalog.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Catalog needs explicitly selected samples")
    datasets, paths = set(), set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Invalid sample")
        dataset = _text(sample.get("dataset"), "dataset")
        _text(sample.get("sample_id"), "sample_id")
        if dataset in datasets:
            raise ValueError("Select at most one scene sample per dataset")
        datasets.add(dataset)
        if sample.get("user_id") is not None:
            _text(sample["user_id"], "user_id")
        if sample.get("environment_kind") not in KINDS:
            raise ValueError("Unknown environment kind")
        if sample.get("publication_scope") not in SCOPES:
            raise ValueError("Only explicitly reviewed rendered output scopes are supported")
        if (selected == "source-scenes" and sample["environment_kind"] not in
                {"source_visible_predicted_surface", "reconstructed_source_scene"}):
            raise ValueError("Source-scene sections cannot substitute authored or reference environments")
        # Existing signing publication decisions cover robot-only results, not
        # source-background pixels. Never carry that decision across scopes.
        if ((sample["environment_kind"] in {"source_visible_predicted_surface", "source_visible_plus_authored_completion"}
                or selected == "source-scenes")
                and sample["publication_scope"] not in {"metadata_only", "status_only"}
                and (dataset != "actionsense" or sample["publication_scope"] != "licensed_derived_render")):
            raise ValueError("Source-textured public renders are currently reviewed only for licensed ActionSense derivatives")
        if "user_info" in sample:
            _user_info_text(sample["user_info"])
        if sample.get("status") not in STATUSES:
            raise ValueError("Unknown scene status")
        # A visual scene demo is not a validated personalized task-success trial.
        if sample.get("primary_metric_status") != "NOT_EVALUATED":
            raise ValueError("Scene demonstrations cannot assert personalized task success")
        limitations = sample.get("limitations")
        if not isinstance(limitations, list) or not limitations:
            raise ValueError("Every sample must declare its actual limitations")
        for value in limitations:
            _text(value, "limitation")
        _validate_attribution(sample.get("attribution"))
        if "environment_attribution" in sample:
            _validate_attribution(sample["environment_attribution"])
        media = sample.get("media")
        if sample["publication_scope"] in {"metadata_only", "status_only"}:
            if not isinstance(media, list) or media:
                raise ValueError("Metadata-only cards cannot include public media")
            _private_preview(sample.get("private_preview_url"))
            if sample["publication_scope"] == "status_only" and sample["status"] not in {"FAIL", "PARTIAL", "NOT_ATTEMPTED"}:
                raise ValueError("Status-only cards cannot claim a successful scene")
        elif not isinstance(media, list) or not media:
            raise ValueError("Every selected sample needs explicitly reviewed MP4 or PNG media")
        for asset in media:
            if not isinstance(asset, dict):
                raise ValueError("Invalid media entry")
            _text(asset.get("label"), "media label")
            relative = asset.get("public_path")
            if (not isinstance(relative, str) or not relative.startswith("scenes/")
                    or not canonical_url("/" + relative) or Path(relative).suffix not in {".mp4", ".png"}
                    or any(p.startswith(".") for p in relative.split("/"))):
                raise ValueError("New public paths must be canonical scenes/...mp4 or ...png paths")
            if relative in paths:
                raise ValueError("Duplicate public media path")
            paths.add(relative)
            source = asset.get("source_file")
            if (not isinstance(source, str) or not Path(source).is_absolute()
                    or os.path.normpath(source) != source or Path(source).suffix != Path(relative).suffix):
                raise ValueError("Source media paths must be real absolute paths with matching MP4/PNG suffixes")
            if (not isinstance(asset.get("sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]) is None
                    or type(asset.get("bytes")) is not int or asset["bytes"] < 12):
                raise ValueError("Every reviewed media file needs a valid expected SHA-256 and byte count")


def _digest_fd(fd):
    digest, offset = hashlib.sha256(), 0
    while block := os.pread(fd, 1024 * 1024, offset):
        digest.update(block)
        offset += len(block)
    return digest.hexdigest(), offset


def _copy_fd(fd, target, expected_hash, expected_size):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, offset = hashlib.sha256(), 0
    with target.open("xb") as stream:
        while block := os.pread(fd, 1024 * 1024, offset):
            stream.write(block)
            digest.update(block)
            offset += len(block)
    if offset != expected_size or digest.hexdigest() != expected_hash:
        raise ValueError("Source changed after review or during snapshot construction")


def scene_section(catalog):
    selected = section_id(catalog)
    begin, end = f"<!-- {selected}:start -->", f"<!-- {selected}:end -->"
    cards = []
    for sample in catalog["samples"]:
        attribution = sample["attribution"]
        videos = "".join(
            f'<figure><figcaption>{escape(asset["label"])}</figcaption>'
            + (f'<img loading="lazy" src="{escape(asset["public_path"], quote=True)}" alt="{escape(asset["label"], quote=True)}">'
               f'<a href="{escape(asset["public_path"], quote=True)}">单独打开图片</a></figure>'
               if Path(asset["public_path"]).suffix == ".png" else
               f'<video controls playsinline preload="none" src="{escape(asset["public_path"], quote=True)}"></video>'
               f'<a href="{escape(asset["public_path"], quote=True)}">单独打开视频</a></figure>')
            for asset in sample["media"])
        if sample["publication_scope"] == "metadata_only":
            videos = ('<p class="scene-restricted">许可范围受限：本公开页仅展示元信息，'
                      '视频和派生资产保留在登录后的目录，不在本站公开提供。</p>'
                      f'<p><a href="{escape(sample["private_preview_url"], quote=True)}" rel="noreferrer">登录查看 ↗</a></p>')
        elif sample["publication_scope"] == "status_only":
            videos = ('<p class="scene-restricted">本例尚无通过验证的完整场景视频；下方记录实际失败或未完成阶段。</p>'
                      f'<p><a href="{escape(sample["private_preview_url"], quote=True)}" rel="noreferrer">登录查看原始输入与诊断 ↗</a></p>')
        user_info = ("<details><summary>已发布的用户信息 / conditioning</summary><pre>"
                     + escape(_user_info_text(sample["user_info"])) + "</pre></details>"
                     if "user_info" in sample else "")
        limitations = "".join(f"<li>{escape(value)}</li>" for value in sample["limitations"])
        user = sample.get("user_id")
        # Existing free-text dataset labels remain supported. Canonical slugs
        # additionally get stable, section-specific links without using raw HTML.
        card_id = (f' id="{selected}-{sample["dataset"]}"'
                   if re.fullmatch(r"[a-z0-9_]+", sample["dataset"]) else "")
        cards.append(f'''<article class="scene-card"{card_id}><h3>{escape(sample['dataset'])}</h3>
<p>Sample：<code>{escape(sample['sample_id'])}</code> · User：<code>{escape(user) if user is not None else '未提供'}</code></p>
<p><b>{escape(KINDS[sample['environment_kind']])}</b></p>
<p>场景加载 / 回放状态：{escape(sample['status'])} · personalized goal-state task success：NOT_EVALUATED</p>
{videos}{user_info}<ul>{limitations}</ul><p class="scene-source">来源：<a href="{escape(attribution['source_url'], quote=True)}" rel="noreferrer">{escape(attribution['source_name'])}</a> ·
<a href="{escape(attribution['license_url'], quote=True)}" rel="noreferrer">{escape(attribution['license'])}</a><br>
修改说明：{escape(attribution['changes'])}</p>{environment_attribution_html(sample.get('environment_attribution'))}</article>''')
    composition_note = ('<p>参考房间与动作来自不同来源。合成只展示动作在参考环境中的位置和运动，'
                        '不表示恢复了数据集原房间，也不表示已验证接触、碰撞或任务完成。</p>'
                        if any(sample["environment_kind"] == "reference_scene_composition" for sample in catalog["samples"]) else "")
    # Long pinned revision hashes must wrap on mobile. Scope this extra style
    # to the new section so the existing rendered page remains unchanged.
    environment_style = (f'<style>#{selected} .scene-environment-source{{font-size:13px;'
                         'color:#586577;overflow-wrap:anywhere}</style>'
                         if any(sample.get("environment_attribution") for sample in catalog["samples"]) else "")
    image_style = (f'<style>#{selected} .scene-card img{{display:block;width:100%;'
                   'height:auto;margin:8px 0}</style>'
                   if any(Path(asset["public_path"]).suffix == ".png"
                          for sample in catalog["samples"] for asset in sample["media"]) else "")
    return begin + '''
<style>.scene-demos{margin:40px 0;line-height:1.65}.scene-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:20px}.scene-card{padding:18px;border:1px solid #d8dfe8;border-radius:12px;background:#fff}.scene-card figure{margin:16px 0}.scene-card video{display:block;width:100%;height:auto;margin:8px 0;background:#111}.scene-card code{overflow-wrap:anywhere}.scene-card pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.scene-source{font-size:13px;color:#586577}.scene-restricted{padding:10px;background:#fff3de}</style>
<section class="scene-demos" id="''' + selected + '''"><h2>''' + escape(catalog["title"]) + "</h2><p>" + escape(catalog["description"]) + '''</p>
<p>每个数据集展示一条选定样本。场景演示单独记录，不改变上方历史数据／回放计数；人工测试环境不等于原视频场景重建，播放完成不等于个性化任务成功。</p>
''' + image_style + environment_style + composition_note + source_surface_note(catalog, catalog["samples"]) + '''<div class="scene-grid">''' + "".join(cards) + "</div></section>\n" + end


def build(source_root, source_manifest, catalog, output, manifest):
    validate_catalog(catalog)
    source_root, source_manifest, output, manifest = map(
        lambda path: Path(os.path.abspath(path)), (source_root, source_manifest, output, manifest))
    if output.exists() or output.is_symlink() or manifest.exists() or manifest.is_symlink():
        raise FileExistsError("Use a fresh release directory and external manifest")
    if (output.is_relative_to(source_root) or source_root.is_relative_to(output)
            or manifest.is_relative_to(output) or source_manifest.is_relative_to(output)):
        raise ValueError("Keep old/new releases separate and all manifests outside the new release")
    if output != output.resolve() or manifest != manifest.resolve():
        raise ValueError("Release and manifest destinations must not traverse symlinks")
    with ExitStack() as stack:
        snapshot = Snapshot(source_root, source_manifest)
        stack.callback(snapshot.close)
        # Retain the exact old URL/path mapping. Cross-check a fresh manifest
        # read against both verified descriptors and each named regular file.
        with os.fdopen(open_without_symlinks(source_manifest), "r") as stream:
            old_document = json.load(stream)
        old_rows = old_document["files"]
        if (len(old_rows) != len(snapshot.assets)
                or {row["url"] for row in old_rows} != set(snapshot.assets)):
            raise ValueError("Existing manifest changed after validation")
        for row in old_rows:
            asset = snapshot.assets[row["url"]]
            if (row["sha256"], row["bytes"]) != (asset.sha256, asset.size):
                raise ValueError("Existing manifest changed after validation")
            if (not isinstance(row["path"], str) or not canonical_url("/" + row["path"])
                    or Path(row["path"]).suffix != Path(row["url"]).suffix):
                raise ValueError("Existing manifest path changed after validation")
            fd = open_without_symlinks(source_root / row["path"])
            try:
                current, verified = os.fstat(fd), os.fstat(asset.fd)
                if (current.st_dev, current.st_ino) != (verified.st_dev, verified.st_ino):
                    raise ValueError("Existing asset path changed after validation")
            finally:
                os.close(fd)
        page_path = next(row["path"] for row in old_rows if row["url"] == "/pilot_preview.html")
        page_asset = snapshot.assets["/pilot_preview.html"]
        original = os.pread(page_asset.fd, page_asset.size, 0)
        if len(original) != page_asset.size or hashlib.sha256(original).hexdigest() != page_asset.sha256:
            raise ValueError("Existing HTML changed after snapshot validation")
        original.decode("utf-8")
        selected = section_id(catalog)
        markers = (f"<!-- {selected}:start -->", f"<!-- {selected}:end -->")
        if (any(marker.encode() in original for marker in markers)
                or re.search(rb'\bid\s*=\s*([\"\'])' + selected.encode() + rb'\1', original)):
            raise ValueError("Scene section already exists; do not append duplicate sections")
        closing = next((tag for tag in (b"</body>", b"</main>", b"</html>") if original.count(tag) == 1), None)
        if closing is None:
            raise ValueError("Expected an unambiguous HTML closing element")
        section = scene_section(catalog).encode("utf-8")
        position = original.index(closing)
        content = original[:position] + section + original[position:]
        new_assets = []
        for sample in catalog["samples"]:
            for entry in sample["media"]:
                url = "/" + entry["public_path"]
                if url in snapshot.assets or any(entry["public_path"] == row["path"] for row in old_rows):
                    raise ValueError("New media must not replace any existing asset")
                fd = open_without_symlinks(Path(entry["source_file"]))
                stack.callback(os.close, fd)
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size != entry["bytes"]:
                    raise ValueError("Reviewed source must be a regular file of the expected size")
                if Path(entry["public_path"]).suffix == ".png":
                    verify_png_fd(fd, info.st_size)
                elif os.pread(fd, 8, 0)[4:8] != b"ftyp":
                    raise ValueError("Source is not an MP4 with an ISO media file-type header")
                if _digest_fd(fd) != (entry["sha256"], entry["bytes"]):
                    raise ValueError("Reviewed source hash does not match")
                new_assets.append((fd, dict(url=url, path=entry["public_path"], sha256=entry["sha256"], bytes=entry["bytes"])))
        output.mkdir(parents=True)
        copied = set()
        for row in old_rows:
            if row["url"] != "/pilot_preview.html":
                if row["path"] == page_path:
                    raise ValueError("The page must not share its file with another public URL")
                if row["path"] in copied:
                    continue
                _copy_fd(snapshot.assets[row["url"]].fd, output / row["path"], row["sha256"], row["bytes"])
                copied.add(row["path"])
        for fd, row in new_assets:
            _copy_fd(fd, output / row["path"], row["sha256"], row["bytes"])
        (output / page_path).parent.mkdir(parents=True, exist_ok=True)
        with (output / page_path).open("xb") as stream:
            stream.write(content)
        page_row = dict(url="/pilot_preview.html", path=page_path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))
        rows = [page_row, *(row for row in old_rows if row["url"] != page_row["url"]), *(row for _, row in new_assets)]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x") as stream:
            json.dump(dict(format="persona_robot_bench.public_gallery.v1", files=rows), stream, indent=2)
            stream.write("\n")
        verification = Snapshot(output, manifest)
        verification.close()
        return dict(status="BUILT_NOT_DEPLOYED", public_root=str(output), manifest=str(manifest), section_id=selected,
                    original_page_sha256=page_asset.sha256, page_sha256=page_row["sha256"],
                    existing_media_unchanged=True, existing_html_preserved_outside_scene_section=True,
                    scene_samples=len(catalog["samples"]),
                    added_videos=sum(row["path"].endswith(".mp4") for _, row in new_assets),
                    added_images=sum(row["path"].endswith(".png") for _, row in new_assets),
                    metadata_only_samples=sum(s["publication_scope"] == "metadata_only" for s in catalog["samples"]),
                    files=len(rows), bytes=sum(row["bytes"] for row in rows),
                    video_decoding_and_visual_review="REQUIRED_SEPARATELY",
                    primary_metric_status="NOT_EVALUATED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("source-root", "source-manifest", "catalog", "output", "manifest", "report"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    report = build(args.source_root, args.source_manifest, catalog, args.output, args.manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
