"""Build an offline gallery from verified Isaac Sim capture artifacts.

This module never launches a simulator or judges scene quality. Pillow is
optional; the HTML gallery remains usable without it.
"""

from collections import defaultdict
import hashlib
from html import escape
from pathlib import Path
import re
import textwrap
from urllib.parse import quote


def _digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _sort_key(job):
    layout = str(job.get("layout", ""))
    camera = str(job.get("camera_name", ""))
    return (
        int(job.get("task_id", 0)), str(job.get("folder", "")),
        (layout != "initial", layout), (camera != "overview", camera),
    )


def _task_label(job):
    return f"Task {job.get('task_id', '?')} · {job.get('title') or job.get('folder', '')}"


def _capture_label(job):
    layout = "Initial" if job.get("layout") == "initial" else f"Persona {job.get('layout', '?')}"
    camera = {"overview": "Overview", "topdown": "TopDown"}.get(
        job.get("camera_name"), job.get("camera_name", "Camera")
    )
    return f"{layout} · {camera}"


def _review_summary(jobs):
    reviewed = sum(job.get("visual_review_status") == "reviewed" for job in jobs)
    if jobs and reviewed == len(jobs):
        return "Static visual review complete · see recorded findings"
    return f"Static visual review pending · {reviewed}/{len(jobs)} views reviewed"


def _verified_jobs(manifest, root, warnings, image_module=None):
    jobs = []
    for original in sorted(manifest.get("jobs", []), key=_sort_key):
        job = dict(original)
        job["display_status"] = job.get("status", "pending")
        job["verified_image"] = None
        if job["display_status"] == "captured":
            try:
                relative = Path(str(job.get("image", "")))
                path = (root / relative).resolve()
                if relative.is_absolute() or not path.is_relative_to(root):
                    raise ValueError("Image path is outside the capture output directory.")
                if not path.is_file():
                    raise ValueError("Captured image file is missing.")
                expected = str(job.get("image_sha256", "")).lower()
                if not re.fullmatch(r"[0-9a-f]{64}", expected):
                    raise ValueError("Captured image has no valid SHA-256 record.")
                if _digest(path) != expected:
                    raise ValueError("Image SHA-256 does not match the capture record.")
                if image_module is not None:
                    with image_module.open(path) as opened:
                        opened.load()
                job["verified_image"] = path
                job["image_url"] = quote(relative.as_posix(), safe="/")
            except (OSError, ValueError) as error:
                job["display_status"] = "invalid"
                job["error"] = str(error)
                warnings.append(f"{job.get('id', 'capture')}: {error}")
        jobs.append(job)
    return jobs


def _font(image_font, size):
    try:
        return image_font.truetype("DejaVuSans.ttf", size)
    except OSError:
        return image_font.load_default()


def _thumbnail(image_module, canvas, path, bounds):
    x, y, width, height = bounds
    with image_module.open(path) as opened:
        thumbnail = opened.convert("RGB")
    thumbnail.thumbnail((width, height), image_module.Resampling.LANCZOS)
    canvas.paste(thumbnail, (x + (width - thumbnail.width) // 2, y + (height - thumbnail.height) // 2))


def _write_sheets(groups, root, modules, warnings):
    image_module, image_draw, image_font = modules
    title_font, label_font, small_font = (_font(image_font, size) for size in (23, 17, 14))
    sheets, overview_pages = [], []
    cell_width, image_height, label_height = 400, 250, 42
    margin, gutter, row_label_width = 20, 12, 96

    for (task_id, folder), jobs in groups.items():
        if not any(job["verified_image"] is not None for job in jobs):
            continue
        layouts = sorted({job.get("layout", "") for job in jobs}, key=lambda value: (value != "initial", value))
        cameras = sorted({job.get("camera_name", "") for job in jobs}, key=lambda value: (value != "overview", value))
        by_cell = {(job.get("layout"), job.get("camera_name")): job for job in jobs}
        width = margin * 2 + row_label_width + len(layouts) * (cell_width + gutter) - gutter
        height = 112 + len(cameras) * (image_height + label_height + gutter) + margin
        sheet = image_module.new("RGB", (width, height), "#f3f5f7")
        draw = image_draw.Draw(sheet)
        draw.text((margin, 15), _task_label(jobs[0]), fill="#17212b", font=title_font)
        draw.text((margin, 48), _review_summary(jobs), fill="#754c00", font=label_font)
        for column, layout in enumerate(layouts):
            label = "Initial" if layout == "initial" else f"Persona {layout}"
            draw.text((margin + row_label_width + column * (cell_width + gutter), 83), label, fill="#17212b", font=label_font)
        for row, camera in enumerate(cameras):
            y = 112 + row * (image_height + label_height + gutter)
            draw.text((margin, y + 12), "TopDown" if camera == "topdown" else camera.title(), fill="#17212b", font=small_font)
            for column, layout in enumerate(layouts):
                x = margin + row_label_width + column * (cell_width + gutter)
                draw.rectangle((x, y, x + cell_width - 1, y + image_height - 1), fill="#e1e5e9")
                job = by_cell.get((layout, camera))
                if job and job["verified_image"] is not None:
                    _thumbnail(image_module, sheet, job["verified_image"], (x, y, cell_width, image_height))
                    label = "Capture file and SHA-256 verified"
                else:
                    state = job["display_status"] if job else "not requested"
                    draw.text((x + 14, y + 18), "No verified capture", fill="#7b3030", font=label_font)
                    draw.text((x + 14, y + 48), state, fill="#7b3030", font=small_font)
                    label = "See gallery.html for capture status and errors"
                draw.text((x, y + image_height + 7), label, fill="#425466", font=small_font)
        safe_folder = re.sub(r"[^A-Za-z0-9_-]", "_", str(folder))
        relative = f"contact_sheets/{int(task_id):04d}_{safe_folder}.png"
        destination = root / relative
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(destination)
            sheets.append(relative)
        except OSError as error:
            warnings.append(f"Could not write {relative}: {error}")

    initial = [job for jobs in groups.values() for job in jobs
               if job.get("layout") == "initial" and job.get("camera_name") == "overview"
               and job["verified_image"] is not None]
    for offset in range(0, len(initial), 6):
        page = image_module.new("RGB", (margin * 2 + cell_width * 2 + gutter, 88 + (image_height + 68 + gutter) * 3), "#f3f5f7")
        draw = image_draw.Draw(page)
        draw.text((margin, 15), "Initial scenes · Overview", fill="#17212b", font=title_font)
        draw.text((margin, 48), _review_summary(initial[offset:offset + 6]), fill="#754c00", font=label_font)
        for index, job in enumerate(initial[offset:offset + 6]):
            x = margin + (index % 2) * (cell_width + gutter)
            y = 88 + (index // 2) * (image_height + 68 + gutter)
            draw.rectangle((x, y, x + cell_width - 1, y + image_height - 1), fill="#e1e5e9")
            _thumbnail(image_module, page, job["verified_image"], (x, y, cell_width, image_height))
            lines = textwrap.wrap(_task_label(job), width=44)[:2]
            draw.multiline_text((x, y + image_height + 7), "\n".join(lines), fill="#17212b", font=label_font, spacing=3)
        relative = f"overview_{offset // 6 + 1:02d}.png"
        try:
            page.save(root / relative)
            overview_pages.append(relative)
        except OSError as error:
            warnings.append(f"Could not write {relative}: {error}")
    return sheets, overview_pages


def build_gallery(manifest, output_dir):
    """Write gallery.html and optional contact sheets; return relative artifact paths.

    A capture is displayed only when its status is ``captured`` and the image
    exists under ``output_dir`` with the SHA-256 recorded in the manifest. The
    supplied manifest is not modified. Contact sheets are omitted when there
    are no verified captures, including for a dry-run plan.
    """
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    warnings = []
    modules = None
    try:
        from PIL import Image, ImageDraw, ImageFont
        modules = (Image, ImageDraw, ImageFont)
    except ImportError:
        warnings.append("Pillow is unavailable; PNG contact sheets were skipped. HTML images remain available.")
    jobs = _verified_jobs(manifest, root, warnings, modules[0] if modules else None)
    groups = defaultdict(list)
    for job in jobs:
        groups[(job.get("task_id", 0), job.get("folder", ""))].append(job)
    sheets, pages = _write_sheets(groups, root, modules, warnings) if modules else ([], [])
    verified_count = sum(job["verified_image"] is not None for job in jobs)
    runtime = manifest.get("runtime") or {}
    version = runtime.get("version") or "not recorded"
    chunks = ["""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Isaac Sim document task captures</title><style>
body{margin:0;background:#f3f5f7;color:#17212b;font:16px/1.5 system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:24px}h1{margin-bottom:8px}h2{margin-top:36px}
a{color:#075c9a}nav{display:flex;gap:16px;flex-wrap:wrap}.notice{background:#fff2cd;padding:14px;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}
article{background:white;padding:14px;border:1px solid #d8dfe5;border-radius:6px}article h3{margin:0 0 8px}
img{display:block;width:100%;height:auto;background:#e1e5e9}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 monospace}
.meta{color:#425466;font-size:14px;overflow-wrap:anywhere}.bad{color:#862828}.status{font-weight:600}
</style></head><body><main><h1>Isaac Sim document task captures</h1>
"""]
    chunks.append(f'<p class="notice"><strong>{escape(_review_summary(jobs))}.</strong> '
                  'Static image inspection and file/hash checks do not establish physics validity or task execution success.</p>')
    chunks.append(f"<p>{verified_count} of {len(jobs)} requested views have verified capture files. "
                  f"Isaac Sim version: {escape(str(version))}. Run status: {escape(str(manifest.get('status', 'unknown')))}.</p>")
    if pages:
        chunks.append("<nav>" + "".join(f'<a href="{quote(path, safe="/")}">Initial overview page {index}</a>' for index, path in enumerate(pages, 1)) + "</nav>")
    sheet_by_task = {Path(path).stem: path for path in sheets}
    for (task_id, folder), task_jobs in groups.items():
        chunks.append(f"<section><h2>{escape(_task_label(task_jobs[0]))}</h2>")
        sheet_key = f"{int(task_id):04d}_{re.sub(r'[^A-Za-z0-9_-]', '_', str(folder))}"
        if sheet_key in sheet_by_task:
            chunks.append(f'<p><a href="{quote(sheet_by_task[sheet_key], safe="/")}">Open task contact sheet</a></p>')
        chunks.append('<div class="grid">')
        for job in task_jobs:
            chunks.append(f"<article><h3>{escape(_capture_label(job))}</h3>")
            if job["verified_image"] is not None:
                url = job["image_url"]
                alt = escape(f"{_task_label(job)} — {_capture_label(job)}", quote=True)
                review = "visually reviewed" if job.get("visual_review_status") == "reviewed" else "visual review pending"
                chunks.append(f'<a href="{url}"><img loading="lazy" src="{url}" alt="{alt}"></a>'
                              f'<p class="status">Captured · {review}</p><p><a href="{url}">Open full resolution</a></p>')
                if job.get("visual_review_notes"):
                    chunks.append(f'<p>{escape(str(job["visual_review_notes"]))}</p>')
            else:
                chunks.append(f'<p class="status bad">No verified capture: {escape(str(job["display_status"]))}</p>')
                if job.get("error"):
                    chunks.append(f'<pre class="bad">{escape(str(job["error"]))}</pre>')
            chunks.append(f'<p class="meta">Scene: {escape(str(job.get("scene", "")))}<br>'
                          f'Camera: {escape(str(job.get("camera", "")))}</p></article>')
        chunks.append("</div></section>")
    if warnings:
        chunks.append("<section><h2>Artifact warnings</h2><ul>" + "".join(f"<li>{escape(warning)}</li>" for warning in warnings) + "</ul></section>")
    chunks.append("</main></body></html>\n")
    (root / "gallery.html").write_text("\n".join(chunks), encoding="utf-8")
    return {"html": "gallery.html", "contact_sheets": sheets, "overview_pages": pages, "warnings": warnings}
