"""Link published task previews without rendering or changing capture evidence."""
from pathlib import Path
import json
import os
import re
from scripts.background_paths import background_directory
from scripts.task_registry import ALL_TASKS
from home_backgrounds.task_scope import BACKGROUND_EXCLUSIONS


START = "<!-- task-previews:start -->"
END = "<!-- task-previews:end -->"
_MANAGED_BLOCK = re.compile(r"(?m)^" + re.escape(START) + r"\n.*?^" + re.escape(END) + r"\n?(?:[ \t]*\n)*", re.DOTALL)
HOME_START = "<!-- furnished-preview:start -->"
HOME_END = "<!-- furnished-preview:end -->"
_HOME_BLOCK = re.compile(r"(?m)^" + re.escape(HOME_START) + r"\n.*?^" + re.escape(HOME_END) + r"\n?(?:[ \t]*\n)*", re.DOTALL)


def _furnished_capture_predates_task(task_root, furnished_manifest):
    """Compare recorded source identities; leave capture verification to the publisher."""
    current = Path(task_root) / "previews/usd_capture_manifest.json"
    if not current.is_file():
        return False
    latest = json.loads(current.read_text()).get("captures", {})
    recorded = json.loads(furnished_manifest.read_text()).get("images", [])
    for image in recorded:
        if image.get("folder") != Path(task_root).name:
            continue
        newer = latest.get(image.get("layout"), {}).get("source_layer_hashes", {})
        if any(path in newer and newer[path] != sha for path, sha in image.get("source_layer_hashes", {}).items()):
            return True
    return False


def with_furnished_preview(readme, task_root):
    """Preserve published 4K background links when a task README is regenerated."""
    root = Path(task_root)
    if root.name in BACKGROUND_EXCLUSIONS:
        return _HOME_BLOCK.sub("", readme)
    previews = background_directory(root) / "previews/4k"
    if not (previews / "manifest.json").is_file():
        return readme
    personas = json.loads((root / "config/personas.json").read_text())
    layouts = ("initial", *personas)
    if not all((previews / f"{root.name}_{layout}.jpg").is_file() for layout in layouts):
        return readme
    prefix = Path(os.path.relpath(previews, root)).as_posix() + "/"
    links = [f"[{('Initial' if layout == 'initial' else 'Persona ' + layout)}]({prefix}{root.name}_{layout}.jpg)"
             for layout in layouts]
    config_id = json.loads((root / "config/task.json").read_text())["task_id"]
    number = next((number for number, _, folder in ALL_TASKS if folder == root.name), config_id)
    historical = _furnished_capture_predates_task(root, previews / "manifest.json")
    caption = "Historical furnished capture" if historical else "Furnished initial scene"
    scope = ("These furnished captures predate the current task geometry. Use the current task previews below."
             if historical else "Persona images show authored reference layouts, not robot execution.")
    block = "\n".join([
        HOME_START,
        f"![{caption} — 4K Isaac Sim render]({prefix}{root.name}_initial.jpg)", "",
        "**Furnished scene, 3840 × 2160:** " + " · ".join(links) + ".", "",
        f"[Capture provenance]({prefix}manifest.json) · [All furnished scenes]({prefix}index.html#{root.name})", "",
        f"From the repository root: `bash open_task.sh --task {number} --home`.",
        scope, HOME_END,
    ])
    text = _HOME_BLOCK.sub("", readme)
    title = re.search(r"(?m)^# [^\n]*(?:\n|$)", text)
    if title is None:
        return block + "\n\n" + text.lstrip("\n")
    return text[:title.end()].rstrip("\n") + "\n\n" + block + "\n\n" + text[title.end():].lstrip("\n")


def with_task_previews(readme, task_root):
    """Insert one preview block after the title when both published images exist.

    Capture validation belongs to the publishing tool. This documentation-only
    helper reads file existence and returns text; it writes no files and makes
    no claim that reference images demonstrate a successful robot execution.
    """
    previews = Path(task_root) / "previews"
    if all((previews / name).is_file() for name in
           ("usd_initial.png", "usd_persona_comparison.png", "usd_capture_manifest.json")):
        lines = [START,
                 "![Current initial scene rendered with OpenUSD Storm](previews/usd_initial.png)", "",
                 "[Initial and persona reference layouts — OpenUSD Storm](previews/usd_persona_comparison.png)", "",
                 "[Current scene capture provenance](previews/usd_capture_manifest.json)", "",
                 "Static renders show authored geometry and reference layouts; they do not demonstrate robot task completion.", END]
        block = "\n".join(lines)
        text = _MANAGED_BLOCK.sub("", readme)
        title = re.search(r"(?m)^# [^\n]*(?:\n|$)", text)
        if title is None:
            result = block + "\n\n" + text.lstrip("\n")
        else:
            result = text[:title.end()].rstrip("\n") + "\n\n" + block + "\n\n" + text[title.end():].lstrip("\n")
        return with_furnished_preview(result, task_root)
    if not all((previews / name).is_file() for name in
               ("isaac_initial.png", "isaac_persona_comparison.png")):
        return with_furnished_preview(readme, task_root)
    lines = [START,
             "![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)", "",
             "[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)", ""]
    if (previews / "isaac_capture_manifest.json").is_file():
        lines += ["[Capture provenance](previews/isaac_capture_manifest.json)", ""]
    lines += ["Static renders show directly authored reference layouts; robot execution is unverified.", END]
    block = "\n".join(lines)
    text = _MANAGED_BLOCK.sub("", readme)
    title = re.search(r"(?m)^# [^\n]*(?:\n|$)", text)
    if title is None:
        result = block + "\n\n" + text.lstrip("\n")
    else:
        result = text[:title.end()].rstrip("\n") + "\n\n" + block + "\n\n" + text[title.end():].lstrip("\n")
    return with_furnished_preview(result, task_root)
