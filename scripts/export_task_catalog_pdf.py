"""Export the complete task catalog as a readable PDF (requires reportlab).

Run after scripts/update_task_catalog.py. Source PDFs are never modified.
"""
import argparse
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def format_ids(numbers):
    groups = []
    for number in sorted(set(numbers)):
        if groups and number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    return ", ".join(str(group[0]) if len(group) == 1 else f"{group[0]}–{group[-1]}" for group in groups)


def export(catalog_path, output):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

    catalog = json.loads(Path(catalog_path).read_text())
    tasks = catalog["tasks"]
    total = len(tasks)
    supplied = [task for task in tasks if task.get("source", {}).get("kind") == "supplied_pdf"]
    extensions = [task for task in tasks if task.get("source", {}).get("kind") == "new_repository_design"]
    numbers = [task["task_id"] for task in tasks]
    if (not numbers or any(type(number) is not int or number < 1 for number in numbers)
            or numbers != sorted(set(numbers))):
        raise ValueError("The PDF requires ordered, unique positive task IDs")
    shared = [task for task in tasks if task.get("source", {}).get("kind") == "shared_google_document"]
    if len(supplied) + len(extensions) + len(shared) != total:
        raise ValueError("Every task must identify its PDF, repository-design or shared-document source")
    if any(task.get("design_status") != "defined" for task in tasks):
        raise ValueError(f"Finish all {total} task definitions before exporting")
    extension_ids = format_ids(task["task_id"] for task in extensions)
    absent_ids = format_ids(task["task_id"] for task in supplied if task.get("package_status") != "present")
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    for name, filename in (("Catalog", "DejaVuSans.ttf"), ("CatalogBold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("Catalog", normal="Catalog", bold="CatalogBold", italic="Catalog", boldItalic="CatalogBold")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TaskBody", fontName="Catalog", fontSize=9.3, leading=14.4, spaceAfter=8))
    styles.add(ParagraphStyle("TaskTitle", fontName="CatalogBold", fontSize=16, leading=21, spaceAfter=16,
                             textColor=colors.HexColor("#17344f")))
    styles.add(ParagraphStyle("CatalogTitle", fontName="CatalogBold", fontSize=30, leading=36, spaceAfter=18,
                             textColor=colors.HexColor("#17344f")))
    styles.add(ParagraphStyle("SmallText", parent=styles["TaskBody"], fontSize=7.3, leading=10.5, spaceAfter=3))
    styles.add(ParagraphStyle("TableText", parent=styles["TaskBody"], fontSize=7, leading=9.6, spaceAfter=0))

    def p(text, style="TaskBody", markup=False):
        return Paragraph(text if markup else html.escape(str(text)), styles[style])

    story = [Spacer(1, 26 * mm), p("PersonaRobotBench", "CatalogTitle"),
             p(f"{total} task designs", "TaskTitle"), p("Task catalog and detailed designs · " + catalog["updated"]),
             Spacer(1, 8 * mm),
             p("The same initial scene and instruction can require different robot behavior for different users."),
             p(f'This edition contains {len(supplied)} active supplied-PDF designs, '
               f'{len(extensions)} repository extensions (tasks {extension_ids}) and '
               f'{len(shared)} shared-document designs. '
               f'The repository currently contains {catalog["counts"]["local_packages"]} local task packages.'),
             p(f"Supplied designs {absent_ids or 'none'} are recorded here but do not have local packages in this checkout. "
               "Historical PDF statuses are retained separately from local implementation and validation."),
             *[p(note) for note in catalog.get("catalog_notes", [])],
             p("Offline checks and static simulator images are evidence about scene construction and evaluation. "
               "They do not establish successful robot execution."),
             p("Source records: docs/task_catalog.json and docs/document_tasks.json. "
               "Original supplied PDFs remain unchanged."), PageBreak(), p("Task index", "TaskTitle")]
    rows = [[p(x, "TableText") for x in ("ID", "Task", "Source status", "Local package")]]
    for task in tasks:
        title = task["title"].removeprefix("Personalized ")
        status = task.get("source_status") if task["source"]["kind"] in ("supplied_pdf", "shared_google_document") else "Repository design"
        if status == "Not specified in supplied design PDF":
            status = "Not specified"
        local = "Present" if task.get("package_status") == "present" else "Not in checkout"
        rows.append([p(task["task_id"], "TableText"), p(title, "TableText"), p(status, "TableText"), p(local, "TableText")])
    table = Table(rows, colWidths=[11 * mm, 88 * mm, 32 * mm, 35 * mm], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe8f0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor("#90a9ba")),
    ]))
    story.append(table)
    for task in tasks:
        number = task["task_id"]
        story.extend([PageBreak(), p(f'Task {number}: {task["title"]}', "TaskTitle"),
                      p("Shared instruction: “" + task["instruction"] + "”")])
        source = task.get("source", {})
        from_pdf = source.get("kind") == "supplied_pdf"
        source_note = (f'Supplied design, {source.get("design_document", "PDF")}, '
                       f'page {source.get("design_pdf_page", "—")}. Source status: {task["source_status"]}.' if from_pdf
                       else "Shared Google-document design." if source.get("kind") == "shared_google_document"
                       else "Repository benchmark design.")
        if task.get("previous_task_ids"):
            source_note += " Previous public task ID: " + ", ".join(map(str, task["previous_task_ids"])) + "."
        local_note = f'Local package: tasks/{task["package"]}.' if task.get("package_status") == "present" else "Local package: absent from this checkout."
        story.append(p(source_note + " " + local_note, "SmallText"))
        story.append(Spacer(1, 4 * mm))
        if from_pdf:
            excerpt = task.get("source_design_excerpt", "")
            # Editorial build notes are source metadata, not task instructions.
            excerpt = re.split(r"Note for Tasks 74[–-]81", excerpt)[0].strip()
            for paragraph in re.split(r"\n\s*\n", excerpt):
                text = re.sub(r"\s+", " ", paragraph).strip()
                if text:
                    story.append(p(text))
        elif source.get("kind") == "shared_google_document":
            story.append(p("Source: " + source["url"], "SmallText"))
            for paragraph in task["design_description"].split("\n\n"):
                story.append(p(paragraph))
            story.append(p("Implementation and evidence: tasks/" + task["package"] + "/README.md.", "SmallText"))
        else:
            cfg = task["scene_setup"]
            personas = task["source_personalization"]
            objects = ", ".join(name.replace("_", " ") for name in cfg["objects"])
            fixtures = ", ".join(name.replace("_", " ") for name in cfg.get("fixtures", {}))
            setup = "Users share the same robot and initial workspace."
            if objects:
                setup += " Manipulated objects: " + objects + "."
            if fixtures:
                setup += " Adjustable fixtures: " + fixtures + "."
            story.append(p(setup))
            for key, persona in personas.items():
                story.append(p(f'User {key} prefers: {persona["preference_text"]}'))
            assumptions = task["design_assumptions"]
            for paragraph in assumptions.strip().split("\n\n"):
                story.append(p(re.sub(r"\s+", " ", paragraph)))
            for persona, criteria in task["success_criteria"].items():
                settings = []
                for criterion in criteria:
                    if criterion["check"] == "joint":
                        name = criterion["fixture"]
                        unit = "degrees" if cfg["fixtures"][name]["type"] == "revolute" else "m"
                        lo, hi = criterion["range"]
                        settings.append(f'{name.replace("_", " ")}: {lo:g} to {hi:g} {unit}')
                if settings:
                    story.append(p(f'User {persona} mechanical ranges: ' + "; ".join(settings) + ".", "SmallText"))
            story.append(p("Success criteria: every stated placement, orientation and joint state must hold. "
                           "Runtime evaluation also requires measured final stationarity. "
                           "Persona-independent progress is the best fraction of required object and fixture work units completed toward any one persona's layout, excluding work units already satisfied initially for that layout."))
            story.append(p("Goal: same scene + same instruction + different user persona → different correct robot behavior."))
            story.append(p("Configuration and reference layouts: tasks/" + task["package"] + "/config/. "
                           "Reproducible design source: " + task["design_sources"]["definition"] + ".", "SmallText"))

    output = Path(output) if output else ROOT / f"docs/PersonaRobotBench_{total}_tasks.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=22 * mm, leftMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=19 * mm,
                            title=f"PersonaRobotBench — {total} task designs", author="PersonaRobotBench",
                            subject="Task designs, persona preferences and local implementation record")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Catalog", 7)
        canvas.setFillColor(colors.HexColor("#586978"))
        canvas.drawString(22 * mm, 11 * mm, f"PersonaRobotBench · {total} task designs · " + catalog["updated"])
        canvas.drawRightString(A4[0] - 22 * mm, 11 * mm, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "docs/task_catalog.json")
    parser.add_argument("--output", type=Path, help="Defaults to docs/PersonaRobotBench_<task count>_tasks.pdf")
    args = parser.parse_args()
    export(args.catalog, args.output)
