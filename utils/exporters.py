"""Save a finished run as Markdown, JSON or PDF."""
import io
import json
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

OUTPUT = Path("outputs")


def _path(state, ext) -> Path:
    OUTPUT.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", state["topic"].lower()).strip("_")[:50] or "report"
    return OUTPUT / f"{slug}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"


def as_json(state) -> dict:
    return {"topic": state["topic"], "queries": state["tried_queries"], "papers": state["paper_analyses"],
            "gap_analysis": state["gap_analysis"], "critique": state["critique"], "warnings": state["warnings"]}


def pdf_bytes(markdown: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    css = getSampleStyleSheet()

    def inline(text):
        # the built-in PDF fonts only have Latin letters; anything else becomes "?"
        text = text.translate({0x2192: "->", 0x2010: "-", 0x2011: "-", 0x202f: " ", 0x2009: " ", 0x2264: "<=", 0x2265: ">="})
        text = escape(text.encode("cp1252", "replace").decode("cp1252"))
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)

    story, rows = [], []

    def flush():
        if rows:
            body = [[Paragraph(inline(c), css["BodyText"]) for c in r] for r in rows]
            t = Table(body, colWidths=[8 * mm, 45 * mm, 50 * mm, 33 * mm, 34 * mm][:len(rows[0])], repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(t)
            rows.clear()

    for line in markdown.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            continue
        flush()
        heading = re.match(r"(#{1,3}) (.+)", line)
        if heading:
            story.append(Paragraph(inline(heading[2]), css[f"Heading{len(heading[1])}"]))
        elif line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), css["BodyText"], bulletText="•"))
        elif line.strip():
            story += [Paragraph(inline(line), css["BodyText"]), Spacer(1, 1.5 * mm)]
    flush()
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, margin=20 * mm).build(story)
    return out.getvalue()


def export_markdown(state):
    p = _path(state, "md")
    p.write_text(state["final_report"], encoding="utf-8")
    return p


def export_json(state):
    p = _path(state, "json")
    p.write_text(json.dumps(as_json(state), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def export_pdf(state):
    p = _path(state, "pdf")
    p.write_bytes(pdf_bytes(state["final_report"]))
    return p


EXPORTERS = {"md": export_markdown, "json": export_json, "pdf": export_pdf}
