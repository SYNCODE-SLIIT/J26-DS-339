"""Build self-contained HTML (base64-embedded figures) and print-ready PDF for
Component1_Complete_Story_From_Beginning_to_Now.md.
"""
from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

DELIVERABLES = Path(__file__).resolve().parents[1] / "deliverables"
DEFAULT_MD = DELIVERABLES / "Component1_Complete_Story_From_Beginning_to_Now.md"
DEFAULT_HTML = DELIVERABLES / "Component1_Complete_Story_From_Beginning_to_Now.html"
DEFAULT_PDF = DELIVERABLES / "Component1_Complete_Story_From_Beginning_to_Now.pdf"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

CSS = """
@page {
  size: A4;
  margin: 16mm 15mm 18mm 15mm;
}
:root {
  --ink: #1e293b;
  --muted: #475569;
  --accent: #1d4ed8;
  --accent-soft: #eff6ff;
  --border: #cbd5e1;
  --bg: #ffffff;
  --card-bg: #f8fafc;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
  color: var(--ink);
  background: var(--bg);
  line-height: 1.58;
  font-size: 14.5px;
  max-width: 960px;
  margin: 0 auto;
  padding: 24px 28px 48px 28px;
}
.cover-banner {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
  color: #ffffff;
  padding: 28px 30px;
  border-radius: 12px;
  margin-bottom: 22px;
}
.cover-banner h1 {
  margin: 0 0 8px 0;
  font-size: 26px;
  line-height: 1.25;
  color: #ffffff;
  border: none;
}
.cover-meta {
  font-size: 13px;
  color: #dbeafe;
  line-height: 1.5;
}
.toc-box {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-left: 5px solid var(--accent);
  border-radius: 8px;
  padding: 14px 18px;
  margin-bottom: 26px;
  page-break-inside: avoid;
}
.toc-box h2 {
  margin: 0 0 8px 0;
  font-size: 15px;
  color: var(--accent);
  border: none;
  padding: 0;
}
.toc-box ul {
  margin: 0;
  padding-left: 18px;
  columns: 2;
  column-gap: 24px;
}
.toc-box li {
  margin-bottom: 4px;
  font-size: 13px;
}
.toc-box a {
  color: var(--ink);
  text-decoration: none;
}
.toc-box a:hover { text-decoration: underline; color: var(--accent); }
h1, h2, h3 {
  color: #0f172a;
  margin-top: 24px;
  margin-bottom: 10px;
  page-break-after: avoid;
}
h2 {
  font-size: 20px;
  border-bottom: 2px solid #e2e8f0;
  padding-bottom: 5px;
}
h3 {
  font-size: 16px;
  color: #1e3a8a;
}
p { margin: 0 0 10px 0; }
ul, ol { margin: 0 0 12px 0; padding-left: 22px; }
li { margin-bottom: 4px; }
code {
  font-family: Consolas, "Courier New", monospace;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 0.9em;
}
blockquote.callout {
  margin: 14px 0;
  padding: 12px 16px;
  border-radius: 8px;
  border: 1px solid var(--border);
  border-left: 5px solid var(--accent);
  background: var(--accent-soft);
  page-break-inside: avoid;
}
blockquote.callout.warn {
  background: #fffbeb;
  border-color: #fde68a;
  border-left-color: #d97706;
}
blockquote.callout.fail {
  background: #fef2f2;
  border-color: #fecaca;
  border-left-color: #dc2626;
}
blockquote.callout.win {
  background: #f0fdf4;
  border-color: #bbf7d0;
  border-left-color: #16a34a;
}
figure.story-figure {
  margin: 18px 0 22px 0;
  padding: 10px;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  text-align: center;
  page-break-inside: avoid;
}
figure.story-figure img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
  border-radius: 4px;
}
figure.story-figure figcaption {
  margin-top: 8px;
  font-size: 12.5px;
  color: var(--muted);
  font-style: italic;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 14px 0 18px 0;
  font-size: 13px;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid var(--border);
  padding: 7px 9px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  font-weight: 600;
  color: #0f172a;
}
tr:nth-child(even) td { background: #f8fafc; }
hr {
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 22px 0;
}
@media print {
  body { max-width: none; padding: 0; font-size: 11.5pt; }
  .cover-banner { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  blockquote.callout, th, tr:nth-child(even) td {
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  h2 { page-break-before: auto; }
}
"""


def _inline_format(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
    return escaped


def _slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _embed_image(src: str, alt: str, base_dir: Path) -> str:
    img_path = (base_dir / src).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing story figure: {img_path}")
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    alt_esc = html.escape(alt)
    return (
        f'<figure class="story-figure">'
        f'<img src="data:{mime};base64,{b64}" alt="{alt_esc}">'
        f'<figcaption>{alt_esc}</figcaption>'
        f"</figure>"
    )


def _callout_class(lines: List[str]) -> str:
    joined = " ".join(lines).lower()
    if "why it failed" in joined or "never claim" in joined or "confound" in joined:
        return "callout fail"
    if "what that parameter means" in joined or "honest" in joined or "ambiguous" in joined:
        return "callout warn"
    if "what we did next" in joined or "win" in joined:
        return "callout win"
    return "callout"


def markdown_to_html(md_text: str, base_dir: Path) -> Tuple[str, str, List[Tuple[str, str]]]:
    lines = md_text.splitlines()
    title = "Component 1 Complete Story"
    meta_lines: List[str] = []
    toc: List[Tuple[str, str]] = []
    body_parts: List[str] = []

    i = 0
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        i = 1
        while i < len(lines) and not lines[i].startswith("## "):
            if lines[i].strip().startswith("**"):
                meta_lines.append(_inline_format(lines[i].strip()))
            elif lines[i].strip().startswith(">"):
                break
            i += 1

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            body_parts.append("<hr>")
            i += 1
            continue

        img_m = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_m:
            body_parts.append(_embed_image(img_m.group(2), img_m.group(1), base_dir))
            i += 1
            continue

        if stripped.startswith("## "):
            h_text = stripped[3:].strip()
            slug = _slugify(h_text)
            toc.append((slug, h_text))
            body_parts.append(f'<h2 id="{slug}">{_inline_format(h_text)}</h2>')
            i += 1
            continue

        if stripped.startswith("### "):
            h_text = stripped[4:].strip()
            slug = _slugify(h_text)
            body_parts.append(f'<h3 id="{slug}">{_inline_format(h_text)}</h3>')
            i += 1
            continue

        if stripped.startswith(">"):
            q_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            cls = _callout_class(q_lines)
            inner = "<br>".join(_inline_format(ql) for ql in q_lines if ql)
            body_parts.append(f'<blockquote class="{cls}">{inner}</blockquote>')
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th_html = "".join(f"<th>{_inline_format(h)}</th>" for h in headers)
            tr_html = "".join(
                "<tr>" + "".join(f"<td>{_inline_format(c)}</td>" for c in row) + "</tr>"
                for row in rows
            )
            body_parts.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>")
            continue

        if re.match(r"^(\*|-|\d+\.)\s+", stripped):
            ordered = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if ordered else "ul"
            items: List[str] = []
            while i < len(lines):
                s = lines[i].strip()
                if ordered and re.match(r"^\d+\.\s+", s):
                    items.append(re.sub(r"^\d+\.\s+", "", s))
                    i += 1
                elif (not ordered) and re.match(r"^(\*|-)\s+", s):
                    items.append(re.sub(r"^(\*|-)\s+", "", s))
                    i += 1
                elif lines[i].startswith("  ") and items and s:
                    items[-1] += " " + re.sub(r"^(\*|-|\d+\.)\s+", "", s)
                    i += 1
                else:
                    break
            li_html = "".join(f"<li>{_inline_format(it)}</li>" for it in items)
            body_parts.append(f"<{tag}>{li_html}</{tag}>")
            continue

        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("|")
                or re.match(r"^(\*|-|\d+\.)\s+", nxt)
                or re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", nxt)
            ):
                break
            p_lines.append(nxt)
            i += 1
        body_parts.append(f"<p>{_inline_format(' '.join(p_lines))}</p>")

    banner = (
        '<div class="cover-banner">'
        f"<h1>{html.escape(title)}</h1>"
        f'<div class="cover-meta">{"<br>".join(meta_lines)}</div>'
        "</div>"
    )
    toc_items = "".join(f'<li><a href="#{slug}">{html.escape(label)}</a></li>' for slug, label in toc)
    toc_box = f'<nav class="toc-box"><h2>Chapters at a Glance</h2><ul>{toc_items}</ul></nav>'
    full_body = banner + toc_box + "\n".join(body_parts)
    doc = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(title)}</title>\n"
        f"<style>{CSS}</style>\n"
        "</head>\n<body>\n"
        f"{full_body}\n"
        "</body>\n</html>\n"
    )
    return doc, title, toc


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    if not CHROME_EXE.is_file():
        raise FileNotFoundError(f"Chrome executable not found at {CHROME_EXE}")
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(CHROME_EXE),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Chrome PDF render failed ({res.returncode}): {res.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Story HTML and optional PDF.")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--render-pdf", action="store_true")
    parser.add_argument("--scratch-pdf", type=Path, default=None)
    args = parser.parse_args()

    md_text = args.md.read_text(encoding="utf-8")
    doc, _, toc = markdown_to_html(md_text, args.md.parent)
    args.html.write_text(doc, encoding="utf-8")
    print(f"Wrote {args.html} ({args.html.stat().st_size:,} bytes, {len(toc)} chapters)")

    if args.render_pdf:
        target = args.scratch_pdf if args.scratch_pdf else args.pdf
        render_pdf(args.html, target)
        if args.scratch_pdf and args.scratch_pdf.resolve() != args.pdf.resolve():
            shutil.copy2(args.scratch_pdf, args.pdf)
        print(f"Wrote {args.pdf} ({args.pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
