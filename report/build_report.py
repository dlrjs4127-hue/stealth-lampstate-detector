"""보고서 빌더: report_content_kr.py 하나에서 HTML→PDF와 DOCX를 모두 생성한다.

출력
  report/최종보고서_초안_2026-12-06.html
  report/최종보고서_초안_2026-12-06.pdf   (Playwright 인쇄)
  report/최종보고서_초안_2026-12-06.docx  (Word 편집용)
"""
import base64
import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_content_kr as C  # noqa: E402
import report_additions as A  # noqa: E402
import report_nightanom as N  # noqa: E402
try:
    import report_night_run as R  # noqa: E402  (자동 생성: 야간 실측)
except Exception:
    R = None



def merged_blocks():
    """본문 블록에 4.8(정책), 5.10~5.13(추가 모델·스캔·ablation·정책결과), 7장(의미)을 끼워 넣는다."""
    split = next(i for i, x in enumerate(A.BLOCKS_POLICY) if str(x[1]).startswith("5.13"))
    out = []
    for b in C.BLOCKS:
        if b[0] == "h1" and b[1] == "5. 실험 결과":
            out.extend(A.BLOCKS_POLICY[:split])
            out.extend(A.BLOCKS_LEGAL)
            out.extend(A.BLOCKS_PLATE)
        if b[0] == "h1" and b[1] == "6. 논의":
            out.extend(A.BLOCKS_510)
            out.extend(A.BLOCKS_511)
            out.extend(A.BLOCKS_POLICY[split:])
            out.extend(A.BLOCKS_INFOBOOST)
            out.extend(A.BLOCKS_VIEWFIX)
            out.extend(A.BLOCKS_ROUND3)
            out.extend(A.BLOCKS_LIVE)
            out.extend(A.BLOCKS_ITSACC)
            out.extend(A.BLOCKS_ONECLASS)
            out.extend(A.BLOCKS_SPOT)
            out.extend(A.BLOCKS_RULEHONEST)
            out.extend(A.BLOCKS_CLOSERANGE)
            out.extend(A.BLOCKS_HEATMAP)
            out.extend(A.BLOCKS_CARD)
            out.extend(A.BLOCKS_CONSENSUS)
            out.extend(A.BLOCKS_PRIORITY)
            out.extend(A.BLOCKS_LAMPDET)
            out.extend(A.BLOCKS_TRACK)
            out.extend(N.BLOCKS_NIGHTANOM)
            if R is not None:
                out.extend(R.BLOCKS_NIGHTRUN)
        if b[0] == "h1" and b[1] == "7. 결론":
            out.extend(A.BLOCKS_7)
            out.extend(A.BLOCKS_USE)
            out.append(("h1", "9. 결론"))
            out.extend(A.BLOCKS_CLAIMS)
            continue
        out.append(b)
    return out


BLOCKS = merged_blocks()

OUT_HTML = HERE / "최종보고서_초안_2026-12-06.html"
OUT_DOCX = HERE / "최종보고서_초안_2026-12-06.docx"

CSS = """
@page { size: A4; margin: 17mm 16mm 15mm 16mm; }
* { box-sizing: border-box; }
body { font-family: 'Malgun Gothic','맑은 고딕',system-ui,sans-serif; font-size: 9.8pt;
       line-height: 1.5; color: #14171a; margin: 0; }
.cover { height: 240mm; display: flex; flex-direction: column; justify-content: center;
         text-align: center; page-break-after: always; }
.cover .course { font-size: 12pt; color: #4a5560; letter-spacing: .08em; }
.cover h1 { font-size: 21pt; line-height: 1.42; margin: 10mm 4mm 4mm; }
.cover .en { font-size: 10.5pt; color: #5a6570; font-style: italic; margin: 0 8mm 14mm; }
.cover .meta { font-size: 11pt; line-height: 2.0; color: #22282e; }
h1 { font-size: 12.6pt; margin: 5mm 0 2mm; padding-bottom: 1.4mm;
     border-bottom: 1.1px solid #cfd6dd; page-break-after: avoid; }
h2 { font-size: 10.8pt; margin: 3.4mm 0 1.2mm; color: #1f2a35; page-break-after: avoid; }
p { margin: 0 0 2.1mm; text-align: justify; }
.abstract { background: #f6f8fa; border: 1px solid #e2e8ee; border-radius: 3px;
            padding: 3mm 4mm; margin: 0 0 3.6mm; font-size: 9.4pt; }
.abstract b { display: block; margin-bottom: 1.5mm; font-size: 10.6pt; }
figure { margin: 2.2mm 0 3.4mm; page-break-inside: avoid; text-align: center; }
figure img { max-width: 94%; }
figcaption { font-size: 9.2pt; color: #4d5762; margin-top: 1.6mm; }
table { width: 100%; border-collapse: collapse; font-size: 8.7pt; margin: 1.6mm 0 3.4mm;
        page-break-inside: avoid; }
caption { caption-side: top; text-align: left; font-size: 9.4pt; font-weight: 600;
          margin-bottom: 1.4mm; color: #22282e; }
th, td { border: 0.7px solid #c9d1d9; padding: 1.5mm 2mm; vertical-align: top; }
th { background: #eef2f6; font-weight: 600; }
td:first-child { text-align: left; }
.ref { font-size: 9.2pt; margin: 0 0 1.6mm; padding-left: 6mm; text-indent: -6mm;
       line-height: 1.5; }
.small { font-size: 9pt; color: #5a6570; }
"""


def img_src(name):
    p = HERE / C.FIG / name
    if not p.exists():
        return None
    b = base64.b64encode(p.read_bytes()).decode()
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b}"


def md(t):
    """**강조** 를 <strong>으로 바꾼다(문단용)."""
    t = html.escape(str(t), quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t, flags=re.S)


def esc(t):
    return html.escape(str(t), quote=False)


def build_html():
    parts = ['<!doctype html><html lang="ko"><head><meta charset="utf-8">',
             f"<title>{esc(C.TITLE)}</title><style>{CSS}</style></head><body>"]
    parts.append('<div class="cover">')
    parts.append(f'<div class="course">독립심화학습Ⅱ 최종보고서 초안</div>')
    parts.append(f"<h1>{esc(C.TITLE)}</h1>")
    parts.append(f'<div class="en">{esc(C.TITLE_EN)}</div>')
    parts.append('<div class="meta">' + "<br>".join(esc(m) for m in C.META) + "</div></div>")

    parts.append(f'<div class="abstract"><b>초록</b>{md(C.ABSTRACT)}</div>')
    parts.append(f'<div class="abstract en"><b>Abstract</b>{esc(C.ABSTRACT_EN)}</div>')

    for b in BLOCKS:
        kind = b[0]
        if kind == "h1":
            parts.append(f"<h1>{esc(b[1])}</h1>")
        elif kind == "h2":
            parts.append(f"<h2>{esc(b[1])}</h2>")
        elif kind == "p":
            parts.append(f"<p>{md(b[1])}</p>")
        elif kind == "small":
            parts.append(f'<p class="small">{esc(b[1])}</p>')
        elif kind == "ref":
            parts.append(f'<p class="ref">{esc(b[1])}</p>')
        elif kind == "fig":
            src = img_src(b[1])
            width = b[3] if len(b) > 3 else 94
            if src:
                parts.append(f'<figure><img style="max-width:{width}%" src="{src}">'
                             f'<figcaption>{esc(b[2])}</figcaption></figure>')
            else:
                parts.append(f'<figure><figcaption>[이미지 없음: {esc(b[1])}]</figcaption></figure>')
        elif kind == "table":
            _, cap, headers, rows = b
            th = "".join(f"<th>{esc(h)}</th>" for h in headers)
            trs = "".join("<tr>" + "".join(f"<td>{md(c)}</td>" for c in r) + "</tr>" for r in rows)
            parts.append(f"<table><caption>{esc(cap)}</caption><thead><tr>{th}</tr></thead>"
                         f"<tbody>{trs}</tbody></table>")
    parts.append("</body></html>")
    html_text = "\n".join(parts)
    OUT_HTML.write_text(html_text, encoding="utf-8")
    return OUT_HTML


def build_docx():
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "맑은 고딕"
    st.font.size = Pt(10)
    for s in doc.sections:
        s.top_margin = Cm(2.0); s.bottom_margin = Cm(1.8)
        s.left_margin = Cm(1.8); s.right_margin = Cm(1.8)

    def para(text, size=10, bold=False, align=None, space_after=6, italic=False, color=None):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.font.size = Pt(size); r.bold = bold; r.italic = italic
        if color:
            r.font.color.rgb = RGBColor(*color)
        if align:
            p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.5
        return p

    para("독립심화학습Ⅱ 최종보고서 초안", 12, True, WD_ALIGN_PARAGRAPH.CENTER, 18,
         color=(0x4A, 0x55, 0x60))
    para(C.TITLE, 17, True, WD_ALIGN_PARAGRAPH.CENTER, 8)
    para(C.TITLE_EN, 9.5, False, WD_ALIGN_PARAGRAPH.CENTER, 20, italic=True,
         color=(0x5A, 0x65, 0x70))
    for m in C.META:
        para(m, 10.5, False, WD_ALIGN_PARAGRAPH.CENTER, 2)
    doc.add_page_break()

    para("초록", 11, True, None, 4)
    para(C.ABSTRACT, 9.5, False, WD_ALIGN_PARAGRAPH.JUSTIFY, 10)
    para(C.ABSTRACT_EN, 9.0, False, WD_ALIGN_PARAGRAPH.JUSTIFY, 8)

    for b in BLOCKS:
        kind = b[0]
        if kind == "h1":
            doc.add_paragraph()
            para(b[1], 13, True, None, 4)
        elif kind == "h2":
            para(b[1], 11, True, None, 3)
        elif kind == "p":
            para(b[1], 10, False, WD_ALIGN_PARAGRAPH.JUSTIFY, 6)
        elif kind == "small":
            para(b[1], 9, False, None, 6, color=(0x5A, 0x65, 0x70))
        elif kind == "ref":
            p = doc.add_paragraph()
            r = p.add_run(b[1]); r.font.size = Pt(9)
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_after = Pt(3)
        elif kind == "fig":
            img = HERE / C.FIG / b[1]
            if img.exists():
                width = Cm(15.5) if img.suffix.lower() == ".png" else Cm(13.5)
                doc.add_picture(str(img), width=width)
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            para(b[2], 8.5, False, WD_ALIGN_PARAGRAPH.CENTER, 10, color=(0x4D, 0x57, 0x62))
        elif kind == "table":
            _, cap, headers, rows = b
            para(cap, 9.2, True, None, 2)
            t = doc.add_table(rows=1, cols=len(headers))
            t.style = "Table Grid"
            for i, h in enumerate(headers):
                cell = t.rows[0].cells[i]
                cell.text = ""
                r = cell.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(8.5)
            for row in rows:
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = ""
                    r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(8.5)
            doc.add_paragraph()

    doc.save(OUT_DOCX)
    return OUT_DOCX


# ---- 번호 자동 정리 (표·그림) ----
_TBL = re.compile(r"표\s*((?:[A-Z]-\d+)|(?:\d+(?:-\d+)?))")
_FIG = re.compile(r"그림\s*((?:[A-Z]-\d+)|(?:\d+(?:-\d+)?))")


def _renumber(blocks):
    """표·그림 번호를 등장 순서로 다시 매기고, 본문 참조도 함께 고친다. 셀의 ** 도 제거."""
    tmap, fmap = {}, {}
    tn = fn = 0
    out = []
    for b in blocks:
        b = list(b)
        if b[0] == "table":
            tn += 1
            old = _TBL.match(b[1] or "")
            if old and old.group(1) not in tmap:
                tmap[old.group(1)] = str(tn)
            rest = _TBL.sub("", b[1] or "", count=1).lstrip(". ")
            prefix = "부록 " if rest[:1] in "ABCDEFGH" and rest[1:2] == " " else ""
            b[1] = f"{prefix}표 {tn}. {rest}" if not prefix else f"표 {tn}. {rest}"
            if len(b) > 3:
                b[3] = [[str(c).replace("**", "") for c in row] for row in b[3]]
        elif b[0] == "fig":
            fn += 1
            old = _FIG.match(str(b[2]) if len(b) > 2 else "")
            if old and old.group(1) not in fmap:
                fmap[old.group(1)] = str(fn)
            rest = _FIG.sub("", str(b[2]), count=1).lstrip(". ")
            b[2] = f"그림 {fn}. {rest}"
        elif b[0] in ("p", "small"):
            txt = b[1]
            for k in sorted(tmap, key=len, reverse=True):
                txt = txt.replace(f"표 {k}", f"표 {tmap[k]}")
            for k in sorted(fmap, key=len, reverse=True):
                txt = txt.replace(f"그림 {k}", f"그림 {fmap[k]}")
            b[1] = txt
        out.append(tuple(b))
    return out


BLOCKS = _renumber(BLOCKS)


if __name__ == "__main__":
    h = build_html()
    print("html:", h, h.stat().st_size)
    d = build_docx()
    print("docx:", d, d.stat().st_size)
