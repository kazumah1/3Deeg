"""Tiny two-backend layout engine: one list of elements -> editable PPTX (python-pptx) + PDF (reportlab).

Units are inches, origin top-left. Text is measured with reportlab using Arial metrics, so the PPTX (Arial) wraps
the same way. Markup inside text: **bold**, {{#RRGGBB|coloured text}}.
"""
import re
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

FONTDIR = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", FONTDIR + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FONTDIR + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FONTDIR + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FONTDIR + "Arial Bold Italic.ttf"))
pdfmetrics.registerFont(TTFont("Times-NR-Bold", FONTDIR + "Times New Roman Bold.ttf"))
pdfmetrics.registerFont(TTFont("Times-NR", FONTDIR + "Times New Roman.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")
pdfmetrics.registerFontFamily("Times-NR", normal="Times-NR", bold="Times-NR-Bold", italic="Times-NR",
                              boldItalic="Times-NR-Bold")
PDF_FONT = {"Arial": "Arial", "Times New Roman": "Times-NR"}
LEAD = 1.2  # line height / font size, both backends
TOKEN = re.compile(r"(\*\*.+?\*\*|\{\{#[0-9A-Fa-f]{6}\|.+?\}\})")


def runs(text):
    """'a **b** {{#ff0000|c}}' -> [(text, bold, color|None)]"""
    out = []
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append((tok[2:-2], True, None))
        elif tok.startswith("{{#"):
            col, t = tok[2:-2].split("|", 1)
            out.append((t, False, col))
        else:
            out.append((tok, False, None))
    return out


@dataclass
class P:  # paragraph
    text: str
    size: float = 26
    bold: bool = False
    color: str = "#1A1A1A"
    align: str = "left"
    bullet: int = 0          # 0 none, 1 bullet, 2 sub-bullet
    after: float = 6         # points after
    font: str = "Arial"
    italic: bool = False


@dataclass
class Text:
    x: float
    y: float
    w: float
    paras: list
    h: float = None          # set by measure()
    valign: str = "top"
    box_h: float = None      # for valign middle


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    fill: str = None
    line: str = None
    lw: float = 0
    radius: float = 0


@dataclass
class Image:
    x: float
    y: float
    w: float
    h: float
    path: str


@dataclass
class Arrow:
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "#25344F"
    lw: float = 4
    head: bool = True


def _style(p):
    al = {"left": TA_LEFT, "center": TA_CENTER, "right": TA_RIGHT, "justify": TA_JUSTIFY}[p.align]
    ind = {0: 0, 1: 0.32, 2: 0.62}[p.bullet] * p.size / 26 * 72
    fam = PDF_FONT[p.font]
    name = fam + "-Bold" if p.bold else fam
    return ParagraphStyle("s", fontName=name, fontSize=p.size, leading=p.size * LEAD, alignment=al, textColor=HexColor(p.color),
                          leftIndent=ind, bulletIndent=ind - 0.3 * p.size / 26 * 72 if p.bullet else 0,
                          bulletFontName="Arial", bulletFontSize=p.size, spaceAfter=0, spaceBefore=0)


def _rl_markup(p):
    s = ""
    for t, b, c in runs(p.text):
        t = escape(t)
        if c:
            t = f'<font color="{c}">{t}</font>'
        if b and not p.bold:
            t = f"<b>{t}</b>"
        s += t
    if p.italic:
        s = f"<i>{s}</i>"
    return s


def _rl_para(p):
    bt = {0: None, 1: "•", 2: "–"}[p.bullet]
    return Paragraph(_rl_markup(p), _style(p), bulletText=bt)


def measure(t: Text):
    h = 0
    for i, p in enumerate(t.paras):
        _, ph = _rl_para(p).wrap(t.w * 72, 1e6)
        h += ph + (p.after if i < len(t.paras) - 1 else 0)
    t.h = h / 72
    return t.h


# ------------------------------------------------------------------ PDF backend
def render_pdf(elems, W, H, path):
    c = canvas.Canvas(path, pagesize=(W * 72, H * 72))
    c.setTitle("3Deeg symposium poster")
    for e in elems:
        if isinstance(e, Rect):
            c.saveState()
            if e.fill:
                c.setFillColor(HexColor(e.fill))
            if e.line:
                c.setStrokeColor(HexColor(e.line)); c.setLineWidth(e.lw)
            args = (e.x * 72, (H - e.y - e.h) * 72, e.w * 72, e.h * 72)
            if e.radius:
                c.roundRect(*args, e.radius * 72, stroke=1 if e.line else 0, fill=1 if e.fill else 0)
            else:
                c.rect(*args, stroke=1 if e.line else 0, fill=1 if e.fill else 0)
            c.restoreState()
        elif isinstance(e, Image):
            c.drawImage(ImageReader(e.path), e.x * 72, (H - e.y - e.h) * 72, e.w * 72, e.h * 72, mask="auto")
        elif isinstance(e, Arrow):
            import math
            c.saveState(); col = HexColor(e.color)
            c.setStrokeColor(col); c.setFillColor(col); c.setLineWidth(e.lw)
            x1, y1, x2, y2 = e.x1 * 72, (H - e.y1) * 72, e.x2 * 72, (H - e.y2) * 72
            ang = math.atan2(y2 - y1, x2 - x1); L = e.lw * 3.2
            xs, ys = (x2 - L * 0.8 * math.cos(ang), y2 - L * 0.8 * math.sin(ang)) if e.head else (x2, y2)
            c.line(x1, y1, xs, ys)
            if e.head:
                pth = c.beginPath(); pth.moveTo(x2, y2)
                for s in (+1, -1):
                    pth.lineTo(x2 - L * math.cos(ang) + s * L * 0.55 * math.sin(ang),
                               y2 - L * math.sin(ang) - s * L * 0.55 * math.cos(ang))
                pth.close(); c.drawPath(pth, fill=1, stroke=0)
            c.restoreState()
        elif isinstance(e, Text):
            if e.h is None:
                measure(e)
            y = e.y + ((e.box_h - e.h) / 2 if e.valign == "middle" and e.box_h else 0)
            top = (H - y) * 72
            for i, p in enumerate(e.paras):
                para = _rl_para(p)
                _, ph = para.wrap(e.w * 72, 1e6)
                para.drawOn(c, e.x * 72, top - ph)
                top -= ph + p.after
    c.showPage(); c.save()


# ------------------------------------------------------------------ PPTX backend
def _rgb(h):
    return RGBColor.from_string(h.lstrip("#").upper())


def render_pptx(elems, W, H, path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    for e in elems:
        if isinstance(e, Rect):
            shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if e.radius else MSO_SHAPE.RECTANGLE,
                                     Inches(e.x), Inches(e.y), Inches(e.w), Inches(e.h))
            if e.radius:
                shp.adjustments[0] = e.radius / min(e.w, e.h)
            if e.fill:
                shp.fill.solid(); shp.fill.fore_color.rgb = _rgb(e.fill)
            else:
                shp.fill.background()
            if e.line:
                shp.line.color.rgb = _rgb(e.line); shp.line.width = Pt(e.lw)
            else:
                shp.line.fill.background()
            shp.shadow.inherit = False
        elif isinstance(e, Image):
            s.shapes.add_picture(e.path, Inches(e.x), Inches(e.y), Inches(e.w), Inches(e.h))
        elif isinstance(e, Arrow):
            cn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(e.x1), Inches(e.y1), Inches(e.x2), Inches(e.y2))
            cn.line.color.rgb = _rgb(e.color); cn.line.width = Pt(e.lw)
            if e.head:
                ln = cn.line._get_or_add_ln()
                te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
        elif isinstance(e, Text):
            if e.h is None:
                measure(e)
            y = e.y + ((e.box_h - e.h) / 2 if e.valign == "middle" and e.box_h else 0)
            tb = s.shapes.add_textbox(Inches(e.x), Inches(y), Inches(e.w), Inches(e.h + 0.05))
            tf = tb.text_frame; tf.word_wrap = True
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.TOP
            bp = tf._txBody.find(qn("a:bodyPr"))
            for ch in list(bp):
                bp.remove(ch)
            etree.SubElement(bp, qn("a:noAutofit"))
            for i, p in enumerate(e.paras):
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT,
                                  "justify": PP_ALIGN.JUSTIFY}[p.align]
                # Percentage, not exact points: Google Slides turns exact points into a percentage and then
                # multiplies by its own single-line height (~1.2x), giving ~1.44x. 100% = ~1.2x in both
                # PowerPoint and Slides for Arial / Times, matching LEAD in the PDF backend.
                para.line_spacing = LEAD / 1.2
                para.space_after = Pt(p.after if i < len(e.paras) - 1 else 0)
                para.space_before = Pt(0)
                pPr = para._p.get_or_add_pPr()
                if p.bullet:
                    ind = {1: 0.32, 2: 0.62}[p.bullet] * p.size / 26
                    hang = 0.3 * p.size / 26
                    pPr.set("marL", str(Emu(Inches(ind)))); pPr.set("indent", str(-Emu(Inches(hang))))
                    bf = etree.SubElement(pPr, qn("a:buFont")); bf.set("typeface", "Arial")
                    bc = etree.SubElement(pPr, qn("a:buChar")); bc.set("char", "•" if p.bullet == 1 else "–")
                else:
                    etree.SubElement(pPr, qn("a:buNone"))
                for t, b, col in runs(p.text):
                    r = para.add_run(); r.text = t
                    f = r.font; f.size = Pt(p.size); f.name = p.font
                    f.bold = p.bold or b; f.italic = p.italic
                    f.color.rgb = _rgb(col or p.color)
    prs.save(path)
