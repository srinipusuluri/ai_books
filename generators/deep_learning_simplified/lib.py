"""Layout helpers for ML Simplified (matches the LLMs Simplified look: navy banners, orange rule, coloured callouts)."""
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Table, TableStyle, Spacer, Image, Flowable, PageBreak, KeepTogether
from reportlab.lib.fonts import addMapping

FD = "/private/tmp/claude-501/s/437119253141/scratchpad/venv/lib/python3.14/site-packages/matplotlib/mpl-data/fonts/ttf/"
for n, f in (("DV", "DejaVuSans"), ("DV-B", "DejaVuSans-Bold"), ("DV-I", "DejaVuSans-Oblique"),
             ("DV-BI", "DejaVuSans-BoldOblique"), ("DVM", "DejaVuSansMono"), ("DVM-B", "DejaVuSansMono-Bold")):
    pdfmetrics.registerFont(TTFont(n, FD + f + ".ttf"))
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")
addMapping("DVM", 0, 0, "DVM"); addMapping("DVM", 1, 0, "DVM-B"); addMapping("DVM", 0, 1, "DVM"); addMapping("DVM", 1, 1, "DVM-B")

NAVY = colors.HexColor("#0B1F3A"); ORANGE = colors.HexColor("#F59E0B"); BLUE = colors.HexColor("#0EA5E9")
GREEN = colors.HexColor("#059669"); PURPLE = colors.HexColor("#7C3AED"); RED = colors.HexColor("#DC2626")
GREY = colors.HexColor("#64748B"); LIGHT = colors.HexColor("#F1F5F9"); LINE = colors.HexColor("#CBD5E1"); INK = colors.HexColor("#1E293B")
W, H = letter
LM = RM = 0.75 * inch
CW = W - LM - RM  # content width

body = ParagraphStyle("body", fontName="DV", fontSize=8.3, leading=11.3, textColor=INK, spaceAfter=3)
small = ParagraphStyle("small", parent=body, fontSize=7.6, leading=10.4, spaceAfter=0)
cell = ParagraphStyle("cell", parent=body, fontSize=7.3, leading=9.4, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")
cellh = ParagraphStyle("cellh", parent=cell, fontName="DV-B", textColor=colors.white)
h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=10.4, leading=12.6, textColor=NAVY, spaceBefore=3, spaceAfter=2)
codest = ParagraphStyle("code", fontName="DVM", fontSize=6.9, leading=9, textColor=INK)
cap = ParagraphStyle("cap", parent=body, fontSize=7.2, leading=9.5, textColor=GREY, alignment=TA_CENTER, spaceAfter=3)


def P(t, st=body): return Paragraph(t, st)
def H2(t): return Paragraph(t, h2)
def SP(h=4): return Spacer(1, h)


class Mark(Flowable):
    """Zero-size flowable that records which page a chapter lands on."""
    pages = {}
    def __init__(self, key): super().__init__(); self.key = key
    def wrap(self, *a): return (0, 0)
    def draw(self): Mark.pages[self.key] = self.canv.getPageNumber()


def chapter(n, title, learn):
    num = f"CHAPTER {n}" if isinstance(n, int) else n
    t = Table([[P(f'<font color="#F59E0B"><b>{num}</b></font>', ParagraphStyle("a", parent=body, fontSize=8.2, leading=10, spaceAfter=0))],
               [P(f'<font color="white"><b>{title}</b></font>', ParagraphStyle("b", parent=body, fontName="DV-B", fontSize=19, leading=23, spaceAfter=0))],
               [P(f'<font color="white"><b>You will learn:</b></font> <font color="#E2E8F0">{learn}</font>', ParagraphStyle("c", parent=body, fontSize=8.2, leading=11, spaceAfter=0))]],
              colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 13), ("RIGHTPADDING", (0, 0), (-1, -1), 13),
                           ("TOPPADDING", (0, 0), (0, 0), 8), ("BOTTOMPADDING", (0, 0), (0, 0), 0), ("TOPPADDING", (0, 1), (-1, 1), 1),
                           ("BOTTOMPADDING", (0, 1), (-1, 1), 1), ("TOPPADDING", (0, 2), (-1, 2), 1), ("BOTTOMPADDING", (0, 2), (-1, 2), 7),
                           ("LINEBELOW", (0, 2), (-1, 2), 2.4, ORANGE)]))
    return [Mark(n), t, SP(5)]


CALL = {"analogy": ("Real-life analogy", BLUE, "#E3F2FB"), "remember": ("Remember", GREEN, "#E3F5EE"),
        "think": ("Think about it", PURPLE, "#ECE6FB"), "watch": ("Watch out", RED, "#FDE8E8"),
        "fun": ("Fun fact", colors.HexColor("#0891B2"), "#E0F4F8"), "turn": ("Your turn", ORANGE, "#FEF1D6")}


def callout(kind, text, width=CW):
    title, col, bg = CALL[kind]
    t = Table([[P(f'<font color="{col.hexval().replace("0x", "#")}"><b>{title}</b></font>', ParagraphStyle("ct", parent=body, fontSize=8.2, leading=10.5, spaceAfter=1))],
               [P(text, ParagraphStyle("cb", parent=body, fontSize=7.9, leading=10.4, spaceAfter=0))]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)), ("LINEBEFORE", (0, 0), (0, -1), 3.2, col),
                           ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (0, 0), 4), ("BOTTOMPADDING", (0, 0), (0, 0), 0), ("TOPPADDING", (0, 1), (0, 1), 0), ("BOTTOMPADDING", (0, 1), (0, 1), 4)]))
    return t


def pair(k1, t1, k2, t2, gap=8):
    w = (CW - gap) / 2
    t = Table([[callout(k1, t1, w), "", callout(k2, t2, w)]], colWidths=[w, gap, w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def tbl(rows, widths, bold_first=True, fs=None, hdr=True):
    out = []
    for i, r in enumerate(rows):
        row = []
        for j, c in enumerate(r):
            if isinstance(c, str):
                st = cellh if (hdr and i == 0) else (cellb if (bold_first and j == 0) else cell)
                row.append(Paragraph(c, st))
            else: row.append(c)
        out.append(row)
    cw = [CW * w for w in widths] if sum(widths) <= 1.001 else widths
    t = Table(out, colWidths=cw, repeatRows=1 if hdr else 0)
    ts = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("GRID", (0, 0), (-1, -1), .4, LINE)]
    if hdr: ts += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
    for i in range(1 if hdr else 0, len(out)):
        if (i - (1 if hdr else 0)) % 2 == 1: ts.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F1F5F9")))
    t.setStyle(TableStyle(ts))
    return t


def code(text, width=CW):
    t = Table([[Paragraph(text.replace("\n", "<br/>").replace(" ", "&nbsp;"), codest)]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")), ("LINEBEFORE", (0, 0), (0, -1), 3, GREY),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def flow(steps, cols=None, sub=None):
    """Row of rounded-ish boxes joined by arrows. steps = list of (title, subtitle)."""
    cols = cols or [NAVY, BLUE, GREEN, ORANGE, PURPLE, RED]
    n = len(steps); aw = 13; bw = (CW - aw * (n - 1)) / n
    cells, widths = [], []
    for i, (a, b) in enumerate(steps):
        c = cols[i % len(cols)]
        box = Table([[Paragraph(f'<font color="white"><b>{a}</b></font>', ParagraphStyle("fa", parent=body, fontSize=8, leading=10, alignment=TA_CENTER, spaceAfter=0))],
                     [Paragraph(f'<font color="#334155">{b}</font>', ParagraphStyle("fb", parent=body, fontSize=7.1, leading=9.2, alignment=TA_CENTER, spaceAfter=0))]], colWidths=[bw])
        box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), c), ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                                 ("BOX", (0, 0), (-1, -1), .8, c), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        cells.append(box); widths.append(bw)
        if i < n - 1:
            cells.append(Paragraph('<font color="#94A3B8"><b>→</b></font>', ParagraphStyle("ar", parent=body, fontSize=12, alignment=TA_CENTER, spaceAfter=0))); widths.append(aw)
    t = Table([cells], colWidths=widths)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def img(name, width=CW, caption=None):
    from PIL import Image as PI
    path = "/private/tmp/claude-501/s/437119253141/scratchpad/build_dl/" + name
    w, h = PI.open(path).size
    out = [Image(path, width=width, height=width * h / w)]
    if caption: out.append(P(caption, cap))
    return out
