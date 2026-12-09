"""Render the final report (report/VP8_Final_Report.pdf) from report/report_final.md.

Supports the Markdown used in the report: '#', '##', '###' headings, paragraphs with **bold**,
'- ' bullet lists, pipe tables, and ![caption](path) figures (aspect ratio preserved).
The first plain paragraph after the title is treated as the author line.
Run: python report/build_report.py
"""
from pathlib import Path
import html
import re
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether, Table, TableStyle, ListFlowable, ListItem

root = Path(__file__).resolve().parent
text = (root / 'report_final.md').read_text(encoding='utf-8')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='PaperTitle', parent=styles['Title'], fontName='Helvetica-Bold', fontSize=16, leading=19, alignment=TA_CENTER, spaceAfter=6))
styles.add(ParagraphStyle(name='Authors', parent=styles['BodyText'], fontName='Helvetica', fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle(name='PaperBody', parent=styles['BodyText'], fontName='Helvetica', fontSize=10, leading=14, spaceAfter=8))
styles.add(ParagraphStyle(name='PaperHeading', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=12, leading=15, spaceBefore=8, spaceAfter=6, keepWithNext=True))
styles.add(ParagraphStyle(name='PaperSub', parent=styles['Heading3'], fontName='Helvetica-Bold', fontSize=10.5, leading=13, spaceBefore=4, spaceAfter=4, keepWithNext=True))
styles.add(ParagraphStyle(name='PaperReference', parent=styles['PaperBody'], fontSize=8.5, leading=11.5, spaceAfter=5))
styles.add(ParagraphStyle(name='Cell', parent=styles['PaperBody'], fontSize=8.5, leading=10.5, spaceAfter=0))
styles.add(ParagraphStyle(name='HeadCell', parent=styles['Cell'], textColor=colors.white, fontName='Helvetica-Bold'))
WIDTH = 6.9 * inch


def safe(t):
    t = html.escape(t)
    t = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', t)
    return re.sub(r'`(.*?)`', r'<font face="Courier">\1</font>', t)


def footer(canvas, doc):
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(0.8 * inch, 0.48 * inch, 'VP8 configuration regression testing with NSGA-II')
    canvas.drawRightString(7.7 * inch, 0.48 * inch, str(doc.page))


def table(block):
    lines = [l.strip().strip('|') for l in block.splitlines() if not re.fullmatch(r'\|?[\s:\-|]+\|?', l.strip())]
    data = [[Paragraph(safe(c.strip()), styles['HeadCell' if r == 0 else 'Cell']) for c in l.split('|')] for r, l in enumerate(lines)]
    n = len(data[0])
    first = WIDTH * (0.34 if n > 3 else 0.4)
    t = Table(data, repeatRows=1, hAlign='LEFT', colWidths=[first] + [(WIDTH - first) / (n - 1)] * (n - 1))
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F2A44')),
                           ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#C9D1DC')), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                           ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F2F4F7')])]))
    return t


doc = SimpleDocTemplate(str(root / 'VP8_Final_Report.pdf'), pagesize=(8.5 * inch, 11 * inch), leftMargin=.8 * inch,
                        rightMargin=.8 * inch, topMargin=.7 * inch, bottomMargin=.75 * inch,
                        title='Choosing VP8 Configurations to Retest', author='Nishanth Patri and Bharath Kamma')
story = []
authors_done = False
for block in text.split('\n\n'):
    block = block.strip()
    if not block:
        continue
    if block.startswith('!['):
        m = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', block)
        if not m:
            raise ValueError('Invalid image directive: ' + block)
        path = (root / m.group(2)).resolve()
        iw, ih = ImageReader(str(path)).getSize()
        w = 6.0 * inch; h = w * ih / iw
        if h > 3.3 * inch:
            h = 3.3 * inch; w = h * iw / ih
        story.append(KeepTogether([Image(str(path), width=w, height=h), Paragraph(safe(m.group(1)), styles['PaperReference'])]))
    elif block.startswith('# '):
        story.append(Paragraph(safe(block[2:]), styles['PaperTitle']))
    elif block.startswith('## '):
        story.append(Paragraph(safe(block[3:]), styles['PaperHeading']))
    elif block.startswith('### '):
        story.append(Paragraph(safe(block[4:]), styles['PaperSub']))
    elif block.startswith('|'):
        story.append(KeepTogether([table(block), Spacer(1, 8)]))
    elif block.startswith('- '):
        items = [ListItem(Paragraph(safe(i.strip().replace('\n', ' ')), styles['PaperBody']), leftIndent=12)
                 for i in re.split(r'\n- ', block[2:])]
        story.append(ListFlowable(items, bulletType='bullet', start='•', leftIndent=12))
    elif not authors_done:
        story.append(Paragraph(safe(block), styles['Authors'])); authors_done = True
    else:
        style = styles['PaperReference'] if block.startswith('[') else styles['PaperBody']
        story.append(Paragraph(safe(block.replace('\n', ' ')), style))
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(root / 'VP8_Final_Report.pdf')
