"""Build local Milestone 4 deliverables from the saved experiment evidence.

Run with python-docx, python-pptx, reportlab, pymupdf, Pillow and Matplotlib
available. This script never trains a model or changes the application.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import textwrap
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage, ImageOps, ImageDraw
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Mm, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt as PptPt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "figures"
PREVIEW = OUT / "previews"
REPOSITORY_URL = "https://github.com/saif2020azk-ux/ecg-arrhythmia-classification"
CLASSES = ["N", "S", "V", "F", "Q"]
NAVY = "173E32"
TEAL = "246A4F"
MUTED = "526573"
INK = "172C3A"
PAPER = "F3F6F0"
ORANGE = "B45D1A"
FONTDIR = Path("/System/Library/Fonts/Supplemental")



def read_json(path):
    return json.loads(path.read_text())


def register_fonts():
    variants = [
        ("TimesNR", "Times New Roman.ttf"),
        ("TimesNR-Bold", "Times New Roman Bold.ttf"),
        ("TimesNR-Italic", "Times New Roman Italic.ttf"),
        ("TimesNR-BoldItalic", "Times New Roman Bold Italic.ttf"),
        ("ArialLocal", "Arial.ttf"),
        ("ArialLocal-Bold", "Arial Bold.ttf"),
    ]
    for name, filename in variants:
        pdfmetrics.registerFont(TTFont(name, str(FONTDIR / filename)))
    pdfmetrics.registerFontFamily("TimesNR", normal="TimesNR", bold="TimesNR-Bold",
                                  italic="TimesNR-Italic", boldItalic="TimesNR-BoldItalic")


def build_report_pdf(content, e):
    width,height=A4
    left=right=14.32*mm; top=19*mm; bottom=43*mm; gap=4.22*mm
    cw=(width-left-right-gap)/2
    styles={
        "p": ParagraphStyle("body",fontName="TimesNR",fontSize=10,leading=11.5,alignment=TA_JUSTIFY,firstLineIndent=10,spaceAfter=4),
        "abstract": ParagraphStyle("abstract",fontName="TimesNR-Bold",fontSize=9,leading=10.6,alignment=TA_JUSTIFY,spaceAfter=7),
        "keywords": ParagraphStyle("keywords",fontName="TimesNR-BoldItalic",fontSize=9,leading=10.6,spaceAfter=7),
        "h1": ParagraphStyle("h1",fontName="TimesNR",fontSize=10,leading=12,alignment=TA_CENTER,spaceBefore=9,spaceAfter=5,keepWithNext=True),
        "h2": ParagraphStyle("h2",fontName="TimesNR-Italic",fontSize=10,leading=11.5,spaceBefore=5,spaceAfter=3,keepWithNext=True),
        "caption": ParagraphStyle("caption",fontName="TimesNR",fontSize=8,leading=9.5,spaceBefore=3,spaceAfter=6),
        "table_title": ParagraphStyle("table_title",fontName="TimesNR",fontSize=8,leading=10,alignment=TA_CENTER,spaceBefore=5,spaceAfter=4),
        "cell": ParagraphStyle("cell",fontName="TimesNR",fontSize=7.7,leading=9),
        "ref": ParagraphStyle("reference",fontName="TimesNR",fontSize=8.4,leading=9.8,spaceAfter=4,leftIndent=12,firstLineIndent=-12,splitLongWords=True),
    }
    class ReportDoc(BaseDocTemplate):
        def afterFlowable(self, flowable):
            if isinstance(flowable, Paragraph) and flowable.style.name == "h1":
                key="section-"+str(self.seq.nextf("section"))
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(flowable.getPlainText(),key,level=0,closed=False)
    doc=ReportDoc(str(OUT/"ECG_Milestone4_Report.pdf"),pagesize=A4,
                  title=content["title"],author=e["author"]["name"],subject="Milestone 4 project report; SE ResNet; prepared-signal benchmark and external image checks",
                  leftMargin=left,rightMargin=right,topMargin=top,bottomMargin=bottom)
    # Reserve enough full-width space for a three-line title and author block;
    # overflowing this frame would incorrectly start the abstract in column 2.
    header_height=160
    def frame(x,y,w,h,key):
        return Frame(x,y,w,h,id=key,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    first=[frame(left,height-top-header_height,width-left-right,header_height,"title"),
           frame(left,bottom,cw,height-top-bottom-header_height,"left"),
           frame(left+cw+gap,bottom,cw,height-top-bottom-header_height,"right")]
    later=[frame(left,bottom,cw,height-top-bottom,"left"),
           frame(left+cw+gap,bottom,cw,height-top-bottom,"right")]
    doc.addPageTemplates([PageTemplate(id="First",frames=first,autoNextPageTemplate="Body"),PageTemplate(id="Body",frames=later)])
    title_style=ParagraphStyle("title",fontName="TimesNR",fontSize=24,leading=26.5,alignment=TA_CENTER,spaceAfter=9)
    author_style=ParagraphStyle("author",fontName="TimesNR",fontSize=10,leading=11.5,alignment=TA_CENTER)
    a=e["author"]
    author_text=(f"{escape(a['name'])} · Enrollment: {escape(a['enrollment'])}<br/>"
                 f"<i>{escape(a['department'])}<br/>{escape(a['university'])}</i><br/>{escape(a['email'])}"
                 f'<br/><font size="9">Project repository: <link href="{escape(content["repository_url"])}" '
                 f'color="#246A4F">{escape(content["repository_url"])}</link></font>')
    story=[Paragraph(escape(content["title"]),title_style),Paragraph(author_text,author_style),FrameBreak(),
           Paragraph("Abstract—"+escape(content["abstract"]),styles["abstract"]),
           Paragraph("Keywords—"+escape(content["keywords"]),styles["keywords"])]
    tn=fn=0
    for section in content["sections"]:
        story.append(Paragraph(escape(section["title"]),styles["h1"]))
        for block in section["blocks"]:
            kind=block["type"]
            if kind in ("p","h2"):
                story.append(Paragraph(escape(block["text"]),styles[kind]))
            elif kind=="table":
                tn+=1
                title,rows,ratios,note=table_data(block["id"],e)
                data=[[Paragraph(escape(str(cell)),styles["cell"]) for cell in row] for row in rows]
                table=Table(data,colWidths=[cw*r for r in ratios],hAlign="CENTER")
                table.setStyle(TableStyle([
                    ("LINEABOVE",(0,0),(-1,0),.6,colors.black),
                    ("LINEBELOW",(0,0),(-1,0),.4,colors.black),
                    ("LINEBELOW",(0,-1),(-1,-1),.6,colors.black),
                    ("VALIGN",(0,0),(-1,-1),"TOP"),
                    ("LEFTPADDING",(0,0),(-1,-1),2), ("RIGHTPADDING",(0,0),(-1,-1),2),
                    ("TOPPADDING",(0,0),(-1,-1),3), ("BOTTOMPADDING",(0,0),(-1,-1),3),
                ]))
                roman=["I","II","III","IV","V","VI"][tn-1]
                story.append(KeepTogether([Paragraph(f"TABLE {roman}. {title}",styles["table_title"]),table,
                                           Paragraph(escape(note),styles["caption"])]))
            elif kind=="figure":
                fn+=1; path=FIG/f"{block['id']}.png"
                with PILImage.open(path) as im: iw,ih=im.size
                h=min(cw*ih/iw,220)
                w=h*iw/ih
                story.append(KeepTogether([Spacer(1,5),Image(str(path),width=w,height=h),
                    Paragraph(f"Fig. {fn}. "+escape(FIGURE_CAPTIONS[block["id"]]),styles["caption"])]))
            else:
                raise ValueError(f"Unknown report block {kind}")
    story.append(Paragraph("REFERENCES",styles["h1"]))
    for ref in content["references"]:
        story.append(Paragraph(escape(ref),styles["ref"]))
    doc.build(story)


def build_report_docx(content,e):
    doc=Document()
    sec=doc.sections[0]
    for section in [sec]:
        section.page_width=Mm(210); section.page_height=Mm(297)
        section.top_margin=Mm(19); section.bottom_margin=Mm(43)
        section.left_margin=Mm(14.32); section.right_margin=Mm(14.32)
    styles=doc.styles
    normal=styles["Normal"]
    normal.font.name="Times New Roman"; normal.font.size=Pt(10)
    normal.paragraph_format.line_spacing=1
    normal.paragraph_format.space_after=Pt(4)
    normal.paragraph_format.first_line_indent=Pt(10)
    for name in ["Heading 1","Heading 2"]:
        styles[name].font.name="Times New Roman"; styles[name].font.size=Pt(10)
        styles[name].font.color.rgb=None
        styles[name].paragraph_format.first_line_indent=Pt(0)
        styles[name].paragraph_format.space_before=Pt(8)
        styles[name].paragraph_format.space_after=Pt(4)
    styles["Heading 1"].font.bold=False
    styles["Heading 1"].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
    styles["Heading 2"].font.italic=True
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Pt(0)
    run=p.add_run(content["title"]);run.font.size=Pt(24)
    a=e["author"]
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
    p.add_run(f"{a['name']} · Enrollment: {a['enrollment']}\n")
    r=p.add_run(a["department"]+"\n"+a["university"]+"\n");r.italic=True
    p.add_run(a["email"])
    p.add_run("\nProject repository: ").font.size=Pt(9)
    hyperlink=OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"),p.part.relate_to(content["repository_url"],RELATIONSHIP_TYPE.HYPERLINK,is_external=True))
    link_run=OxmlElement("w:r")
    properties=OxmlElement("w:rPr")
    for tag,attributes in [("w:color",{"w:val":"246A4F"}),
                           ("w:u",{"w:val":"single"}),
                           ("w:sz",{"w:val":"18"}),
                           ("w:rFonts",{"w:ascii":"Times New Roman","w:hAnsi":"Times New Roman"})]:
        element=OxmlElement(tag)
        for key,value in attributes.items():element.set(qn(key),value)
        properties.append(element)
    link_run.append(properties)
    link_text=OxmlElement("w:t");link_text.text=content["repository_url"]
    link_run.append(link_text);hyperlink.append(link_run);p._p.append(hyperlink)
    body=doc.add_section(WD_SECTION_START.CONTINUOUS)
    cols=body._sectPr.find(qn("w:cols"));cols.set(qn("w:num"),"2");cols.set(qn("w:space"),"238")
    def para(text,size=10,bold=False,italic=False,center=False):
        p=doc.add_paragraph()
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
        if center or size!=10:p.paragraph_format.first_line_indent=Pt(0)
        r=p.add_run(text);r.bold=bold;r.italic=italic;r.font.size=Pt(size)
        return p
    para("Abstract—"+content["abstract"],9,bold=True)
    para("Keywords—"+content["keywords"],9,bold=True,italic=True)
    tn=fn=0
    for section in content["sections"]:
        doc.add_paragraph(section["title"],style="Heading 1")
        for b in section["blocks"]:
            if b["type"]=="p":para(b["text"])
            elif b["type"]=="h2":doc.add_paragraph(b["text"],style="Heading 2")
            elif b["type"]=="table":
                tn+=1;title,rows,ratios,note=table_data(b["id"],e)
                roman=["I","II","III","IV","V","VI"][tn-1]
                p=para(f"TABLE {roman}. {title}",8,center=True);p.paragraph_format.keep_with_next=True
                table=doc.add_table(rows=len(rows),cols=len(rows[0]));table.autofit=False
                cw=88.9
                for col,ratio in zip(table.columns,ratios):col.width=Mm(cw*ratio)
                for row_index,row in enumerate(rows):
                    for col_index,cell_text in enumerate(row):
                        cell=table.cell(row_index,col_index);cell.width=Mm(cw*ratios[col_index])
                        p=cell.paragraphs[0];p.paragraph_format.first_line_indent=Pt(0)
                        p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
                        p.paragraph_format.keep_with_next=row_index<len(rows)-1
                        r=p.add_run(str(cell_text));r.font.size=Pt(7.7);r.bold=row_index==0
                    trpr=table.rows[row_index]._tr.get_or_add_trPr()
                    cant=OxmlElement("w:cantSplit");trpr.append(cant)
                tblPr=table._tbl.tblPr
                borders=OxmlElement("w:tblBorders")
                for edge in ("top","bottom"):
                    item=OxmlElement("w:"+edge);item.set(qn("w:val"),"single");item.set(qn("w:sz"),"6");borders.append(item)
                tblPr.append(borders)
                para(note,8)
            elif b["type"]=="figure":
                fn+=1
                p=doc.add_paragraph();p.paragraph_format.first_line_indent=Pt(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next=True
                path=FIG/f"{b['id']}.png"
                with PILImage.open(path) as im:iw,ih=im.size
                w=min(88.9,77*iw/ih)
                p.add_run().add_picture(str(path),width=Mm(w))
                para(f"Fig. {fn}. "+FIGURE_CAPTIONS[b["id"]],8)
    doc.add_paragraph("REFERENCES",style="Heading 1")
    for ref in content["references"]:
        p=para(ref,8.4);p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent=Pt(12);p.paragraph_format.first_line_indent=Pt(-12)
    doc.core_properties.title=content["title"];doc.core_properties.author=a["name"]
    doc.core_properties.subject="Milestone 4 project report; IEEE-style A4 layout"
    doc.save(OUT/"ECG_Milestone4_Report.docx")


class Slide:
    """Shared drawing instructions for an editable PPTX and a matching PDF."""
    def __init__(self,title,subtitle="",dark=False,source=""):
        self.commands=[];self.dark=dark;self.title=title
        self.rect(0,0,960,540,NAVY if dark else PAPER)
        if not dark:
            self.text(38,22,880,18,"MILESTONE 4  /  ECG HEARTBEAT CLASSIFICATION",10,True,TEAL)
            self.text(38,51,884,44,title,30,True,INK)
            if subtitle:self.text(38,105,884,35,subtitle,14,False,MUTED)
        self.rect(38,510,884,1,"355063" if dark else "D5DFE5")
        self.source=source

    def rect(self,x,y,w,h,color,line=None,radius=False):
        assert min(x,y,w,h)>=0 and x+w<=960.1 and y+h<=540.1
        self.commands.append(("rect",x,y,w,h,color,line,radius))

    def text(self,x,y,w,h,content,size=18,bold=False,color=INK,align="left",leading=None):
        font="ArialLocal-Bold" if bold else "ArialLocal"
        lines=[]
        for raw in str(content).split("\n"):
            if not raw:lines.append("");continue
            line=""
            for word in raw.split():
                test=(line+" "+word).strip()
                if pdfmetrics.stringWidth(test,font,size)>w and line:
                    lines.append(line);line=word
                else:line=test
            lines.append(line)
        leading=leading or size*1.18
        assert leading*len(lines)<=h+1, (self.title,content,len(lines),h,leading)
        assert x>=0 and y>=0 and x+w<=960.1 and y+h<=540.1
        self.commands.append(("text",x,y,w,h,lines,size,bold,color,align,leading))

    def image(self,x,y,w,h,path):
        with PILImage.open(path) as im:iw,ih=im.size
        scale=min(w/iw,h/ih);nw=iw*scale;nh=ih*scale
        self.commands.append(("image",x+(w-nw)/2,y+(h-nh)/2,nw,nh,str(path)))

    def card(self,x,y,w,h,label,value,description="",accent=TEAL):
        self.rect(x,y,w,h,"FFFFFF",radius=True)
        self.rect(x,y,4,h,accent)
        self.text(x+18,y+15,w-36,24,label,13,True,MUTED)
        self.text(x+18,y+49,w-36,48,value,30,True,accent)
        if description:self.text(x+18,y+103,w-36,h-110,description,14,False,MUTED)

    def bullet(self,x,y,w,title,body,title_size=18,body_size=16):
        self.rect(x,y+4,6,6,TEAL)
        self.text(x+20,y,w-20,26,title,title_size,True)
        self.text(x+20,y+31,w-20,62,body,body_size,False,MUTED)


def slide_table(s,x,y,widths,rows,header_h=40,row_h=42,size=17):
    for i,row in enumerate(rows):
        h=header_h if i==0 else row_h
        yy=y+header_h+(i-1)*row_h if i else y
        xx=x
        for w,value in zip(widths,row):
            s.rect(xx,yy,w,h,NAVY if i==0 else ("FFFFFF" if i%2 else "E8EFF3"))
            s.text(xx+10,yy+10,w-20,h-12,value,size if i else size-2,i==0,"FFFFFF" if i==0 else INK)
            xx+=w


def render_deck_pdf(slides,e):
    path=OUT/"ECG_Milestone4_Presentation.pdf"
    c=canvas.Canvas(str(path),pagesize=(960,540))
    c.setTitle("ECG heartbeat classification — Milestone 4")
    c.setAuthor(e["author"]["name"])
    for s in slides:
        for cmd in s.commands:
            if cmd[0]=="rect":
                _,x,y,w,h,fill,line,rounded=cmd
                c.setFillColor(colors.HexColor("#"+fill))
                c.setStrokeColor(colors.HexColor("#"+(line or fill)))
                if rounded:c.roundRect(x,540-y-h,w,h,7,fill=1,stroke=bool(line))
                else:c.rect(x,540-y-h,w,h,fill=1,stroke=bool(line))
            elif cmd[0]=="text":
                _,x,y,w,h,lines,size,bold,col,align,leading=cmd
                font="ArialLocal-Bold" if bold else "ArialLocal"
                c.setFont(font,size);c.setFillColor(colors.HexColor("#"+col))
                for i,line in enumerate(lines):
                    yy=540-y-size-i*leading
                    if align=="center":c.drawCentredString(x+w/2,yy,line)
                    elif align=="right":c.drawRightString(x+w,yy,line)
                    else:c.drawString(x,yy,line)
            elif cmd[0]=="image":
                _,x,y,w,h,path=cmd;c.drawImage(path,x,540-y-h,width=w,height=h,mask="auto")
        c.showPage()
    c.save()


def render_deck_pptx(slides,e):
    prs=Presentation();prs.slide_width=Inches(13+1/3);prs.slide_height=Inches(7.5)
    prs.core_properties.title="ECG heartbeat classification — Milestone 4"
    prs.core_properties.author=e["author"]["name"]
    notes=(OUT/"PRESENTATION_NOTES.txt").read_text() if (OUT/"PRESENTATION_NOTES.txt").exists() else ""
    sections=re.split(r"(?m)^SLIDE \d+[^\n]*\n",notes)
    def units(v):return Inches(v/72)
    for i,s in enumerate(slides):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        for cmd in s.commands:
            if cmd[0]=="rect":
                _,x,y,w,h,fill,line,rounded=cmd
                shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                             units(x),units(y),units(w),units(h))
                shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(fill)
                if line:shape.line.color.rgb=RGBColor.from_string(line)
                else:shape.line.fill.background()
                if rounded:shape.adjustments[0]=.04
            elif cmd[0]=="text":
                _,x,y,w,h,lines,size,bold,col,align,leading=cmd
                shape=slide.shapes.add_textbox(units(x),units(y),units(w),units(h))
                tf=shape.text_frame;tf.clear();tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.TOP
                tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
                from pptx.enum.text import PP_ALIGN
                for j,line in enumerate(lines):
                    p=tf.paragraphs[0] if j==0 else tf.add_paragraph()
                    p.text=line;p.font.name="Arial";p.font.size=PptPt(size);p.font.bold=bold
                    p.font.color.rgb=RGBColor.from_string(col)
                    p.space_before=p.space_after=PptPt(0);p.line_spacing=PptPt(leading)
                    p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[align]
            elif cmd[0]=="image":
                _,x,y,w,h,path=cmd;slide.shapes.add_picture(path,units(x),units(y),width=units(w),height=units(h))
        if len(sections)>i+1:
            slide.notes_slide.notes_text_frame.text=sections[i+1].split("TWO-MINUTE")[0].strip()
        else:
            slide.notes_slide.notes_text_frame.text=(f"Slide {i+1}: {s.title}. "+s.source+
                " See PRESENTATION_NOTES.txt for the complete speaking and demonstration guide.")
    prs.save(OUT/"ECG_Milestone4_Presentation.pptx")


def collect_evidence():
    import sys
    sys.path.insert(0, str(ROOT))
    from ecg_pipeline import APP_MODEL_PATH
    model = APP_MODEL_PATH
    manifest = read_json(model.parent / 'manifest.json')
    validation = read_json(model.parent / 'se_resnet1d_validation_metrics.json')
    benchmark = ROOT / 'reports/deep_learning' / model.parent.name / 'benchmark'
    bm = read_json(benchmark / 'manifest.json')
    test = read_json(benchmark / 'se_resnet1d_test_metrics.json')
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    assert bm['status'] == 'complete' and bm['checkpoint_sha256'] == digest
    assert bm['dataset_sha256'] == manifest['dataset_sha256']
    assert bm['checkpoint_epoch'] == manifest['best_epoch'] == 50
    assert manifest['architecture'] == bm['architecture'] == 'se_resnet1d'
    assert manifest['class_codes'] == bm['class_codes'] == CLASSES
    assert abs(validation['macro_f1'] - bm['validation_macro_f1']) < 1e-10
    assert abs(test['macro_f1'] - bm['test_macro_f1']) < 1e-10
    original = read_json(ROOT / 'reports/csv/comparison.json')
    tuned = read_json(ROOT / 'reports/deep_learning/resnet1d_tuned_mps_seed42/benchmark/resnet1d_test_metrics.json')
    external = read_json(ROOT / 'reports/image_import/external_images.json')
    assert external['checkpoint_sha256'] == digest
    assert len(external['examples']) == 4
    for row in external['examples']:
        path = ROOT / row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['image_sha256']
    reliability = read_json(ROOT / 'reports/deep_learning/se_resnet1d_calibrated_seed42/reliability_report.json')
    assert reliability['checkpoint_sha256'] == digest
    evidence = {
        'author': read_json(OUT / 'source/author.json'),
        'manifest': manifest, 'validation': validation, 'test': test,
        'cnn_test': original['results']['cnn']['test'], 'tuned_test': tuned,
        'reliability': reliability, 'external': external,
        'checkpoint_relative_path': str(model.relative_to(ROOT)),
        'checkpoint_sha256': digest,
        'format_status': 'IEEE conference-style A4, two columns; teacher template supplied as screenshots only',
        'source_paths': [str(model.parent.relative_to(ROOT)), str(benchmark.relative_to(ROOT)),
                         'reports/csv/comparison.json', 'reports/image_import/external_images.json',
                         'testing samples/teacher demo/external_sources.json'],
    }
    (OUT / 'evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence


def make_figures(e):
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.4, 4.6)); ax.axis('off')
    stages = [('Input: one prepared heartbeat', '1 channel x 187 normalized samples'),
              ('Convolutional stem', '32 channels; kernel 7; BatchNorm and ReLU'),
              ('Three residual blocks with SE gates', '32 / 64 / 128 channels; kernel-5 convolutions'),
              ('Four temporal pooling bins', '512 features; dense 64; dropout 0.1'),
              ('Five logits and calibrated scores', 'softmax(logits / 2.854); N, S, V, F, Q')]
    for i, (title, desc) in enumerate(stages):
        y = .86 - i * .185
        ax.add_patch(FancyBboxPatch((.04, y-.065), .92, .13, boxstyle='round,pad=0.015', fc='#F0F6F2', ec='#184D3F'))
        ax.text(.5, y+.018, title, ha='center', va='center', fontsize=10.5, weight='bold')
        ax.text(.5, y-.027, desc, ha='center', va='center', fontsize=8.5)
        if i < 4: ax.annotate('', (.5,y-.112), (.5,y-.085), arrowprops={'arrowstyle':'->','color':'#526573'})
    fig.savefig(FIG/'architecture.png', dpi=220, bbox_inches='tight', facecolor='white'); plt.close(fig)
    cm = np.asarray(e['test']['confusion_matrix']); norm = cm/cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4,4.5))
    ax.imshow(norm, cmap='Greens', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f'{cm[i,j]:,}\n{norm[i,j]*100:.1f}%',ha='center',va='center',fontsize=9,
                    color='white' if norm[i,j]>.55 else '#172C3A')
    ax.set_xticks(range(5), CLASSES); ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel('Predicted category'); ax.set_ylabel('Dataset reference category')
    ax.set_title('Prepared-signal test benchmark', fontsize=12, pad=12)
    fig.tight_layout(); fig.savefig(FIG/'confusion.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(fig)
    history = read_json(ROOT/'models/deep/se_resnet1d_calibrated_seed42/history.json')
    fig, axes = plt.subplots(1,2,figsize=(8,3))
    axes[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],color='#184D3F')
    axes[0].set_ylabel('Weighted training loss')
    axes[1].plot([h['epoch'] for h in history],[h['validation_macro_f1'] for h in history],color='#184D3F')
    axes[1].set_ylabel('Validation macro F1')
    for a in axes:a.set_xlabel('Epoch');a.grid(alpha=.15)
    fig.tight_layout();fig.savefig(FIG/'learning.png',dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig)
    fig, ax=plt.subplots(figsize=(7.5,3.8)); ax.axis('off')
    nodes=[(.02,.68,.42,.25,'Prepared CSV','Validate 187 finite normalized values'),
           (.56,.68,.42,.25,'ECG image: experimental','Crop / align / digitize / extract beats'),
           (.16,.31,.68,.21,'Shared SE residual classifier','Learned weights; labels never enter inference'),
           (.16,.00,.68,.20,'Scores, review status and export','Temperature scaling; uncertain cases flagged')]
    for x,y,w,h,t,d in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01',fc='#F0F6F2',ec='#184D3F'))
        ax.text(x+w/2,y+h*.67,t,ha='center',va='center',fontsize=10,weight='bold')
        ax.text(x+w/2,y+h*.29,d,ha='center',va='center',fontsize=8.4)
    for p,q in [((.23,.67),(.4,.54)),((.77,.67),(.6,.54)),((.5,.30),(.5,.22))]:
        ax.annotate('',q,p,arrowprops={'arrowstyle':'->','color':'#526573'})
    fig.savefig(FIG/'pipeline.png',dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)
    # Contact sheet of actual prepared external image files, never regenerated traces.
    sheet=PILImage.new('RGB',(1500,4*190),'white'); draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(e['external']['examples']):
        image=PILImage.open(ROOT/row['image']).convert('RGB'); image.thumbnail((1450,145))
        sheet.paste(image,(25,i*190+30));draw.text((25,i*190+8),f"{Path(row['image']).name}: {row['source_condition']}",fill='#172C3A')
    sheet.save(FIG/'external_images.png')


def table_data(table_id, e):
    m=e['manifest']
    if table_id=='dataset':
        rows=[['Class','Train','Validation','Test']]
        for i,c in enumerate(CLASSES):rows.append([c,f"{m['train_class_counts'][i]:,}",f"{m['validation_class_counts'][i]:,}",f"{m['test_class_counts'][i]:,}"])
        rows.append(['Total','70,043','17,511','21,892'])
        return 'DATA SPLITS AND CLASS COUNTS',rows,[.14,.28,.30,.28],'The CSVs contain heartbeat rows without patient identifiers.'
    if table_id=='comparison':
        rows=[['Model','Accuracy','Macro F1']]
        for title,key in [('Original CNN','cnn_test'),('Tuned ResNet','tuned_test'),('SE ResNet (active)','test')]:
            v=e[key];rows.append([title,f"{v['accuracy']*100:.2f}%",f"{v['macro_f1']:.4f}"])
        return 'COMPARISON ON THE EXISTING TEST SET',rows,[.48,.26,.26],'All three models use the same 21,892 test beats, which were inspected in earlier experiments.'
    if table_id=='per_class':
        rows=[['Class','Precision','Recall','F1','Support']]
        for c in CLASSES:
            p=e['test']['per_class'][c]
            rows.append([c,f"{p['precision']:.4f}",f"{p['recall']:.4f}",f"{p['f1-score']:.4f}",f"{int(p['support']):,}"])
        return 'TEST RESULTS FOR EACH CLASS',rows,[.11,.23,.22,.21,.23],'These scores describe prepared heartbeat signals. Support is the number of reference beats.'
    if table_id=='external':
        rows=[['File','Source condition','Outputs','Beats','Review']]
        for r in e['external']['examples']:
            counts=', '.join(f'{n} {c}' for c,n in r['prediction_counts'].items() if n)
            rows.append([f"{r['number']:02d}",r['source_condition'],counts,str(r['beat_count']),str(r['review_count'])])
        return 'RESULTS FROM FOUR PUBLISHED ECG IMAGES',rows,[.10,.38,.22,.15,.15],'Outputs show predicted beat counts. Crops were selected manually; beat-level reference labels are unavailable.'
    raise ValueError(table_id)


FIGURE_CAPTIONS={
    'pipeline':'How CSV signals and ECG images reach the same classifier. Category labels are used to check results, not as prediction inputs.',
    'architecture':'The 1D SE ResNet used in this project. Each residual block includes channel attention, followed by four-bin pooling and classification.',
    'confusion':'Correct predictions appear on the diagonal. Each cell shows its count and share of the true class on the prepared-signal test set.',
    'learning':'Training loss and validation macro F1 across 50 epochs. The best validation checkpoint was saved at epoch 50.',
}


def build_content(e):
    """Read the editable paper text and refresh the recorded image counts."""
    content = read_json(OUT / 'source/report_content.json')
    content['repository_url'] = REPOSITORY_URL
    successful = sum(row['status'] == 'converted' for row in e['external']['examples'])
    beats = sum(row['beat_count'] for row in e['external']['examples'])
    review = sum(row['review_count'] for row in e['external']['examples'])
    external = content['sections'][5]['blocks'][-1]
    external['text'] = (
        f'The four published images produced {successful} successful conversions and {beats} heartbeat windows. '
        f'{review} windows were flagged for review. Table IV includes the actual outputs, including the '
        'source described as ventricular-paced, which received two N predictions without review flags. '
        'This shows why a confident image-derived output still needs caution. The source descriptions '
        'refer to recording conditions and do not provide a reference label for every extracted beat. '
        'For example, atrial flutter is not the same task as identifying isolated supraventricular '
        'ectopic beats. Image accuracy, precision, recall, and F1 are therefore not calculated from '
        'these four files.'
    )
    return content


def make_slides(e):
    a=e['author']; slides=[]
    s=Slide('Title',dark=True)
    s.text(46,43,868,20,'BENNETT UNIVERSITY  /  MILESTONE 4',12,True,'CFF58D')
    s.text(46,111,870,160,'ECG Heartbeat\nClassification',46,True,'FFFFFF',leading=55)
    s.text(48,280,850,64,'Learning heartbeat patterns with a 1D SE ResNet\nCSV input and an experimental image workflow',23,False,'D3E6DB')
    s.rect(48,365,72,4,'CFF58D')
    s.text(48,397,850,27,f"{a['name']}  |  {a['enrollment']}",20,True,'FFFFFF')
    s.text(48,436,850,40,a['department'],14,False,'D3E6DB')
    s.text(48,478,850,22,a['email'],13,False,'D3E6DB');slides.append(s)

    s=Slide('From a heartbeat to five category scores','The classifier reads one prepared waveform at a time.',source='Dataset and category background: report references [1], [2].')
    s.image(40,156,430,282,FIG/'pipeline.png')
    s.text(48,447,418,47,'Images are converted to waveforms. Q is a category; uncertainty is shown separately.',16,False,MUTED)
    slide_table(s,500,155,[65,355],[['Code','Dataset group'],['N','Normal-category group'],['S','Supraventricular ectopic'],['V','Ventricular ectopic'],['F','Fusion'],['Q','Unclassifiable / paced']],header_h=36,row_h=47,size=17)
    slides.append(s)

    s=Slide('Data used to train and test the model','109,446 prepared heartbeats · 187 normalized values per heartbeat',source='Counts and saved split rows come from the training manifest. Patient separation is unverified.')
    s.card(40,156,280,160,'TRAINING','70,043','Learn the model weights')
    s.card(340,156,280,160,'VALIDATION','17,511','Choose the best saved model')
    s.card(640,156,280,160,'EXISTING TEST','21,892','Measure the selected model')
    s.text(42,343,870,27,'Validation support: N 14,494 · S 445 · V 1,158 · F 128 · Q 1,286',16,True)
    s.rect(40,397,880,83,'E9F1E9',radius=True)
    s.text(58,413,843,56,'The CSVs contain no patient IDs, so performance on new patients is unverified. This test set was inspected in earlier project experiments.',17,False,INK)
    slides.append(s)

    s=Slide('How our SE ResNet reads a heartbeat','214,433 trainable parameters · trained from scratch on 1D signals',source='Model code: ecg_models.py. Residual learning and SE attention: report [3], [4].')
    s.image(40,149,460,345,FIG/'architecture.png')
    s.bullet(530,164,385,'Residual shortcuts','Carry an earlier representation forward while the block learns a transformation.',body_size=16)
    s.bullet(530,278,385,'Feature importance','SE learns how much weight to give each feature channel for the input heartbeat.',body_size=16)
    s.bullet(530,392,385,'Pooling and classification','Four summaries per channel feed a classifier that produces five category outputs.',body_size=16)
    slides.append(s)

    s=Slide('How the model was trained','Validation macro F1 was used to choose the best checkpoint.',source='Training settings and history are saved. AdamW: report [5]. All models reuse the saved split.')
    rows=[['Training setting','Value used'],['Optimizer / learning rate','AdamW / 0.001; cosine decay to 0.00001'],['Batch / seed / weight decay','256 / 42 / 0.0001'],['Class imbalance','Square-root inverse-frequency class weights'],['Epochs / best checkpoint','50 epochs / epoch 50'],['Starting widths compared','16 and 32 channels; 32 selected']]
    slide_table(s,40,154,[295,585],rows,header_h=36,row_h=45,size=17)
    s.text(45,447,870,48,'The model, training settings, split rows and learning history are saved. Only one seed was tested, so run-to-run stability still needs checking.',16,False,MUTED)
    slides.append(s)

    s=Slide('Results compared with earlier models','All three models were checked on the same 21,892 prepared test beats.',source='Saved test metrics for CNN, tuned ResNet and SE ResNet. These results do not measure photo accuracy.')
    rows=[['Model','Accuracy','Macro F1']]
    for name,key in [('Original 1D CNN','cnn_test'),('Tuned 1D ResNet','tuned_test'),('SE ResNet: final','test')]:
        v=e[key];rows.append([name,f"{v['accuracy']*100:.2f}%",f"{v['macro_f1']:.4f}"])
    slide_table(s,40,155,[420,230,230],rows,header_h=40,row_h=53,size=20)
    s.card(40,381,280,112,'MACRO PRECISION','94.35%')
    s.card(340,381,280,112,'MACRO RECALL','92.00%')
    s.card(640,381,280,112,'VALIDATION MACRO F1','0.9413')
    slides.append(s)

    s=Slide('Where the model still makes mistakes','The class-level results show what overall accuracy can hide.',source='Test confusion matrix and per-class scores for the final model. The test set has 162 F beats.')
    s.image(40,149,490,347,FIG/'confusion.png')
    s.bullet(555,163,360,'S beats are harder','S test F1 is 0.8612. Some S beats are predicted as N.',body_size=16)
    s.bullet(555,277,360,'F has few examples','F test F1 is 0.8411, based on only 162 test beats.',body_size=16)
    s.bullet(555,391,360,'What needs testing next','Use different patients across splits, repeat seeds and add a new external test.',body_size=16)
    slides.append(s)

    s=Slide('Understanding the model score','A score describes one heartbeat; accuracy describes the test set.',source='Temperature scaling [6] was fitted on validation beats. Calibration on patient photos is unverified.')
    s.card(40,157,425,170,'AN UNCERTAIN DATASET S EXAMPLE','S 43.6%','V is close at 39.7%',accent=ORANGE)
    s.card(495,157,425,170,'CALIBRATION TEMPERATURE','2.8541','Rescales scores; predicted categories stay the same')
    s.text(45,354,870,57,'Ask for review if the top score is below 80%, or the top-two gap is below 20 percentage points. Keep flagged beats in the evaluation.',20,True)
    s.text(45,432,870,55,'Prepared-test ECE fell from 0.00947 to 0.00156. Calibration makes scores more reliable; it does not correct the winning category.',17,False,MUTED)
    slides.append(s)

    s=Slide('Trying four published ECG images','Examples 07–10 use source-image pixels, with preparation recorded.',source='Images: PhysioNet eye-tracking ECG dataset [7]. Counts describe extraction and predictions, not accuracy.')
    rows=[['Image','Source description','Predicted beats','Flagged / total']]
    for row in e['external']['examples']:
        counts=', '.join(f'{n} {c}' for c,n in row['prediction_counts'].items() if n)
        rows.append([f"{row['number']:02d}",row['source_condition'],counts,f"{row['review_count']} / {row['beat_count']}"])
    slide_table(s,40,153,[70,380,280,150],rows,header_h=36,row_h=44,size=16)
    s.text(45,408,870,80,'Example 10 comes from a paced recording but produces two N predictions. These files have no reference label for every extracted beat, so image accuracy and F1 are not reported.',16,False,ORANGE)
    slides.append(s)

    s=Slide('Work completed and next steps','The application works; new-patient and photo performance still need testing.',source='The report provides the full method, comparisons, references and remaining limitations.')
    s.bullet(40,159,425,'Live demonstration','Upload a CSV, then an external image. Inspect the waveform, scores and review flags.',body_size=16)
    s.bullet(40,280,425,'Work completed','Data preparation, model comparisons, calibration, image conversion and the application.',body_size=16)
    s.bullet(500,159,420,'Measured result','98.79% prepared-test accuracy and macro F1 of 0.9312. Image accuracy is still unmeasured.',body_size=16)
    s.bullet(500,280,420,'Next steps','Separate patients across splits, label an image test set and improve lead and beat detection.',body_size=16)
    s.rect(40,422,880,67,'E9F1E9',radius=True)
    s.text(58,438,843,43,'N does not establish patient health, and Q is not a general noise detector. Clinical use of this application has not been validated.',17,False,INK)
    slides.append(s)
    assert len(slides)==10
    for i,s in enumerate(slides,1):
        s.text(39,518,830,17,s.source or 'Mohd Saif Khan · S24CSEU0337 · November 2026',8.5,False,'B7D2C3' if s.dark else MUTED)
        s.text(883,518,38,17,f'{i:02d} / 10',9,True,'B7D2C3' if s.dark else MUTED,align='right')
    return slides


def write_notes(e):
    notes=[
      ('Project overview','Good morning. This project takes a prepared ECG heartbeat and predicts one of five dataset categories. It began with a basic CNN, and the final version uses a 1D residual network with SE attention. I will explain how the model works, what improved, and what the image tests still struggle with.'),
      ('Input and output','The diagram shows two routes into the same model. A CSV already contains waveform values. An image first needs to be converted into a waveform. The classifier receives 187 normalized values for one heartbeat and returns scores for N, S, V, F and Q. N is a dataset group; it does not establish patient health. Q is also a learned group. Uncertain results have a separate review warning.'),
      ('Data and split','Each row represents one heartbeat. There are 70,043 training beats, 17,511 validation beats and 21,892 test beats. Training updates the weights, validation helps select the model, and testing measures the selected model. The same saved rows are used in the comparisons. The CSVs have no patient IDs, and the test set was inspected earlier, so I cannot claim an untouched or patient-separated test.'),
      ('How the model works','Convolutional layers learn waveform features. A residual shortcut carries an earlier representation forward and adds it to the block’s learned transformation. SE learns how much to scale each feature channel. These channels are internal representations, not ECG leads. The three blocks use 32, 64 and 128 channels. Four temporal summaries per channel feed a 64-unit dense layer and five outputs. The model has 214,433 learned weights and biases and was trained from scratch.'),
      ('How training works','AdamW updates the weights after each batch of 256 heartbeats. Class weights give rare categories more influence on the loss. A cosine schedule gradually reduces the learning rate. One epoch is a complete pass through the training data. The selected run completed 50 epochs, and epoch 50 had the best validation macro F1. Starting widths of 16 and 32 were compared, and 32 was selected. Several settings changed together, so I cannot give attention alone the credit for the improvement.'),
      ('Comparing the results','The original CNN reached 95.91% accuracy and 0.8223 macro F1. The final SE ResNet reaches 98.79% and 0.9312 on the same existing test beats. Macro F1 gives each class equal weight, which matters because N is much more common than F. Macro precision is 94.35% and macro recall is 92.00%. This table measures prepared signals; image performance needs its own evaluation.'),
      ('Reading the errors','In this confusion matrix, rows are the reference categories and columns are predictions. Correct predictions lie on the diagonal. S and F are still harder: their test F1 scores are 0.8612 and 0.8411. There are only 162 F test beats. I would next check whether these results hold across different patients, more training seeds and a new external test.'),
      ('Understanding a score','This example has the dataset label S, but its scores are S 43.6% and V 39.7%. The alternatives are close, so the app asks for review. Temperature scaling makes scores better match observed correctness; it leaves the winning category unchanged. The review rule uses a top score below 80% or a top-two gap below 20 percentage points. It cannot catch every mistake, and calibration has not been verified on patient photos.'),
      ('Published ECG images','Examples 01–06 are plots of dataset signals. Examples 07–10 are crops from published PhysioNet ECG images. Their sources and preparation are documented. Together they yield 34 windows and 10 review flags. The table keeps the mixed results visible: the paced source gives two N predictions. Source descriptions are recording conditions, not labels for every extracted beat, so I do not calculate image accuracy or F1 from these four files.'),
      ('Demonstration and next steps','For the demonstration, I will upload a CSV and then an external image, inspect the waveform and scores, and show the exported results. The work brings together data preparation, model experiments, calibration, image conversion and the interface. My next priorities are patient-separated testing and an independently labeled image set. The current application is an educational prototype and has not been validated for clinical use.')]
    text='MILESTONE 4 — PRESENTATION AND DEMONSTRATION NOTES\n\nUse these notes as prompts and rehearse in your own words.\n\n'
    for i,(title,body) in enumerate(notes,1):text+=f'SLIDE {i} — {title}\n{body}\n\n'
    text+='LIVE COMMAND\n.venv/bin/python -m streamlit run app.py\nhttp://localhost:8501\n\n'
    text+='IMAGE CHECKS\nSee testing samples/teacher demo/EXTERNAL_IMAGES.md for sources, preparation and actual model outputs. Use the paper-image route, not the prepared-plot override, for images 07–10.\n'
    (OUT/'PRESENTATION_NOTES.txt').write_text(text)


def render_previews():
    import pymupdf
    results={}
    for name,kind in [('ECG_Milestone4_Report.pdf','report'),('ECG_Milestone4_Presentation.pdf','slides')]:
        document=pymupdf.open(OUT/name);thumbs=[]
        for old in PREVIEW.glob(f'{kind}_*.png'):
            match=re.fullmatch(rf'{kind}_([0-9]+)\.png',old.name)
            if match and int(match.group(1))>len(document):old.unlink()
        for i,page in enumerate(document):
            pix=page.get_pixmap(matrix=pymupdf.Matrix(1.15,1.15),alpha=False)
            im=PILImage.frombytes('RGB',[pix.width,pix.height],pix.samples);im.save(PREVIEW/f'{kind}_{i+1:02d}.png')
            im.thumbnail((480,650) if kind=='report' else (480,270))
            tile=PILImage.new('RGB',(500,690) if kind=='report' else (500,306),'#DFE8DF')
            tile.paste(im,((tile.width-im.width)//2,12));ImageDraw.Draw(tile).text((12,tile.height-25),f'{kind.capitalize()} {i+1}',fill='#173E32');thumbs.append(tile)
        columns=2 if kind=='report' else 3
        sheet=PILImage.new('RGB',(columns*thumbs[0].width,((len(thumbs)+columns-1)//columns)*thumbs[0].height),'#DFE8DF')
        for i,tile in enumerate(thumbs):sheet.paste(tile,((i%columns)*tile.width,(i//columns)*tile.height))
        sheet.save(PREVIEW/f'{kind}_contact_sheet.png')
        alltext='\n'.join(p.get_text() for p in document)
        for expected in ['Mohd Saif Khan','S24CSEU0337','98.79%','0.9312']:assert expected in alltext, (kind,expected)
        assert '94.83%' not in alltext and 'test inference is deferred' not in alltext
        if kind=='slides':assert len(document)==10
        else:assert all(abs(p.rect.width-595.276)<1 and abs(p.rect.height-841.89)<1 for p in document)
        results[kind+'_pages']=len(document);results[kind+'_text_characters']=len(alltext)
        document.close()
    return results


def write_start_here(e,checks):
    text=f'''MILESTONE 4 — CURRENT SUBMISSION

Upload these two primary files to LMS:
  ECG_Milestone4_Report.pdf — {checks['report_pages']} pages; IEEE conference-style A4, two columns
  ECG_Milestone4_Presentation.pptx — 10 editable slides; compatible with PowerPoint/Keynote

Also supplied:
  ECG_Milestone4_Report.docx — editable paper
  ECG_Milestone4_Presentation.pdf — presentation backup for Mac Preview
  PRESENTATION_NOTES.txt — speaking notes and live demonstration
  evidence.json — exact model and metric provenance

Author: {e['author']['name']} / {e['author']['enrollment']}
Email: {e['author']['email']}
Active checkpoint: {e['checkpoint_relative_path']}
SHA-256: {e['checkpoint_sha256']}

Prepared-signal benchmark: 98.79% accuracy; macro F1 0.9312.
These are not real-image accuracy figures. Examples 07–10 are source-image
crops with documented preparation; see testing samples/teacher demo/EXTERNAL_IMAGES.md.
Source recording diagnoses are not beat-level five-class annotations.

The report follows IEEE conference-style A4 two-column formatting with Times
New Roman text, numbered sections, captions and bracketed references. The
teacher's exact DOCX file was not available; only template screenshots were
provided. Slides use a readable 16:9 academic layout and cite the report;
IEEE conference paper formatting is not a separate universal slide standard.

Run from the project folder:
  .venv/bin/python -m streamlit run app.py
  http://localhost:8501

Rebuild documents with source/build_submission.py in an environment containing
the project dependencies plus source/requirements-docs.txt. Document tools
are separate from application dependencies. From the project root:
  .venv/bin/python -m pip install -r submission/Milestone_4/source/requirements-docs.txt
  .venv/bin/python -B submission/Milestone_4/source/build_submission.py
'''
    (OUT/'START_HERE.txt').write_text(text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-previews',action='store_true');args=parser.parse_args()
    for directory in [OUT,FIG,PREVIEW]:directory.mkdir(parents=True,exist_ok=True)
    register_fonts();e=collect_evidence();make_figures(e)
    content=build_content(e)
    (OUT/'source/report_content.json').write_text(json.dumps(content,indent=2)+'\n')
    build_report_pdf(content,e);build_report_docx(content,e)
    write_notes(e);slides=make_slides(e);render_deck_pdf(slides,e);render_deck_pptx(slides,e)
    checks=render_previews() if not args.skip_previews else {'report_pages':'unverified','slides_pages':10}
    write_start_here(e,checks)
    print(json.dumps({'output':str(OUT),**checks},indent=2))


if __name__ == "__main__":
    main()
