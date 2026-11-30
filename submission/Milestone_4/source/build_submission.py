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
                 f"<i>{escape(a['department'])}<br/>{escape(a['university'])}</i><br/>{escape(a['email'])}")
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
        return 'PREPARED-SIGNAL PARTITIONS',rows,[.14,.28,.30,.28],'Beat-level splits; patient independence cannot be verified from these CSVs.'
    if table_id=='comparison':
        rows=[['Model','Accuracy','Macro F1']]
        for title,key in [('Original CNN','cnn_test'),('Tuned ResNet','tuned_test'),('SE ResNet (active)','test')]:
            v=e[key];rows.append([title,f"{v['accuracy']*100:.2f}%",f"{v['macro_f1']:.4f}"])
        return 'EXISTING CSV TEST BENCHMARK',rows,[.48,.26,.26],'Same 21,892 supplied test rows. This benchmark was inspected in earlier experiments.'
    if table_id=='per_class':
        rows=[['Class','Precision','Recall','F1','Support']]
        for c in CLASSES:
            p=e['test']['per_class'][c]
            rows.append([c,f"{p['precision']:.4f}",f"{p['recall']:.4f}",f"{p['f1-score']:.4f}",f"{int(p['support']):,}"])
        return 'ACTIVE MODEL PER-CLASS TEST RESULTS',rows,[.11,.23,.22,.21,.23],'Scores describe prepared waveforms, not external photographs.'
    if table_id=='external':
        rows=[['File','Source condition','Outputs','Beats','Review']]
        for r in e['external']['examples']:
            counts=', '.join(f'{c}{n}' for c,n in r['prediction_counts'].items() if n)
            rows.append([f"{r['number']:02d}",r['source_condition'],counts,str(r['beat_count']),str(r['review_count'])])
        return 'EXTERNAL IMAGE EXTRACTION CHECK',rows,[.10,.38,.22,.15,.15],'Outputs count the predicted classes. Crops are manually selected; no beat-level reference labels or image accuracy/F1.'
    raise ValueError(table_id)


FIGURE_CAPTIONS={
    'pipeline':'CSV and experimental image inputs share the same saved classifier. Reference labels are excluded from inference.',
    'architecture':'Implemented one-dimensional residual network with squeeze-and-excitation (SE) channel gates and four-bin temporal pooling.',
    'confusion':'Test confusion matrix for the active model: counts and percentages within each true class. This is a prepared-signal benchmark.',
    'learning':'Recorded training loss and validation macro F1 over 50 epochs. Epoch 50 was selected before the separate test evaluation.',
}


def build_content(e):
    def p(t):return {'type':'p','text':t}
    def h(t):return {'type':'h2','text':t}
    def table(t):return {'type':'table','id':t}
    def figure(t):return {'type':'figure','id':t}
    def section(t,blocks):return {'title':t,'blocks':blocks}
    success=sum(r['status']=='converted' for r in e['external']['examples'])
    beats=sum(r['beat_count'] for r in e['external']['examples'])
    review=sum(r['review_count'] for r in e['external']['examples'])
    return {
      'title':'ECG Heartbeat Classification Using a One-Dimensional Residual Network with Channel Attention',
      'abstract':('This project implements a five-category electrocardiogram heartbeat classifier and a local signal-analysis application. '
      'The prepared dataset contains 109,446 beats, each represented by 187 normalized samples. A fixed beat-level split supplies '
      '70,043 training, 17,511 validation, and 21,892 test examples. The active architecture combines one-dimensional residual '
      'blocks, squeeze-and-excitation channel gates, and temporal-bin pooling, with 214,433 trainable parameters. Training uses '
      'square-root inverse-frequency class weights, AdamW, and a cosine learning-rate schedule. The selected checkpoint achieves '
      '98.79% accuracy and 0.9312 macro F1 on the existing prepared-signal test benchmark, compared with 95.91% and 0.8223 '
      'for the original CNN. Temperature scaling improves score reliability without changing predicted classes. The application '
      'supports prepared CSVs and experimental image digitization, with explicit review flags for ambiguous outputs. Four '
      'externally sourced ECG images extend testing beyond locally rendered plots. These are crop-assisted extraction checks, '
      'not a labeled photograph benchmark. Missing patient identifiers, prior test inspection, one training seed, and unverified '
      'image-domain calibration limit generalization claims. The contribution is an integrated and traceable educational prototype.'),
      'keywords':'electrocardiogram; heartbeat classification; residual learning; channel attention; calibration; ECG digitization',
      'sections':[
        section('I. INTRODUCTION',[
          p('An electrocardiogram (ECG) represents cardiac electrical activity. This project addresses heartbeat categorization: '
            'given one prepared waveform, predict one of five dataset groups. The task differs from diagnosing a patient or '
            'interpreting all findings in a complete twelve-lead examination. The MIT-BIH Arrhythmia Database supplies the '
            'foundational recording resource [1].'),
          p('The original system used a one-dimensional convolutional neural network (CNN). Development focused on better '
            'minority-category performance, transparent confidence reporting, and a practical upload interface. The final '
            'system uses a residual model with channel attention; historical models remain comparison artifacts. The objectives '
            'are to improve measured accuracy and macro F1 on the existing protocol, preserve reproducibility, and expose the '
            'additional difficulties of extracting signals from independently sourced images. Fig. 1 shows the workflow.'),
          figure('pipeline')]),
        section('II. RELATED WORK',[
          p('Kachuee, Fazeli, and Sarrafzadeh investigated deep representations for ECG heartbeat classification [2]. Their work '
            'provides context for learning from short prepared sequences. This project does not reproduce their entire protocol '
            'or directly compare published accuracy across different splits. All reported project metrics are read from locally '
            'saved experiment artifacts.'),
          p('Residual learning uses shortcuts across learned transformations [3]. Squeeze-and-excitation (SE) blocks learn '
            'channel-wise gates from globally aggregated features [4]. Here, these established methods are adapted to a short '
            'one-dimensional input. The network is a custom residual CNN, not standard image ResNet-18 and not a newly invented '
            'learning algorithm. AdamW supplies decoupled weight decay [5]. Scalar temperature scaling is used for post-training '
            'score calibration [6]. The engineering contribution combines these methods with controlled split reuse and an '
            'auditable application.')]),
        section('III. DATA AND EVALUATION PROTOCOL',[
          h('A. Prepared Waveforms and Labels'),
          p('The local prepared MIT-BIH-derived archive contains 109,446 rows of 187 finite amplitudes normalized to [0, 1]. '
            'The supplied training partition contains 87,554 beats. Stratified splitting produces 70,043 optimization and '
            '17,511 validation beats; the supplied test partition contains 21,892 beats. Table I records support. No category '
            'label is included among the model features.'),
          p('The fixed output order is N, S, V, F, and Q: normal-category group, supraventricular ectopic, ventricular ectopic, '
            'fusion, and unclassifiable/paced grouping. N is broader than a claim of normal patient health; in the grouping '
            'used by the project, bundle-branch-block beats can belong to N. Q is a learned category rather than a general '
            'image-quality or uncertainty detector.'),
          table('dataset'),h('B. Selection and Measurement'),
          p('Model runs reuse identical saved training and validation indices after checking the dataset SHA-256 digest. '
            'Training rows update weights; validation macro F1 selects checkpoints and compares prespecified configurations. '
            'The selected model is frozen before its separately recorded test evaluation. However, the supplied test '
            'benchmark has been inspected in earlier project experiments and demonstrations and is not a pristine final holdout.'),
          p('Accuracy is the fraction of correctly classified beats. Per-class precision measures correct predictions among '
            'predictions of that class; recall measures recovered beats among reference beats of that class. F1 is '
            '2PR/(P+R), with zero assigned when the denominator is zero. Macro F1 averages the five class F1 values equally, '
            'making errors in rare classes visible despite the dominance of N. The CSVs lack patient identifiers, so beat-level '
            'stratification does not establish unseen-patient performance.')]),
        section('IV. MODEL, TRAINING, AND SCORE CALIBRATION',[
          h('A. SE Residual Architecture'),
          p('The model accepts tensors shaped (batch, 1, 187). A kernel-7 convolution with batch normalization and ReLU '
            'produces 32 channels. Three residual blocks use 32, 64, and 128 channels; each has two kernel-5 convolutions. '
            'The last two blocks downsample with stride two. A projection shortcut matches dimensions when needed. SE '
            'gates reweight channels before residual addition. Four adaptive temporal-bin means preserve coarse position '
            'information; the resulting 512 features pass through a 64-unit dense layer, ReLU, dropout 0.1, and five output '
            'logits. The model contains 214,433 trainable parameters (Fig. 2).'),figure('architecture'),
          h('B. Training Configuration'),
          p('The selected run uses seed 42, batch size 256, and square-root inverse-frequency class weights calculated '
            'only from training labels. AdamW starts at learning rate 0.001 with weight decay 0.0001. Cosine scheduling '
            'decays toward 0.00001; the gradient norm is clipped at 5. The budget is 50 epochs with early-stopping patience '
            '15. Training completed all 50 epochs on Apple MPS and selected epoch 50 by validation macro F1. Widths 16 '
            'and 32 were compared under the saved validation protocol; width 32 was selected before test evaluation. '
            'This combined configuration comparison does not isolate the causal benefit of attention.'),
          h('C. Calibration and Review'),
          p('Scores are computed as softmax(z/T), where z denotes the logits and T = 2.8541. The scalar temperature '
            'minimizes negative log likelihood on 8,755 stratified validation rows; the other 8,756 rows provide a reliability '
            'audit. Both partitions previously contributed to checkpoint selection and therefore are not independent final '
            'holdouts. Positive scalar temperature preserves the largest-logit class. On the existing test benchmark, '
            'negative log likelihood decreases from 0.0998 to 0.0479, Brier score from 0.0216 to 0.0199, and 15-bin expected '
            'calibration error from 0.00947 to 0.00156. Accuracy and F1 remain unchanged. Image-derived scores have not '
            'been calibrated on a photograph cohort.'),
          p('The application flags a prediction for review when its largest score is below 80% or the gap between the '
            'two highest scores is below 20 percentage points. These are research display rules, not medical decision '
            'thresholds. Flagged cases remain in the accuracy denominator; the app displays the leading alternatives '
            'rather than converting uncertainty into a Q prediction.')]),
        section('V. RESULTS ON PREPARED SIGNALS',[
          p('The active model achieves 98.90% validation accuracy and 0.9413 validation macro F1. On the existing test '
            'benchmark it achieves 98.79% accuracy, macro precision 0.9435, macro recall 0.9200, and macro F1 0.9312. '
            'Table II compares completed deep-learning runs on the same supplied test rows. Compared with the original '
            'CNN, accuracy increases by 2.88 percentage points and macro F1 by 0.1088. The tuned compact ResNet also '
            'improves on the original, while the final SE configuration gives the strongest scores among these reported runs.'),
          table('comparison'),
          p('Table III and Fig. 3 expose remaining errors. N, V, and Q achieve F1 values above 0.96, while S and F remain '
            'harder at 0.8612 and 0.8411. Only 162 F examples occur in the test partition. High aggregate accuracy therefore '
            'does not imply equally reliable performance for every category. A built-in S example remains ambiguous: '
            'calibrated scores are approximately S 43.6% and V 39.7%, and the app correctly marks it for review.'),
          table('per_class'),figure('confusion'),
          p('The numbers are measurements of this prepared-signal benchmark, not clinical diagnostic accuracy. The '
            'project uses a single training seed, repeated development on the same validation fold, and a previously '
            'inspected test set. No confidence interval over training seeds, patient-separated result, or independently '
            'labeled image accuracy is claimed.')]),
        section('VI. APPLICATION AND EXTERNAL IMAGE CHECKS',[
          p('Pulse Studio is a local Streamlit application with custom HTML/CSS panels and an interactive JavaScript '
            'waveform viewer. It accepts prepared CSVs, ECG images, and bundled demonstrations. Both input paths use '
            'the same checkpoint. Outputs include all five scores, review status, and downloadable predictions with model '
            'identity. Checkpoint metadata, class order, input contract, and saved evidence hashes are checked before '
            'inference and performance display.'),
          p('The experimental image path aligns the image, selects a trace geometrically, estimates the paper scale, '
            'resamples to 125 Hz, detects prominent upright peaks, and forms R-peak-led windows using 1.2 times median '
            'R-R before padding to 187 samples. Raster-gap repair is limited to two horizontal pixels; wider missing '
            'segments and competing long traces remain rejection cases. The peak detector is a heuristic, not a '
            'validated clinical QRS detector. Perspective correction, reliable lead identification, and complete '
            'twelve-lead diagnosis are outside the current implementation.'),
          p('The original examples 01–06 are plots of supplied test waveforms; the first five were originally selected '
            'for successful CNN predictions and cannot estimate accuracy. Examples 07–10 add independently downloaded '
            'ECG image files. All four are published in the PhysioNet eye-tracking dataset [7]. '
            'Original bytes, source links, licence terms, crop coordinates, '
            'photometric changes, and file hashes are retained. Preparation uses source pixels and geometric choices, '
            'not the classifier output; no waveform is generated to force a target category.'),
          table('external'),
          p(f'The four prepared images yield {success}/4 successful conversions and {beats} extracted windows; '
            f'{review} windows trigger the review rule. These counts assess software extraction on crop-assisted '
            'examples. Published recording conditions are not beat-by-beat reference annotations, so no external '
            'accuracy, precision, recall, or F1 is computed. Left bundle branch block and atrial flutter are recording '
            'descriptions and must not be equated automatically with a single five-class label. In particular, atrial '
            'flutter is not the same task as detecting isolated supraventricular ectopic beats. Any mismatch or '
            'uncertain output is retained in the saved results. The source-described ventricular-paced example '
            'produces two N outputs without review flags, illustrating that confidence rules do not reliably detect '
            'image-domain failure and that the application must not substitute for full ECG interpretation.')]),
        section('VII. LIMITATIONS AND FUTURE WORK',[
          p('The strongest next evaluation requires recordings with subject identifiers and fixed patient-separated '
            'training, validation, and external test groups. Multiple seeds, confidence intervals, prespecified '
            'hyperparameter comparisons, and targeted analysis of S/F errors would better establish stability. The '
            'existing raw-recording preparation code has not produced a completed real-data experiment and is not '
            'used to claim patient independence.'),
          p('Image testing should expand to independently annotated beat locations and categories with paired digital '
            'signals, including scans, phone photographs, noise, and perspective distortion. Separate digitization '
            'and classification measurements are necessary. The four internet images are a useful challenge to the '
            'pipeline but too few and insufficiently annotated for a medical performance claim. Calibration and review '
            'thresholds also need independent image-domain validation. The system remains an educational research prototype.')]),
        section('VIII. CONCLUSION',[
          p('A residual heartbeat classifier with SE channel attention improves the existing prepared-signal benchmark '
            'to 98.79% accuracy and 0.9312 macro F1. Temperature scaling improves score reliability while preserving '
            'class predictions. The application integrates both CSV and experimental image inputs, explicit uncertainty '
            'reporting, and reproducible evidence. External source images broaden the demonstration while making the '
            'remaining gap between prepared-waveform evaluation and real-image validation explicit.')])],
      'references':[
        '[1] G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45–50, 2001, doi: 10.1109/51.932724.',
        '[2] M. Kachuee, S. Fazeli, and M. Sarrafzadeh, "ECG heartbeat classification: A deep transferable representation," in Proc. IEEE ICHI, 2018, pp. 443–444, doi: 10.1109/ICHI.2018.00092.',
        '[3] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE CVPR, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.',
        '[4] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in Proc. IEEE CVPR, 2018, pp. 7132–7141, doi: 10.1109/CVPR.2018.00745.',
        '[5] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. ICLR, 2019, arXiv:1711.05101.',
        '[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. ICML, PMLR, vol. 70, pp. 1321–1330, 2017.',
        '[7] M. Tahri Sqalli, D. Al-Thani, M. Elshazly, and M. Al-Hijji, "Eye Tracking Dataset for the 12-Lead Electrocardiogram Interpretation of Medical Practitioners and Students," v1.0.0, PhysioNet, 2022, doi: 10.13026/gsr5-8b11.',
      ]}


def make_slides(e):
    a=e['author']; slides=[]
    s=Slide('Title',dark=True)
    s.text(46,43,868,20,'BENNETT UNIVERSITY  /  MILESTONE 4',12,True,'CFF58D')
    s.text(46,111,870,160,'ECG Heartbeat\nClassification',46,True,'FFFFFF',leading=55)
    s.text(48,280,850,64,'1D residual learning with SE channel attention\nPrepared signals and experimental image input',23,False,'D3E6DB')
    s.rect(48,365,72,4,'CFF58D')
    s.text(48,397,850,27,f"{a['name']}  |  {a['enrollment']}",20,True,'FFFFFF')
    s.text(48,436,850,40,a['department'],14,False,'D3E6DB')
    s.text(48,478,850,22,a['email'],13,False,'D3E6DB');slides.append(s)

    s=Slide('What the system predicts','One prepared heartbeat enters; five category scores come out.',source='Dataset/category context: report references [1], [2].')
    s.image(40,156,430,282,FIG/'pipeline.png')
    s.text(48,447,418,47,'Both input routes use the same classifier. Q remains a learned category; uncertainty is flagged separately.',16,False,MUTED)
    slide_table(s,500,155,[65,355],[['Code','Dataset group'],['N','Normal-category group'],['S','Supraventricular ectopic'],['V','Ventricular ectopic'],['F','Fusion'],['Q','Unclassifiable / paced']],header_h=36,row_h=47,size=17)
    slides.append(s)

    s=Slide('Data and evaluation protocol','109,446 prepared beats · 187 normalized amplitudes per beat',source='Saved active-run manifest and split arrays; patient independence is unverified.')
    s.card(40,156,280,160,'TRAINING','70,043','Weight updates')
    s.card(340,156,280,160,'VALIDATION','17,511','Checkpoint / configuration selection')
    s.card(640,156,280,160,'EXISTING TEST','21,892','Separate frozen-model evaluation')
    s.text(42,343,870,27,'Validation support: N 14,494 · S 445 · V 1,158 · F 128 · Q 1,286',16,True)
    s.rect(40,397,880,83,'E9F1E9',radius=True)
    s.text(58,413,843,56,'Fixed saved indices and dataset hash. CSVs contain no patient IDs. The supplied test benchmark was inspected earlier; it is not a pristine holdout.',17,False,INK)
    slides.append(s)

    s=Slide('The active model: SE residual network','214,433 trainable parameters · trained from scratch · one-dimensional input',source='Implementation: ecg_models.py. Established residual and SE methods: report [3], [4].')
    s.image(40,149,460,345,FIG/'architecture.png')
    s.bullet(530,164,385,'Residual shortcuts','Learn an added transformation while preserving a path across each block.',body_size=16)
    s.bullet(530,278,385,'SE channel attention','Reweight learned channels using the signal representation.',body_size=16)
    s.bullet(530,392,385,'Preserve coarse position','Four pooling bins feed a dense classifier with five logits.',body_size=16)
    slides.append(s)

    s=Slide('Training and reproducibility','Validation macro F1 selects the checkpoint; test labels do not tune it.',source='Saved training manifest/history; AdamW [5]; same saved split as earlier project models.')
    rows=[['Setting','Selected SE ResNet run'],['Optimizer / learning rate','AdamW / 0.001; cosine decay to 0.00001'],['Batch / seed / weight decay','256 / 42 / 0.0001'],['Imbalance handling','Square-root inverse-frequency class weights'],['Budget / selected epoch','50 epochs / epoch 50'],['Widths compared','16 and 32 channels; width 32 selected']]
    slide_table(s,40,154,[295,585],rows,header_h=36,row_h=45,size=17)
    s.text(45,447,870,48,'Checkpoint, split indices, class mapping, training history, dataset hash and evaluation artifacts are saved. One seed limits stability claims.',16,False,MUTED)
    slides.append(s)

    s=Slide('Results improved on the existing benchmark','All values below use the same 21,892 prepared test beats.',source='Saved CNN, tuned ResNet and active SE ResNet test metrics; no photograph-accuracy claim.')
    rows=[['Model','Accuracy','Macro F1']]
    for name,key in [('Original 1D CNN','cnn_test'),('Tuned 1D ResNet','tuned_test'),('SE ResNet: active','test')]:
        v=e[key];rows.append([name,f"{v['accuracy']*100:.2f}%",f"{v['macro_f1']:.4f}"])
    slide_table(s,40,155,[420,230,230],rows,header_h=40,row_h=53,size=20)
    s.card(40,381,280,112,'MACRO PRECISION','94.35%')
    s.card(340,381,280,112,'MACRO RECALL','92.00%')
    s.card(640,381,280,112,'VALIDATION MACRO F1','0.9413')
    slides.append(s)

    s=Slide('Where the remaining errors occur','High overall accuracy does not mean equal performance in every class.',source='Active checkpoint test confusion matrix and per-class metrics; F support is 162 beats.')
    s.image(40,149,490,347,FIG/'confusion.png')
    s.bullet(555,163,360,'S remains challenging','Test S F1: 0.8612. Some supraventricular beats are missed.',body_size=16)
    s.bullet(555,277,360,'F is rare','Test F F1: 0.8411. Small support makes the score sensitive to errors.',body_size=16)
    s.bullet(555,391,360,'Next evaluation step','Use patient-separated recordings, more seeds and a new external test.',body_size=16)
    slides.append(s)

    s=Slide('Model score and uncertainty','A per-beat score is different from overall test accuracy.',source='Temperature scaling [6]; fitted on validation beats. Patient-photo calibration is unverified.')
    s.card(40,157,425,170,'AMBIGUOUS BUILT-IN S EXAMPLE','S 43.6%','Closest alternative: V 39.7%',accent=ORANGE)
    s.card(495,157,425,170,'CALIBRATION TEMPERATURE','2.8541','Class rankings and accuracy stay unchanged')
    s.text(45,354,870,57,'Review rule: top score below 80%, or top-two gap below 20 percentage points. Flagged beats are not removed from evaluation.',20,True)
    s.text(45,432,870,55,'Prepared-test ECE: 0.00947 → 0.00156. Calibration improves score reliability; it does not fix every uncertain classification.',17,False,MUTED)
    slides.append(s)

    s=Slide('Four images sourced outside the project','Examples 07–10 retain real ECG pixels and documented source provenance.',source='Published source: PhysioNet eye-tracking ECG dataset [7]; results are extraction checks, not image accuracy.')
    rows=[['File','Published recording condition','Model outputs','Review / beats']]
    for row in e['external']['examples']:
        counts=' / '.join(f'{c}{n}' for c,n in row['prediction_counts'].items() if n)
        rows.append([f"{row['number']:02d}",row['source_condition'],counts,f"{row['review_count']} / {row['beat_count']}"])
    slide_table(s,40,153,[70,380,280,150],rows,header_h=36,row_h=44,size=16)
    s.text(45,408,870,80,'Outputs count predicted beat categories. The paced source yields N predictions: a visible limitation. These crops have no beat-level ground truth, so no image accuracy or F1 is claimed.',16,False,ORANGE)
    slides.append(s)

    s=Slide('Demonstration, contribution and next steps','A working research prototype, with a clear boundary around its evidence.',source='Full methodology, references and limitations are provided in the IEEE-style report.')
    s.bullet(40,159,425,'Live demonstration','Upload CSV, then examples 07–10. Inspect extraction, scores, review status and exported results.',body_size=16)
    s.bullet(40,280,425,'Individual contribution','Data pipeline, model experiments, calibration, interface, image integration and documented evaluation.',body_size=16)
    s.bullet(500,159,420,'Measured outcome','98.79% prepared-test accuracy; macro F1 0.9312. Real-image accuracy remains unmeasured.',body_size=16)
    s.bullet(500,280,420,'Next steps','Patient-separated validation; independently labeled photo cohort; stronger lead/QRS detection.',body_size=16)
    s.rect(40,422,880,67,'E9F1E9',radius=True)
    s.text(58,438,843,43,'N is not proof of patient health. Q is not a noise detector. These outputs do not provide a clinical diagnosis.',17,False,INK)
    slides.append(s)
    assert len(slides)==10
    for i,s in enumerate(slides,1):
        s.text(39,518,830,17,s.source or 'Mohd Saif Khan · S24CSEU0337 · November 2026',8.5,False,'B7D2C3' if s.dark else MUTED)
        s.text(883,518,38,17,f'{i:02d} / 10',9,True,'B7D2C3' if s.dark else MUTED,align='right')
    return slides


def write_notes(e):
    notes=[
      ('Project overview','My project classifies prepared ECG heartbeat waveforms into five dataset categories. I developed the data pipeline, trained and compared models, added calibration, and integrated the local application. The active model is a custom 1D residual network with SE attention.'),
      ('Task boundaries','N is a dataset grouping, not a declaration that a patient is healthy. S is supraventricular ectopic, V ventricular ectopic, F fusion, and Q unclassifiable/paced. A full ECG diagnosis is a broader task.'),
      ('Data protocol','There are 70,043 training, 17,511 validation and 21,892 supplied test beats, with 187 features per beat. Saved indices make comparisons consistent. Patient IDs are unavailable. The test set was inspected before, so I do not call it a pristine holdout.'),
      ('Architecture','The stem uses 32 channels, followed by residual blocks with 32, 64 and 128 channels. SE gates reweight channels. Four temporal pooling bins preserve coarse position information, followed by a 64-unit dense layer and five logits. There are 214,433 parameters. This is not standard image ResNet-18 or a novel attention algorithm.'),
      ('Training','The selected configuration uses AdamW, square-root class weighting, cosine learning-rate decay, dropout 0.1, batch 256, seed 42 and 50 epochs. Validation macro F1 selected epoch 50 and width 32. The comparison changes several factors, so it is not an isolated attention ablation.'),
      ('Results','The existing test benchmark improves from 95.91% accuracy and 0.8223 macro F1 for the original CNN to 98.79% and 0.9312 for the active SE model. Macro precision is 94.35% and macro recall 92.00%. These values describe prepared signals, not photographs.'),
      ('Errors','S and F remain weaker than other categories, with test F1 values of 0.8612 and 0.8411. Macro F1 gives each class equal weight, preventing dominant N beats from hiding minority errors. More subject-separated data and multiple seeds are needed.'),
      ('Confidence','The model score is per-beat support, not overall accuracy or the chance of a patient having a disease. Temperature scaling changes score magnitudes, not the winning class. The ambiguous built-in S example is flagged for review rather than shown as a confident success. Photo calibration is unverified.'),
      ('External images','Examples 01–06 are generated dataset plots. Examples 07–10 come from published ECG image files, with original files, licences, crop coordinates and hashes retained. They are crop-assisted tests; source recording conditions are not beat-level labels. I report extraction and predictions, and do not invent image accuracy or F1.'),
      ('Demonstration and conclusion','Start with a prepared CSV, then upload external images using ECG image. Inspect the extracted waveform and review flags; download the results. My next priorities are an independently labeled image cohort and patient-separated model evaluation. The project is for educational research, not clinical diagnosis.')]
    text='MILESTONE 4 — PRESENTATION AND DEMONSTRATION NOTES\n\n'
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
