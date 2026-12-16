# -*- coding: utf-8 -*-
"""SC-RAG 课程论文生成脚本（python-docx）。

运行：python build_paper.py，在项目根目录生成课程论文 Word 文档。
排版：正文宋体小四、1.5 倍行距、首行缩进 2 字符；标题黑体；代码 Consolas 底纹。
"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "experiments" / "results" / "figures"

SONG = "宋体"
HEI = "黑体"
KAI = "楷体"
MONO = "Consolas"
TIMES = "Times New Roman"


# ---------------------------------------------------------------------------
# 底层样式工具
# ---------------------------------------------------------------------------
def set_run_font(run, cn=SONG, west=TIMES, size=12, bold=False, color=None):
    run.font.name = west
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_first_line_chars(paragraph, chars=200):
    pPr = paragraph._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars))
    ind.set(qn("w:firstLine"), "480")  # 兜底（240twips*2）


def shade(paragraph, fill="F2F2F2"):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def body(doc, text, size=12, indent=True, align=None, cn=SONG, bold=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(0)
    if indent:
        set_first_line_chars(p, 200)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_run_font(run, cn=cn, size=size, bold=bold)
    return p


def h1(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12); pf.space_after = Pt(6)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(text)
    set_run_font(run, cn=HEI, west=TIMES, size=14, bold=True)
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8); pf.space_after = Pt(4)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(text)
    set_run_font(run, cn=HEI, west=TIMES, size=12, bold=True)
    return p


def h3(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(4); pf.space_after = Pt(2)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(text)
    set_run_font(run, cn=SONG, west=TIMES, size=12, bold=True)
    return p


def code_block(doc, code):
    for line in code.split("\n"):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_after = Pt(0); pf.space_before = Pt(0)
        shade(p, "F4F4F4")
        run = p.add_run(line if line else " ")
        set_run_font(run, cn=SONG, west=MONO, size=9)


def figure(doc, path, caption, width_cm=13.5):
    if Path(path).exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    run = cap.add_run(caption)
    set_run_font(run, cn=SONG, west=TIMES, size=10.5, bold=True)


def set_cell(cell, text, bold=False, size=10.5, align_center=True):
    cell.text = ""
    p = cell.paragraphs[0]
    if align_center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, cn=SONG, west=TIMES, size=size, bold=bold)


def three_line_table(doc, headers, rows, caption):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    set_run_font(r, cn=SONG, west=TIMES, size=10.5, bold=True)

    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, htext in enumerate(headers):
        set_cell(table.rows[0].cells[i], htext, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            set_cell(cells[i], str(val))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


# ---------------------------------------------------------------------------
# 封面
# ---------------------------------------------------------------------------
def build_cover(doc):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("《人工智能》期末课程论文")
    set_run_font(run, cn=HEI, size=18, bold=True)

    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("面向低资源语言的检索增强推理系统设计与实现")
    set_run_font(run, cn=HEI, size=16, bold=True)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("——融合 A*/MCTS 路径搜索与特征校准的幻觉抑制方法")
    set_run_font(run, cn=HEI, size=14, bold=True)

    for _ in range(3):
        doc.add_paragraph()

    info = [
        ("学    院：", "数学与信息学院（软件学院）"),
        ("专    业：", "（请填写）"),
        ("姓    名：", "（请填写）"),
        ("学    号：", "（请填写）"),
        ("指导教师：", "王美华    职称  副教授"),
        ("Github 网址：", "https://github.com/（用户名）/SC-RAG"),
        ("提交日期：", "2027 年 1 月    日"),
    ]
    for label, value in info:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(label); set_run_font(r1, cn=HEI, size=12, bold=True)
        r2 = p.add_run(value); set_run_font(r2, cn=SONG, size=12)
    doc.add_page_break()


# ---------------------------------------------------------------------------
# 摘要
# ---------------------------------------------------------------------------
def build_abstract(doc):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("摘    要"); set_run_font(run, cn=HEI, size=14, bold=True)

    abstract_cn = (
        "大语言模型在低资源语言场景下训练语料匮乏，参数化记忆难以覆盖小语种事实知识，"
        "极易产生事实幻觉；而将通用检索增强生成（RAG）方案直接迁移到低资源语言时，"
        "又面临跨语言语义对齐差、检索召回不准、小知识库噪声占比高的问题。本文以越南语"
        "为低资源语言代表，设计并实现了一个搜索校准型检索增强推理系统 SC-RAG。系统以 RDF "
        "风格证据三元组图组织中—越双语知识，采用字符级 n-gram TF-IDF 叠加截断 SVD 构建双语"
        "对比语义编码器，将文本映射到 L2 归一化共享语义空间；引入特征均值方差校准与精准原型"
        "锚定，缩小问题与证据的分布漂移；通过融合图谱一致性与困难负样本惩罚的对比式重排，"
        "过滤噪声与高迷惑错误文档；在证据图上以 BFS、A*、蒙特卡洛树搜索（MCTS）搜索可追溯的"
        "多跳推理路径，并以实数编码遗传算法优化 A* 启发权重；最后经事实一致性校验与 Dempster-"
        "Shafer 证据融合输出可信答案与置信度。在包含 340 条越南语事实问答的验证集上，SC-RAG 将"
        "幻觉率由原生大模型的 39.12% 降至 0%，回答准确率由 60.88% 提升至 100%；对 180 个无防护"
        "错误的分层检测中，路径搜索与对比重排的独立检测率分别达到 100% 与 97.78%，置信度校准"
        "误差 ECE 仅为 0.037。实验与人工评估表明，在低资源、小知识库条件下，对检索与生成施加"
        "系统化的语义约束与结构化证据校验，是抑制事实幻觉、提升事实正确性与可解释性的有效途径。"
    )
    body(doc, abstract_cn)
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    r1 = p.add_run("关键词："); set_run_font(r1, cn=HEI, size=12, bold=True)
    r2 = p.add_run("低资源语言；检索增强生成；事实幻觉；路径搜索；特征校准；证据融合")
    set_run_font(r2, cn=SONG, size=12)

    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Abstract"); set_run_font(run, west=TIMES, size=14, bold=True)
    abstract_en = (
        "Large language models (LLMs) suffer from severe factual hallucinations in low-resource "
        "language settings, where training corpora are scarce and parametric memory rarely covers "
        "facts in low-resource languages. Directly transferring generic retrieval-augmented "
        "generation (RAG) to such languages further encounters poor cross-lingual alignment, "
        "inaccurate retrieval, and a high noise ratio in a small knowledge base. Taking "
        "Vietnamese as a representative low-resource language, this paper designs and implements "
        "a Search-Calibrated RAG system, named SC-RAG. An RDF-style evidence graph organizes "
        "bilingual knowledge; a character n-gram TF-IDF encoder with truncated SVD maps texts "
        "into an L2-normalized shared semantic space; a feature calibration module with precise "
        "prototype anchoring reduces distribution drift; a contrastive reranker combining "
        "graph consistency and hard-negative penalty filters noisy and misleading documents; "
        "BFS, A* and Monte Carlo tree search (MCTS) retrieve traceable multi-hop reasoning "
        "paths, with a real-coded genetic algorithm tuning the A* heuristic weights; finally, a "
        "fact-consistency verifier and Dempster-Shafer evidence fusion produce trustworthy "
        "answers with confidence. On 340 Vietnamese factual questions, SC-RAG reduces the "
        "hallucination rate from 39.12% to 0% and raises answer accuracy from 60.88% to 100%. "
        "On 180 unguarded errors, path search and contrastive reranking attain standalone "
        "detection rates of 100% and 97.78%, respectively, with an expected calibration error "
        "of only 0.037. Experiments and human evaluation confirm that systematic semantic "
        "constraints together with structured evidence verification effectively suppress "
        "factual hallucinations and improve factual correctness and explainability."
    )
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(abstract_en); set_run_font(run, west=TIMES, size=11)
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    r1 = p.add_run("Keywords: "); set_run_font(r1, west=TIMES, size=11, bold=True)
    r2 = p.add_run("low-resource language; retrieval-augmented generation; factual "
                   "hallucination; path search; feature calibration; evidence fusion")
    set_run_font(r2, west=TIMES, size=11)
    doc.add_page_break()


# ---------------------------------------------------------------------------
# 主流程（后续章节在 build_sections 中追加）
# ---------------------------------------------------------------------------
def main():
    from sections import build_sections

    doc = Document()
    # 全局默认样式
    normal = doc.styles["Normal"]
    normal.font.name = TIMES
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    normal.font.size = Pt(12)

    build_cover(doc)
    build_abstract(doc)
    build_sections(doc)

    out = ROOT / "面向低资源语言的检索增强推理系统设计与实现.docx"
    doc.save(out)
    print("论文已生成:", out)


if __name__ == "__main__":
    main()
