#!/usr/bin/env python3
"""从实际实验结果生成课程报告 DOCX；PDF 由 Office 转换后交付。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUTPUT = ROOT / "report" / "report.docx"
BODY_EA = "Songti SC"
HEAD_EA = "Heiti SC"
LATIN = "Times New Roman"
HEAD_LATIN = "Arial"
INK = RGBColor(0x1F, 0x29, 0x37)
NAVY = RGBColor(0x17, 0x3E, 0x66)
GRAY = RGBColor(0x59, 0x65, 0x75)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CONTENT_WIDTH_CM = 16.6


def set_run_font(run, size: float, *, east_asia: str = BODY_EA, latin: str = LATIN,
                 bold: bool = False, color: RGBColor | None = INK, italic: bool = False) -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:cs"), latin)


def set_style_font(style, size: float, *, east_asia: str, latin: str, bold: bool = False,
                   color: RGBColor = INK) -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)


def paragraph_border(paragraph, *, position: str = "bottom", color: str = "173E66", size: int = 8,
                     space: int = 4) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    borders = ppr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        ppr.append(borders)
    element = OxmlElement(f"w:{position}")
    element.set(qn("w:val"), "single")
    element.set(qn("w:sz"), str(size))
    element.set(qn("w:space"), str(space))
    element.set(qn("w:color"), color)
    borders.append(element)


def shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def cell_margins(cell, top: int = 45, bottom: int = 45, left: int = 70, right: int = 70) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = OxmlElement("w:tcMar")
    for key, value in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        element = OxmlElement(f"w:{key}")
        element.set(qn("w:w"), str(value))
        element.set(qn("w:type"), "dxa")
        margins.append(element)
    tc_pr.append(margins)


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def no_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    tr_pr.append(cant)


def add_field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    text = OxmlElement("w:instrText")
    text.set(qn("xml:space"), "preserve")
    text.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, text, separate, end])
    set_run_font(run, 8, color=GRAY)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


class ReportWriter:
    def __init__(self, summary: dict, github_url: str | None = None):
        self.summary = summary
        self.quality = summary["data_quality"]
        self.eda = summary["eda"]
        self.models = summary["models"]
        self.github_url = github_url
        self.doc = Document()
        self._setup_page()
        self._setup_styles()

    def _setup_page(self) -> None:
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(1.9)
        section.bottom_margin = Cm(1.8)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        section.header_distance = Cm(0.8)
        section.footer_distance = Cm(0.8)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run("第 ")
        set_run_font(run, 8, color=GRAY)
        add_field(footer, "PAGE")
        run = footer.add_run(" 页 / 共 ")
        set_run_font(run, 8, color=GRAY)
        add_field(footer, "NUMPAGES")
        run = footer.add_run(" 页")
        set_run_font(run, 8, color=GRAY)

    def _setup_styles(self) -> None:
        normal = self.doc.styles["Normal"]
        set_style_font(normal, 10.2, east_asia=BODY_EA, latin=LATIN)
        normal.paragraph_format.line_spacing = 1.22
        normal.paragraph_format.space_after = Pt(2.5)
        normal.paragraph_format.space_before = Pt(0)
        for name, size, before, after in (("Heading 1", 14, 8, 3), ("Heading 2", 11.2, 5, 2)):
            style = self.doc.styles[name]
            set_style_font(style, size, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=NAVY)
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(after)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.line_spacing = 1.12

    def title(self) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run("2026 年秋季学期 · 《基于 Python 的问题解析》期末大作业")
        set_run_font(run, 9, east_asia=HEAD_EA, latin=HEAD_LATIN, color=GRAY)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run("成人收入层级的探索与可解释预测")
        set_run_font(run, 19.5, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=NAVY)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(5)
        run = p.add_run("——基于 UCI Adult 数据的 Python 机器学习分析")
        set_run_font(run, 11.2, east_asia=HEAD_EA, latin=LATIN, color=GRAY)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(5)
        run = p.add_run("曹芳    学号：2026104386    2026 年 12 月")
        set_run_font(run, 9.8, east_asia=HEAD_EA, latin=LATIN, color=INK)
        paragraph_border(p, space=4)

    def abstract(self) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run("摘  要")
        set_run_font(run, 11, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=NAVY)
        text = (
            "收入分层是社会科学与公共政策的重要议题。本文选取 UCI Adult 人口普查收入数据集（48,842 条原始记录），"
            "围绕“哪些可观测特征与高收入相关、机器学习模型能否在类别不平衡条件下识别高收入者”开展分析。数据清洗去除 52 条重复记录，"
            "并将分类缺失显式编码为 Unknown。以收入 >50K 为正类，按 60%/20%/20% 分层划分，在训练集上用五折交叉验证比较带类别权重的 "
            "Logistic Regression、Random Forest 与 HistGradientBoosting，在验证集选择正类 F1 最优阈值，最后仅在独立测试集评价一次。"
            f"HistGradientBoosting 综合表现最佳：测试集 PR-AUC 为 {fmt(self.models['HistGradientBoosting']['metrics']['pr_auc'])}、"
            f"ROC-AUC 为 {fmt(self.models['HistGradientBoosting']['metrics']['roc_auc'])}、"
            f"F1 为 {fmt(self.models['HistGradientBoosting']['metrics']['f1'])}、"
            f"召回率为 {pct(self.models['HistGradientBoosting']['metrics']['recall'])}，优于逻辑回归的 "
            f"{fmt(self.models['Logistic Regression']['metrics']['pr_auc'])} / {fmt(self.models['Logistic Regression']['metrics']['roc_auc'])} / "
            f"{fmt(self.models['Logistic Regression']['metrics']['f1'])}（PR-AUC / ROC-AUC / F1）。排列重要性与回归系数均显示资本收益、婚姻状况、"
            "教育年限、年龄、资本损失和职业是主要预测关联特征。分组审计显示模型对女性、黑人等高收入样本的召回率较低，提示需关注历史偏差。"
            "本文严格区分预测关联与因果效应，并讨论资本收益等与收入构成相关变量用于预测时的局限。"
        )
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.17
        run = p.add_run(text)
        set_run_font(run, 9.4, color=INK)
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run("关键词：")
        set_run_font(run, 9.4, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=NAVY)
        run = p.add_run("UCI Adult；收入预测；类别不平衡；梯度提升；可解释性")
        set_run_font(run, 9.4, color=INK)

    def h1(self, text: str) -> None:
        self.doc.add_paragraph(text, style="Heading 1")

    def h2(self, text: str) -> None:
        self.doc.add_paragraph(text, style="Heading 2")

    def body(self, text: str, *, indent: bool = True, size: float = 10.2, after: float = 2.5, justify: bool = True) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
        if indent:
            p.paragraph_format.first_line_indent = Pt(size * 2)
        p.paragraph_format.space_after = Pt(after)
        run = p.add_run(text)
        set_run_font(run, size, color=INK)

    def bullet(self, text: str, *, lead: str | None = None) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.45)
        p.paragraph_format.first_line_indent = Cm(-0.3)
        p.paragraph_format.space_after = Pt(1.2)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run("• ")
        set_run_font(run, 10.2, color=NAVY, bold=True)
        if lead:
            run = p.add_run(lead)
            set_run_font(run, 10.2, bold=True, color=INK)
        run = p.add_run(text)
        set_run_font(run, 10.2, color=INK)

    def caption(self, text: str, *, before: float = 2, after: float = 2) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.keep_with_next = False
        run = p.add_run(text)
        set_run_font(run, 8.6, east_asia=HEAD_EA, latin=LATIN, bold=False, color=GRAY)

    def figure(self, filename: str, caption: str, width: float = 6.15) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        run = p.add_run()
        run.add_picture(str(FIGURES / filename), width=Inches(width))
        self.caption(caption, before=1, after=3)

    def table(self, caption: str, headers: list[str], rows: list[list[str]], widths: list[float],
              *, font_size: float = 8.5, first_col_left: bool = False, highlight_rows: set[int] | None = None, compact: bool = False) -> None:
        self.caption(caption, before=3, after=1.5)
        # 让表题与表格保持在一起
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        table.style = "Table Grid"
        total = sum(widths)
        widths_cm = [w / total * CONTENT_WIDTH_CM for w in widths]
        hdr = table.rows[0]
        set_repeat_header(hdr)
        no_split(hdr)
        for j, text in enumerate(headers):
            cell = hdr.cells[j]
            cell.width = Cm(widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            shade(cell, "173E66")
            cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 0.94 if compact else 1.0
            run = p.add_run(text)
            set_run_font(run, font_size, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=WHITE)
        for i, row in enumerate(rows):
            cells = table.add_row()
            no_split(cells)
            fill = "EEF3F8" if i % 2 == 1 else "FFFFFF"
            if highlight_rows and i in highlight_rows:
                fill = "FFF1E0"
            for j, value in enumerate(row):
                cell = cells.cells[j]
                cell.width = Cm(widths_cm[j])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                shade(cell, fill)
                cell_margins(cell, top=12 if compact else 45, bottom=12 if compact else 45, left=48 if compact else 70, right=48 if compact else 70)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (first_col_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 0.94 if compact else 1.0
                run = p.add_run(str(value))
                set_run_font(run, font_size, east_asia=BODY_EA, latin=LATIN, color=INK)
                if compact and i < len(rows) - 1:
                    p.paragraph_format.keep_with_next = True
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)

    def code(self, text: str) -> None:
        table = self.doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        cell = table.cell(0, 0)
        cell.width = Cm(CONTENT_WIDTH_CM)
        shade(cell, "F3F5F8")
        cell_margins(cell, top=70, bottom=70, left=120, right=120)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        for idx, line in enumerate(text.strip("\n").splitlines()):
            if idx:
                p.add_run().add_break()
            run = p.add_run(line)
            set_run_font(run, 7.7, east_asia=BODY_EA, latin="Menlo", color=RGBColor(0x1F, 0x29, 0x37))
        # 表格边框改为浅灰
        tbl_pr = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            element = OxmlElement(f"w:{edge}")
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "4")
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "CBD5E1")
            borders.append(element)
        tbl_pr.append(borders)
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0

    def build(self) -> None:
        m = self.models
        q = self.quality
        log = m["Logistic Regression"]
        rf = m["Random Forest"]
        hgb = m["HistGradientBoosting"]
        lm, rm, hm = log["metrics"], rf["metrics"], hgb["metrics"]
        n_missing = q["missing_before_fill"]
        raw = q["raw_rows"]
        self.title()
        self.abstract()

        # ---------------- 1 ----------------
        self.h1("1  问题背景与问题提出")
        self.h2("1.1  问题背景")
        self.body(
            "收入水平与教育、职业、劳动时间及人口特征之间的关系，是劳动经济学与社会分层研究长期关注的问题。传统统计分析便于解释，却难以刻画多个变量之间复杂的非线性与交互；机器学习能够提高预测表现，但若只追求准确率，容易在类别不平衡时掩盖对少数高收入群体的漏判。本文以公开的人口普查数据为对象，把统计分析、模型比较与可解释性结合起来，既回答“数据呈现怎样的结构”，也检验“模型是否真正识别出高收入者”。"
        )
        self.h2("1.2  问题提出")
        self.body("围绕数据探索与监督学习，本文将研究问题分解为三个相互衔接的部分：")
        self.bullet("高收入样本占多大比例？教育、年龄、每周工时、职业、性别与种族等特征呈现怎样的分布差异？", lead="描述问题：")
        self.bullet("在线性模型与树集成模型之间，哪一种在类别不平衡的收入二分类中取得更好的 PR-AUC、F1 与召回率？交叉验证调参带来的增益是否能在独立测试集上保持？", lead="预测问题：")
        self.bullet("哪些特征对预测贡献最大？模型在不同性别与种族组中的召回率、假阳性率是否存在值得注意的差异？", lead="解释问题：")
        self.h2("1.3  技术路线")
        self.body(
            "分析流程为：下载并校验原始数据 → 清洗与质量审查 → 探索性可视化 → 构建无泄漏的预处理和模型管道 → 仅在训练集上五折交叉验证调参 → 用验证集选择分类阈值 → 在测试集上一次性评价 → 解释重要特征并审计分组误差。实现使用 Python 3.14 与 scikit-learn；所有随机过程固定种子 2026，图表和数字由同一套代码自动生成。"
        )

        # ---------------- 2 ----------------
        self.h1("2  数据来源与变量说明")
        self.h2("2.1  数据来源")
        self.body(
            "数据来自 UCI Machine Learning Repository 的 Adult（Census Income）数据集，原始数据由 Barry Becker 从 1994 年美国人口普查数据库中抽取。该数据集常被用于收入分类与算法公平性教学研究。本文使用的官方压缩包为 https://archive.ics.uci.edu/static/public/2/adult.zip，来源页面为 https://archive.ics.uci.edu/dataset/2/adult，文献引用为 Becker 与 Kohavi（1996），DOI：10.24432/C5XW20。原始文件于 2026 年 12 月 28 日获取并保存在仓库 data/raw 中，运行前逐一核对 SHA-256。",
            justify=False,
        )
        self.body(
            "官方数据由 adult.data（32,561 条）与 adult.test（16,281 条）组成，共 48,842 条记录、15 个字段。测试文件首行是说明文字而非表头，读取时已自动跳过；标签在测试文件中带有末尾句点。目标变量 income 表示年收入是否超过 50K 美元，本文把“>50K”编码为正类 1，“<=50K”编码为负类 0。需要注意，这是 1994 年的历史样本，收入门槛未按通胀调整，结论不能直接外推到当代劳动市场。"
        )
        self.table(
            "表 1  变量分组与建模角色",
            ["变量组", "字段（原始英文名）", "本文用途"],
            [
                ["数值特征", "age、education-num、capital-gain、capital-loss、hours-per-week", "保留入模；逻辑回归中标准化"],
                ["分类特征", "workclass、marital-status、occupation、relationship、race、sex、native-country", "独热编码后入模"],
                ["辅助字段", "fnlwgt；education（文本）", "fnlwgt 为抽样权重，不入模；education 仅用于 EDA，不重复入模"],
                ["目标变量", "income（<=50K / >50K）", "二分类标签"],
            ],
            [1.25, 4.7, 4.1], font_size=8.4, first_col_left=False,
        )
        # ---------------- 3 ----------------
        self.h1("3  数据清洗与探索性分析")
        self.h2("3.1  数据清洗与质量审查")
        self.body(
            f"读取阶段显式指定字段与字符串类型，去除首尾空格，将“?”和空字符串识别为缺失；随后校验数值列能否转换以及取值范围。原始标签含尾部句点的记录被统一规范化；若出现未知标签、非法数值或缺失文件，程序会抛出相应异常而不是静默跳过。分类缺失不删除样本，而是填为显式类别“Unknown”，使“未报告”成为一种可观察的信息；本数据数值列没有缺失。合并官方两个文件后，按“原始全部特征 + 标准化标签”精确去重，共识别并移除 {q['duplicate_rows_removed']} 条重复记录，保留 {q['clean_rows']:,} 条唯一记录。去重发生在划分之前，可避免同一条记录同时出现在训练与测试集而高估性能。"
        )
        self.body(
            f"清洗后负类 {q['income_counts']['0']:,} 条（{pct(q['income_counts']['0']/q['clean_rows'])}），正类 {q['income_counts']['1']:,} 条（{pct(q['income_counts']['1']/q['clean_rows'])}）。原始缺失主要集中在 workclass（{n_missing['workclass']:,} 条，{pct(n_missing['workclass']/raw)}）、occupation（{n_missing['occupation']:,} 条，{pct(n_missing['occupation']/raw)}）与 native-country（{n_missing['native-country']:,} 条，{pct(n_missing['native-country']/raw)}），其余建模字段无缺失。按 60%/20%/20% 分层随机划分后，训练、验证、测试集分别为 {self.summary['split_sizes']['train']:,}、{self.summary['split_sizes']['validation']:,}、{self.summary['split_sizes']['test']:,} 条，三者正类比例均约为 {pct(q['income_high_rate'],2)}；索引互不重叠，测试集不参与任何拟合或阈值选择。"
        )
        self.figure("eda_target.png", "图 1  清洗后收入类别分布：正类仅占约四分之一", width=5.55)
        self.body(
            "类别不平衡直接影响评价方式。若模型简单预测所有人为“<=50K”，准确率可达 76.1%，但正类召回率与 F1 都为 0，对识别高收入者毫无帮助。因此本文同时报告 PR-AUC、ROC-AUC、正类 F1、精确率、召回率与平衡准确率，并以 PR-AUC 调参。"
        )
        self.h2("3.2  探索性发现：教育、年龄与工时")
        edu = pd.read_csv(RESULTS / "eda_education.csv")
        top = edu.sort_values("high_income_rate", ascending=False).iloc[0]
        bottom = edu.sort_values("high_income_rate").iloc[0]
        masters = edu.loc[edu["education"] == "Masters", "high_income_rate"].iloc[0]
        bachelors = edu.loc[edu["education"] == "Bachelors", "high_income_rate"].iloc[0]
        hs = edu.loc[edu["education"] == "HS-grad", "high_income_rate"].iloc[0]
        self.figure("eda_education.png", "图 2  不同教育水平的高收入比例（虚线为总体 23.9%）", width=5.72)
        self.body(
            f"教育水平与高收入比例呈现清晰而陡峭的梯度：Prof-school 最高（{pct(top['high_income_rate'])}，n={int(top['n']):,}），其后是 Doctorate（72.6%）、Masters（{pct(masters)}）与 Bachelors（{pct(bachelors)}）；高中毕业 HS-grad 仅 {pct(hs)}，最低的 Preschool 为 {pct(bottom['high_income_rate'])}。最高与最低类别相差约 { (top['high_income_rate']-bottom['high_income_rate'])*100:.1f} 个百分点。需要注意的是，高学历类别样本量较小（如 Prof-school 仅 {int(top['n']):,} 人），比例的不确定性更大；这一梯度也不能直接解释为提高教育必然带来相应幅度的收入增长。"
        )
        self.figure("eda_age_hours.png", "图 3  年龄组（左）与每周工时（右）的高收入比例", width=6.28)
        self.body(
            "年龄与收入并非单调关系：45–54 岁组高收入比例最高（约 39%），25–34 岁仅约 17%，65 岁及以上回落至约 20%，符合职业积累与退休阶段的描述。每周工时在 44 小时以下时高收入比例不足两成，45–59 小时达到约 41%，但更长工时不再继续上升；这提示工时与职业类型、年龄等存在交互，而非简单“越忙越富”。"
        )
        sex = {row["sex"]: row for row in self.eda["sex"]}
        race = {row["race"]: row for row in self.eda["race"]}
        self.table(
            "表 2  性别与种族分组的高收入比例（描述性统计，未调整其他变量）",
            ["分组字段", "类别", "样本数", "高收入人数", "高收入比例"],
            [
                ["性别", "Male", f"{sex['Male']['n']:,}", f"{sex['Male']['high_income_count']:,}", pct(sex['Male']['high_income_rate'])],
                ["", "Female", f"{sex['Female']['n']:,}", f"{sex['Female']['high_income_count']:,}", pct(sex['Female']['high_income_rate'])],
                ["种族", "Asian-Pac-Islander", f"{race['Asian-Pac-Islander']['n']:,}", f"{race['Asian-Pac-Islander']['high_income_count']:,}", pct(race['Asian-Pac-Islander']['high_income_rate'])],
                ["", "White", f"{race['White']['n']:,}", f"{race['White']['high_income_count']:,}", pct(race['White']['high_income_rate'])],
                ["", "Black", f"{race['Black']['n']:,}", f"{race['Black']['high_income_count']:,}", pct(race['Black']['high_income_rate'])],
                ["", "Amer-Indian-Eskimo", f"{race['Amer-Indian-Eskimo']['n']:,}", f"{race['Amer-Indian-Eskimo']['high_income_count']:,}", pct(race['Amer-Indian-Eskimo']['high_income_rate'])],
                ["", "Other", f"{race['Other']['n']:,}", f"{race['Other']['high_income_count']:,}", pct(race['Other']['high_income_rate'])],
            ],
            [1.4, 2.3, 1.2, 1.5, 1.8], font_size=8.5, first_col_left=False,
        )
        self.body(
            f"描述统计显示男性高收入比例为 {pct(sex['Male']['high_income_rate'])}，女性为 {pct(sex['Female']['high_income_rate'])}；White 与 Asian-Pac-Islander 分别约为 {pct(race['White']['high_income_rate'])} 与 {pct(race['Asian-Pac-Islander']['high_income_rate'])}，Black 与 Amer-Indian-Eskimo 约为 {pct(race['Black']['high_income_rate'])} 与 {pct(race['Amer-Indian-Eskimo']['high_income_rate'])}。职业上 Exec-managerial 与 Prof-specialty 的高收入比例最高（约 47.8% 与 45.1%）；婚姻状态 Married-civ-spouse 为 44.6%，Divorced 仅 10.1%。数值特征与收入标签的 Spearman 相关系数依次为 education-num 0.328、capital-gain 0.278、age 0.269、hours-per-week 0.268、capital-loss 0.138；抽样权重 fnlwgt 仅 −0.006，进一步支持不将其作为个体预测特征。"
        )

        # ---------------- 4 ----------------
        self.h1("4  方法设计与代码实现")
        self.h2("4.1  模块化代码、类与异常处理")
        self.body(
            "项目按照“数据—建模—报告”分层组织。income_analysis.data 中的 AdultIncomeData 类封装原始文件核对、读取、清洗和分层划分；DatasetBundle 与 DataSplit 数据类传递清洗表、质量记录及各数据集；modeling 模块提供预处理、调参、阈值选择、评价、解释等函数，由 run_all.py 编排。异常体系统一继承 AdultAnalysisError：DataSourceError 表示文件缺失、下载失败或哈希不符；DataSchemaError 表示字段、数值范围或标签非法；ModelingError 表示样本不足、某划分缺少正类或输出非法概率。命令行入口捕获业务异常并返回非零状态，避免错误结果被当作成功输出。以下为实际实现的节选。"
        )
        self.code("""
class AdultAnalysisError(Exception): ...
class DataSourceError(AdultAnalysisError): ...
class DataSchemaError(AdultAnalysisError): ...
class ModelingError(AdultAnalysisError): ...

class AdultIncomeData:
    def load_raw(self) -> pd.DataFrame: ...     # 校验 SHA-256 并合并官方文件
    def prepare(self, save: bool = True) -> DatasetBundle: ...  # 清洗、去重、质量记录
    def split(self, bundle: DatasetBundle) -> DataSplit: ...      # 60/20/20 分层划分

try:
    bundle = AdultIncomeData(config).prepare()
except DataSchemaError as exc:                    # 缺字段、非法数值或未知标签
    print(f"数据校验失败：{exc}")
""")
        self.body(
            "测试使用标准库 unittest，覆盖标签末尾句点规范化、未知/缺失标签、非法数值与越界年龄、缺失原始目录、真实数据样本量与划分互斥、阈值和混淆矩阵计算、逻辑回归管道处理未知国家类别等 9 个用例。notebook 中另以内存中的非法标签演示 DataSchemaError 的捕获，不修改正式数据。"
        )
        self.h2("4.2  预处理与防泄漏设计")
        self.body(
            "模型使用 12 个特征：数值列为 age、education-num、capital-gain、capital-loss、hours-per-week；分类列为 workclass、marital-status、occupation、relationship、race、sex、native-country。剔除 fnlwgt 是因为它表示抽样权重而非个体属性；剔除文本 education 是因为其信息已由有序 education-num 表示，避免重复编码。预处理封装为 ColumnTransformer：数值列中位数填补，逻辑回归附带 StandardScaler；分类列众数填补并以 OneHotEncoder（handle_unknown='ignore'、drop='first'）编码。所有步骤与分类器组成单一 Pipeline，交叉验证的每一折都只在该折训练部分拟合，再应用到验证部分；测试集从不参与填补、编码、缩放、调参或阈值选择。"
        )
        self.h2("4.3  模型、调参过程与阈值")
        self.body(
            "本文比较三种学习器和一个多数类基线。逻辑回归以带类别权重的线性对数优势建模，可解释性和计算效率突出；随机森林通过自助采样和随机特征子集训练大量决策树并投票，降低单树方差；HistGradientBoosting 通过直方图分箱与逐轮拟合残差构建加法树模型，能自动捕获阈值效应、非线性与交互。为应对不平衡，三种模型均使用类别权重，使少数类的误差在训练目标中得到更大惩罚。"
        )
        self.table(
            "表 3  模型设置与交叉验证搜索空间",
            ["模型", "关键设置", "搜索网格", "候选数×折数"],
            [
                ["Logistic Regression", "class_weight=balanced；liblinear；L2；max_iter=3000", "C ∈ {0.01, 0.1, 1, 10}", "4×5"],
                ["Random Forest", "300 棵树；class_weight=balanced_subsample；random_state=2026", "max_depth ∈ {None, 16}；min_samples_leaf ∈ {1, 5, 10}；max_features ∈ {sqrt, 0.3}", "12×5"],
                ["HistGradientBoosting", "class_weight=balanced；early_stopping=False；random_state=2026", "learning_rate ∈ {0.05, 0.1}；max_iter ∈ {200, 400}；max_leaf_nodes ∈ {15, 31}；l2_regularization ∈ {0, 1}", "16×5"],
            ],
            [1.55, 3.35, 4.75, 0.95], font_size=7.4, first_col_left=False, compact=True,
        )
        self.body(
            "每个候选组合在训练集上进行 5 折分层交叉验证，以 PR-AUC（average precision）均值选择参数，共评估 (4+12+16)×5=160 次拟合，最优参数在全部训练集上重训。然后在验证集上遍历概率阈值，选择使正类 F1 最大的阈值；该阈值锁定后仅用于一次测试集评价。由于类别权重改变了概率分布，三个模型的最优阈值都高于 0.5，但这不表示概率已良好校准，故本文只用排序与阈值化结果，不将输出解释为真实收入概率。"
        )

        # ---------------- 5 ----------------
        self.h1("5  实验结果与模型比较")
        self.h2("5.1  调参结果")
        self.table(
            "表 4  三种模型的最佳交叉验证 PR-AUC 与参数",
            ["模型", "最优参数", "CV PR-AUC（均值±标准差）"],
            [
                ["Logistic Regression", "C=1.0", f"{fmt(log['cv_pr_auc_mean'],4)} ± {fmt(log['cv_pr_auc_std'],4)}"],
                ["Random Forest", "max_depth=16, max_features=0.3, min_samples_leaf=5", f"{fmt(rf['cv_pr_auc_mean'],4)} ± {fmt(rf['cv_pr_auc_std'],4)}"],
                ["HistGradientBoosting", "learning_rate=0.1, max_iter=200, max_leaf_nodes=15, l2_regularization=0.0", f"{fmt(hgb['cv_pr_auc_mean'],4)} ± {fmt(hgb['cv_pr_auc_std'],4)}"],
            ],
            [1.9, 4.9, 2.3], font_size=8.4, first_col_left=False,
        )
        self.body(
            f"交叉验证阶段，HGB 的平均 PR-AUC 为 {fmt(hgb['cv_pr_auc_mean'],4)}，高于随机森林的 {fmt(rf['cv_pr_auc_mean'],4)} 与逻辑回归的 {fmt(log['cv_pr_auc_mean'],4)}。逻辑回归最优 C=1.0，说明在标准化与 84 维特征表示下，中等 L2 正则即可取得稳定表现；随机森林选择深度 16、叶节点至少 5 个样本、每次分裂抽样 30% 特征，适度限制单树复杂度；HGB 在较大学习率 0.1、200 轮、最多 15 个叶节点且不作 L2 惩罚时最佳，更深的树或更久训练并未在该网格内胜出。各模型内部最优与次优候选的差距较小（见结果 CSV），表明性能并非来自单个偶然参数。"
        )
        self.h2("5.2  独立测试集表现")
        rows = []
        for key, label in (("Majority baseline", "多数类基线"), ("Logistic Regression", "Logistic Regression"), ("Random Forest", "Random Forest"), ("HistGradientBoosting", "HGB")):
            met = m[key]["metrics"]
            rows.append([label, fmt(met["threshold"]), fmt(met["pr_auc"]), fmt(met["roc_auc"]), fmt(met["f1"]), fmt(met["precision"]), fmt(met["recall"]), fmt(met["balanced_accuracy"])])
        self.table(
            "表 5  锁定验证集阈值后各模型在测试集上的表现（HGB 即 HistGradientBoosting）",
            ["模型", "阈值", "PR-AUC", "ROC-AUC", "F1", "精确率", "召回率", "平衡准确率"],
            rows,
            [1.72, 0.72, 0.86, 0.9, 0.78, 0.82, 0.82, 1.0], font_size=8.1, highlight_rows={3},
        )
        self.body(
            f"测试集共 9,758 条，其中真实高收入者 2,336 条（23.94%）。逻辑回归已取得 PR-AUC {fmt(lm['pr_auc'])}、ROC-AUC {fmt(lm['roc_auc'])}，说明标准化后的线性组合是强基线。随机森林把 PR-AUC 提升至 {fmt(rm['pr_auc'])}、ROC-AUC 至 {fmt(rm['roc_auc'])}；HGB 进一步达到 PR-AUC {fmt(hm['pr_auc'])}、ROC-AUC {fmt(hm['roc_auc'])}、F1 {fmt(hm['f1'])}、召回率 {pct(hm['recall'])}、精确率 {pct(hm['precision'])}、平衡准确率 {pct(hm['balanced_accuracy'])}。相较逻辑回归，HGB 的 PR-AUC 提高 {(hm['pr_auc']-lm['pr_auc'])*100:.1f} 个百分点、F1 提高 {(hm['f1']-lm['f1'])*100:.1f} 个百分点、召回率提高 {(hm['recall']-lm['recall'])*100:.1f} 个百分点；相较随机森林，PR-AUC 提高 {(hm['pr_auc']-rm['pr_auc'])*100:.1f} 个百分点、F1 提高 {(hm['f1']-rm['f1'])*100:.1f} 个百分点，但精确率低 {(rm['precision']-hm['precision'])*100:.2f} 个百分点。"
        )
        self.figure("model_roc_pr.png", "图 4  测试集 ROC 曲线（左）与 Precision–Recall 曲线（右）", width=6.28)
        self.body(
            "ROC 曲线显示三个模型都远高于随机猜测的 0.5；在不平衡数据中 PR 曲线更有区分度：逻辑回归的整条曲线位于最内侧，HGB 在绝大多数召回区间位于最外侧，随机森林居中。PR-AUC 使用平均精确率，即对召回率变化下的精确率求平均，不会像 ROC-AUC 那样受大量真负类主导，因此更适合本文的正类识别目标。"
        )
        self.figure("model_confusions.png", "图 5  三个学习器在各自验证集阈值下的测试集混淆矩阵", width=6.28)
        cm_h, cm_l, cm_r = hm["confusion_matrix"], lm["confusion_matrix"], rm["confusion_matrix"]
        self.body(
            f"从混淆矩阵看，HGB 正确识别 {cm_h['tp']:,} 名高收入者，漏判 {cm_h['fn']:,} 名，同时把 {cm_h['fp']:,} 名“<=50K”误判为高收入，{cm_h['tn']:,} 名负类判断正确。相较逻辑回归，HGB 少漏判 {cm_l['fn']-cm_h['fn']} 人，且假阳性少 {cm_l['fp']-cm_h['fp']} 个；相较随机森林，HGB 少漏判 {cm_r['fn']-cm_h['fn']} 人，但多 {cm_h['fp']-cm_r['fp']} 个假阳性。换言之，随机森林略偏保守、精确率略高，而 HGB 在保持较平衡精确率的同时覆盖了更多真实高收入者，更契合本文关注少数类识别的目标。"
        )
        self.h2("5.3  优劣比较及原因分析")
        self.bullet("对数优势是特征的线性组合，系数、优势比可直接检查，训练和推理最快，调参也最轻量；但相邻特征的交互、资本收益的跳跃效应等需要人工构造，测试集上对高收入者的召回率和 PR-AUC 最低。其差距说明数据中存在不可忽视的非线性与交互结构。", lead="逻辑回归：")
        self.bullet(f"Bagging 与随机特征降低了高方差深树的波动，受特征量纲影响小，自动建模交互，测试精确率略高于 HGB；但 300 棵大树的拟合和推理成本最高（本机调参约 {rf['tuning_seconds']:.0f} 秒、推理约 {rf['test_inference_seconds']:.2f} 秒），在同样关注 PR-AUC 时召回率明显低于 HGB，说明并行平均并不总能高效刻画提升树擅长的序列式残差结构。", lead="随机森林：")
        self.bullet(f"逐轮拟合残差、直方图分箱与受限叶节点使其在偏差—方差之间取得更好平衡，对非线性和类别组合更敏感，取得最高的交叉验证与测试 PR-AUC、ROC-AUC、F1 和召回率；代价是超参数更多、需要更谨慎地防止过拟合，且概率受类别权重影响需额外校准才可作为风险概率。本文网格内它训练调参约 {hgb['tuning_seconds']:.0f} 秒，推理约 {hgb['test_inference_seconds']:.3f} 秒，明显快于随机森林。", lead="直方图梯度提升：")
        self.body(
            "三种模型在交叉验证与独立测试集上的排序一致（HGB > 随机森林 > 逻辑回归），且两个树模型相对线性模型的提升均超过 4 个百分点的 PR-AUC，因此结论不是某一次划分的偶然现象。本文未对模型差异做配对显著性检验，故不宣称微小差距具有统计显著性，也不把本机耗时当作普适常数。"
        )

        # ---------------- 6 ----------------
        self.h1("6  可解释性与误差分析")
        self.h2("6.1  回归系数的方向与边界")
        self.figure("model_logistic_coefficients.png", "图 6  逻辑回归中绝对值最大的 14 个系数：橙色为正、蓝色为负", width=6.2)
        self.body(
            "逻辑回归中数值特征已标准化，系数可解释为其他变量固定时，该特征增加一个标准差对高收入对数优势的改变；分类变量系数则相对各自被剔除的基准类别。资本收益每增加一个标准差，条件对数优势增加约 2.26（优势比约 9.63），是最强正向关联；已婚公民配偶、Wife 等类别呈正系数，而私人家庭服务、农业渔业、其他服务、无薪工作和非公司自雇等职业/工作类别呈负系数。婚姻状态与 relationship、性别彼此相关，且部分小国别类别样本很少，L2 收缩后的单个系数不能当作独立因果效应；上述结果只说明模型在给定特征下如何组合信息。"
        )
        self.h2("6.2  HGB 的排列重要性")
        self.figure("model_permutation_importance.png", "图 7  在测试集上置换各原始特征后 HGB 的 PR-AUC 下降（8 次重复）", width=6.2)
        self.body(
            "排列重要性直接衡量“打乱一列、其余列不变”时模型排序性能的损失，不依赖树的分裂次数，对原始特征更易解释。HGB 中资本收益平均使测试 PR-AUC 下降约 0.249，远高于其余特征；婚姻状态约 0.126、教育年限约 0.062、年龄约 0.060、资本损失约 0.042、职业约 0.031、每周工时约 0.021，其余特征的下降均不足 0.01。这与逻辑回归及 EDA 的方向一致：资产性收入相关变量、家庭结构、人力资本与劳动供给共同构成预测信号。"
        )
        self.body(
            "需要格外谨慎的是：第一，置换会破坏特征间相关性，相关变量的贡献会分摊或互相替代；第二，sex、race 的边际排列重要性很小，仅表示在当前模型和其他特征已存在时，打乱它们对排序改变有限，绝不代表历史数据不存在性别或种族差异，也不能证明模型公平；第三，capital-gain 与 capital-loss 本身可能是收入的组成部分或近乎同义的信息，其高重要性带有一定的机械成分，后文将作为主要局限讨论。"
        )
        self.h2("6.3  分组误差审计")
        subgroup = pd.read_csv(RESULTS / "subgroup_metrics.csv")
        label_map = {"Female": "女性", "Male": "男性", "White": "White", "Black": "Black", "Asian-Pac-Islander": "Asian-Pac-Islander"}
        sub_rows = []
        for attribute in ("sex", "race"):
            part = subgroup[(subgroup["attribute"] == attribute) & (subgroup["n"] >= 100)]
            for _, row in part.iterrows():
                sub_rows.append([label_map.get(row["group"], row["group"]), f"{int(row['n']):,}", pct(row["actual_positive_rate"]), pct(row["predicted_positive_rate"]), pct(row["recall_tpr"]), pct(row["false_positive_rate"]), pct(row["precision"])])
        self.table(
            "表 6  最佳模型 HGB 在测试集上的分组表现（仅列样本量不少于 100 的组）",
            ["组别", "样本数", "实际高收入率", "预测高收入率", "召回率", "假阳性率", "精确率"],
            sub_rows,
            [1.75, 0.86, 1.28, 1.28, 0.94, 1.0, 0.9], font_size=8.2,
        )
        self.body(
            "表 6 显示模型表现并非在各组间一致。女性实际高收入率 11.2%，模型预测高收入率 10.7%，召回率 69.6%；男性实际 30.1%、预测 34.5%、召回率 79.0%。女性被漏判的比例高约 9.4 个百分点，但其精确率更高（72.9% 对 68.9%）、假阳性率更低（3.3% 对 15.4%），说明模型整体上更少把女性判为高收入者。种族方面，Black 组召回率 60.6%，明显低于 White 组的 78.8%，预测高收入率 10.7% 也低于其实际 12.2%；Asian-Pac-Islander 的精确率最低（61.3%）。这些差异可能与训练样本量、特征分布、类别权重及历史标注偏差共同相关，不能仅凭此表断言歧视程度；但足以说明“总体准确率高”不等于“各组同样好用”。样本量小于 100 的 Amer-Indian-Eskimo（n=97）与 Other（n=66）未列入表中，避免对不稳定比例过度解读。"
        )
        self.h2("6.4  错误类型与代价")
        self.body(
            f"HGB 将 {hm['confusion_matrix']['fn']} 名实际高收入者预测为“<=50K”，占全部真实正类的 {(1-hm['recall'])*100:.1f}%；把 {hm['confusion_matrix']['fp']} 名实际较低收入者预测为高收入，占全部真实负类的 {hm['confusion_matrix']['fp']/(hm['confusion_matrix']['fp']+hm['confusion_matrix']['tn'])*100:.1f}%。从 F1 最优阈值看，精确率与召回率处于相对均衡的位置，但两类错误的社会含义并不对称：若用于资助资格初筛，漏判高收入潜力个体的机会成本可能更高，此时可下调阈值提高召回率；若用于反向筛查或资源分配，假阳性的成本更高，应上调阈值。阈值应由具体场景的代价矩阵与人工复核流程决定，而不是把 0.656 当作普遍最优。"
        )

        # ---------------- 7 ----------------
        self.h1("7  结论、局限与展望")
        self.h2("7.1  主要结论")
        self.body(
            f"（1）教育、年龄、每周工时、职业与婚姻状态与 1994 年样本的高收入层级存在明显统计关联，教育梯度最直观；群体间高收入比例差异显著，且类别不平衡使“看起来很高”的准确率具有误导性。"
        )
        self.body(
            f"（2）在统一的防泄漏流程下，带类别权重的 HGB 在交叉验证和测试集均优于逻辑回归与随机森林：测试集 PR-AUC {fmt(hm['pr_auc'])}、ROC-AUC {fmt(hm['roc_auc'])}、F1 {fmt(hm['f1'])}、召回率 {pct(hm['recall'])}。非线性与特征交互确有价值，但线性模型以显著更低的复杂度提供可观的基线，适合作为优先部署或解释的候选。"
        )
        self.body(
            "（3）预测信号主要来自资本收益、婚姻状态、教育年限、年龄、资本损失、职业与工时；但分组审计发现女性与 Black 组高收入样本召回率较低，说明总体性能不能替代对少数群体的误差审查。"
        )
        self.h2("7.2  局限")
        self.bullet("样本仅代表 1994 年美国人口普查的特定抽取规则，收入门槛未经通胀调整，不能外推到今天或其他国家。", lead="时代与外推：")
        self.bullet("capital-gain 与 capital-loss 直接参与收入构成或与其高度相关，本实验为保证使用完整官方特征集而保留，这会抬高预测指标并降低“纯粹由背景特征预测收入”的可信度；若研究人力资本回报，应做主模型剔除这些变量的消融实验。这是本文最重要的解释限制。", lead="近义信息与泄漏风险：")
        self.bullet("观察数据只能支持关联，不能给出“多读一年书会使收入增加多少”的因果结论；婚姻、关系、性别、职业等互相相关，也可能携带历史不平等与代理效应。", lead="因果识别：")
        self.bullet("仅采用一个随机种子和一次分层划分，未做重复交叉验证或外部时间验证；网格较克制，未做概率校准和成对显著性检验；公平性只审计两个属性，小样本组估计不稳定。", lead="实验设计：")
        self.bullet("本模型不是信用、招聘或社会福利决策系统。若用于任何重要决定，必须引入法律与伦理审查、人工申诉、持续监控和数据治理。", lead="应用边界：")
        self.h2("7.3  后续工作")
        self.body(
            "后续可以补充剔除 capital-gain/loss 的消融比较、在独立外部年份上的验证、概率校准（如 Platt/Isotonic）与代价敏感阈值曲线；公平性方面可估计分组召回率的置信区间，并比较移除敏感属性或采用分组阈值后的效率—公平权衡。模型解释可结合部分依赖或 SHAP 交互值，但仍需以因果设计而非解释事后预测为依据回答政策问题。"
        )

        # ---------------- 8 ----------------
        self.h1("参考文献")
        refs = [
            "[1] Becker, B., & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20.",
            "[2] UCI Machine Learning Repository. Adult Dataset Page. https://archive.ics.uci.edu/dataset/2/adult（访问日期：2026-12-28）.",
            "[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
            "[4] Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.",
            "[5] Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics, 29(5), 1189–1232.",
        ]
        for ref in refs:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.55)
            p.paragraph_format.first_line_indent = Cm(-0.55)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.12
            run = p.add_run(ref)
            set_run_font(run, 9.1, color=INK)

        # ---------------- 9 ----------------
        self.h1("附录  复现说明与代码仓库")
        self.body(
            "运行环境：macOS arm64，Python 3.14.6；numpy 2.4.6、pandas 3.0.3、scipy 1.18.0、scikit-learn 1.9.0、joblib 1.5.3、matplotlib 3.11.0、python-docx 1.2.0。精确版本见仓库 requirements.txt。仓库包含原始数据 data/raw、清洗后的 data/processed/adult_clean.csv、源码 src/income_analysis、一键脚本 scripts/run_all.py、已执行 notebook、全部结果 results 与 figures、测试 tests 及本报告生成脚本。",
            size=9.7,
        )
        self.code("""
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py --n-jobs -1       # 离线复现全部结果；加 --download 可重新取数
python -m unittest discover -s tests -v     # 9 个单元测试
""",)
        link_text = self.github_url if self.github_url else "待上传后补充（本文件为上传前预览版，不代表最终可提交版）"
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        run = p.add_run("GitHub 仓库：")
        set_run_font(run, 10, east_asia=HEAD_EA, latin=HEAD_LATIN, bold=True, color=NAVY)
        run = p.add_run(link_text)
        set_run_font(run, 9.6, color=INK)
        self.doc.save(OUTPUT)
        print(f"Saved {OUTPUT}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-url", default=None, help="已上传的公开 GitHub 仓库地址；未提供时生成预览版")
    args = parser.parse_args()
    summary = json.loads((RESULTS / "analysis_summary.json").read_text(encoding="utf-8"))
    ReportWriter(summary, github_url=args.github_url).build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
