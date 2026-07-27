#!/usr/bin/env python3
"""Generate an editable PPTX deck for the TokMem GUI Agent project report.

The environment used for this report may not have python-pptx or LibreOffice,
so this script writes a minimal Office Open XML presentation directly.
"""

from __future__ import annotations

import html
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Sequence


OUT = "/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1/docs/TokMem_for_GUI_Agent_项目汇报.pptx"

EMU_PER_INCH = 914400
SLIDE_W = int(13.333333 * EMU_PER_INCH)
SLIDE_H = int(7.5 * EMU_PER_INCH)

COLORS = {
    "ink": "172033",
    "muted": "5B6475",
    "light": "F6F8FB",
    "line": "D6DCE8",
    "navy": "203A5F",
    "teal": "168A8A",
    "green": "2D9A62",
    "amber": "D98A18",
    "red": "C74343",
    "blue": "2E6EB5",
    "white": "FFFFFF",
    "soft_teal": "E8F5F4",
    "soft_amber": "FFF4E3",
    "soft_red": "FBEAEA",
    "soft_blue": "EAF1FA",
}


def emu(inches: float) -> int:
    return int(inches * EMU_PER_INCH)


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


@dataclass
class Run:
    text: str
    size: int = 24
    color: str = COLORS["ink"]
    bold: bool = False


class Slide:
    def __init__(self, title: str | None = None, section: str | None = None):
        self.title = title
        self.section = section
        self.elements: list[str] = []
        self.next_id = 2
        self.add_background()
        if title:
            self.add_title(title, section)

    def _id(self) -> int:
        value = self.next_id
        self.next_id += 1
        return value

    def add_background(self) -> None:
        self.elements.append(
            self.shape_xml(
                emu(0),
                emu(0),
                SLIDE_W,
                SLIDE_H,
                fill=COLORS["white"],
                line=None,
                name="Background",
            )
        )
        self.elements.append(
            self.shape_xml(
                emu(0),
                emu(0),
                SLIDE_W,
                emu(0.11),
                fill=COLORS["teal"],
                line=None,
                name="Top rule",
            )
        )

    def shape_xml(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        fill: str | None = None,
        line: str | None = COLORS["line"],
        radius: str = "rect",
        name: str = "Shape",
    ) -> str:
        sid = self._id()
        fill_xml = "<a:noFill/>" if fill is None else f"<a:solidFill><a:srgbClr val=\"{fill}\"/></a:solidFill>"
        if line is None:
            line_xml = "<a:ln><a:noFill/></a:ln>"
        else:
            line_xml = f"<a:ln w=\"9525\"><a:solidFill><a:srgbClr val=\"{line}\"/></a:solidFill></a:ln>"
        return f"""
        <p:sp>
          <p:nvSpPr><p:cNvPr id="{sid}" name="{esc(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
            <a:prstGeom prst="{radius}"><a:avLst/></a:prstGeom>
            {fill_xml}{line_xml}
          </p:spPr>
          <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>
        </p:sp>"""

    def line_xml(self, x: float, y: float, w: float, color: str = COLORS["line"], width: int = 12700) -> None:
        sid = self._id()
        self.elements.append(
            f"""
        <p:cxnSp>
          <p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="0"/></a:xfrm>
            <a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>
            <a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:ln>
          </p:spPr>
        </p:cxnSp>"""
        )

    def tx(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        paragraphs: Sequence[str | Sequence[Run]],
        size: int = 24,
        color: str = COLORS["ink"],
        bold: bool = False,
        align: str = "l",
        valign: str = "top",
        fill: str | None = None,
        line: str | None = None,
        margin: float = 0.08,
        name: str = "Text",
    ) -> None:
        sid = self._id()
        p_xml = []
        for para in paragraphs:
            if isinstance(para, str):
                runs = [Run(para, size=size, color=color, bold=bold)]
            else:
                runs = list(para)
            run_xml = []
            for run in runs:
                b = ' b="1"' if run.bold else ""
                run_xml.append(
                    f"""
                <a:r><a:rPr lang="zh-CN" sz="{run.size * 100}"{b}>
                  <a:solidFill><a:srgbClr val="{run.color}"/></a:solidFill>
                  <a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/>
                </a:rPr><a:t>{esc(run.text)}</a:t></a:r>"""
                )
            p_xml.append(
                f"""
              <a:p><a:pPr algn="{align}"><a:defRPr sz="{size * 100}"/></a:pPr>{''.join(run_xml)}</a:p>"""
            )
        fill_xml = "<a:noFill/>" if fill is None else f"<a:solidFill><a:srgbClr val=\"{fill}\"/></a:solidFill>"
        line_xml = "<a:ln><a:noFill/></a:ln>" if line is None else f"<a:ln w=\"9525\"><a:solidFill><a:srgbClr val=\"{line}\"/></a:solidFill></a:ln>"
        self.elements.append(
            f"""
        <p:sp>
          <p:nvSpPr><p:cNvPr id="{sid}" name="{esc(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
            <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}
          </p:spPr>
          <p:txBody>
            <a:bodyPr wrap="square" anchor="{valign}" lIns="{emu(margin)}" tIns="{emu(margin)}" rIns="{emu(margin)}" bIns="{emu(margin)}"/>
            <a:lstStyle/>{''.join(p_xml)}
          </p:txBody>
        </p:sp>"""
        )

    def bullet_list(
        self,
        x: float,
        y: float,
        w: float,
        items: Sequence[str],
        size: int = 21,
        color: str = COLORS["ink"],
        bullet_color: str = COLORS["teal"],
        gap: float = 0.42,
    ) -> None:
        for idx, item in enumerate(items):
            yy = y + idx * gap
            self.tx(x, yy, 0.22, 0.28, ["•"], size=size, color=bullet_color, bold=True, margin=0.0)
            self.tx(x + 0.28, yy - 0.02, w - 0.28, 0.36, [item], size=size, color=color, margin=0.0)

    def add_title(self, title: str, section: str | None = None) -> None:
        if section:
            self.tx(0.58, 0.28, 2.4, 0.28, [section], size=12, color=COLORS["teal"], bold=True, margin=0)
        self.tx(0.58, 0.54, 11.2, 0.58, [title], size=30, color=COLORS["ink"], bold=True, margin=0)
        self.line_xml(0.58, 1.18, 12.0, color=COLORS["line"], width=9525)

    def footer(self, num: int) -> None:
        self.tx(11.9, 7.05, 0.8, 0.25, [str(num)], size=11, color=COLORS["muted"], align="r", margin=0)
        self.tx(0.58, 7.05, 3.3, 0.25, ["TokMem for GUI Agent"], size=10, color=COLORS["muted"], margin=0)

    def card(self, x: float, y: float, w: float, h: float, title: str, body: Sequence[str], fill: str = COLORS["light"], accent: str = COLORS["teal"]) -> None:
        self.elements.append(self.shape_xml(emu(x), emu(y), emu(w), emu(h), fill=fill, line=COLORS["line"], radius="roundRect", name="Card"))
        self.elements.append(self.shape_xml(emu(x), emu(y), emu(0.08), emu(h), fill=accent, line=None, name="Card accent"))
        self.tx(x + 0.22, y + 0.16, w - 0.35, 0.32, [title], size=17, color=COLORS["ink"], bold=True, margin=0)
        self.bullet_list(x + 0.25, y + 0.58, w - 0.4, body, size=14, gap=0.33)

    def metric(self, x: float, y: float, w: float, label: str, value: str, note: str, fill: str, color: str) -> None:
        self.elements.append(self.shape_xml(emu(x), emu(y), emu(w), emu(1.18), fill=fill, line=None, radius="roundRect", name="Metric"))
        self.tx(x + 0.15, y + 0.13, w - 0.3, 0.25, [label], size=12, color=COLORS["muted"], bold=True, margin=0)
        self.tx(x + 0.15, y + 0.4, w - 0.3, 0.38, [value], size=27, color=color, bold=True, margin=0)
        self.tx(x + 0.15, y + 0.84, w - 0.3, 0.22, [note], size=10, color=COLORS["muted"], margin=0)

    def table(self, x: float, y: float, col_w: Sequence[float], row_h: Sequence[float], data: Sequence[Sequence[str]], header_rows: int = 1, font_size: int = 11) -> None:
        total_w = sum(col_w)
        for r, row in enumerate(data):
            cy = y + sum(row_h[:r])
            for c, text in enumerate(row):
                cx = x + sum(col_w[:c])
                fill = COLORS["navy"] if r < header_rows else (COLORS["light"] if r % 2 else COLORS["white"])
                tcolor = COLORS["white"] if r < header_rows else COLORS["ink"]
                bold = r < header_rows or c == 0
                self.elements.append(self.shape_xml(emu(cx), emu(cy), emu(col_w[c]), emu(row_h[r]), fill=fill, line=COLORS["line"], name="Table cell"))
                align = "ctr" if c > 0 else "l"
                self.tx(cx + 0.03, cy + 0.03, col_w[c] - 0.06, row_h[r] - 0.06, [text], size=font_size, color=tcolor, bold=bold, align=align, valign="mid", margin=0.02)
        self.elements.append(self.shape_xml(emu(x), emu(y), emu(total_w), emu(sum(row_h)), fill=None, line=COLORS["line"], name="Table border"))

    def bar_chart(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        values: Sequence[tuple[str, float, str]],
        max_value: float,
        suffix: str = "%",
    ) -> None:
        label_w = 1.95
        value_w = 0.65
        bar_w = w - label_w - value_w
        row_h = h / len(values)
        for i, (label, value, color) in enumerate(values):
            yy = y + i * row_h
            self.tx(x, yy + 0.04, label_w - 0.08, 0.26, [label], size=12, color=COLORS["ink"], bold=True, margin=0, align="r")
            self.elements.append(self.shape_xml(emu(x + label_w), emu(yy + 0.08), emu(bar_w), emu(0.20), fill="EEF2F7", line=None, radius="roundRect", name="Bar bg"))
            self.elements.append(self.shape_xml(emu(x + label_w), emu(yy + 0.08), int(emu(bar_w) * value / max_value), emu(0.20), fill=color, line=None, radius="roundRect", name="Bar"))
            self.tx(x + label_w + bar_w + 0.08, yy + 0.03, value_w, 0.26, [f"{value:.2f}{suffix}"], size=12, color=COLORS["muted"], bold=True, margin=0)

    def xml(self) -> str:
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {''.join(self.elements)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def add_token_diagram(s: Slide, x: float, y: float) -> None:
    tokens = ["<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>", "<MEM_back>", "<MEM_wait>"]
    s.elements.append(s.shape_xml(emu(x + 3.55), emu(y + 0.18), emu(3.0), emu(0.82), fill=COLORS["soft_blue"], line=COLORS["blue"], radius="roundRect", name="Backbone"))
    s.tx(x + 3.78, y + 0.38, 2.55, 0.28, ["Qwen3-VL-4B frozen backbone"], size=14, color=COLORS["blue"], bold=True, align="ctr", margin=0)
    for i, token in enumerate(tokens):
        row = i // 3
        col = i % 3
        xx = x + col * 1.4
        yy = y + row * 0.55
        s.elements.append(s.shape_xml(emu(xx), emu(yy), emu(1.25), emu(0.34), fill=COLORS["soft_teal"], line=COLORS["teal"], radius="roundRect", name="Token"))
        s.tx(xx + 0.03, yy + 0.08, 1.18, 0.14, [token], size=8, color=COLORS["teal"], bold=True, align="ctr", margin=0)
    s.line_xml(x + 3.0, y + 0.45, 0.45, color=COLORS["teal"], width=19050)
    s.tx(x + 0.1, y + 1.35, 6.2, 0.28, ["每类任务一个独立 learnable token；新增任务只训练新 token"], size=13, color=COLORS["muted"], align="ctr", margin=0)


def make_slides() -> list[Slide]:
    slides: list[Slide] = []

    s = Slide()
    s.elements.append(s.shape_xml(emu(0), emu(0), SLIDE_W, SLIDE_H, fill="F7FAFC", line=None, name="Title background"))
    s.elements.append(s.shape_xml(emu(0), emu(0), emu(4.2), SLIDE_H, fill=COLORS["navy"], line=None, name="Title band"))
    s.tx(0.72, 0.78, 2.95, 0.9, ["TokMem"], size=40, color=COLORS["white"], bold=True, margin=0)
    s.tx(0.74, 1.62, 2.85, 0.6, ["for GUI Agent"], size=22, color="CFE7EA", bold=True, margin=0)
    s.tx(4.75, 1.08, 7.6, 0.72, ["TokMem for GUI Agent"], size=36, color=COLORS["ink"], bold=True, margin=0)
    s.tx(4.78, 1.95, 7.5, 0.48, ["Frozen backbone + modular memory token 的 GUI Agent 持续学习探索"], size=19, color=COLORS["muted"], margin=0)
    s.metric(4.8, 3.0, 1.9, "可训参数", "17,920", "7 × 2560 mem embeddings", COLORS["soft_teal"], COLORS["teal"])
    s.metric(7.0, 3.0, 1.9, "HL-SR", "43.77%", "Base 12.22%", COLORS["soft_amber"], COLORS["amber"])
    s.metric(9.2, 3.0, 1.9, "LL-SR", "70.51%", "Base 32.32%", COLORS["soft_blue"], COLORS["blue"])
    s.tx(4.8, 5.0, 7.1, 0.36, ["核心问题：能否把新 GUI 技能写进独立 token，而不反复改 backbone 权重？"], size=18, color=COLORS["ink"], bold=True, margin=0)
    s.tx(4.8, 6.45, 4.0, 0.25, ["项目汇报 | 2026-05-06"], size=12, color=COLORS["muted"], margin=0)
    slides.append(s)

    s = Slide("背景：GUI Agent 适配成本高", "01 技术背景")
    s.card(0.75, 1.55, 3.65, 2.0, "GUI Agent 任务", ["屏幕截图 + 自然语言指令", "映射为 click / type / scroll", "需要同时处理格式、动作和坐标"], fill=COLORS["light"], accent=COLORS["teal"])
    s.card(4.85, 1.55, 3.65, 2.0, "主流做法", ["Full SFT：更新数十亿参数", "LoRA：更新数百万 adapter", "新任务仍要修改共享权重"], fill=COLORS["light"], accent=COLORS["amber"])
    s.card(8.95, 1.55, 3.65, 2.0, "实际问题", ["增量学习需要 replay", "旧任务可能灾难性遗忘", "任务知识压缩到共享 adapter"], fill=COLORS["light"], accent=COLORS["red"])
    s.tx(1.0, 4.2, 11.3, 0.44, ["核心矛盾：持续学新 app / 新任务时，训练成本和遗忘风险都会随任务数增长"], size=24, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    s.tx(1.1, 5.0, 11.1, 0.9, ["本工作探索的路线不是继续扩大 adapter，而是把每类任务的知识放进物理隔离的 learnable memory token。"], size=19, color=COLORS["muted"], align="ctr", margin=0)
    slides.append(s)

    s = Slide("路线选择：不改 backbone，只加 token", "01 技术背景")
    add_token_diagram(s, 0.9, 1.65)
    s.elements.append(s.shape_xml(emu(1.1), emu(4.0), emu(11.1), emu(1.12), fill=COLORS["soft_teal"], line=COLORS["teal"], radius="roundRect", name="Claim"))
    s.tx(1.45, 4.28, 10.35, 0.42, ["结构性 no forgetting：旧 token 与 backbone 都不更新，旧任务没有被新任务训练影响的路径"], size=21, color=COLORS["teal"], bold=True, align="ctr", margin=0)
    s.bullet_list(1.6, 5.65, 10.0, ["新任务只训练新 token，无需 replay 旧数据", "每个任务 18K 参数，边际成本近似恒定", "token 可组合，为多技能 GUI 场景预留接口"], size=19, gap=0.48)
    slides.append(s)

    s = Slide("TokMem 原论文到 GUI 场景", "02 方法设计")
    s.card(0.85, 1.55, 5.25, 2.2, "TokMem 原论文", ["每个 task procedure 一个 memory token", "coupled embedding：input 与 lm_head 同写", "backbone 冻结，只训练 mem embedding", "NLP tool use：0.2M 参数接近 LoRA 3.4M"], fill=COLORS["soft_blue"], accent=COLORS["blue"])
    s.card(7.1, 1.55, 5.25, 2.2, "GUI 迁移设置", ["Backbone：Qwen3-VL-4B", "数据：OS-Genesis Android Control", "任务：step-level action prediction", "7 个 action-type memory tokens"], fill=COLORS["soft_teal"], accent=COLORS["teal"])
    s.tx(0.9, 4.35, 5.4, 0.35, ["7 个 mem token"], size=18, color=COLORS["ink"], bold=True, margin=0)
    tokens = ["click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait"]
    for i, token in enumerate(tokens):
        x = 0.95 + (i % 4) * 1.35
        y = 4.88 + (i // 4) * 0.55
        s.elements.append(s.shape_xml(emu(x), emu(y), emu(1.15), emu(0.35), fill=COLORS["light"], line=COLORS["teal"], radius="roundRect", name="Token chip"))
        s.tx(x + 0.04, y + 0.09, 1.05, 0.13, [token], size=9, color=COLORS["teal"], bold=True, align="ctr", margin=0)
    s.card(7.1, 4.35, 5.25, 1.5, "关键工程选择", ["v1 layout：mem token 插在 assistant 开头、thought 之前", "soft routing：推理时模型 greedy emit mem token", "LL routing accuracy 87.9%，soft-oracle gap 2.31pp"], fill=COLORS["soft_amber"], accent=COLORS["amber"])
    slides.append(s)

    s = Slide("TokMem 的四个结构性优势", "02 方法设计")
    s.card(0.85, 1.55, 5.35, 1.65, "1. 向量引导", ["梯度优化的 embedding", "比纯文本 prompt 更精准"], fill=COLORS["light"], accent=COLORS["teal"])
    s.card(7.05, 1.55, 5.35, 1.65, "2. 物理隔离", ["每个 token 独立存储", "持续学习天然不遗忘"], fill=COLORS["soft_teal"], accent=COLORS["green"])
    s.card(0.85, 4.0, 5.35, 1.65, "3. 极低边际成本", ["每个任务 1 个向量", "单任务仅 18K 参数"], fill=COLORS["soft_amber"], accent=COLORS["amber"])
    s.card(7.05, 4.0, 5.35, 1.65, "4. 可组合技能", ["独立 token 可自由组合", "避免 adapter 权重纠缠"], fill=COLORS["soft_blue"], accent=COLORS["blue"])
    s.tx(1.1, 6.28, 11.0, 0.35, ["核心 claim：2 和 4 是 LoRA 结构上做不到的；1 和 3 是附带优势。"], size=19, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    s = Slide("评测设置：AndroidControl 单步静态评测", "03 实验结果")
    s.card(0.85, 1.5, 3.6, 2.1, "数据与指标", ["HL：高层指令", "LL：详细指令", "Step-SR / Type-SR / Traj-SR"], fill=COLORS["light"], accent=COLORS["teal"])
    s.card(4.85, 1.5, 3.6, 2.1, "评测规模", ["7,708 steps", "1,412 episodes", "AndroidControl benchmark"], fill=COLORS["light"], accent=COLORS["blue"])
    s.card(8.85, 1.5, 3.6, 2.1, "重要局限", ["单步静态评测", "无 error compounding", "对 LoRA 的 precision 更友好"], fill=COLORS["soft_red"], accent=COLORS["red"])
    s.tx(1.1, 4.35, 10.9, 0.45, ["解释结果时要注意：AC 更强调单步动作和坐标精度，mem token 的上下文优势没有完全展开。"], size=22, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    s.bullet_list(1.7, 5.35, 9.9, ["多步优势需要 Android World / MobiBench / Mobile-Bench-v2 进一步验证", "当前结果更适合分析参数效率边界和机制，而不是宣称单步 SOTA"], size=18, gap=0.48)
    slides.append(s)

    s = Slide("完整结果：18K mem token 已明显起效", "03 实验结果")
    data = [
        ["Method", "Params", "HL-SR", "HL-Type", "LL-SR", "LL-Type", "Traj-HL", "Traj-LL"],
        ["Base", "0", "12.22", "20.98", "32.32", "48.33", "0.00", "0.00"],
        ["TokMem-NoAdapt", "17,920", "43.77", "63.96", "70.51", "82.11", "5.10", "20.82"],
        ["TokMem-Oracle", "17,920", "48.94", "71.20", "72.82", "85.22", "8.07", "23.80"],
        ["TokMem-Adapt", "17,920+2.9M", "52.82", "71.26", "79.98", "91.04", "10.20", "38.81"],
        ["LoRA-only", "2.9M", "54.85", "71.81", "78.19", "89.06", "10.13", "34.77"],
        ["Full SFT", "4.44B", "52.10", "70.01", "77.11", "88.47", "10.48", "34.07"],
    ]
    s.table(0.45, 1.48, [2.15, 1.45, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1], [0.42] * len(data), data, font_size=9)
    s.metric(0.95, 5.15, 2.45, "NoAdapt HL-SR", "43.77%", "+31.55pp vs Base", COLORS["soft_teal"], COLORS["teal"])
    s.metric(3.75, 5.15, 2.45, "NoAdapt LL-SR", "70.51%", "+38.19pp vs Base", COLORS["soft_blue"], COLORS["blue"])
    s.metric(6.55, 5.15, 2.45, "参数效率", "246,000×", "少于 Full SFT", COLORS["soft_amber"], COLORS["amber"])
    s.metric(9.35, 5.15, 2.45, "LL Traj-SR", "20.82%", "Base 为 0", COLORS["soft_red"], COLORS["red"])
    slides.append(s)

    s = Slide("发现 1：18K 参数带来 +31.55pp", "04 机制分析")
    s.bar_chart(
        1.0,
        1.65,
        5.4,
        2.7,
        [
            ("Base HL-SR", 12.22, COLORS["muted"]),
            ("TokMem-NoAdapt", 43.77, COLORS["teal"]),
            ("LoRA-only", 54.85, COLORS["amber"]),
            ("Full SFT", 52.10, COLORS["blue"]),
        ],
        max_value=60,
    )
    s.bar_chart(
        7.0,
        1.65,
        5.4,
        2.7,
        [
            ("Base LL-SR", 32.32, COLORS["muted"]),
            ("TokMem-NoAdapt", 70.51, COLORS["teal"]),
            ("LoRA-only", 78.19, COLORS["amber"]),
            ("Full SFT", 77.11, COLORS["blue"]),
        ],
        max_value=85,
    )
    s.elements.append(s.shape_xml(emu(1.0), emu(4.8), emu(11.4), emu(1.0), fill=COLORS["soft_teal"], line=None, radius="roundRect", name="Main finding"))
    s.tx(1.35, 5.08, 10.7, 0.38, ["Backbone 完全冻结，唯一变量是 7 个 mem embedding；单步性能达到 Full SFT 的 84-93%。"], size=21, color=COLORS["teal"], bold=True, align="ctr", margin=0)
    s.tx(1.3, 6.22, 10.6, 0.28, ["这证明 mem token 不是普通 prompt，而是在可训练参数极少的条件下显著改变输出分布。"], size=16, color=COLORS["muted"], align="ctr", margin=0)
    slides.append(s)

    s = Slide("发现 2：mem token 主要解锁 parse_fail", "04 机制分析")
    s.table(
        0.72,
        1.48,
        [2.25, 1.05, 1.25, 1.25, 1.2, 1.25, 1.25],
        [0.42] * 7,
        [
            ["Bucket", "Base HL", "NoAdapt", "LoRA", "Base LL", "NoAdapt", "LoRA"],
            ["correct", "12.71%", "43.75%", "54.84%", "32.32%", "70.51%", "78.19%"],
            ["parse_fail", "73.30%", "16.74%", "1.38%", "42.00%", "4.39%", "0.64%"],
            ["action_type_wrong", "5.24%", "20.65%", "27.50%", "9.68%", "13.51%", "10.30%"],
            ["coord_imprecise", "3.01%", "6.76%", "5.28%", "5.33%", "4.59%", "3.94%"],
            ["coord_far", "5.31%", "9.80%", "6.89%", "10.22%", "5.28%", "3.94%"],
            ["arg_wrong", "0.43%", "2.31%", "4.11%", "0.45%", "1.73%", "2.98%"],
        ],
        font_size=9,
    )
    s.metric(1.05, 5.05, 2.6, "Base parse_fail", "5,650", "HL / 7,708 steps", COLORS["soft_red"], COLORS["red"])
    s.metric(3.98, 5.05, 2.6, "离开该桶", "78.73%", "Base → NoAdapt", COLORS["soft_amber"], COLORS["amber"])
    s.metric(6.9, 5.05, 2.6, "直接正确", "38.81%", "parse_fail → correct", COLORS["soft_teal"], COLORS["teal"])
    s.metric(9.82, 5.05, 2.6, "贡献份额", "86.0%", "rescue-to-correct", COLORS["soft_blue"], COLORS["blue"])
    s.tx(1.0, 6.42, 11.3, 0.28, ["结论：TokMem 首先把不可解析输出解锁为可解析状态，再暴露 action_type 与 coord 错误。"], size=17, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    s = Slide("为什么追不上 LoRA：干预方式不同", "04 机制分析")
    s.card(0.85, 1.52, 5.2, 3.15, "TokMem：additive 干预", ["插入一个固定 embedding", "Q/K/V 投影矩阵不变", "attention routing 几何不变", "更擅长 format / procedure"], fill=COLORS["soft_teal"], accent=COLORS["teal"])
    s.card(7.1, 1.52, 5.2, 3.15, "LoRA：multiplicative 干预", ["W ← W + α·BA", "直接改 q_proj / v_proj", "改变 routing 与 value lookup", "更擅长 coordinate readout"], fill=COLORS["soft_amber"], accent=COLORS["amber"])
    s.tx(0.95, 5.25, 11.2, 0.45, ["关键证据：LoRA 只改 LLM q/v，vision tower 全冻，但 coord 错误率仍明显下降。"], size=22, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    s.tx(1.2, 6.08, 10.7, 0.4, ["这说明瓶颈是 LLM 端 spatial readout，而不是视觉编码本身。"], size=18, color=COLORS["muted"], align="ctr", margin=0)
    slides.append(s)

    s = Slide("Modality Boundary：NLP 与 GUI 的差别", "04 机制分析")
    s.card(0.9, 1.55, 5.15, 3.45, "NLP tool use", ["瓶颈：format / procedure", "additive token 足够表达", "TokMem 可接近 LoRA", "原论文场景更匹配"], fill=COLORS["soft_blue"], accent=COLORS["blue"])
    s.card(7.05, 1.55, 5.15, 3.45, "GUI action prediction", ["额外瓶颈：spatial precision", "需要改 attention readout", "LoRA 在 coord 上更强", "AC 单步评测更偏 precision"], fill=COLORS["soft_red"], accent=COLORS["red"])
    s.elements.append(s.shape_xml(emu(1.05), emu(5.55), emu(11.1), emu(0.72), fill=COLORS["light"], line=COLORS["line"], radius="roundRect", name="Insight"))
    s.tx(1.28, 5.77, 10.65, 0.25, ["这是 transferability insight，不是 negative result：TokMem 的优势需要放到持续学习和多步场景验证。"], size=17, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    s = Slide("定位：不追求单步 SOTA，强调安全积累", "05 技术定位")
    s.card(0.85, 1.52, 3.5, 3.7, "差异化", ["learn-accumulate-consolidate", "token 物理隔离", "无 replay 的增量学习接口", "与 RL reward 方法正交"], fill=COLORS["soft_teal"], accent=COLORS["green"])
    s.card(4.9, 1.52, 3.5, 3.7, "当前差距", ["SOTA 模型更大：8B+", "SFT+RL 优于 SFT only", "AgentCPM-GUI Type-Match 96.9%", "本工作 4B、单步 AC"], fill=COLORS["soft_red"], accent=COLORS["red"])
    s.card(8.95, 1.52, 3.5, 3.7, "真正贡献", ["参数效率边界", "no forgetting 结构保证", "机制分析：parse vs coord", "可持续学习框架"], fill=COLORS["soft_amber"], accent=COLORS["amber"])
    s.tx(1.1, 6.0, 11.0, 0.32, ["核心假设：当 agent 需要持续学习 50 个 app 时，TokMem 的安全积累可能优于反复改共享权重。"], size=18, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    s = Slide("下一步 1：多步评测与多任务评测", "06 下一步")
    s.card(0.85, 1.55, 3.55, 3.45, "Android World", ["优点：真实多步交互", "问题：需要 emulator + KVM", "当前服务器环境有困难"], fill=COLORS["light"], accent=COLORS["red"])
    s.card(4.9, 1.55, 3.55, 3.45, "MobiBench", ["2025.12 benchmark", "离线多步多路径", "94.72% 人类一致性", "不需要 emulator"], fill=COLORS["soft_teal"], accent=COLORS["teal"])
    s.card(8.95, 1.55, 3.55, 3.45, "Mobile-Bench-v2", ["离线多路径", "step reward", "适合分析 error compounding", "可作为中期替代"], fill=COLORS["soft_blue"], accent=COLORS["blue"])
    s.tx(1.0, 5.75, 11.2, 0.35, ["优先级：先用离线多步/多任务验证 safe accumulation，再决定是否投入 emulator 工程。"], size=19, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    s = Slide("下一步 2：Distillation 作为第三阶段", "06 下一步")
    steps = [
        ("Fast Learn", "加 mem token\n快速学习新任务", COLORS["teal"], COLORS["soft_teal"]),
        ("Safe Accumulate", "多个 token\n物理隔离积累", COLORS["amber"], COLORS["soft_amber"]),
        ("Slow Consolidate", "Teacher→Student\nKL 对齐 logits", COLORS["blue"], COLORS["soft_blue"]),
    ]
    for i, (title, body, color, fill) in enumerate(steps):
        x = 1.0 + i * 4.1
        s.elements.append(s.shape_xml(emu(x), emu(1.75), emu(3.15), emu(1.8), fill=fill, line=color, radius="roundRect", name=title))
        s.tx(x + 0.18, 2.05, 2.8, 0.32, [title], size=19, color=color, bold=True, align="ctr", margin=0)
        s.tx(x + 0.25, 2.55, 2.65, 0.55, [body], size=15, color=COLORS["ink"], align="ctr", margin=0)
        if i < 2:
            s.line_xml(x + 3.25, 2.62, 0.65, color=COLORS["muted"], width=19050)
    s.tx(1.1, 4.35, 11.0, 0.45, ["Distillation 不是当前单任务结果的必要补丁，而是持续学习框架的槽位回收机制。"], size=22, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    s.bullet_list(1.65, 5.25, 10.0, ["前提：先确认 TokMem 在多步 / 多任务上有效", "Teacher：带 mem token；Student：无 mem token", "目标：定期内化已积累知识，释放 token 槽位"], size=18, gap=0.48)
    slides.append(s)

    s = Slide("总结：当前结论与决策", "07 总结")
    s.card(0.85, 1.48, 5.35, 1.7, "已经成立", ["18K mem token 可显著提升 AC 单步性能", "主要贡献来自 parse_fail 解锁", "soft routing 在 LL 上接近 oracle"], fill=COLORS["soft_teal"], accent=COLORS["green"])
    s.card(7.05, 1.48, 5.35, 1.7, "边界清楚", ["coord precision 需要 multiplicative 干预", "Adapt phase 不适合 atomic action task", "单步 AC 不能证明持续学习优势"], fill=COLORS["soft_amber"], accent=COLORS["amber"])
    s.card(0.85, 4.0, 5.35, 1.7, "研究定位", ["不追求单步 SOTA", "强调参数组织方式和 no forgetting", "与 RL / 大模型路线正交"], fill=COLORS["soft_blue"], accent=COLORS["blue"])
    s.card(7.05, 4.0, 5.35, 1.7, "下一步", ["离线多步 / 多任务优先", "验证 safe accumulation", "再推进 distillation"], fill=COLORS["soft_red"], accent=COLORS["red"])
    s.tx(1.1, 6.28, 11.0, 0.32, ["一句话：TokMem 在 GUI 单步任务上不是万能 adapter，但给持续学习提供了更干净的参数组织方式。"], size=18, color=COLORS["ink"], bold=True, align="ctr", margin=0)
    slides.append(s)

    for i, slide in enumerate(slides, start=1):
        if i > 1:
            slide.footer(i)
    return slides


def content_types(n: int) -> str:
    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    overrides.extend(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  {''.join(overrides)}
</Types>"""


def root_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def presentation_xml(n: int) -> str:
    slide_ids = "\n".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, n + 1))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId{n + 1}"/></p:sldMasterIdLst>
  <p:sldIdLst>{slide_ids}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="wide"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:defaultTextStyle>
    <a:defPPr><a:defRPr lang="zh-CN"><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/></a:defRPr></a:defPPr>
  </p:defaultTextStyle>
</p:presentation>"""


def presentation_rels(n: int) -> str:
    rels = [
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, n + 1)
    ]
    rels.append(f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>')
    rels.append(f'<Relationship Id="rId{n + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def slide_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>"""


def master_xml() -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
  <p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>
</p:sldMaster>"""


def master_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""


def layout_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""


def layout_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""


def theme_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="TokMem Theme">
  <a:themeElements>
    <a:clrScheme name="TokMem">
      <a:dk1><a:srgbClr val="172033"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="203A5F"/></a:dk2><a:lt2><a:srgbClr val="F6F8FB"/></a:lt2>
      <a:accent1><a:srgbClr val="168A8A"/></a:accent1><a:accent2><a:srgbClr val="D98A18"/></a:accent2>
      <a:accent3><a:srgbClr val="2E6EB5"/></a:accent3><a:accent4><a:srgbClr val="C74343"/></a:accent4>
      <a:accent5><a:srgbClr val="2D9A62"/></a:accent5><a:accent6><a:srgbClr val="5B6475"/></a:accent6>
      <a:hlink><a:srgbClr val="2E6EB5"/></a:hlink><a:folHlink><a:srgbClr val="5B6475"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="TokMem Fonts">
      <a:majorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/></a:majorFont>
      <a:minorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="TokMem Format">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""


def core_props() -> str:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>TokMem for GUI Agent 项目汇报</dc:title>
  <dc:creator>Codex</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>"""


def app_props(n: int) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat><Slides>{n}</Slides>
</Properties>"""


def write_pptx(slides: Sequence[Slide], output: str) -> None:
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
        n = len(slides)
        zf.writestr("[Content_Types].xml", content_types(n))
        zf.writestr("_rels/.rels", root_rels())
        zf.writestr("docProps/core.xml", core_props())
        zf.writestr("docProps/app.xml", app_props(n))
        zf.writestr("ppt/presentation.xml", presentation_xml(n))
        zf.writestr("ppt/_rels/presentation.xml.rels", presentation_rels(n))
        zf.writestr("ppt/slideMasters/slideMaster1.xml", master_xml())
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels())
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml())
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels())
        zf.writestr("ppt/theme/theme1.xml", theme_xml())
        for i, slide in enumerate(slides, start=1):
            zf.writestr(f"ppt/slides/slide{i}.xml", slide.xml())
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels())


def main() -> None:
    slides = make_slides()
    write_pptx(slides, OUT)
    print(f"Wrote {OUT}")
    print(f"Slides: {len(slides)}")


if __name__ == "__main__":
    main()
