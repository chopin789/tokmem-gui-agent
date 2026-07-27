"""Generate TokMem for GUI Agent project report PPT."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from copy import deepcopy
from lxml import etree

OUT = "/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1/docs/5-1 TokMem for GUI Agent — 项目汇报.pptx"

# Colors
NAVY = RGBColor(0x0B, 0x2A, 0x4A)
ACCENT = RGBColor(0x1F, 0x6F, 0xEB)
ACCENT_LIGHT = RGBColor(0xE8, 0xF1, 0xFF)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x55, 0x5C, 0x66)
LIGHT_GRAY = RGBColor(0xF4, 0xF6, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1B, 0x8A, 0x4E)
ORANGE = RGBColor(0xD9, 0x6B, 0x1F)
RED = RGBColor(0xC0, 0x39, 0x2B)

CN_FONT = "Microsoft YaHei"
EN_FONT = "Calibri"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height

BLANK = prs.slide_layouts[6]


def set_run(run, text, size=18, bold=False, color=DARK, font=CN_FONT):
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    # also set East Asian font
    rPr = run._r.get_or_add_rPr()
    eastAsia = rPr.find(qn('a:ea'))
    if eastAsia is None:
        eastAsia = etree.SubElement(rPr, qn('a:ea'))
    eastAsia.set('typeface', CN_FONT)


def add_textbox(slide, left, top, width, height, text="", size=18, bold=False,
                color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=CN_FONT):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    if text:
        run = p.add_run()
        set_run(run, text, size=size, bold=bold, color=color, font=font)
    return tb, tf


def add_rect(slide, left, top, width, height, fill=ACCENT, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
    sh.shadow.inherit = False
    return sh


def add_round_rect(slide, left, top, width, height, fill=ACCENT_LIGHT, line=None, radius=0.05):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def add_header(slide, page_no, title, subtitle=""):
    # top accent bar
    add_rect(slide, 0, 0, SW, Inches(0.08), fill=ACCENT)
    # page number badge
    badge = add_round_rect(slide, Inches(0.45), Inches(0.28), Inches(0.55), Inches(0.55),
                           fill=ACCENT, radius=0.5)
    tb, tf = add_textbox(slide, Inches(0.45), Inches(0.28), Inches(0.55), Inches(0.55),
                         text=str(page_no), size=18, bold=True, color=WHITE,
                         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # title
    add_textbox(slide, Inches(1.15), Inches(0.25), Inches(11.5), Inches(0.55),
                text=title, size=26, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    if subtitle:
        add_textbox(slide, Inches(1.15), Inches(0.78), Inches(11.5), Inches(0.35),
                    text=subtitle, size=14, color=GRAY, anchor=MSO_ANCHOR.TOP)
    # divider
    add_rect(slide, Inches(0.45), Inches(1.18), Inches(12.4), Emu(int(Pt(0.75).emu)),
             fill=RGBColor(0xDD, 0xE2, 0xE8))


def add_footer(slide, idx, total):
    add_textbox(slide, Inches(0.45), Inches(7.10), Inches(8), Inches(0.3),
                text="TokMem for GUI Agent — 项目汇报", size=10, color=GRAY)
    add_textbox(slide, Inches(11.0), Inches(7.10), Inches(2.0), Inches(0.3),
                text=f"{idx} / {total}", size=10, color=GRAY, align=PP_ALIGN.RIGHT)


def add_bullets(slide, left, top, width, height, items, size=16, line_spacing=1.35,
                bullet_color=ACCENT, text_color=DARK):
    """items: list of (text) or (text, sub_size_override) or (heading_text, None for heading)"""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, opts = item
            opts = opts or {}
        else:
            text, opts = item, {}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        # bullet glyph
        run_b = p.add_run()
        set_run(run_b, "▍ " if opts.get("heading") else "•  ",
                size=opts.get("size", size),
                bold=opts.get("heading", False),
                color=opts.get("bullet_color", bullet_color))
        run_t = p.add_run()
        set_run(run_t, text,
                size=opts.get("size", size),
                bold=opts.get("bold", opts.get("heading", False)),
                color=opts.get("color", text_color))
    return tb


def add_table(slide, left, top, width, height, data, header=True,
              header_fill=NAVY, header_color=WHITE,
              row_fill_a=WHITE, row_fill_b=LIGHT_GRAY,
              font_size=13, header_font_size=14, col_widths=None,
              highlight_rows=None, highlight_fill=None):
    rows, cols = len(data), len(data[0])
    table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table
    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            table.columns[i].width = int(width * w / total)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0 and header:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                fcolor, fbold, fsize = header_color, True, header_font_size
            else:
                cell.fill.solid()
                if highlight_rows and r in highlight_rows:
                    cell.fill.fore_color.rgb = highlight_fill or ACCENT_LIGHT
                else:
                    cell.fill.fore_color.rgb = row_fill_a if (r % 2 == 1) else row_fill_b
                fcolor, fbold, fsize = DARK, False, font_size
                if highlight_rows and r in highlight_rows:
                    fbold = True
                    fcolor = NAVY
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = Emu(0)
            tf.margin_right = Emu(0)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 or r == 0 else PP_ALIGN.LEFT
            run = p.add_run()
            set_run(run, str(data[r][c]), size=fsize, bold=fbold, color=fcolor)
    return table


def add_info_card(slide, left, top, width, height, title, body, accent=ACCENT,
                  body_color=DARK, body_size=14, title_size=15):
    sh = add_round_rect(slide, left, top, width, height, fill=WHITE,
                        line=RGBColor(0xDD, 0xE2, 0xE8), radius=0.04)
    # accent bar at left
    add_rect(slide, left, top, Inches(0.08), height, fill=accent)
    add_textbox(slide, left + Inches(0.22), top + Inches(0.12), width - Inches(0.3),
                Inches(0.4), text=title, size=title_size, bold=True, color=NAVY)
    add_textbox(slide, left + Inches(0.22), top + Inches(0.55), width - Inches(0.3),
                height - Inches(0.65), text=body, size=body_size, color=body_color)


# =============== Slide 1: Title ===============
s = prs.slides.add_slide(BLANK)
# Background gradient effect — solid navy with light shape
add_rect(s, 0, 0, SW, SH, fill=NAVY)
# Decorative circles
c1 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10.5), Inches(-1.5), Inches(5), Inches(5))
c1.fill.solid(); c1.fill.fore_color.rgb = RGBColor(0x14, 0x3C, 0x6B); c1.line.fill.background(); c1.shadow.inherit=False
c2 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(-2), Inches(5), Inches(5.5), Inches(5.5))
c2.fill.solid(); c2.fill.fore_color.rgb = RGBColor(0x14, 0x3C, 0x6B); c2.line.fill.background(); c2.shadow.inherit=False
# Accent bar
add_rect(s, Inches(1.0), Inches(2.6), Inches(0.6), Inches(0.08), fill=ACCENT)
# Eyebrow
add_textbox(s, Inches(1.0), Inches(2.2), Inches(8), Inches(0.4),
            text="GUI Agent · Continual Learning · Frozen Backbone",
            size=14, color=RGBColor(0x9F, 0xC0, 0xEB), bold=True)
# Title
add_textbox(s, Inches(1.0), Inches(2.8), Inches(11.5), Inches(1.4),
            text="TokMem for GUI Agent", size=54, bold=True, color=WHITE)
add_textbox(s, Inches(1.0), Inches(3.85), Inches(11.5), Inches(0.8),
            text="项目汇报", size=36, bold=True, color=RGBColor(0x9F, 0xC0, 0xEB))
# Tagline
add_textbox(s, Inches(1.0), Inches(4.95), Inches(11), Inches(0.6),
            text="18K 参数 · +31.55pp · frozen backbone · modular memory token",
            size=18, color=WHITE)
# Footer band
add_rect(s, 0, Inches(6.85), SW, Inches(0.65), fill=RGBColor(0x07, 0x1E, 0x36))
add_textbox(s, Inches(1.0), Inches(6.95), Inches(11), Inches(0.45),
            text="2026-05  ·  GUI Agent 项目组", size=13, color=RGBColor(0x9F, 0xC0, 0xEB),
            anchor=MSO_ANCHOR.MIDDLE)


# =============== Slide 2: Outline ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "目录", "Outline")
sections = [
    ("一", "技术背景", "问题定义 · 业界方法 · TokMem 原论文 · 我们的设计 · 评测 · 方法谱系", ACCENT),
    ("二", "核心结果", "结果表 · 18K 参数 +31.55pp · 失败模式分析 · Modality Boundary · 补充", GREEN),
    ("三", "技术优势与定位", "差异化（安全积累 / 与 RL 正交）· 差距", ORANGE),
    ("四", "下一步", "多步评测 / 多任务评测 · Distillation（待前置验证）", RED),
]
y = Inches(1.55)
for idx, (num, title, desc, col) in enumerate(sections):
    card_top = y + Inches(idx * 1.30)
    sh = add_round_rect(s, Inches(0.6), card_top, Inches(12.1), Inches(1.10),
                        fill=WHITE, line=RGBColor(0xDD, 0xE2, 0xE8), radius=0.08)
    # number circle
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.85), card_top + Inches(0.15),
                              Inches(0.80), Inches(0.80))
    circ.fill.solid(); circ.fill.fore_color.rgb = col; circ.line.fill.background(); circ.shadow.inherit=False
    add_textbox(s, Inches(0.85), card_top + Inches(0.15), Inches(0.80), Inches(0.80),
                text=num, size=22, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, Inches(1.85), card_top + Inches(0.13), Inches(10.5), Inches(0.45),
                text=title, size=22, bold=True, color=NAVY)
    add_textbox(s, Inches(1.85), card_top + Inches(0.60), Inches(10.5), Inches(0.45),
                text=desc, size=13, color=GRAY)


# =============== Slide 3: 问题 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "1", "问题：增量学习的两个痛点", "GUI Agent · 主流做法都修改 backbone 权重")
# Top: core task
add_info_card(s, Inches(0.6), Inches(1.40), Inches(12.1), Inches(1.10),
              "GUI Agent 核心任务",
              "将屏幕截图和自然语言指令映射为具体操作（click / type / scroll 等）。\n"
              "主流做法：在 Vision-Language Model 上做 Full SFT（数十亿参数）或 LoRA（数百万参数）—— 每次都修改 backbone 权重。",
              accent=ACCENT, body_size=13)
# Two pain points
add_info_card(s, Inches(0.6), Inches(2.65), Inches(6.0), Inches(1.55),
              "痛点一：增量学习成本高",
              "每新增一个 app 或任务，都需要 replay 全部旧数据重训，否则旧任务性能可能退化（灾难性遗忘）。\n训练成本随任务数线性增长。",
              accent=ORANGE, body_size=13)
add_info_card(s, Inches(6.75), Inches(2.65), Inches(6.0), Inches(1.55),
              "痛点二：共享权重存在容量干扰",
              "所有任务的知识都压缩在同一套 adapter 权重中，任务数到一定量级后会互相干扰。",
              accent=ORANGE, body_size=13)
# Bottom: our route
sh = add_round_rect(s, Inches(0.6), Inches(4.40), Inches(12.1), Inches(2.50),
                    fill=ACCENT_LIGHT, line=ACCENT, radius=0.04)
add_rect(s, Inches(0.6), Inches(4.40), Inches(0.10), Inches(2.50), fill=ACCENT)
add_textbox(s, Inches(0.85), Inches(4.50), Inches(12), Inches(0.45),
            text="本工作的不同路线：frozen backbone + modular memory token",
            size=18, bold=True, color=NAVY)
add_textbox(s, Inches(0.85), Inches(4.95), Inches(11.8), Inches(1.95),
            text=("• Backbone 完全不动；每个任务类型对应一个独立的 learnable token（18K 参数），token 之间物理隔离\n"
                  "• 新任务只需训练新 token —— 无需 replay 旧数据，无 interference，训练成本恒定\n"
                  "• 这种设计天然支持持续学习 —— 不是通过正则化 \"缓解\" 遗忘，而是在架构层面 \"消除\" 遗忘的可能性\n"
                  "• 当 token 积累到一定数量后，可通过可选的 distillation 阶段将知识内化到 backbone，释放槽位供后续学习"),
            size=14, color=DARK)


# =============== Slide 4: 业界方法 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "2", "业界方法对比", "其他工作都在改 backbone — 只有本工作选择 frozen backbone")
data = [
    ["梯队", "代表工作", "做法", "参数量级"],
    ["Full SFT + RL", "UI-TARS-2, AgentCPM-GUI", "端到端训练 + PPO / GRPO", "7B – 72B"],
    ["RFT", "UI-R1, GUI-R1, CRAFT-GUI", "Rule-based RL，改 reward", "数百万"],
    ["Continual Learning", "GUI-AiF (2026.01)", "RFT + KL 正则缓解遗忘", "数十亿"],
    ["Frozen Backbone", "本工作（TokMem）", "Modular mem token，安全积累 + 按需 distill", "18K"],
]
add_table(s, Inches(0.6), Inches(1.45), Inches(12.1), Inches(2.7),
          data, font_size=14, header_font_size=15,
          col_widths=[1.6, 2.4, 4.2, 1.4],
          highlight_rows=[4], highlight_fill=ACCENT_LIGHT)
# Notes
add_info_card(s, Inches(0.6), Inches(4.35), Inches(12.1), Inches(1.20),
              "结构性保证 vs 训练 trick",
              "TokMem 学新任务时只加新 token，不碰 backbone —— 旧任务不可能被影响（结构上的保证）。\n"
              "GUI-AiF 用 KL 正则让模型 \"尽量少忘\"，但权重还是在变，遗忘只是被压小了，没有真正消除。",
              accent=GREEN, body_size=13)
add_info_card(s, Inches(0.6), Inches(5.65), Inches(12.1), Inches(1.20),
              "关于 distillation 的定位",
              "TokMem 原论文没有 distill 阶段；纯 frozen backbone + mem token 已是完整方案（ICLR 2026）。\n"
              "Distill 是我们为 GUI 场景设计的可选扩展，不是必需的。",
              accent=ACCENT, body_size=13)


# =============== Slide 5: TokMem 原论文 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "3", "TokMem 原论文要点", "Per-task learnable token · coupled embedding · 两阶段")

items = [
    ("每个 task procedure → 一个 learnable memory token", {"size": 17}),
    ("Coupled embedding：同时写入 input embedding 和 lm_head", {"size": 17}),
    ("Backbone 完全冻结，只训 mem embedding", {"size": 17}),
    ("NLP tool use 上 ~0.2M 参数匹配 LoRA 3.4M，天然 no forgetting", {"size": 17}),
    ("两阶段：NoAdapt（只训 mem） → Adapt（加 LoRA 教 interleaving）", {"size": 17}),
]
add_bullets(s, Inches(0.6), Inches(1.45), Inches(12.0), Inches(3.5), items,
            size=17, line_spacing=1.55)

# Diagram-like card showing flow
y0 = Inches(4.55)
boxes = [
    ("Frozen Backbone", "VLM 权重完全不动", NAVY),
    ("+ MEM Token", "per-task 18K 向量，物理隔离", ACCENT),
    ("Coupled Write", "input embed & lm_head 同步", GREEN),
    ("No Forgetting", "结构上消除遗忘可能", ORANGE),
]
box_w = Inches(2.85)
gap = Inches(0.20)
total_w = box_w * 4 + gap * 3
start = (SW - total_w) / 2
for i, (t, sub, col) in enumerate(boxes):
    x = start + (box_w + gap) * i
    add_round_rect(s, x, y0, box_w, Inches(1.6), fill=WHITE,
                   line=col, radius=0.08)
    add_rect(s, x, y0, box_w, Inches(0.45), fill=col)
    add_textbox(s, x, y0, box_w, Inches(0.45), text=t, size=15, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, x + Inches(0.12), y0 + Inches(0.55), box_w - Inches(0.24), Inches(1.0),
                text=sub, size=13, color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + box_w, y0 + Inches(0.65),
                                gap, Inches(0.30))
        ar.fill.solid(); ar.fill.fore_color.rgb = GRAY
        ar.line.fill.background(); ar.shadow.inherit = False


# =============== Slide 6: 我们的设计 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "4", "我们的设计", "Qwen3-VL-4B · OS-Genesis Android Control · 7 个 mem token")

# Left panel: setup
add_info_card(s, Inches(0.6), Inches(1.40), Inches(6.0), Inches(2.7),
              "实验设置",
              "Backbone：Qwen3-VL-4B\n\n"
              "数据：OS-Genesis Android Control（AC），step-level action prediction\n\n"
              "v1 layout：mem token 插在 assistant turn 开头、thought 之前（实验验证优于 v2）\n\n"
              "Soft routing：推理时模型自然 greedy emit mem token，无需 classifier\n"
              "LL routing accuracy 87.9%，soft vs oracle gap 仅 +2.31pp",
              accent=ACCENT, body_size=13, title_size=16)

# Right panel: 7 mem tokens
add_round_rect(s, Inches(6.75), Inches(1.40), Inches(6.0), Inches(2.7),
               fill=WHITE, line=RGBColor(0xDD, 0xE2, 0xE8), radius=0.04)
add_rect(s, Inches(6.75), Inches(1.40), Inches(0.08), Inches(2.7), fill=GREEN)
add_textbox(s, Inches(6.95), Inches(1.50), Inches(5.7), Inches(0.4),
            text="7 个 mem token", size=16, bold=True, color=NAVY)
tokens = ["<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>",
          "<MEM_navigate_back>", "<MEM_long_press>", "<MEM_wait>"]
for i, t in enumerate(tokens):
    row = i // 2
    col = i % 2
    x = Inches(7.0 + col * 2.85)
    y = Inches(1.95 + row * 0.45)
    add_round_rect(s, x, y, Inches(2.7), Inches(0.36),
                   fill=ACCENT_LIGHT, line=ACCENT, radius=0.30)
    add_textbox(s, x, y, Inches(2.7), Inches(0.36),
                text=t, size=12, bold=True, color=NAVY,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font="Consolas")

# Bottom: 4 advantages
add_textbox(s, Inches(0.6), Inches(4.30), Inches(12), Inches(0.4),
            text="TokMem 的四个结构性优势", size=17, bold=True, color=NAVY)
adv_items = [
    ("1.  梯度优化的向量引导 — 比纯文本 prompt 更精准", ACCENT),
    ("2.  物理隔离的 token — 持续学习天然不遗忘 (vs LoRA 共享权重会互相干扰)", GREEN),
    ("3.  每个任务 1 个向量 (18K) — 极低边际成本", ACCENT),
    ("4.  独立 token 自由组合 — 支持 compositional 场景 (vs adapter 权重纠缠)", GREEN),
]
for i, (txt, col) in enumerate(adv_items):
    row = i // 2
    cc = i % 2
    x = Inches(0.6 + cc * 6.10)
    y = Inches(4.80 + row * 0.65)
    add_round_rect(s, x, y, Inches(5.95), Inches(0.55),
                   fill=WHITE, line=col, radius=0.15)
    add_textbox(s, x + Inches(0.15), y, Inches(5.65), Inches(0.55),
                text=txt, size=13, color=DARK, anchor=MSO_ANCHOR.MIDDLE)
add_textbox(s, Inches(0.6), Inches(6.20), Inches(12), Inches(0.55),
            text="其中 ② 和 ④ 是 LoRA 结构上做不到的，是本工作的核心 claim；① 和 ③ 是附带优势。",
            size=13, bold=True, color=ORANGE)


# =============== Slide 7: 评测与多步挑战 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "5", "评测与多步挑战", "AC 评测局限 · 多步 emulator 困难 · 备选方案")

# AC evaluation
add_info_card(s, Inches(0.6), Inches(1.40), Inches(6.0), Inches(2.4),
              "AC 评测",
              "维度：HL（高层指令）/ LL（详细指令）\n\n"
              "指标：Step-SR / Type-SR / Traj-SR\n\n"
              "局限：单步静态评测，无 error compounding\n"
              "对 LoRA 有利（precision-dominant），\n"
              "mem token 的 context 优势体现不足",
              accent=ACCENT, body_size=13, title_size=16)
# Multi-step difficulty
add_info_card(s, Inches(6.75), Inches(1.40), Inches(6.0), Inches(2.4),
              "多步评测困难",
              "Android World 需要 emulator + KVM\n（服务器环境有困难）\n\n"
              "→ 因此选择离线多步评测作为备选方案",
              accent=ORANGE, body_size=13, title_size=16)
# Alternatives
add_textbox(s, Inches(0.6), Inches(4.00), Inches(12), Inches(0.45),
            text="备选方案", size=17, bold=True, color=NAVY)
alts = [
    ("AC 离线 trajectory 切片", "零成本，立即可做", ACCENT),
    ("MobiBench (2025.12)", "离线多步多路径，94.72% 人类一致性，不需 emulator", GREEN),
    ("Mobile-Bench-v2", "离线多路径 + step reward", GREEN),
]
for i, (name, desc, col) in enumerate(alts):
    y = Inches(4.55 + i * 0.65)
    add_round_rect(s, Inches(0.6), y, Inches(12.1), Inches(0.55),
                   fill=WHITE, line=col, radius=0.10)
    add_rect(s, Inches(0.6), y, Inches(0.10), Inches(0.55), fill=col)
    add_textbox(s, Inches(0.85), y, Inches(4.0), Inches(0.55),
                text=name, size=14, bold=True, color=NAVY,
                anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, Inches(4.85), y, Inches(7.6), Inches(0.55),
                text=desc, size=13, color=DARK, anchor=MSO_ANCHOR.MIDDLE)


# =============== Slide 8: 参数高效方法谱系 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "6", "参数高效方法谱系", "Additive vs Multiplicative — 干预方式而非参数量")

data = [
    ["方法", "干预方式", "参数量级"],
    ["Prefix Tuning", "Additive：input-only", "万级"],
    ["TokMem", "Additive + Coupled", "万级"],
    ["LoRA / Full SFT", "Multiplicative：改每层 weight", "百万级 / 十亿级"],
]
add_table(s, Inches(1.5), Inches(1.65), Inches(10.3), Inches(2.4),
          data, font_size=15, header_font_size=16,
          col_widths=[2.5, 5.5, 2.3],
          highlight_rows=[2], highlight_fill=ACCENT_LIGHT)

add_info_card(s, Inches(0.6), Inches(4.30), Inches(12.1), Inches(2.0),
              "核心区分",
              "Additive：加新 token，但不改已有 attention 计算（结构上保留旧能力）\n\n"
              "Multiplicative：直接改每层 weight（attention 路由本身被修改 — 强表达力，但有干扰风险）\n\n"
              "→ TokMem 的 \"安全积累\" 性质本质来自 Additive 干预，不是参数少",
              accent=ACCENT, body_size=14, title_size=16)


# =============== Slide 9: 核心结果表 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "7", "核心结果表", "二、核心结果")

data = [
    ["Method", "Params", "HL-SR", "HL-Type", "LL-SR", "LL-Type", "Traj-HL"],
    ["Base", "0", "12.22", "20.98", "32.32", "48.33", "0.00%"],
    ["NoAdapt soft", "18K", "43.77", "63.96", "70.51", "82.11", "5.10%"],
    ["NoAdapt oracle", "18K", "48.94", "71.20", "72.82", "85.22", "—"],
    ["Adapt soft", "18K + 2.9M", "52.82", "71.26", "79.98", "91.04", "10.20%"],
    ["LoRA-only", "2.9M", "54.85", "71.81", "78.19", "89.06", "10.13%"],
    ["Full SFT", "4.44B", "52.10", "70.01", "77.11", "88.47", "10.48%"],
]
add_table(s, Inches(0.6), Inches(1.45), Inches(12.1), Inches(3.7),
          data, font_size=14, header_font_size=14,
          col_widths=[2.0, 1.5, 1.1, 1.1, 1.1, 1.1, 1.2],
          highlight_rows=[2], highlight_fill=ACCENT_LIGHT)

# Highlight
add_info_card(s, Inches(0.6), Inches(5.40), Inches(12.1), Inches(1.50),
              "Headline",
              "NoAdapt soft：仅 18K 参数 → HL-SR 43.77（Base 12.22，+31.55pp）；与 Full SFT 4.44B 同梯队\n"
              "246,000× 少参数达到 Full SFT 84–93% 性能",
              accent=GREEN, body_size=14, title_size=16)


# =============== Slide 10: 发现 1 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "8", "发现 1：18K 参数 +31.55pp", "Backbone 完全冻结，唯一变量是 7 个 mem embedding")

# Big metric blocks
metrics = [
    ("12.22 → 43.77", "HL-SR  (+31.55pp)", ACCENT),
    ("0% → 20.82%", "Traj-LL", GREEN),
    ("18K", "总参数量", ORANGE),
    ("84 – 93%", "Full SFT 性能匹配", NAVY),
]
mw = Inches(2.95)
gap = Inches(0.15)
total_w = mw * 4 + gap * 3
start = (SW - total_w) / 2
for i, (val, label, col) in enumerate(metrics):
    x = start + (mw + gap) * i
    y = Inches(1.55)
    add_round_rect(s, x, y, mw, Inches(2.10),
                   fill=WHITE, line=col, radius=0.08)
    add_rect(s, x, y, mw, Inches(0.50), fill=col)
    add_textbox(s, x, y, mw, Inches(0.50),
                text=label, size=14, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, x, y + Inches(0.55), mw, Inches(1.55),
                text=val, size=28, bold=True, color=col,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Explanation
add_info_card(s, Inches(0.6), Inches(3.95), Inches(12.1), Inches(2.95),
              "解读",
              "• Base 12.22 → NoAdapt 43.77（HL-SR）\n\n"
              "• Backbone 完全冻结，唯一变量是 7 个 mem embedding（共 18K 参数）\n\n"
              "• Traj-LL 从 0% → 20.82%（轨迹级别也有显著提升）\n\n"
              "• 246,000× 少参数 → 达到 Full SFT 84-93% 性能 → 极高的参数效率",
              accent=GREEN, body_size=14, title_size=16)


# =============== Slide 11: 失败模式分析 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "9", "发现 2：失败模式分析", "HL 失败分布 — 7,708 step 上的 bucket 分解")

data = [
    ["Bucket", "Base", "NoAdapt", "LoRA-only"],
    ["correct", "980 (12.71%)", "3,372 (43.75%)", "4,227 (54.84%)"],
    ["parse_fail", "5,650 (73.30%)", "1,290 (16.74%)", "106 (1.38%)"],
    ["action_type_wrong", "404 (5.24%)", "1,592 (20.65%)", "2,120 (27.50%)"],
    ["coord_wrong", "641 (8.32%)", "1,276 (16.55%)", "938 (12.17%)"],
]
add_table(s, Inches(0.6), Inches(1.45), Inches(7.5), Inches(2.7),
          data, font_size=12, header_font_size=13,
          col_widths=[2.4, 1.7, 1.7, 1.7])

# Right panel: gain attribution
add_round_rect(s, Inches(8.35), Inches(1.45), Inches(4.4), Inches(2.7),
               fill=WHITE, line=ACCENT, radius=0.04)
add_rect(s, Inches(8.35), Inches(1.45), Inches(0.10), Inches(2.7), fill=ACCENT)
add_textbox(s, Inches(8.55), Inches(1.55), Inches(4.0), Inches(0.4),
            text="增益归因（HL）", size=15, bold=True, color=NAVY)
data2 = [
    ["阶段", "新增 correct", "来自 parse_fail"],
    ["Base→NoAdapt", "2,392", "2,193 (91.7%)"],
    ["NoAdapt→LoRA", "855", "583 (68.2%)"],
]
add_table(s, Inches(8.50), Inches(2.05), Inches(4.10), Inches(2.0),
          data2, font_size=11, header_font_size=11,
          col_widths=[1.6, 1.3, 1.6])

# Bottom: insights
add_info_card(s, Inches(0.6), Inches(4.35), Inches(6.0), Inches(2.55),
              "\"解锁\" 而非 \"修复\"",
              "Base 5,650 个 parse_fail 中，78.73% 离开该桶，但仅 38.81% 直接正确。\n"
              "其余暴露出 action_type (21.72%) 和 coord (15.75%) 错误。\n\n"
              "→ Mem token 将不可解析状态解锁为可解析状态。",
              accent=GREEN, body_size=12, title_size=14)
add_info_card(s, Inches(6.75), Inches(4.35), Inches(6.0), Inches(2.55),
              "TokMem 追不上 LoRA 的原因",
              "LoRA 只改 LLM q/v（vision tower 全冻），coord 改善来自 spatial readout 而非 visual grounding。\n"
              "Mem token 是 additive 干预（加 token），改不了 attention routing；\n"
              "LoRA 是 multiplicative 干预（改 weight），直接改变 attention 计算。\n"
              "瓶颈在干预方式，非参数量。",
              accent=ORANGE, body_size=12, title_size=14)


# =============== Slide 12: Modality Boundary & 补充 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "10", "Modality Boundary & 补充", "Transferability insight — 不是 negative result")

# Modality boundary diagram
add_textbox(s, Inches(0.6), Inches(1.40), Inches(12), Inches(0.45),
            text="Modality Boundary — 何时 additive 够用，何时需要 multiplicative",
            size=17, bold=True, color=NAVY)

# NLP arrow
y0 = Inches(2.0)
add_round_rect(s, Inches(0.6), y0, Inches(6.0), Inches(1.55),
               fill=ACCENT_LIGHT, line=ACCENT, radius=0.06)
add_textbox(s, Inches(0.85), y0 + Inches(0.10), Inches(5.5), Inches(0.4),
            text="NLP 场景", size=15, bold=True, color=ACCENT)
add_textbox(s, Inches(0.85), y0 + Inches(0.55), Inches(5.5), Inches(1.0),
            text=("瓶颈在 format/procedure  →  additive 够用\n"
                  "→  TokMem 匹配 LoRA"),
            size=13, color=DARK)
# GUI
add_round_rect(s, Inches(6.75), y0, Inches(6.0), Inches(1.55),
               fill=RGBColor(0xFF, 0xF1, 0xE0), line=ORANGE, radius=0.06)
add_textbox(s, Inches(7.0), y0 + Inches(0.10), Inches(5.5), Inches(0.4),
            text="GUI 场景", size=15, bold=True, color=ORANGE)
add_textbox(s, Inches(7.0), y0 + Inches(0.55), Inches(5.5), Inches(1.0),
            text=("多了 spatial precision  →  需 multiplicative\n"
                  "→  TokMem 有天花板"),
            size=13, color=DARK)

add_info_card(s, Inches(0.6), Inches(3.75), Inches(12.1), Inches(0.95),
              "Insight",
              "这是 transferability insight — 它揭示了 additive 干预的边界，不是 negative result。",
              accent=GREEN, body_size=13, title_size=14)

# 补充
add_textbox(s, Inches(0.6), Inches(4.95), Inches(12), Inches(0.45),
            text="补充观察", size=17, bold=True, color=NAVY)
items = [
    "Adapt phase 不适用于 atomic task（HL 上 mem token 净贡献 −2.03pp）",
    "LoRA-only (2.9M) 超过 Full SFT (4.44B)，待分析",
]
for i, txt in enumerate(items):
    y = Inches(5.50 + i * 0.65)
    add_round_rect(s, Inches(0.6), y, Inches(12.1), Inches(0.55),
                   fill=WHITE, line=ORANGE, radius=0.12)
    add_rect(s, Inches(0.6), y, Inches(0.10), Inches(0.55), fill=ORANGE)
    add_textbox(s, Inches(0.85), y, Inches(11.8), Inches(0.55),
                text=txt, size=13, color=DARK, anchor=MSO_ANCHOR.MIDDLE)


# =============== Slide 13: 差异化 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "12", "差异化：安全积累框架", "三、技术优势与定位")

# Diagram: learn-accumulate-consolidate cycle
add_textbox(s, Inches(0.6), Inches(1.45), Inches(12), Inches(0.45),
            text="learn-accumulate-consolidate 循环", size=17, bold=True, color=NAVY)

stages = [
    ("快速学习", "加 mem token\nbackbone 不动", ACCENT),
    ("安全积累", "50 个 token\n互不干扰", GREEN),
    ("按需内化", "distill 到\nbackbone", ORANGE),
]
sw = Inches(3.6)
gap = Inches(0.45)
total_w = sw * 3 + gap * 2
start = (SW - total_w) / 2
y0 = Inches(2.0)
for i, (t, sub, col) in enumerate(stages):
    x = start + (sw + gap) * i
    add_round_rect(s, x, y0, sw, Inches(1.85),
                   fill=WHITE, line=col, radius=0.08)
    add_rect(s, x, y0, sw, Inches(0.55), fill=col)
    add_textbox(s, x, y0, sw, Inches(0.55), text=f"{i+1}. {t}", size=18, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, x + Inches(0.20), y0 + Inches(0.65), sw - Inches(0.40), Inches(1.20),
                text=sub, size=14, color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + sw + Inches(0.05),
                                y0 + Inches(0.75), gap - Inches(0.10), Inches(0.35))
        ar.fill.solid(); ar.fill.fore_color.rgb = GRAY
        ar.line.fill.background(); ar.shadow.inherit = False

# Comparisons
add_info_card(s, Inches(0.6), Inches(4.10), Inches(6.0), Inches(2.80),
              "vs LoRA / GUI-AiF",
              "LoRA 每次学习都改 backbone — 遗忘风险随任务数累积。\n\n"
              "TokMem 提供 \"安全积累\" 框架：50 个 token 物理隔离，互不干扰；\n"
              "需要时再 distill 到 backbone。\n\n"
              "GUI-AiF 的 KL 正则是单次训练的 soft constraint，不是跨任务的积累框架。",
              accent=ACCENT, body_size=12, title_size=15)

add_info_card(s, Inches(6.75), Inches(4.10), Inches(6.0), Inches(2.80),
              "与 RL 正交可叠加",
              "UI-R1 / GUI-R1 改 reward；\n"
              "TokMem 改参数组织。\n\n"
              "两者作用维度不同 — 理论上可组合：\n"
              "TokMem 提供 frozen-backbone 持续学习骨架，\n"
              "RL 在其上提升单任务策略质量。",
              accent=GREEN, body_size=13, title_size=15)


# =============== Slide 14: 差距 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "13", "差距：清醒认知", "不追求单步 SOTA — 价值在 continual learning 场景")

add_info_card(s, Inches(0.6), Inches(1.45), Inches(12.1), Inches(2.10),
              "绝对性能与 SOTA 的差距",
              "AgentCPM-GUI 96.9% Type-Match  vs  我们 71.81%\n\n"
              "差距主要来自：模型规模（4B vs 8B+）+ 训练范式（SFT only vs SFT + RL）",
              accent=ORANGE, body_size=14, title_size=16)

add_info_card(s, Inches(0.6), Inches(3.70), Inches(12.1), Inches(1.40),
              "我们的 contribution 在被忽视的维度",
              "参数效率边界 + no forgetting 保证 + 机制分析",
              accent=ACCENT, body_size=14, title_size=16)

add_info_card(s, Inches(0.6), Inches(5.25), Inches(12.1), Inches(1.65),
              "TokMem 的潜在优势在 continual learning 场景",
              "当 agent 需要持续学 50 个 app 时 —— LoRA 的累积遗忘可能导致总性能低于 TokMem 的安全积累。\n"
              "需要进一步实验验证（多任务 / 多步评测）。",
              accent=GREEN, body_size=14, title_size=16)


# =============== Slide 15: 下一步 - 多步评测/多任务评测 ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "14", "下一步 (1)：多步 / 多任务评测", "四、下一步")

# Three options
opts = [
    ("Android World", "需要 emulator + KVM\n（服务器环境有困难）", RED, "challenge"),
    ("MobiBench (2025.12)", "离线多步多路径\n94.72% 人类一致性\n不需 emulator", GREEN, "candidate"),
    ("Mobile-Bench-v2", "离线多路径 + step reward", GREEN, "candidate"),
]
ow = Inches(3.95)
gap = Inches(0.15)
total_w = ow * 3 + gap * 2
start = (SW - total_w) / 2
y0 = Inches(1.55)
for i, (t, sub, col, tag) in enumerate(opts):
    x = start + (ow + gap) * i
    add_round_rect(s, x, y0, ow, Inches(2.6),
                   fill=WHITE, line=col, radius=0.06)
    add_rect(s, x, y0, ow, Inches(0.55), fill=col)
    add_textbox(s, x, y0, ow, Inches(0.55), text=t, size=17, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # Tag
    tag_text = "❌ 困难" if tag == "challenge" else "✓ 候选"
    add_textbox(s, x + Inches(0.2), y0 + Inches(0.70), ow - Inches(0.4), Inches(0.4),
                text=tag_text, size=12, bold=True, color=col,
                align=PP_ALIGN.CENTER)
    add_textbox(s, x + Inches(0.20), y0 + Inches(1.15), ow - Inches(0.40), Inches(1.40),
                text=sub, size=13, color=DARK, align=PP_ALIGN.CENTER,
                anchor=MSO_ANCHOR.TOP)

add_info_card(s, Inches(0.6), Inches(4.45), Inches(12.1), Inches(2.40),
              "策略",
              "1. 短期：以 MobiBench / Mobile-Bench-v2 离线多步评测为主（无环境依赖）\n\n"
              "2. 中期：在多任务持续学习场景下，与 LoRA / GUI-AiF 对比累积遗忘曲线\n\n"
              "3. 验证目标：TokMem 在多步 / 多任务上是否真正优于 LoRA —— 是 distillation 上线的前提",
              accent=ACCENT, body_size=14, title_size=16)


# =============== Slide 16: Distillation ===============
s = prs.slides.add_slide(BLANK)
add_header(s, "15", "下一步 (2)：Distillation（待前置验证）", "Fast Learn → Safe Accumulate → Slow Consolidate")

# Diagram
add_textbox(s, Inches(0.6), Inches(1.40), Inches(12), Inches(0.45),
            text="完整循环（三阶段）", size=17, bold=True, color=NAVY)

phases = [
    ("Fast Learn", "学新任务\n加 mem token", "P1", ACCENT),
    ("Safe Accumulate", "token 积累\n互不干扰", "P2", GREEN),
    ("Slow Consolidate", "Distill 内化到\nbackbone，释放槽位", "P3", ORANGE),
]
pw = Inches(3.6)
gap = Inches(0.45)
total_w = pw * 3 + gap * 2
start = (SW - total_w) / 2
y0 = Inches(2.0)
for i, (t, sub, tag, col) in enumerate(phases):
    x = start + (pw + gap) * i
    add_round_rect(s, x, y0, pw, Inches(1.85),
                   fill=WHITE, line=col, radius=0.08)
    add_rect(s, x, y0, pw, Inches(0.55), fill=col)
    add_textbox(s, x, y0, pw, Inches(0.55), text=f"{tag}  {t}", size=17, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, x + Inches(0.20), y0 + Inches(0.65), pw - Inches(0.40), Inches(1.20),
                text=sub, size=13, color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + pw + Inches(0.05),
                                y0 + Inches(0.75), gap - Inches(0.10), Inches(0.35))
        ar.fill.solid(); ar.fill.fore_color.rgb = GRAY
        ar.line.fill.background(); ar.shadow.inherit = False

add_info_card(s, Inches(0.6), Inches(4.10), Inches(12.1), Inches(1.40),
              "Distillation 设计",
              "Teacher（带 mem token）  →  Student（无 mem token），KL 对齐 text token logits。\n"
              "互补学习系统：Fast 学习  →  Slow 内化。",
              accent=ACCENT, body_size=14, title_size=15)

add_info_card(s, Inches(0.6), Inches(5.65), Inches(12.1), Inches(1.30),
              "执行顺序",
              "前提：先确认 TokMem 在多步 / 多任务上有效再做。 单任务价值低，continual learning 场景价值高。\n"
              "→ 先用 P1–P3 验证前两个阶段有效，再推进第三阶段（distillation）。",
              accent=ORANGE, body_size=14, title_size=15)


# =============== Slide 17: Summary / closing ===============
s = prs.slides.add_slide(BLANK)
# Background
add_rect(s, 0, 0, SW, SH, fill=NAVY)
c1 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(-2.5), Inches(-2.5), Inches(6), Inches(6))
c1.fill.solid(); c1.fill.fore_color.rgb = RGBColor(0x14, 0x3C, 0x6B); c1.line.fill.background(); c1.shadow.inherit=False
c2 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10), Inches(4), Inches(6), Inches(6))
c2.fill.solid(); c2.fill.fore_color.rgb = RGBColor(0x14, 0x3C, 0x6B); c2.line.fill.background(); c2.shadow.inherit=False

add_textbox(s, Inches(1.0), Inches(0.8), Inches(11.5), Inches(0.5),
            text="Summary", size=16, color=RGBColor(0x9F, 0xC0, 0xEB), bold=True)
add_rect(s, Inches(1.0), Inches(1.30), Inches(0.6), Inches(0.06), fill=ACCENT)
add_textbox(s, Inches(1.0), Inches(1.45), Inches(11.5), Inches(0.7),
            text="一句话总结", size=32, bold=True, color=WHITE)
add_textbox(s, Inches(1.0), Inches(2.30), Inches(11.5), Inches(2.0),
            text=("Frozen backbone + per-task 18K mem token —\n"
                  "用 246,000× 少参数达到 Full SFT 的 84-93% 性能，\n"
                  "并在结构上保证持续学习不遗忘。"),
            size=22, color=WHITE)

# 4 takeaways
takeaways = [
    ("✓", "+31.55pp", "18K 参数即可达成"),
    ("✓", "No Forget", "结构性保证非训练 trick"),
    ("✓", "正交于 RL", "可与 RL / SFT 组合"),
    ("→", "下一步", "多步评测 → distillation"),
]
tw = Inches(2.85)
gap = Inches(0.15)
total_w = tw * 4 + gap * 3
start = (SW - total_w) / 2
y0 = Inches(5.30)
for i, (icon, t, sub) in enumerate(takeaways):
    x = start + (tw + gap) * i
    add_round_rect(s, x, y0, tw, Inches(1.50),
                   fill=RGBColor(0x14, 0x3C, 0x6B), line=ACCENT, radius=0.06)
    add_textbox(s, x + Inches(0.15), y0 + Inches(0.10), Inches(0.5), Inches(0.5),
                text=icon, size=22, bold=True, color=ACCENT)
    add_textbox(s, x + Inches(0.65), y0 + Inches(0.10), tw - Inches(0.8), Inches(0.5),
                text=t, size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, x + Inches(0.20), y0 + Inches(0.75), tw - Inches(0.40), Inches(0.7),
                text=sub, size=13, color=RGBColor(0x9F, 0xC0, 0xEB),
                anchor=MSO_ANCHOR.MIDDLE)

# Footer
add_rect(s, 0, Inches(7.0), SW, Inches(0.50), fill=RGBColor(0x07, 0x1E, 0x36))
add_textbox(s, Inches(1.0), Inches(7.05), Inches(11.5), Inches(0.40),
            text="Thank You  ·  Q & A", size=14, color=RGBColor(0x9F, 0xC0, 0xEB),
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# Add footers (page numbers) to slides 2..16 (skip title and final)
total = len(prs.slides)
for idx, slide in enumerate(prs.slides, start=1):
    if idx == 1 or idx == total:
        continue
    add_footer(slide, idx, total)

prs.save(OUT)
print(f"Saved: {OUT}")
print(f"Total slides: {total}")
