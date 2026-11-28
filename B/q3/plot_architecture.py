"""Render the original joint model or the fixed-lead spectral encoder."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from B.q1.io import ROOT


def configure_fonts():
    for name in ("msyh.ttc", "msyhbd.ttc"):
        path = Path("C:/Windows/Fonts") / name
        if path.is_file():
            font_manager.fontManager.addfont(path)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def render(output):
    configure_fonts()
    fig, ax = plt.subplots(figsize=(16, 9.5), facecolor="#f5f8fc")
    fig.subplots_adjust(left=.014, right=.986, bottom=.018, top=.985)
    ax.set(xlim=(0, 18), ylim=(0, 10))
    ax.axis("off")

    ink = "#18263a"
    note = "#455971"
    line = "#586e87"
    blue = "#2362a1"
    green = "#247566"
    purple = "#6251a0"
    orange = "#a24a24"

    def text(x, y, value, size=11, color=ink, bold=False, **options):
        ax.text(x, y, value.replace("CO₂", r"CO$_2$"), va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal", **options)

    def panel(x, y, w, h, title, lines, edge, fill="#ffffff", size=10.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=.14",
                                    linewidth=1.35, edgecolor=edge, facecolor=fill, zorder=2))
        text(x+.19, y+h-.28, title, 12.2, edge, True, zorder=3)
        line_top = y+h-.67
        for i, label in enumerate(lines):
            text(x+.19, line_top-i*.32, label, size, ink, zorder=3)

    def arrow(points, color=line, dashed=False):
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                    lw=1.25, ls="--" if dashed else "-", solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=12, shrinkA=0, shrinkB=0,
                                     lw=1.25, color=color, linestyle="--" if dashed else "-"))

    text(.52, 9.54, "光谱、吹氧与烟气的联合预测模型", 23, ink, True)
    text(.55, 9.05, "三路输入的全支路版本  ·  在炉口时刻 s 同时预测两种气体流量和预计到达时刻",
         12, note)

    ax.axhline(8.3, xmin=.03, xmax=.97, color="#cdd8e6", lw=.9)
    for x, label in ((.55, "炉口时刻 s 可用的输入"), (4.37, "各路独立编码"),
                     (10.27, "融合"), (14.0, "双气体读出")):
        text(x, 8.57, label, 11, note, True)

    panel(.55, 6.5, 3.0, 1.55, "炉口火焰光谱",
          ["每帧 2,048 个波长点", "使用当前、1 秒前和 2 秒前"], blue, "#edf5ff")
    panel(4.37, 6.5, 4.72, 1.55, "沿波长做一维卷积",
          ["通道 1 → 8 → 16，卷积核 9 → 5", "分波段池化并拼亮度与覆盖率",
           "单帧 514 → 24，三帧拼接 72 → 24"], blue, "#edf5ff")
    panel(.55, 4.85, 3.0, 1.30, "吹氧过程",
          ["累计量、吹氧速率 q", "速率变化和窗口质量"], green, "#eaf7f3")
    panel(4.37, 4.85, 4.72, 1.30, "吹氧全连接层",
          ["累计量用单侧稳健斜率求 q", "4 个输入 → 8 个神经元"], green, "#eaf7f3")
    panel(.55, 3.27, 3.0, 1.30, "已到达的历史烟气",
          ["CO、CO₂ 水平和斜率", "有效标志、观测年龄"], purple, "#f2effc")
    panel(4.37, 3.27, 4.72, 1.30, "烟气全连接层",
          ["只取严格早于 s 的烟气观测", "8 个输入 → 8 个神经元"], purple, "#f2effc")

    panel(10.27, 4.85, 2.71, 1.55, "拼接与全连接",
          ["24 + 8 + 8 = 40 维", "40 → 24，SiLU"], line)
    panel(14.0, 4.85, 3.40, 1.55, "各自预测瞬时流量",
          ["CO 头     24 → 8 → 1", "CO₂ 头   24 → 8 → 1",
           "Softplus 输出非负值，m³/s"], blue, "#edf5ff")

    for y, color in ((7.28, blue), (5.5, green), (3.92, purple)):
        arrow([(3.55, y), (4.37, y)], color)
    arrow([(9.09, 7.28), (9.66, 7.28), (9.66, 6.04), (10.27, 6.04)], blue)
    arrow([(9.09, 5.50), (10.27, 5.50)], green)
    arrow([(9.09, 3.92), (9.66, 3.92), (9.66, 5.12), (10.27, 5.12)], purple)
    arrow([(12.98, 5.5), (14.0, 5.5)], blue)

    panel(4.37, 1.12, 4.72, 1.55, "独立时滞头",
          ["τ(s) = U × sigmoid[a − b × (q−5)/5]",
           "只用物理单位的 q，a 和 b 可训练",
           "s + τ(s) 经顺序修正得到预计到达时刻"], orange, "#fff3e9")
    panel(10.27, 1.12, 3.13, 1.55, "可微时间对齐",
          ["把两种预测放到到达时间轴", "在固定分析仪时刻 t 插值",
           "得到该时刻的 CO、CO₂ 预测"], blue, "#edf5ff")
    panel(14.0, 1.12, 3.40, 1.55, "训练损失",
          ["与分析仪时刻 t 的实测值比较",
           "两气体各按训练尺度计算 Huber",
           "借同一个误差更新两条路径"], orange, "#fff3e9")

    arrow([(.55, 5.18), (.29, 5.18), (.29, 1.89), (4.37, 1.89)], orange)
    text(2.14, 2.12, "吹氧速率 q", 10.5, orange, ha="center")
    arrow([(9.09, 1.92), (10.27, 1.92)], orange)
    arrow([(15.68, 4.85), (15.68, 3.42), (11.83, 3.42), (11.83, 2.67)], blue)
    text(13.64, 3.67, "在 s 发出的两个流量预测", 10.2, blue, ha="center")
    arrow([(13.4, 1.92), (14.0, 1.92)], blue)
    arrow([(15.72, 1.12), (15.72, .60), (6.73, .60), (6.73, 1.12)], orange, dashed=True)
    arrow([(17.4, 1.89), (17.76, 1.89), (17.76, 5.5), (17.4, 5.5)], orange, dashed=True)
    text(10.55, .29, "橙色虚线表示反向传播，时滞头由烟气预测误差间接监督", 10.5, orange, ha="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_spectral_encoders(output):
    configure_fonts()
    fig, ax = plt.subplots(figsize=(14.5, 8.0), facecolor="#f5f8fc")
    fig.subplots_adjust(left=0.022, right=0.984, top=0.98, bottom=0.035)
    ax.set(xlim=(0, 17.4), ylim=(0, 10))
    ax.axis("off")
    ink, muted = "#18263a", "#51647b"
    blue, green, amber, purple = "#2362a1", "#247566", "#965b23", "#685a87"

    def label(x, y, value, size, color=ink, bold=False):
        ax.text(x, y, value, va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal", zorder=4)

    def block(x, center, width, title, details, color, fill, height=1.4, optional=False):
        y = center - height / 2
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=.11",
                                    linewidth=1.35, edgecolor=color, facecolor=fill,
                                    linestyle="--" if optional else "-", zorder=2))
        label(x + .22, y + height - .30, title, 11.9, color, bold=True)
        for index, detail in enumerate(details):
            label(x + .22, y + height - .67 - .29 * index, detail, 9.8)

    def arrow(points, color, optional=False):
        style = "--" if optional else "-"
        for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
            ax.plot((x1, x2), (y1, y2), color=color, lw=1.4, ls=style, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=14,
                                     shrinkA=0, shrinkB=0, lw=1.4, ls=style, color=color))

    label(.25, 9.48, "第三问｜逐波长全连接预测模型", 24, bold=True)
    label(.28, 8.91, "以发报时刻 s 为准，光谱、吹氧和吹炼时间各自编码后再融合。", 12, muted)
    for x, title in ((.28, "发报时可用的输入"), (4.70, "各支路的全连接层"),
                     (10.53, "特征融合"), (14.03, "固定提前量输出")):
        label(x, 8.27, title, 10.6, muted, bold=True)
    ax.plot((.28, 17.07), (8.02, 8.02), color="#ccd8e5", lw=1)

    block(.28, 6.96, 3.61, "炉口火焰光谱", ["每帧 2,048 个波长 ＋ 2 项辅助量", "当前、1 秒前、2 秒前三帧"], blue, "#edf5ff")
    block(4.70, 6.96, 4.68, "逐波长全连接", ["每帧独立编码 2,050 → 32 → 24", "三帧编码拼接 72 → 24"], blue, "#edf5ff")
    block(.28, 5.25, 3.61, "吹氧过程", ["累计吹氧、瞬时吹氧速率", "速率变化、数据质量"], green, "#eaf7f3")
    block(4.70, 5.25, 4.68, "吹氧全连接", ["用截至 s 的 4 秒数据估计瞬时速率", "4 项输入 → 8 维"], green, "#eaf7f3")
    block(.28, 3.55, 3.61, "吹炼进程", ["发报时距记录起点的秒数"], amber, "#fff5e9")
    block(4.70, 3.55, 4.68, "时间全连接", ["时间按 600 秒定标，1 → 8 维"], amber, "#fff5e9")
    block(.28, 1.85, 3.61, "已实测的历史烟气", [r"CO 和 CO$_2$ 的最近值、各自斜率", "有效标志和距上次测量的秒数"], purple, "#f3f0f8", optional=True)
    block(4.70, 1.85, 4.68, "烟气全连接｜本轮关闭", ["如启用，只读取早于发报时刻的实测", "8 项输入 → 8 维"], purple, "#f3f0f8", optional=True)

    block(10.53, 5.05, 2.60, "拼接后融合", ["本轮 24 + 8 + 8 = 40 维", "打开烟气后再加 8 维", "全连接压到 24 维"], muted, "#ffffff", height=2.10)
    block(14.03, 5.05, 3.07, "两种气体各自预测", [r"CO、CO$_2$ 各用一个输出头", "提前 10、20、30 秒", "输出瞬时流量，单位 m³/s"], blue, "#edf5ff", height=2.10)

    for y, color, optional in ((6.96, blue, False), (5.25, green, False), (3.55, amber, False), (1.85, purple, True)):
        arrow([(3.89, y), (4.70, y)], color, optional)
    arrow([(9.38, 6.96), (9.93, 6.96), (9.93, 5.87), (10.53, 5.87)], blue)
    arrow([(9.38, 5.25), (10.53, 5.25)], green)
    arrow([(9.38, 3.55), (9.86, 3.55), (9.86, 4.72), (10.53, 4.72)], amber)
    arrow([(9.38, 1.85), (10.22, 1.85), (10.22, 4.21), (10.53, 4.21)], purple, True)
    arrow([(13.13, 5.05), (14.03, 5.05)], blue)

    label(.28, .55, "实线为本轮输入。虚线为代码已有的可选烟气支路。训练还包含同刻输出，表中主评分使用三个提前量。", 10.5, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectral-encoders", action="store_true")
    if parser.parse_args().spectral_encoders:
        render_spectral_encoders(ROOT / "B/output/q3_spectral_encoders/model_architecture.png")
    else:
        render(ROOT / "B/output/q3/model_architecture.png")
