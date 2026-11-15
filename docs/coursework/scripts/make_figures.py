"""Строит рисунки отчёта из записанных результатов (данные соревнования не нужны).

    ~/ml_image_captioning/.venv/bin/python docs/coursework/scripts/make_figures.py

Нужен matplotlib (в runtime-окружение проекта не входит). Источники чисел:
public LB из журнала сабмитов (docs/results/submissions.md), кривые обучения из training_log.json
пяти моделей (figures/train_curves_five.json).
"""
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GRAY, INK, INK2, GRID = "#9a9994", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})

# лучший public LB собственной линии после каждого шага (docs/results/submissions.md)
PROGRESS = [
    (date(2026, 9, 21), 0.6485, ("своя GRU на всём train", (8, -14))),
    (date(2026, 9, 22), 0.6505, ("веса последовательностей", (6, 6))),
    (date(2026, 9, 28), 0.6557, ("три разные модели в одном графе", (-150, 8))),
    (date(2026, 9, 29), 0.6577, ("распределительная голова, движок на C", (-215, 8))),
    (date(2026, 9, 30), 0.6588, ("пять моделей, int8", (8, -16))),
    (date(2026, 10, 3), 0.6590, None),
    (date(2026, 10, 5), 0.6605, ("обучение на train и valid", (-150, -2))),
    (date(2026, 10, 6), 0.6611, None),
    (date(2026, 10, 7), 0.6614, None),
]

COMPARE = [
    ("Базовое решение организаторов", 0.5935, GRAY),
    ("Своя GRU, весь train", 0.6485, GRAY),
    ("Одна модель W, train и valid", 0.6592, GRAY),
    ("Пять моделей (основная модель)", 0.6614, BLUE),
    ("Шесть GRU команды (вне курсовой)", 0.6639, "#c3c2b7"),
]
PRIZE = 0.66882  # 8-е место на 12.10.2026

FIVE = [("wnn-reslstm3-d128-distmse-trval-swa-r2", "D128", BLUE),
        ("wnn-reslstm2-distmse-trval-swa", "B2", ORANGE),
        ("wnn-reslstm1-h256-distmse-diff-trval-swa", "W1", AQUA),
        ("wnn-reslstm1-h256-distmse-diff-trval-s2-swa", "W2", YELLOW),
        ("wnn-mlp256-distmse-trval-swa", "Md", MAGENTA)]


def progress():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    d = [p[0] for p in PROGRESS]
    v = [p[1] for p in PROGRESS]
    ax.step(d, v, where="post", color=BLUE, lw=2)
    ax.plot(d, v, "o", color=BLUE, ms=5, mec="white", mew=1.5)
    for (x, y, lab) in PROGRESS:
        if lab:
            ax.annotate(lab[0], (x, y), xytext=lab[1], textcoords="offset points", fontsize=10, color=INK2)
    ax.annotate("0.6614", (d[-1], v[-1]), xytext=(0, -18), textcoords="offset points", ha="center",
                fontsize=11, color=INK, weight="bold")
    ax.set_ylabel("Global Weighted Pearson, public LB")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0.646, 0.664)
    fig.tight_layout()
    fig.savefig(OUT / "lb_progress.png")
    plt.close(fig)


def compare():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    rows = COMPARE[::-1]
    ys = range(len(rows))
    vals = [r[1] for r in rows]
    ax.hlines(ys, 0.58, vals, color=GRID, lw=2)
    ax.scatter(vals, ys, s=70, color=[r[2] for r in rows], edgecolor="white", linewidth=1.5, zorder=3)
    for y, val in zip(ys, vals):
        ax.annotate(f"{val:.4f}", (val, y), xytext=(-12 if val > 0.663 else 0, 7), ha="center", textcoords="offset points",
                    fontsize=11, color=INK)
    ax.axvline(PRIZE, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.annotate("8-е место (0.6688)", (PRIZE, len(rows) - 0.45), xytext=(-4, 0), textcoords="offset points",
                fontsize=10, color=INK2, ha="right", va="center")
    ax.set_yticks(list(ys), [r[0] for r in rows])
    ax.set_xlim(0.58, 0.676)
    ax.set_ylim(-0.5, len(rows) - 0.2)
    ax.set_xlabel("Global Weighted Pearson, public LB")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "lb_compare.png")
    plt.close(fig)


def training():
    curves = json.loads((OUT / "train_curves_five.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for run, name, color in FIVE:
        h = curves[run]
        ep = [r["epoch"] for r in h]
        a.plot(ep, [r["train_loss"] for r in h], color=color, lw=1.8, marker="o", ms=3, label=name)
        b.plot(ep, [r["holdout_gwp"] for r in h], color=color, lw=1.8, marker="o", ms=3, label=name)
    a.set_title("Функция потерь на обучении", fontsize=12)
    b.set_title("GWP на 200 отложенных последовательностях", fontsize=12)
    for ax in (a, b):
        ax.set_xlabel("эпоха")
        ax.grid(color=GRID, lw=0.8)
        ax.set_xticks(range(2, 13, 2))
    b.legend(fontsize=9, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "training.png")
    plt.close(fig)


def boxes(path, nodes, edges, size, xlim, ylim, width=1.25, fontsize=10):
    fig, ax = plt.subplots(figsize=size)
    for x, y, label, fill in nodes.values():
        ax.add_patch(FancyBboxPatch((x - width / 2, y - .27), width, .54, boxstyle="round,pad=.02",
                                   facecolor=fill, edgecolor="#333333", linewidth=1))
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, fontfamily="DejaVu Sans")
    for a, b in edges:
        x1, y1, *_ = nodes[a]
        x2, y2, *_ = nodes[b]
        if y1 == y2:
            s = 1 if x2 > x1 else -1
            x1 += (width / 2 + .04) * s
            x2 -= (width / 2 + .04) * s
        else:
            y1 += -.3 if y2 < y1 else .3
            y2 += .3 if y2 < y1 else -.3
        ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.1})
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def arch_five():
    c, m = "#eef2f6", "#fdf1e8"
    nodes = {
        "x": (2.8, 3, "Строка рынка,\n112 признаков", c),
        "d": (0, 2, "D128\n3 residual-блока\nLSTM 96, поток 128", m),
        "b": (1.4, 2, "B2\n2 residual-блока\nLSTM 96, поток 64", m),
        "w1": (2.8, 2, "W1\n1 residual-блок\nLSTM 256, x и Δx", m),
        "w2": (4.2, 2, "W2\nкак W1,\nдругой seed", m),
        "md": (5.6, 2, "Md\nMLP по x и\nотклонениям от EMA", m),
        "h": (2.8, 1, "Распределительная\nголова у каждой\nмодели, 62 значения", c),
        "o": (2.8, 0, "Среднее с весами 0.2\nпрогноз t0 и t1", c),
    }
    edges = [("x", k) for k in ("d", "b", "w1", "w2", "md")] + [(k, "h") for k in ("d", "b", "w1", "w2", "md")]
    edges += [("h", "o")]
    boxes(OUT / "arch_five.png", nodes, edges, (8.6, 4.4), (-.75, 6.35), (-.4, 3.4), width=1.3, fontsize=8.5)


def arch_block():
    c = "#eef2f6"
    nodes = {
        "i": (0, 1, "Поток x", c),
        "n1": (1.45, 1, "RMSNorm", c),
        "r": (2.9, 1, "LSTM", c),
        "p": (4.35, 1, "Linear\n+ сложение с x", c),
        "n2": (4.35, 0, "RMSNorm", c),
        "f": (2.9, 0, "FFN с GLU\n(SiLU)", c),
        "o": (1.45, 0, "+ сложение,\nвыход блока", c),
    }
    edges = [("i", "n1"), ("n1", "r"), ("r", "p"), ("p", "n2"), ("n2", "f"), ("f", "o")]
    boxes(OUT / "arch_block.png", nodes, edges, (8.0, 2.4), (-.75, 5.1), (-.4, 1.4))


def arch_gru():
    c, g = "#eef2f6", "#e8f5ef"
    nodes = {
        "x": (0, 2, "Строка рынка\n112 признаков", c),
        "n": (1.45, 2, "Нормализация,\nPLE, приращения или z", c),
        "m": (2.9, 2, "Входной MLP\n256 и 128", c),
        "g": (2.9, 1, "Два слоя GRU по 128", g),
        "h": (1.45, 1, "Голова: линейная\nили гистограмма", c),
        "e": (0, 1, "Шесть сетей: 3 рецепта\nпо 2 seed, int8", g),
        "o": (0, 0, "Среднее и калибровка\nпрогноз t0 и t1", c),
    }
    edges = [("x", "n"), ("n", "m"), ("m", "g"), ("g", "h"), ("h", "e"), ("e", "o")]
    boxes(OUT / "arch_gru.png", nodes, edges, (8.0, 3.6), (-.75, 3.6), (-.4, 2.4))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    progress()
    compare()
    training()
    arch_five()
    arch_block()
    arch_gru()
    print("ok:", *sorted(p.name for p in OUT.glob("*.png")))
