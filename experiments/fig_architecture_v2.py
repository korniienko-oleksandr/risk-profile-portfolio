# -*- coding: utf-8 -*-
"""Рис. 2.1: попередній та оперативний етапи технології."""
from repo_paths import FIGURES
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14, 7.6), dpi=200)
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.6)
ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", lw=1.6, ec="black", fc=color)
    )
    ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="top", fontsize=14.5, fontweight="bold")
    ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", fontsize=13)


def arr(a, b, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=20, lw=1.9, color="black", linestyle=ls))


ax.text(
    0.2, 7.45, "Попередній етап (після оновлення ринкових даних або моделі)", fontsize=16, fontweight="bold", va="top"
)
ax.text(0.2, 0.28, "Оперативний етап (для кожного користувача)", fontsize=16, fontweight="bold", va="top")
W, H, X = 3.0, 2.3, [0.3, 3.8, 7.3, 10.8]
top = [
    ("Дані (D)", "ряди дохідностей,\nоцінки μ, Σ;\nанкети", "#dbe9fb"),
    ("Скорочення (Algo)", "Алгоритми 1 і 4:\nробоча множина Aε\nіз межею втрати", "#dcf1d9"),
    ("Залежність (C)", "Алгоритми 2 і 3:\nобмеження C(R),\nвідрізки w*(R)", "#dcf1d9"),
    ("Калібрування (M)", "радіус q\nза тим самим\nправилом опитування", "#fff0c7"),
]
bot = [
    ("Опитування (M)", "питання за\nобраним правилом,\nвідповіді", "#fff0c7"),
    ("Прогноз (M)", "оцінка R̂ та\nінтервал\n[R̂ − q; R̂ + q]", "#fff0c7"),
    ("Портфель (Algo)", "w*(R̂) з готової\nзалежності;\nмежі δ і τ", "#dcf1d9"),
    ("Подання (V)", "портфель разом\nз межею його\nможливої зміни", "#eee3f8"),
]
for x, b in zip(X, top):
    box(x, 4.45, W, H, *b)
for x, b in zip(X, bot):
    box(x, 0.45, W, H, *b)
for i in (0, 1):
    arr((X[i] + W + 0.05, 5.6), (X[i + 1] - 0.05, 5.6))
for i in range(3):
    arr((X[i] + W + 0.05, 1.6), (X[i + 1] - 0.05, 1.6))
arr((X[2] + W / 2, 4.4), (X[2] + W / 2, 2.82), "--")
ax.plot([X[3] + W / 2, X[3] + W / 2, X[1] + W / 2], [4.4, 3.8, 3.8], "k--", lw=1.9)
arr((X[1] + W / 2, 3.82), (X[1] + W / 2, 2.82), "--")
ax.text(X[3] - 0.1, 3.86, "q", fontsize=14, style="italic", va="bottom")
ax.text(X[2] + W / 2 + 0.12, 3.25, "відрізки w*(R)", fontsize=13, style="italic", va="center")
plt.savefig(FIGURES / "fig_it_architecture.png", dpi=200, bbox_inches="tight")
