# -*- coding: utf-8 -*-
"""Рис. 3.12 і 3.12а за exp_questionnaire.json (спершу виконати exp_questionnaire.py)."""
from repo_paths import LOGS, FIGURES
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
RR = json.load(open(LOGS / "exp_questionnaire.json"))["мультиплікативна"]
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
k = np.arange(1, 13)
for o, n, c, m, l in (
    ("imp", "за приростом точності", "#0b5fa5", "o", "-"),
    ("fixed", "фіксований", "#d1660a", "s", "--"),
    ("corr", "за кореляцією", "#7a3fa0", "^", "-."),
    ("rand", "випадковий", "#666666", "d", ":"),
):
    ax.plot(k, np.mean([r["r2"][o] for r in RR], 0), color=c, marker=m, ls=l, lw=2, ms=6, label=n)
ax.axhline(0.75, color="black", lw=1, ls=(0, (4, 4)))
ax.set_xticks(k)
ax.set_xlabel("Кількість відповідей k")
ax.set_ylabel("R²")
ax.legend(frameon=False, title="Порядок питань")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "fig_adaptive_question_efficiency.png")
plt.close()

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
rng = np.random.default_rng(0)
R = [
    ("trigger", "дворівневе\nправило"),
    ("stop0.1", "зупинка,\nціль 0,10"),
    ("stop0.11", "зупинка,\nціль 0,11"),
    ("stop0.12", "зупинка,\nціль 0,12"),
]
for j, (c, n, col, m) in enumerate(
    (
        ("full", "за повними анкетами", "#d1660a", "s"),
        ("mcar", "за випадковими пропусками", "#666666", "d"),
        ("rule", "за тим самим правилом", "#0b5fa5", "o"),
    )
):
    for i, (r, _) in enumerate(R):
        v = 100 * np.array([x[r][c]["R"] for x in RR])
        x0 = i + (j - 1) * 0.25
        ax.scatter(
            x0 + rng.uniform(-0.05, 0.05, len(v)), v, s=16, color=col, marker=m, alpha=0.55, label=n if i == 0 else None
        )
        ax.plot([x0 - 0.09, x0 + 0.09], [v.mean()] * 2, color="black", lw=2.2)
ax.axhline(90, color="black", lw=1, ls=(0, (4, 4)))
ax.set_xticks(range(4))
ax.set_xticklabels([b for _, b in R])
ax.set_ylabel("Покриття ризик-профілю, %")
ax.legend(frameon=False, title="Калібрування", loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "fig_rule_calibration.png")
