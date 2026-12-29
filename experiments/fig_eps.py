# -*- coding: utf-8 -*-
"""Рис. 3.5а, 3.7, 3.8, 3.9 для робочої множини A_eps (за exp_backtest_eps.json і boot_weights_eps.npy; спершу виконати exp_backtest_eps.py)."""
from repo_paths import LOGS, FIGURES
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import technology_core as tc
from working_set import PathEval, build_working_set

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
O = FIGURES
J = json.load(open(LOGS / "exp_backtest_eps.json"))
C5 = ["#9ecae1", "#4292c6", "#08519c", "#fdae6b", "#a63603"]
# 3.7
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(5)
P = [f"{s}–{s+1}" for s in range(2020, 2025)]
for i, (n, l) in enumerate(
    (
        ("R=0.2", "R = 0,2"),
        ("R=0.5", "R = 0,5"),
        ("R=0.8", "R = 0,8"),
        ("1/N, 28", "рівноважний"),
        ("Марковіц, 28", "Марковіц без C(R)"),
    )
):
    M = np.array(J["blocks"][n])
    ax[0].bar(x + (i - 2) * 0.16, M[:, 2], 0.15, color=C5[i], label=l)
    ax[1].bar(x + (i - 2) * 0.16, 100 * M[:, 3], 0.15, color=C5[i])
for a, t in zip(ax, ("Дохідність / волатильність", "Найбільша просадка, %")):
    a.set_xticks(x)
    a.set_xticklabels(P)
    a.set_ylabel(t)
    a.grid(axis="y", alpha=0.3)
    a.set_axisbelow(True)
    a.axhline(0, color="black", lw=0.8)
ax[0].set_xlabel("Тестовий рік (грудень – листопад)")
ax[1].set_xlabel("Тестовий рік (грудень – листопад)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(f"{O}/fig_multiregime_bars.png", dpi=170)
plt.close()
# 3.8: окрема панель для кожного активу
W = np.load(LOGS / "boot_weights_eps.npy")
A = J["boot_assets"]
o = np.argsort(-W.std(0))[:6]
fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
for a, i in zip(ax.ravel(), o):
    a.hist(W[:, i], bins=np.linspace(0, 0.31, 32), color="#4292c6")
    a.set_title(f"{A[i]} (ст. відх. " + f"{W[:, i].std():.3f})".replace(".", ","), fontsize=12)
    a.grid(axis="y", alpha=0.3)
    a.set_axisbelow(True)
for a in ax[1]:
    a.set_xlabel("Вага")
for a in ax[:, 0]:
    a.set_ylabel("Кількість повторів")
plt.tight_layout()
plt.savefig(f"{O}/fig_bootstrap_hist.png", dpi=170)
plt.close()
# 3.9
plt.figure(figsize=(8.5, 4.6))
L = sorted(J["lam"], key=float)
for i, (l, c, m) in enumerate((("R = 0,2", C5[0], "o"), ("R = 0,5", C5[1], "s"), ("R = 0,8", C5[2], "^"))):
    plt.plot([float(k) for k in L], [J["lam"][k][i][2] for k in L], color=c, marker=m, lw=2, label=l)
plt.axvline(0.5, ls="--", color="gray")
plt.xlabel("λ")
plt.ylabel("Дохідність / волатильність")
plt.grid(axis="y", alpha=0.3)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{O}/fig_lambda_sensitivity.png", dpi=170)
plt.close()
# 3.5а
w = build_working_set(tc.load_returns())
E = PathEval(w["path"])
g = np.linspace(0, 1, 401)
V = E.W(g)
fig, ax = plt.subplots(figsize=(10.5, 5.4))
st = [
    ("#0b5fa5", "-"),
    ("#d1660a", "-"),
    ("#2a7d2a", "--"),
    ("#2a7d2a", "-"),
    ("#c62828", "-"),
    ("#6a3d9a", (0, (5, 4))),
    ("#6a3d9a", ":"),
]
for i, a in enumerate(w["assets"]):
    ax.plot(g, V[:, i], color=st[i][0], ls=st[i][1], lw=2.2, label=a)
for b in E.brk[1:-1]:
    ax.axvline(b, color="gray", lw=0.8, ls=":")
ax.set_xlabel("Ризик-профіль R")
ax.set_ylabel("Вага")
ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
plt.tight_layout()
plt.savefig(f"{O}/fig_wR_paths_eps.png", dpi=170)
plt.close()
