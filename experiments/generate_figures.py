# -*- coding: utf-8 -*-
"""
Рис. 2.2 (граф Алгоритму 1), 2.3 (межі C(R)), 3.1 (кореляційна матриця) і 3.5 (w*(R) на A*).
"""
from repo_paths import FIGURES
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

import technology_core as tc

OUT = FIGURES
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})

ret = tc.load_returns().dropna()
equity_all, all_assets = tc.EQUITY_ALL, tc.ALL_ASSETS
corr_full = ret.corr()


TAU = 0.9
equity_star, _ = tc.algo1_reduce(corr_full, TAU, equity_all)

# ---------------------------------------------------------------------------
# Рис. 2.2: Пороговий кореляційний граф (Алгоритм 1) - клас "equity" (найбільший),
# обраних представників виділено кольором.
# ---------------------------------------------------------------------------
G = nx.Graph()
G.add_nodes_from(equity_all)
for i in range(len(equity_all)):
    for j in range(i + 1, len(equity_all)):
        a, b = equity_all[i], equity_all[j]
        c = corr_full.loc[a, b]
        if abs(c) >= TAU:
            G.add_edge(a, b, weight=c)

isolated = [n for n in G.nodes() if G.degree(n) == 0]
connected_nodes = [n for n in G.nodes() if G.degree(n) > 0]
G_main = G.subgraph(connected_nodes)

fig, ax = plt.subplots(figsize=(10, 8))
# розміщення Kamada-Kawai; вершини без ребер винесено в окремий стовпець праворуч
pos = nx.kamada_kawai_layout(G_main, scale=3.4) if len(G_main) > 0 else {}
main_xs = [p[0] for p in pos.values()] if pos else [0]
col_x = max(main_xs) + 2.8
for i, n in enumerate(isolated):
    pos[n] = np.array([col_x, 1.6 - 1.6 * i])

node_colors = ["#ff8a80" if n in equity_star else "#b3d9ff" for n in G.nodes()]
nx.draw_networkx_edges(G_main, pos, ax=ax, width=1.1, edge_color="#aaaaaa")
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=1300, edgecolors="black", linewidths=1.0)
nx.draw_networkx_labels(G, pos, ax=ax, font_size=8.5, font_weight="bold")
ax.axis("off")
xs = [p[0] for p in pos.values()]
ys = [p[1] for p in pos.values()]
ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
ax.set_ylim(min(ys) - 0.9, max(ys) + 0.7)
if isolated:
    divider_x = col_x - 1.4
    ax.plot([divider_x, divider_x], [min(ys) - 0.7, max(ys) + 0.5], linestyle="--", linewidth=1.0, color="#999999")
    ax.text(col_x, max(ys) + 0.55, "без ребер ≥ τ", ha="center", fontsize=9, color="#666666", style="italic")
red_patch = mpatches.Patch(color="#ff8a80", label="Обраний представник A*")
blue_patch = mpatches.Patch(color="#b3d9ff", label="Виключено (є в компоненті)")
ax.legend(handles=[red_patch, blue_patch], loc="upper left", fontsize=9, framealpha=0.95)
ax.set_title(f"Пороговий кореляційний граф, клас 'акції' (τ={TAU})", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_algo1_graph.png", dpi=170)
plt.close()
print("Рис. 2.2 збережено: граф Алгоритму 1")

# ---------------------------------------------------------------------------
# Рис. 3.1: Теплокарта кореляційної матриці (28 активів, реальний набір моделі)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(corr_full.loc[all_assets, all_assets].values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(all_assets)))
ax.set_xticklabels(all_assets, rotation=90, fontsize=7)
ax.set_yticks(range(len(all_assets)))
ax.set_yticklabels(all_assets, fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8, label="Кореляція")
ax.set_title("Кореляційна матриця повного набору активів A (28 інструментів)", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_correlation_heatmap.png", dpi=160)
plt.close()
print("Рис. 3.1 збережено: кореляційна матриця")

# ---------------------------------------------------------------------------
# Рис. 3.5: w*(R) - кусково-лінійні траєкторії ваг активів (Теорема 2.4.1)
# ---------------------------------------------------------------------------
ret_full = tc.load_returns()
A_star, class_of = tc.build_A_star(ret_full)
n = len(A_star)
Sigma, mu = tc.fit_sigma_mu(ret_full, A_star)
print(f"Дані для рис. 3.5: A* ({n} активів, узгоджено з розд. 3.3): {A_star}")


R_grid = np.linspace(0, 1, 101)
W = np.array([tc.solve_technology(R, Sigma, mu, A_star, class_of)[0] for R in R_grid])

# активи з однаковою вагою (межа wmax(R)) мають окремі колір, стиль лінії й маркер
colors = plt.cm.tab20(np.linspace(0, 1, n))
linestyles = ["-", "--", "-.", ":"]
markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]
fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=160)
for i, a in enumerate(A_star):
    is_small = W[:, i].max() <= 0.02
    if is_small:
        ax.plot(
            R_grid, W[:, i], label=f"{a} ({class_of[a]})", color=colors[i], linewidth=1.0, alpha=0.55, linestyle="--"
        )
    else:
        ax.plot(
            R_grid,
            W[:, i],
            label=f"{a} ({class_of[a]})",
            color=colors[i],
            linewidth=1.6,
            alpha=0.95,
            linestyle=linestyles[i % len(linestyles)],
            marker=markers[i % len(markers)],
            markevery=10,
            markersize=5,
        )
ax.set_xlabel("Ризик-профіль R")
ax.set_ylabel("Вага активу w*(R)")
fig.suptitle("Кусково-лінійні траєкторії оптимальних ваг w*(R) — усі 11 активів A*", fontsize=13, y=0.985)
ax.set_title(
    "Різні кольори/штрихи/маркери — щоб розрізняти лінії, що накладаються; сума в кожній точці ≡ 1",
    fontsize=10.5,
    pad=10,
)
ax.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.grid(alpha=0.3)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f"{OUT}/fig_wR_paths.png", dpi=160)
plt.close()
print("Рис. 3.5 збережено: w*(R)")

# ---------------------------------------------------------------------------
# Рис. 2.3: C(R) - афінні межі класів як функції R
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
Rg = np.linspace(0, 1, 50)
specs = {
    "Акції": (0.05, 0.45, 0.30, 0.50, "#1f77b4"),
    "Облігації": (0.00, 0.10, 0.25, 0.15, "#2ca02c"),
    "Крипто": (0.00, 0.00, 0.00, 0.15, "#d62728"),
    "Анкер (ОВДП)": (0.60, -0.50, 0.90, -0.40, "#9467bd"),
}
for label, (lo0, lo1, hi0, hi1, color) in specs.items():
    lo = lo0 + lo1 * Rg
    hi = hi0 + hi1 * Rg
    ax.fill_between(Rg, lo, hi, alpha=0.25, color=color, label=label)
    ax.plot(Rg, lo, color=color, linewidth=1)
    ax.plot(Rg, hi, color=color, linewidth=1)
ax.plot(Rg, 0.35 - 0.10 * Rg, "k--", linewidth=1.3, label="Макс. вага 1 активу w̄(R)")
ax.set_xlabel("Ризик-профіль R")
ax.set_ylabel("Частка портфеля")
ax.set_title("Афінні межі системи обмежень C(R)")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_CR_bounds.png", dpi=160)
plt.close()
print("Рис. 2.3 збережено: межі C(R)")

print("\nУсі рисунки збережено в results/figures")
