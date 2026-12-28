# -*- coding: utf-8 -*-
"""Рис. 3.2, 3.3, 3.4, 3.6 і числа для розд. 3.3 на множині A*. Рис. 3.4 будується за журналом tau_sensitivity.log."""
from repo_paths import LOGS, FIGURES
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.covariance import LedoitWolf
import technology_core as tc

ret = tc.load_returns()
O = FIGURES
EQ, BD, CR, AN = tc.EQUITY_ALL, tc.BONDS_ALL, tc.CRYPTO_ALL, tc.ANCHOR_ALL
ALL = tc.ALL_ASSETS
col = {a: ("#4C72B0" if a in EQ else "#55A868" if a in BD else "#C44E52" if a in CR else "#8172B3") for a in ALL}
from matplotlib.patches import Patch

leg = [
    Patch(color=c, label=l)
    for c, l in [("#4C72B0", "акції"), ("#55A868", "облігації"), ("#C44E52", "крипто"), ("#8172B3", "анкер (ОВДП)")]
]
full = ret[ALL].dropna()
S = LedoitWolf().fit(full.values).covariance_
corr = full.corr().values
# HRP
dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
np.fill_diagonal(dist, 0)
order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
w = np.ones(len(ALL))
cl = [order]


def cvar(ix):
    sub = S[np.ix_(ix, ix)]
    iv = 1 / np.diag(sub)
    iv /= iv.sum()
    return iv @ sub @ iv


while cl:
    cl = [c[j:k] for c in cl for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
    for i in range(0, len(cl), 2):
        a, b = cl[i], cl[i + 1]
        al = 1 - cvar(a) / (cvar(a) + cvar(b))
        w[a] *= al
        w[b] *= 1 - al
s = pd.Series(w, index=ALL).sort_values(ascending=False)
print("HRP", s.head(8).round(4).to_dict(), "eff", 1 / (w**2).sum())
plt.figure(figsize=(11, 4.5))
plt.bar(s.index, s.values, color=[col[a] for a in s.index])
plt.xticks(rotation=90)
plt.ylabel("Вага HRP")
plt.legend(handles=leg)
plt.tight_layout()
plt.savefig(f"{O}/fig_hrp_weights.png", dpi=160)
plt.close()
# MST
D = np.sqrt(2 * (1 - np.clip(corr, -1, 1)))
np.fill_diagonal(D, 0)
T = minimum_spanning_tree(D).toarray()
import networkx as nx

G = nx.Graph()
G.add_nodes_from(ALL)
for i, j in zip(*np.nonzero(T)):
    G.add_edge(ALL[i], ALL[j], weight=T[i, j])
assert G.number_of_edges() == len(ALL) - 1
deg = dict(G.degree())
hubs = sorted(deg, key=lambda a: -deg[a])[:5]
print("hubs", [(h, deg[h]) for h in hubs])
pos = nx.kamada_kawai_layout(G, weight=None)
plt.figure(figsize=(10, 8))
nx.draw_networkx_edges(G, pos, alpha=0.5)
nx.draw_networkx_nodes(
    G,
    pos,
    node_color=[col[a] for a in G],
    node_size=[180 + 160 * deg[a] for a in G],
    edgecolors=["black" if a in hubs else "white" for a in G],
    linewidths=[2.5 if a in hubs else 0.5 for a in G],
)
nx.draw_networkx_labels(G, pos, font_size=8)
plt.legend(handles=leg)
plt.axis("off")
plt.tight_layout()
plt.savefig(f"{O}/fig_mst_network.png", dpi=160)
plt.close()
# tau
log = open(LOGS / "tau_sensitivity.log", encoding="utf-8").read()
rows = [l.split() for l in log.splitlines() if re.match(r"0\.\d{3} ", l)]
tau = [float(r[0]) for r in rows]
n = [int(r[1]) for r in rows]
fig, ax = plt.subplots(figsize=(8, 4.5))
for k, R in zip((3, 4, 5), ("0.2", "0.5", "0.8")):
    ax.plot(tau, [float(r[k]) for r in rows], "o-", label=f"розрив J, R={R}")
ax.set_xlabel("Поріг τ")
ax.set_ylabel("Розрив цільової функції, %")
ax.legend(loc="center left")
a2 = ax.twinx()
a2.plot(tau, n, "s--", color="gray")
a2.set_ylabel("|A*| (пунктир)")
plt.tight_layout()
plt.savefig(f"{O}/fig_tau_sensitivity.png", dpi=160)
plt.close()
# активні набори та приклад R=0.5 (11 активів)
A, cls = tc.build_A_star(ret)
Sg, mu = tc.fit_sigma_mu(ret, A)
n_ = len(A)


def system(R):
    b = tc.bounds_at(R)
    rows, h, names = [], [], []
    for k in ("equity", "bonds", "crypto", "anchor"):
        ind = np.array([1.0 if cls[a] == k else 0 for a in A])
        rows += [ind, -ind]
        h += [b[k][1], -b[k][0]]
        names += [f"{k}<=hi", f"{k}>=lo"]
    for i, a in enumerate(A):
        e = np.eye(n_)[i]
        rows += [e, -e]
        h += [0.35 - 0.10 * R, 0]
        names += [f"{a}<=max", f"{a}>=0"]
    return np.array(rows), np.array(h), names


def act(R):
    x = tc.solve_technology(R, Sg, mu, A, cls)[0]
    G_, h, names = system(R)
    return x, tuple(i for i in range(len(h)) if h[i] - G_[i] @ x < 1e-7), names, G_


grid = np.round(np.arange(0, 1.001, 0.01), 2)
sets = [act(R)[1] for R in grid]
runs = []
for R, s_ in zip(grid, sets):
    if runs and runs[-1][2] == s_:
        runs[-1][1] = R
    else:
        runs.append([R, R, s_])
for r in runs:
    G_ = system(r[0])[0][list(r[2])]
    print("set", r[0], r[1], len(r[2]), np.linalg.matrix_rank(np.vstack([G_, np.ones(n_)])), len(r[2]) + 1)
plt.figure(figsize=(11, 2.6))
for a_, b_, s_ in runs:
    if b_ > a_:
        plt.barh(0, b_ - a_ + 0.01, left=a_ - 0.005, color="#4C72B0", edgecolor="white")
        plt.text(
            (a_ + b_) / 2,
            0,
            f"|S|={len(s_)}",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            rotation=90 if b_ - a_ < 0.05 else 0,
        )
    else:
        plt.plot(a_, 0, "D", color="#C44E52", ms=9, zorder=5)
plt.yticks([])
plt.xlabel("R")
plt.xlim(-0.03, 1.03)
plt.tight_layout()
plt.savefig(f"{O}/fig_active_set_timeline.png", dpi=160)
plt.close()
x, s_, names, G_ = act(0.5)
print("w05", dict(zip(A, x.round(6))))
print("S", [names[i] for i in s_])
g = Sg @ x - 0.5 * mu
print("grad", dict(zip(A, g.round(6))))
i, j = A.index("BTC-USD"), A.index("ETH-USD")
print(
    "Srow diff BTC-ETH", dict(zip(A, (Sg[i] - Sg[j]).round(6))), "mu", mu[i], mu[j], "muETH max", A[int(np.argmax(mu))]
)
others = [k for k in range(n_) if k not in (i, j)]
# w_BTC = x, w_ETH = 0.075 - x
base = x.copy()
base[i] = 0
base[j] = 0.075
d = np.eye(n_)[i] - np.eye(n_)[j]
a1 = d @ Sg @ d
rhs = 0.5 * (mu[i] - mu[j]) - d @ Sg @ base
print("coef", a1, "rhs", rhs, "x", rhs / a1)
print("cond raw28", np.linalg.cond(full.cov().values), "rawA*", np.linalg.cond(ret[A].dropna().cov().values))
# портфель для R = 0,244 на множині A*
ret9 = ret.loc[full.index]
A9, c9 = tc.build_A_star(ret9)
S9, m9 = tc.fit_sigma_mu(ret9, A9)
x9 = tc.solve_technology(0.244, S9, m9, A9, c9)[0]
print(
    "R=0.244",
    len(A9),
    {a: round(float(v), 3) for a, v in zip(A9, x9) if v > 1e-4},
    "bounds",
    tc.bounds_at(0.244),
    0.35 - 0.0244,
)
