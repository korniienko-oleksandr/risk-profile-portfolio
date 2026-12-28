# -*- coding: utf-8 -*-
"""
Порівняння Алгоритму 1 (пороговий граф + зв'язні компоненти) з HRP (Lopez de Prado, 2016)
та MST-кластеризацією (Mantegna, 1999) на реальних даних (розд. 3.1).
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.covariance import LedoitWolf

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

all_assets = tc.ALL_ASSETS
ret = tc.load_returns().dropna()
corr = ret.corr()
n = len(all_assets)
print(f"Повний набір: {n} активів, {len(ret)} повних спостережень")

# ===========================================================================
# 1. Алгоритм 1 (пороговий граф) на повному наборі активів
# ===========================================================================

print("\n" + "=" * 70)
print("МЕТОД 1: Алгоритм 1 (пороговий граф, tau=0.9) - на ПОВНОМУ наборі 28 активів")
print("=" * 70)
algo1_star, algo1_comps = tc.algo1_reduce(corr, 0.9, all_assets)
print(f"|A|={n} -> |A*|={len(algo1_star)}: {algo1_star}")
print(f"К-сть компонент: {len(algo1_comps)}, найбільша: {max(len(c) for c in algo1_comps)}")


# ===========================================================================
# 2. HRP (Lopez de Prado, 2016) - повний алгоритм: tree clustering, quasi-diag, recursive bisection
# ===========================================================================
def get_quasi_diag(link, n_leaves):
    """Рекурсивний обхід дендрограми -> порядок листків (seriation)."""
    link = link.astype(int)

    def _recurse(node):
        if node < n_leaves:
            return [node]
        left, right = link[node - n_leaves, 0], link[node - n_leaves, 1]
        return _recurse(left) + _recurse(right)

    root = 2 * n_leaves - 2
    return _recurse(root)


def get_cluster_var(cov, items):
    sub = cov.loc[items, items]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return ivp @ sub.values @ ivp


def recursive_bisection(cov, sorted_items):
    w = pd.Series(1.0, index=sorted_items)
    clusters = [sorted_items]
    while clusters:
        clusters = [
            c[start:end] for c in clusters for start, end in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1
        ]
        clusters = [c for c in clusters if len(c) > 0]
        for i in range(0, len(clusters), 2):
            if i + 1 >= len(clusters):
                continue
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = get_cluster_var(cov, c0), get_cluster_var(cov, c1)
            alpha = 1 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1 - alpha
    return w


print("\n" + "=" * 70)
print("МЕТОД 2: Hierarchical Risk Parity (Lopez de Prado, 2016)")
print("=" * 70)
d = np.sqrt(0.5 * (1 - corr.values))
np.fill_diagonal(d, 0)
d_condensed = squareform(d, checks=False)
Z = linkage(d_condensed, method="single")
order = get_quasi_diag(Z, n)
sorted_assets = [all_assets[i] for i in order]

cov_lw = pd.DataFrame(LedoitWolf().fit(ret.values).covariance_, index=all_assets, columns=all_assets)
hrp_weights = recursive_bisection(cov_lw, sorted_assets)
print("HRP ваги (топ-10 за величиною):")
print(hrp_weights.sort_values(ascending=False).head(10))
print(f"Ефективна к-сть активів (1/sum(w^2)): {1/np.sum(hrp_weights.values**2):.2f} з {n}")

# ===========================================================================
# 3. MST (Mantegna, 1999) - мінімальне кістякове дерево + кластери через обрізання найдовших ребер
# ===========================================================================
print("\n" + "=" * 70)
print("МЕТОД 3: MST-фільтрація (Mantegna, 1999)")
print("=" * 70)
d_mst = np.sqrt(2 * (1 - corr.values))
np.fill_diagonal(d_mst, 0)
mst = minimum_spanning_tree(d_mst).toarray()
mst = mst + mst.T  # симетризація (csgraph повертає верхньотрикутну)
n_edges = np.sum(mst > 0) // 2
print(f"MST: {n_edges} ребер (очікувано n-1={n-1})")

# degree centrality - вузли-хаби
degree = np.sum(mst > 0, axis=1)
hub_order = np.argsort(-degree)
print("Топ-5 вузлів-хабів (найвищий degree в MST):")
for i in hub_order[:5]:
    print(f"  {all_assets[i]}: degree={degree[i]}")

# кластеризація через обрізання найдовших ребер MST (subdominant ultrametric,
# еквівалент single-linkage) - ріжемо до тієї ж кількості кластерів, що дав Алгоритм 1
target_k = len(algo1_comps)
edges = [(i, j, mst[i, j]) for i in range(n) for j in range(i + 1, n) if mst[i, j] > 0]
edges.sort(key=lambda e: -e[2])  # найдовші перші - ріжемо їх
# union-find для визначення компонент після видалення top (target_k-1) найдовших ребер
parent = list(range(n))


def find(x):
    while parent[x] != x:
        x = parent[x]
    return x


def union(x, y):
    parent[find(x)] = find(y)


edges_sorted_asc = sorted(edges, key=lambda e: e[2])
cut_edges = set((e[0], e[1]) for e in edges[: target_k - 1])  # top-(k-1) найдовших вирізаємо
for i, j, wgt in edges_sorted_asc:
    if (i, j) not in cut_edges:
        union(i, j)
mst_clusters = {}
for i in range(n):
    r = find(i)
    mst_clusters.setdefault(r, []).append(all_assets[i])
mst_clusters = list(mst_clusters.values())
print(
    f"\nMST-кластери після вирізання {target_k-1} найдовших ребер (щоб зрівняти к-сть кластерів з Алгоритмом 1={target_k}):"
)
for c in sorted(mst_clusters, key=len, reverse=True)[:10]:
    print(f"  {c}")


def choose_rep_mst(comp, corr):
    if len(comp) == 1:
        return comp[0]
    sub = corr.loc[comp, comp].abs().copy()
    np.fill_diagonal(sub.values, np.nan)
    return sub.mean(axis=1, skipna=True).idxmin()


mst_star = sorted(choose_rep_mst(c, corr) for c in mst_clusters)
print(f"MST-представники (для порівняння з A*): {mst_star}")

# ===========================================================================
# 4. Кількісне порівняння: mean/max |corr|, condition number, effective N
# ===========================================================================
print("\n" + "=" * 70)
print("ПІДСУМКОВЕ ПОРІВНЯННЯ")
print("=" * 70)


def diag_stats(items, label):
    sub = corr.loc[items, items].abs().values
    np.fill_diagonal(sub, np.nan)
    mean_c = np.nanmean(sub) if len(items) > 1 else 0.0
    max_c = np.nanmax(sub) if len(items) > 1 else 0.0
    cov_sub = cov_lw.loc[items, items].values
    cond = np.linalg.cond(cov_sub) if len(items) > 1 else 1.0
    print(
        f"{label:30s} |A*|={len(items):3d}  mean|corr|={mean_c:.4f}  max|corr|={max_c:.4f}  cond(Sigma_LW)={cond:10.2f}"
    )


diag_stats(all_assets, "Повний набір A (без редукції)")
diag_stats(algo1_star, "Алгоритм 1 (пороговий граф tau=0.9)")
diag_stats(mst_star, "MST-представники (та сама к-сть кластерів)")
print(
    f"{'HRP (ефективна к-сть активів)':30s} eff_N={1/np.sum(hrp_weights.values**2):.2f} (HRP не відкидає активи, а перерозподіляє ваги)"
)

print(
    """
ПРИМІТКА щодо умов порівняння:
- Алгоритм 1 і MST-представники дають ПІДМНОЖИНУ активів однакового розміру (|A*|),
  тому mean/max|corr| і cond(Sigma) порівнюються безпосередньо.
- HRP - принципово інший підхід: не відбирає підмножину, а розподіляє ваги між
  УСІМА активами через ієрархічну структуру. Тому для HRP наведено ефективну
  кількість активів (1/sum(w^2)) - показник концентрації/диверсифікації, не |A*|.
- Усі три методи використовують ОДНУ І ТУ САМУ Ledoit-Wolf-регуляризовану Sigma,
  щоб порівняння не залежало від різної обробки похибки оцінювання (Michaud).
"""
)
