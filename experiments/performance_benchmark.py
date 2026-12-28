# -*- coding: utf-8 -*-
"""Два заміри часу: (а) Алгоритм 1 vs |A| - перевірка оцінки O(n^2);
(б) розв'язання QP w*(R) vs n*=|A*|. Час прогнозу моделі M вимірює exp_online_timing.py."""
from repo_paths import FIGURES
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import technology_core as tc

rng = np.random.default_rng(7)


def make_synthetic_corr(n, rng):
    """Синтетична, але коректна (symmetric PSD->корекція до коректної кореляційної)
    матриця кореляцій розміру n x n - для чистого вимірювання часу Алгоритму 1
    незалежно від конкретного реального набору активів."""
    X = rng.normal(size=(max(n, 2) + 5, n))
    corr = np.corrcoef(X, rowvar=False)
    assets = [f"A{i}" for i in range(n)]
    return pd.DataFrame(corr, index=assets, columns=assets), assets


# ---------------------------------------------------------------------------
# (а) Алгоритм 1: час виконання vs |A|
# ---------------------------------------------------------------------------
print("=" * 78)
print("(а) Алгоритм 1 (редукція активів): час виконання залежно від |A|")
print("=" * 78)
sizes_algo1 = [10, 20, 28, 50, 100, 200, 400, 800]
times_algo1 = []
for n in sizes_algo1:
    corr, assets = make_synthetic_corr(n, rng)
    reps = 5
    block_times = []
    for _block in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            tc.algo1_reduce(corr, 0.9, assets)
        block_times.append((time.perf_counter() - t0) / reps)
    dt = float(np.median(block_times))
    times_algo1.append(dt)
    print(f"  n={n:4d}  t={dt*1000:8.3f} мс (медіана за 3 блоками)")

# Перевірка показника степеневого закону t ~ n^p через лог-лог регресію
logs_n = np.log(sizes_algo1)
logs_t = np.log(times_algo1)
p, logC = np.polyfit(logs_n, logs_t, 1)
print(f"\n  Оцінений показник степеня (лог-лог регресія): p={p:.2f} " f"(очікування для O(n^2): p≈2.0)")

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.loglog(sizes_algo1, np.array(times_algo1) * 1000, "o", markersize=7, label="Вимірювання (медіана за 3 блоками)")
n_fit = np.array(sizes_algo1, dtype=float)
t_fit = np.exp(logC) * n_fit**p * 1000
ax.loglog(n_fit, t_fit, "--", linewidth=1.5, label=f"Степенева регресія: $t\\propto n^{{{p:.2f}}}$")
ax.set_xlabel("Кількість активів $n=|A|$ (лог. шкала)")
ax.set_ylabel("Час виконання Алгоритму 1, мс (лог. шкала)")
ax.set_title("Емпірична перевірка складності Алгоритму 1: $O(n^2)$")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
out_path = FIGURES / "fig_algo1_complexity_loglog.png"
fig.savefig(out_path, dpi=150)
print(f"\nЗбережено: {out_path.name}")

# ---------------------------------------------------------------------------
# (б) Розв'язання QP w*(R): час виконання vs n*=|A*|
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("(б) Розв'язання персоналізованої QP-задачі w*(R): час залежно від n*")
print("=" * 78)
# n* < 8 не розглядається: один анкерний актив (вага <= 0,30) не досягає нижньої межі
# класу 0,35 за R=0,5, тому допустима множина порожня
sizes_qp = [9, 11, 15, 20, 28]
times_qp = []
N_INSTANCES = 5
for n in sizes_qp:
    assets = [f"A{i}" for i in range(n)]
    cls_cycle = ["equity", "bonds", "crypto", "anchor"]
    class_of = {a: cls_cycle[i % 4] for i, a in enumerate(assets)}
    dts = []
    for inst in range(N_INSTANCES):
        X = rng.normal(0, 0.05, size=(60, n))
        Sigma = np.cov(X, rowvar=False) + 1e-4 * np.eye(n)
        mu = rng.normal(0.005, 0.01, size=n)
        _, res = tc.solve_technology(0.5, Sigma, mu, assets, class_of)  # прогрів
        assert res.success, res.message
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            tc.solve_technology(0.5, Sigma, mu, assets, class_of)
        dts.append((time.perf_counter() - t0) / reps)
    dt = float(np.median(dts))
    times_qp.append(dt)
    print(f"  n*={n:3d}  t={dt*1000:8.3f} мс (медіана за {N_INSTANCES} випадковими екземплярами)")
