# -*- coding: utf-8 -*-
"""
Числова оцінка похибки при заміні повної множини активів A (28) на редуковану
A*, отриману Алгоритмом 1 (розд. 3.2, Таблиця 3.1а).

Порівнюємо w*(R) розв'язану на повній множині A (28 активів, з тими самими
класовими обмеженнями C(R)) проти w*(R) на A* (обчисленої тут окремо), вкладеної назад
у 28-вимірний простір (нулі на виключених активах).
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import technology_core as tc
from working_set import CLASS_OF

np.set_printoptions(precision=4, suppress=True)

equity_all, bonds_all, crypto_all, anchor_all = tc.EQUITY_ALL, tc.BONDS_ALL, tc.CRYPTO_ALL, tc.ANCHOR_ALL
all_assets = tc.ALL_ASSETS
ret = tc.load_returns().dropna()
n_full = len(all_assets)
print(f"Повна множина A: {n_full} активів, {len(ret)} повних спостережень")

corr_full = ret.corr()
Sigma_full = LedoitWolf().fit(ret.values).covariance_
mu_full = ret.mean().values
lam = 0.5


TAU = 0.9
equity_star, eq_comps = tc.algo1_reduce(corr_full, TAU, equity_all)
bonds_star, bd_comps = tc.algo1_reduce(corr_full, TAU, bonds_all)
crypto_star, _ = tc.algo1_reduce(corr_full, TAU, crypto_all)
anchor_star, _ = tc.algo1_reduce(corr_full, TAU, anchor_all)
A_star = sorted(equity_star + bonds_star + crypto_star + anchor_star)
n_star = len(A_star)
print(f"A* ({n_star} активів): {A_star}")


def J(w, Sigma, mu):
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    return 0.5 * w @ Q @ w + c @ w


print("\n" + "=" * 78)
print("Порівняння w*(R) на повній A (28) проти w*(R) на A* (обчисленої тут окремо), вкладеної в 28-вим. простір")
print("=" * 78)

idx_of_full = {a: i for i, a in enumerate(all_assets)}
Sigma_star_df = pd.DataFrame(Sigma_full, index=all_assets, columns=all_assets).loc[A_star, A_star]
mu_star = pd.Series(mu_full, index=all_assets).loc[A_star].values

rows = []
for R in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
    w_full, res_full = tc.solve_technology(R, Sigma_full, mu_full, all_assets, CLASS_OF, lam)
    w_star, res_star = tc.solve_technology(R, Sigma_star_df.values, mu_star, A_star, CLASS_OF, lam)

    # вкладаємо w_star у 28-вимірний простір (нулі на виключених активах)
    w_star_embedded = np.zeros(n_full)
    for a, w in zip(A_star, w_star):
        w_star_embedded[idx_of_full[a]] = w

    diff_norm = np.linalg.norm(w_full - w_star_embedded)
    J_full = J(w_full, Sigma_full, mu_full)
    J_embedded = J(w_star_embedded, Sigma_full, mu_full)
    gap = J_embedded - J_full  # >= 0, бо w_full - оптимум на повній множині

    rows.append(
        dict(
            R=R,
            diff_norm=diff_norm,
            J_full=J_full,
            J_embedded=J_embedded,
            gap=gap,
            feasible_full=res_full.success,
            feasible_star=res_star.success,
        )
    )

df = pd.DataFrame(rows)
print(df.to_string(index=False))

print("\n--- Деталі при R=0.5 ---")
w_full05, _ = tc.solve_technology(0.5, Sigma_full, mu_full, all_assets, CLASS_OF, lam)
print("Топ-5 ваг w*(A), R=0.5:")
top5 = sorted(zip(all_assets, w_full05), key=lambda x: -x[1])[:5]
for a, w in top5:
    marker = " (є в A*)" if a in A_star else " (НЕМАЄ в A* - виключений Алгоритмом 1)"
    print(f"  {a}: {w:.4f}{marker}")

# ---------------------------------------------------------------------------
# Структура найбільшої компоненти порогового графа
# ---------------------------------------------------------------------------
print("\n--- Довідково: структура компонент (для якісної оцінки за tau) ---")
all_comps = eq_comps + bd_comps
biggest = max(all_comps, key=len)
print(f"Найбільша компонента ({len(biggest)} активів): {biggest}")
sub = corr_full.loc[biggest, biggest].abs()
np.fill_diagonal(sub.values, np.nan)
print(
    f"Мін./сер./макс. |corr| всередині найбільшої компоненти: "
    f"{np.nanmin(sub.values):.3f} / {np.nanmean(sub.values):.3f} / {np.nanmax(sub.values):.3f} "
    f"(поріг tau={TAU})"
)
