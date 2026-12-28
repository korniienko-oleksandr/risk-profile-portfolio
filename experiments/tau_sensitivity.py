# -*- coding: utf-8 -*-
"""
Чутливість Алгоритму 1 до вибору порогу tau: як змінюються |A*| і відносний
розрив цільової функції при tau в {0.80, 0.85, 0.90, 0.95} (Таблиця 3.1б).
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import technology_core as tc
from working_set import CLASS_OF

np.set_printoptions(precision=4, suppress=True)

all_assets = tc.ALL_ASSETS
ret = tc.load_returns().dropna()
n_full = len(all_assets)
Sigma_full = LedoitWolf().fit(ret.values).covariance_
mu_full = ret.mean().values
lam = 0.5


def J(w, Sigma, mu):
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    return 0.5 * w @ Q @ w + c @ w


idx_full = {a: i for i, a in enumerate(all_assets)}
rows = []
for tau in [0.80, 0.85, 0.90, 0.95]:
    A_star, _ = tc.build_A_star(ret, tau)
    Sigma_star = pd.DataFrame(Sigma_full, index=all_assets, columns=all_assets).loc[A_star, A_star].values
    mu_star = pd.Series(mu_full, index=all_assets).loc[A_star].values

    gaps = []
    for R in [0.2, 0.5, 0.8]:
        w_full = tc.solve_technology(R, Sigma_full, mu_full, all_assets, CLASS_OF, lam)[0]
        w_star = tc.solve_technology(R, Sigma_star, mu_star, A_star, CLASS_OF, lam)[0]
        w_emb = np.zeros(n_full)
        for a, w in zip(A_star, w_star):
            w_emb[idx_full[a]] = w
        J_full = J(w_full, Sigma_full, mu_full)
        J_emb = J(w_emb, Sigma_full, mu_full)
        gaps.append((J_emb - J_full) / abs(J_full) * 100)

    rows.append(
        dict(
            tau=tau,
            n_star=len(A_star),
            qqq_included=("QQQ" in A_star),
            gap_R02=gaps[0],
            gap_R05=gaps[1],
            gap_R08=gaps[2],
        )
    )

df = pd.DataFrame(rows)
print("=" * 90)
print("Чутливість Алгоритму 1 до порогу tau: |A*|, чи включено QQQ, розрив цільової функції (%)")
print("=" * 90)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
