# -*- coding: utf-8 -*-
"""
Чутливість до λ на реальних даних, множина A* (доповнення до обґрунтування
A=2λ/(1-λ)=2, розд. 2.4).
Той самий out-of-sample train/test поділ, що й у practical_backtest.py:
для кожного lambda з сітки рахуємо w*(R) на train, оцінюємо out-of-sample
відношення дохідність/волатильність на test, дивимось яке lambda емпірично найкраще для кожного R.
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

ret_full = tc.load_returns()


T_total = len(ret_full)
split = int(T_total * 0.6)
train, test = ret_full.iloc[:split], ret_full.iloc[split:]

A_star, class_of = tc.build_A_star(train)

test_star = test[A_star].dropna()
assert len(test_star) == len(test)

Sigma_train, mu_train = tc.fit_sigma_mu(train, A_star)


print("=" * 78)
print("Калібрування lambda: відношення дохідність/волатильність поза вибіркою на сітці lambda для кожного R")
print("=" * 78)

lambda_grid = np.round(np.arange(0.1, 0.95, 0.1), 2)
results = {}
for R in [0.2, 0.5, 0.8]:
    rows = []
    for lam in lambda_grid:
        w = tc.solve_technology(R, Sigma_train, mu_train, A_star, class_of, lam)[0]
        s = tc.perf_stats(w, test_star)
        rows.append(dict(lam=lam, ret_vol=s["ret_vol"], vol=s["ann_vol"], max_dd=s["max_drawdown"]))
    dfR = pd.DataFrame(rows)
    results[R] = dfR
    best = dfR.loc[dfR["ret_vol"].idxmax()]
    print(f"\n--- R={R} ---")
    print(dfR.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f">>> Найкраще out-of-sample lambda за відношенням дохідність/волатильність: {best['lam']:.2f} (дохідність/волатильність={best['ret_vol']:.4f})"
    )

print("\n" + "=" * 78)
print("Довідково: lambda=0.5 (A=2, класична конвенція) - фактичний ранг за дохідністю/волатильністю серед сітки:")
for R in [0.2, 0.5, 0.8]:
    dfR = results[R].sort_values("ret_vol", ascending=False).reset_index(drop=True)
    rank = dfR.index[np.isclose(dfR["lam"], 0.5)][0] + 1
    print(
        f"  R={R}: lambda=0.5 займає {rank}-те місце з {len(dfR)} за відношенням дохідність/волатильність поза вибіркою"
    )
