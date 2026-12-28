# -*- coding: utf-8 -*-
"""
Розд. 3.3: склад A*, найменше власне значення й обумовленість вибіркової
коваріаційної матриці до і після Алгоритму 1.
"""
import repo_paths  # noqa: F401
import numpy as np

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------------------
# 1. Дані та класи активів
# ---------------------------------------------------------------------------
equity_all, bonds_all, crypto_all, anchor_all = tc.EQUITY_ALL, tc.BONDS_ALL, tc.CRYPTO_ALL, tc.ANCHOR_ALL
excluded_commodities = ["GLD", "SLV", "USO", "DBC"]  # немає окремого класу в C(R)

print("=" * 70)
print("КРОК 1: класи активів")
print("=" * 70)
print(f"equity ({len(equity_all)}):", equity_all)
print(f"bonds  ({len(bonds_all)}):", bonds_all)
print(f"crypto ({len(crypto_all)}):", crypto_all)
print(f"anchor ({len(anchor_all)}):", anchor_all)
print(f"Виключено (немає класу в C(R)): {excluded_commodities}")

all_assets = equity_all + bonds_all + crypto_all + anchor_all
ret = tc.load_returns()
Sigma_full_df = ret.cov(min_periods=12)
print(f"\nПропуски по активах (к-сть NaN): {ret.isna().sum()[ret.isna().sum() > 0].to_dict()}")

# ---------------------------------------------------------------------------
# 2. Алгоритм 1: редукція надлишкових активів
# ---------------------------------------------------------------------------
corr_full = ret.corr(min_periods=12)


print("\n" + "=" * 70)
print("КРОК 2: Алгоритм 1 (A -> A*), tau=0.9, окремо для equity і bonds")
print("=" * 70)

equity_star, equity_comps = tc.algo1_reduce(corr_full, 0.9, equity_all)
print(f"equity: {len(equity_all)} -> {len(equity_star)}  A*_equity = {equity_star}")

bonds_star, bonds_comps = tc.algo1_reduce(corr_full, 0.9, bonds_all)
print(f"bonds : {len(bonds_all)} -> {len(bonds_star)}  A*_bonds  = {bonds_star}")

crypto_star, _ = tc.algo1_reduce(corr_full, 0.9, crypto_all)
print(f"crypto: {len(crypto_all)} -> {len(crypto_star)}  A*_crypto = {crypto_star}")

anchor_star, _ = tc.algo1_reduce(corr_full, 0.9, anchor_all)
print(f"anchor: {len(anchor_all)} -> {len(anchor_star)}  A*_anchor = {anchor_star}")

A_star = sorted(equity_star + bonds_star + crypto_star + anchor_star)
n_star = len(A_star)
print(f"\nПовне A* ({n_star} активів): {A_star}")

# ---------------------------------------------------------------------------
# 3. lambda_min(Sigma) до/після Алгоритму 1
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("КРОК 3: lambda_min(Sigma) до/після Алгоритму 1")
print("=" * 70)


def lambda_min(cov_df, assets):
    sub = cov_df.loc[assets, assets].values
    eigvals = np.linalg.eigvalsh(sub)
    return eigvals.min(), np.linalg.cond(sub)


lmin_before, cond_before = lambda_min(Sigma_full_df, all_assets)
lmin_after, cond_after = lambda_min(Sigma_full_df, A_star)
print(
    f"lambda_min(Sigma) на повному A  ({len(all_assets)} активів): {lmin_before:.6e}  (число обумовленості: {cond_before:.2f})"
)
print(
    f"lambda_min(Sigma) на A*         ({n_star} активів)         : {lmin_after:.6e}  (число обумовленості: {cond_after:.2f})"
)
print(f"Покращення lambda_min: {'ТАК' if lmin_after > lmin_before else 'НІ'} ({lmin_after/lmin_before:.2f}x)")
