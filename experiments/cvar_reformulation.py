# -*- coding: utf-8 -*-
"""CVaR-переформулювання з розд. 1.2 (Рокафеллар-Урясєв, β=0.95) - LP замість
mean-variance J(w), ті самі обмеження Omega(R) (розд. 2.3-2.4).
Порівнює склад CVaR-портфеля з w*(R) для кількох значень R на тій самій
множині A* з 11 активів (розд. 3.3, 3.9)."""
from repo_paths import FIGURES
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

import technology_core as tc

BETA = 0.95
A_STAR = ["BTC-USD", "EEM", "ETH-USD", "EWJ", "TLT", "VNQ", "XLE", "XLP", "XLU", "ovdp_fx", "ovdp_uah"]
CLASS_OF = {
    "EEM": "equity",
    "EWJ": "equity",
    "VNQ": "equity",
    "XLE": "equity",
    "XLP": "equity",
    "XLU": "equity",
    "TLT": "bonds",
    "BTC-USD": "crypto",
    "ETH-USD": "crypto",
    "ovdp_fx": "anchor",
    "ovdp_uah": "anchor",
}
assert set(CLASS_OF) == set(A_STAR) and len(A_STAR) == 11


def build_cvar_lp(R, returns):
    """returns: DataFrame (T x n*) місячних дохідностей активів A_STAR.
    Змінні: x = (w_1..w_n, zeta, u_1..u_T). Повертає (c, A_ub, b_ub, A_eq, b_eq, bounds)."""
    n = len(A_STAR)
    T = len(returns)
    n_vars = n + 1 + T  # w, zeta, u

    c = np.zeros(n_vars)
    c[n] = 1.0  # zeta
    c[n + 1 :] = 1.0 / ((1 - BETA) * T)  # u_t

    A_ub_rows, b_ub = [], []

    # u_t >= -r_t^T w - zeta  <=>  -r_t^T w - zeta - u_t <= 0
    R_mat = returns[A_STAR].values  # (T, n)
    for t in range(T):
        row = np.zeros(n_vars)
        row[:n] = -R_mat[t]
        row[n] = -1.0
        row[n + 1 + t] = -1.0
        A_ub_rows.append(row)
        b_ub.append(0.0)

    bounds_cls = tc.bounds_at(R)
    wmax = tc.max_weight(R)
    for cls in tc.CLASSES:
        lo, hi = bounds_cls[cls]
        ind = np.array([1.0 if CLASS_OF[a] == cls else 0.0 for a in A_STAR])
        if ind.sum() == 0:
            continue
        row_hi = np.zeros(n_vars)
        row_hi[:n] = ind
        A_ub_rows.append(row_hi)
        b_ub.append(hi)
        row_lo = np.zeros(n_vars)
        row_lo[:n] = -ind
        A_ub_rows.append(row_lo)
        b_ub.append(-lo)

    A_eq = np.zeros((1, n_vars))
    A_eq[0, :n] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, wmax)] * n + [(None, None)] + [(0.0, None)] * T

    return c, np.array(A_ub_rows), np.array(b_ub), A_eq, b_eq, bounds, n_vars


def solve_cvar(R, returns):
    c, A_ub, b_ub, A_eq, b_eq, bounds, n_vars = build_cvar_lp(R, returns)
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    dt = time.perf_counter() - t0
    n = len(A_STAR)
    w = res.x[:n]
    return w, res, dt, n_vars


def empirical_cvar(w, returns, beta=BETA):
    """Емпіричний CVaR_beta портфеля з вагами w: середнє (1-beta)*T найбільших втрат, де останню
    враховано з дробовою вагою (T=96: чотири найбільші втрати і 0,8 п'ятої, сума поділена на 4,8).
    Збігається з цільовою функцією лінійної програми в точці w, мінімізованою за zeta й u."""
    losses = np.sort(-returns[A_STAR].values @ w)[::-1]
    m = (1 - beta) * len(losses)
    return float(losses @ np.clip(m - np.arange(len(losses)), 0, 1) / m)


def main():
    ret = tc.load_returns()
    # tc.load_returns() повертає усі ALL_ASSETS; відфільтруємо наші 11 й приберемо NaN-рядки
    ret = ret[A_STAR].dropna()
    Sigma, mu = tc.fit_sigma_mu(ret, A_STAR)

    print("=" * 90)
    print(
        f"CVaR-переформулювання (β={BETA}) vs mean-variance на A*={len(A_STAR)} активах, " f"T={len(ret)} спостережень"
    )
    print("=" * 90)

    Rs = (0.0, 0.2, 0.5, 0.8, 1.0)
    W_mv, W_cvar = [], []
    for R in Rs:
        w_mv, _ = tc.solve_technology(R, Sigma, mu, A_STAR, CLASS_OF)
        w_cvar, res, dt, n_vars = solve_cvar(R, ret)
        W_mv.append(w_mv)
        W_cvar.append(w_cvar)

        l1_diff = float(np.sum(np.abs(w_mv - w_cvar)))
        cvar_of_mv = empirical_cvar(w_mv, ret)
        cvar_of_cvar = empirical_cvar(w_cvar, ret)
        assert abs(cvar_of_cvar - res.fun) < 1e-9, "емпіричний CVaR не збігається з оптимумом лінійної програми"
        print(
            f"\n--- R={R:.2f} (n_vars CVaR-LP = {n_vars}, час розв'язання = {dt*1000:.2f} мс, "
            f"статус={'успіх' if res.success else 'НЕ збіглося: ' + res.message}; "
            f"|CVaR - res.fun| = {abs(cvar_of_cvar - res.fun):.1e}) ---"
        )
        print(f"{'Актив':10s} {'MV w*(R)':>10s} {'CVaR w':>10s}")
        for i, a in enumerate(A_STAR):
            if w_mv[i] > 1e-4 or w_cvar[i] > 1e-4:
                print(f"{a:10s} {w_mv[i]*100:9.2f}% {w_cvar[i]*100:9.2f}%")
        print(f"L1-відстань між векторами ваг: {l1_diff:.4f}")
        print(
            f"Емпіричний CVaR_0.95 (місячна втрата): MV-портфель={cvar_of_mv*100:.2f}%, "
            f"CVaR-портфель={cvar_of_cvar*100:.2f}% "
            f"(покращення {100*(cvar_of_mv-cvar_of_cvar)/abs(cvar_of_mv):.1f}%)"
        )

    W_mv = np.array(W_mv)  # (len(Rs), n)
    W_cvar = np.array(W_cvar)
    n = len(A_STAR)
    colors = plt.cm.tab20(np.linspace(0, 1, n))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, W, title in ((axes[0], W_mv, "Mean-variance $w^*(R)$"), (axes[1], W_cvar, "CVaR $w$")):
        bottom = np.zeros(len(Rs))
        for i, a in enumerate(A_STAR):
            ax.bar([str(r) for r in Rs], W[:, i], bottom=bottom, color=colors[i], label=a)
            bottom += W[:, i]
        ax.set_title(title)
        ax.set_xlabel("$R$")
    axes[0].set_ylabel("Частка в портфелі")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.suptitle("Склад портфеля: mean-variance vs CVaR-мінімізація (A*=11, T=96)")
    fig.tight_layout()
    out_path = FIGURES / "fig_cvar_vs_mv_weights.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nЗбережено: {out_path.name}")


if __name__ == "__main__":
    main()
