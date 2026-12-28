# -*- coding: utf-8 -*-
"""Теоретична межа точності оцінки профілю (розд. 3.7.2) і її перевірка двома незалежними способами.
bayes(X) - умовне математичне сподівання профілю за наявними відповідями для ВІДОМОГО генератора анкет: жодна модель
не має меншої середньоквадратичної похибки. Запуск: python3 experiments/exp_hybrid_check.py > results/logs/exp_hybrid_check.log"""
import repo_paths  # noqa: F401
import numpy as np
from scipy.stats import norm, beta
import technology_core as tc

K = tc.K_QUESTIONS
W = list(tc.WILLINGNESS_IDX)
REV = list(tc.REVERSED_QUESTIONS)


def clip_mean(r, s=0.05):  # E[min(1, max(0, N(r, s^2)))]
    a, b = -r / s, (1 - r) / s
    return r * (norm.cdf(b) - norm.cdf(a)) + s * (norm.pdf(a) - norm.pdf(b)) + norm.sf(b)


def loglik(X, w, c, sd):  # логарифм правдоподібності (анкети x точки); 0 і 1 - обрізані значення
    L = np.zeros((len(X), len(w)))
    for j in range(K):
        m = 1 - c if j in REV else (w if j in W else c)
        v = X[:, j]
        s = sd[j]
        lo, hi = v == 0, v == 1
        mid = (v > 0) & (v < 1)
        if lo.any():
            L[lo] += norm.logcdf(-m / s)
        if hi.any():
            L[hi] += norm.logsf((1 - m) / s)
        L[mid] += -0.5 * ((v[mid, None] - m[None]) / s) ** 2
    return L


def bayes(X, gen="mult", g=60):
    if gen == "mult":  # два чинники (w, c) ~ Beta(2,2), сітка g x g
        t = (np.arange(g) + 0.5) / g
        w, c = [a.ravel() for a in np.meshgrid(t, t)]
        L = loglik(X, w, c, np.full(K, 0.12)) + np.log(beta.pdf(w, 2, 2) * beta.pdf(c, 2, 2))
        E = clip_mean(w * (0.3 + 0.7 * c))
    else:  # один чинник: адитивна модель анкет
        w = (np.arange(400) + 0.5) / 400
        sd = np.full(K, 0.12)
        sd[8] = 0.15
        L = loglik(X, w, w, sd) + np.log(beta.pdf(w, 2, 2))
        E = clip_mean(w)
    P = np.exp(L - L.max(1, keepdims=True))
    return P @ E / P.sum(1)


if __name__ == "__main__":
    r2 = lambda y, p: 1 - np.mean((y - p) ** 2) / y.var()
    rng = np.random.default_rng(500)
    V, C = tc._make_synthetic_dataset(rng, 1500)
    # незалежний спосіб: 400 000 пар (w, c) і профілів, породжених самим описом генератора, зважених правдоподібністю
    n = 400000
    w, c = rng.beta(2, 2, n), rng.beta(2, 2, n)
    Cs = np.clip(w * (0.3 + 0.7 * c) + rng.normal(0, 0.05, n), 0, 1)
    for x in (0.0, 0.25, 0.5, 0.75):
        X = np.where(rng.random(V.shape) < x, -1, V)
        a, b = bayes(X), bayes(X, g=200)
        mc = np.empty(300)
        for i in range(0, 300, 20):
            L = loglik(X[i : i + 20], w, c, np.full(K, 0.12))
            P = np.exp(L - L.max(1, keepdims=True))
            mc[i : i + 20] = P @ Cs / P.sum(1)
        print(
            f"пропуски {x:.0%}: R2 сітка 60x60 {r2(C, a):.4f}, сітка 200x200 {r2(C, b):.4f}, найбільша різниця прогнозів {np.abs(a-b).max():.1e}; "
            f"300 анкет: сітка {r2(C[:300], b[:300]):.4f}, Монте-Карло {r2(C[:300], mc):.4f}, середня |різниця| {np.abs(mc-b[:300]).mean():.1e}; зміщення сітки {np.mean(C-b):+.4f}",
            flush=True,
        )
