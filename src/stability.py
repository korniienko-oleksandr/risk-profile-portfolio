# -*- coding: utf-8 -*-
"""Межа відхилення рекомендації (розд. 2.4.5, 2.4.6) для прототипу.

calibrate_by_k    - радіуси q_k для наперед заданої кількості відповідей k = 1..12;
stop_step         - правило зупинки: після третьої відповіді опитування завершують, щойно
                    попередня межа delta не перевищує заданої цілі;
calibrate_by_rule - радіус q для цього правила: калібрувальні анкети скорочено за тим самим правилом;
recommendation    - ваги w*(R), межі delta і tau, діапазон кожної ваги на інтервалі профілю."""
import numpy as np
import technology_core as tc


def conformal_quantile(err, alpha):
    m = len(err)
    r = int(np.ceil((m + 1) * (1 - alpha)))
    return float("inf") if r > m else float(np.sort(err)[r - 1])


def calibrate_by_k(model, alpha=0.10, m=1500, seed=2026):
    """Калібрувальні анкети заповнюються за тим самим правилом, що й у користувача."""
    V, C = tc._make_synthetic_dataset(np.random.default_rng(seed), m)
    order = model.order_
    X = -np.ones_like(V)
    q = {}
    for k in range(1, tc.K_QUESTIONS + 1):
        X[:, order[k - 1]] = V[:, order[k - 1]]
        q[k] = conformal_quantile(np.abs(np.clip(model.predict(X), 0, 1) - C), alpha)
    return q


TARGET, K_MIN = 0.11, 3  # ціль для межі delta і найменша кількість відповідей


def stop_step(path, qk, k, R_hat):
    """True, якщо після k-ї відповіді з прогнозом R_hat опитування слід завершити."""
    return k == tc.K_QUESTIONS or (k >= K_MIN and recommendation(path, R_hat, qk[k])["delta"] <= TARGET)


def calibrate_by_rule(model, path, qk, alpha=0.10, m=1500, seed=2027):
    """qk обчислено на іншій вибірці (calibrate_by_k), тому правило не залежить від цих анкет."""
    V, C = tc._make_synthetic_dataset(np.random.default_rng(seed), m)
    order = model.order_
    X = -np.ones_like(V)
    err = np.full(m, np.nan)
    length = np.zeros(m, int)
    for k in range(1, tc.K_QUESTIONS + 1):
        X[:, order[k - 1]] = V[:, order[k - 1]]
        p = np.clip(model.predict(X), 0, 1)
        for i in np.where(length == 0)[0]:
            if stop_step(path, qk, k, p[i]):
                err[i], length[i] = abs(p[i] - C[i]), k
    return conformal_quantile(err, alpha), length


def w_at(path, R):
    for p in path:
        if R <= p.hi:
            return p.a + p.b * R
    return path[-1].a + path[-1].b * R


def recommendation(path, R, q):
    w0 = w_at(path, R)
    lo, hi = max(0.0, R - q), min(1.0, R + q)
    T = [lo, hi] + [p.hi for p in path[:-1] if lo < p.hi < hi]
    W = np.array([w_at(path, t) for t in T] + [w0])
    D = W - w0
    return dict(
        w=w0,
        lo=lo,
        hi=hi,
        delta=float(np.linalg.norm(D, axis=1).max()),
        tau=float(0.5 * np.abs(D).sum(1).max()),
        wmin=W.min(0),
        wmax=W.max(0),
    )
