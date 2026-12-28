# -*- coding: utf-8 -*-
"""Вибір варіанта моделі профілю (розд. 3.7.2): варіанти випадкового лісу, лінійні моделі з тими самими ознаками
та теоретична межа точності (байєсівська оцінка за відомим генератором).
python3 experiments/exp_rf_improve.py dev > results/logs/exp_rf_improve_dev.log   (вибір варіантів, генерації 300..303)
python3 experiments/exp_rf_improve.py test > results/logs/exp_rf_improve_test.log  (порівняння, генерації 400..419)"""
import repo_paths  # noqa: F401
import sys
import time
import numpy as np
from scipy.stats import norm, beta
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
import technology_core as tc

K = tc.K_QUESTIONS
W = list(tc.WILLINGNESS_IDX)
C_ = list(tc.CAPACITY_IDX)
REV = list(tc.REVERSED_QUESTIONS)
RATES = (0.0, 0.25, 0.5, 0.75)


def plain(X):
    return X


def fac(X):
    """ознаки: відповіді (пропуск = -1), середні за групами готовність/спроможність, їх добуток, кількості відповідей"""
    O = X >= 0
    Z = X.copy()
    Z[:, REV] = np.where(O[:, REV], 1 - X[:, REV], -1)
    cols = []
    mn = []
    for g in (W, C_):
        n = O[:, g].sum(1)
        m = (np.where(O[:, g], Z[:, g], 0).sum(1) + 1.0) / (n + 2)  # згладжене до 0.5
        cols += [m, n]
        mn.append(m)
    return np.column_stack([X] + cols + [mn[0] * mn[1]])


def bayes(X, g=60):
    """E[C | наявні відповіді] за відомим генератором: верхня межа точності будь-якої моделі"""
    t = (np.arange(g) + 0.5) / g
    w, c = [a.ravel() for a in np.meshgrid(t, t)]
    lp = np.log(beta.pdf(w, 2, 2) * beta.pdf(c, 2, 2))
    L = np.tile(lp, (len(X), 1))
    for j in range(K):
        m = w if j in W else (1 - c if j in REV else c)
        v = X[:, j]
        for sel, f in ((v == 0, lambda: norm.logcdf((0 - m) / 0.12)), (v == 1, lambda: norm.logsf((1 - m) / 0.12))):
            if sel.any():
                L[sel] += f()
        mid = (v > 0) & (v < 1)
        L[mid] += -0.5 * ((v[mid, None] - m[None]) / 0.12) ** 2
    L -= L.max(1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(1, keepdims=True)
    r = w * (0.3 + 0.7 * c)
    s = 0.05
    a, b = -r / s, (1 - r) / s  # очікування обрізаної нормальної величини
    Er = r * (norm.cdf(b) - norm.cdf(a)) + s * (norm.pdf(a) - norm.pdf(b)) + norm.sf(b)
    return P @ Er


RF = lambda **kw: (
    lambda s: RandomForestRegressor(n_jobs=-1, random_state=s, **{"n_estimators": 300, "min_samples_leaf": 3, **kw})
)
MODELS = {  # назва: (ознаки, модель)
    "rf_base": (plain, RF()),
    "rf_leaf10": (plain, RF(min_samples_leaf=10)),
    "rf_mf4": (plain, RF(max_features=4)),
    "rf_leaf10_mf4": (plain, RF(max_features=4, min_samples_leaf=10)),
    "rf_fac": (fac, RF(min_samples_leaf=10)),
    "rf_fac_mf5": (fac, RF(min_samples_leaf=10, max_features=5)),
    "extra_fac": (fac, lambda s: ExtraTreesRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=s)),
    "lin_fac": (fac, lambda s: LinearRegression()),
}


def run(seed, names):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 4500)
    tr, te = np.split(np.arange(4500), [3000])
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng, reps=5, uniform_reps=5)
    Xs = {r: np.where(rng.random((1500, K)) < r, -1, V[te]) for r in RATES}
    y = C[te]
    r2 = lambda p: 1 - np.mean((y - np.clip(p, 0, 1)) ** 2) / y.var()
    out = {"bayes": [r2(bayes(Xs[r])) for r in RATES]}
    preds = {}
    for n in names:
        f, mk = MODELS[n]
        m = mk(seed).fit(f(Ve), Ce)
        preds[n] = {r: m.predict(f(Xs[r])) for r in RATES}
        out[n] = [r2(preds[n][r]) for r in RATES]
    # гібрид: лінійна модель на факторних ознаках + ліс на її залишках
    lm = LinearRegression().fit(fac(Ve), Ce)
    res = RF(min_samples_leaf=20, max_features=5)(seed).fit(fac(Ve), Ce - lm.predict(fac(Ve)))
    out["rf_hybrid"] = [r2(lm.predict(fac(Xs[r])) + res.predict(fac(Xs[r]))) for r in RATES]
    return out


dev = sys.argv[1] == "dev"
seeds = range(300, 304) if dev else range(400, 420)
RR = []
for s in seeds:
    t = time.time()
    RR.append(run(s, list(MODELS)))
    print(s, f"{time.time()-t:.0f} c", file=sys.stderr, flush=True)
print(f"генерацій: {len(RR)}; R2 за частки пропусків " + ", ".join(f"{r:.0%}" for r in RATES))
for n in RR[0]:
    M = np.array([r[n] for r in RR])
    print(f"{n:14s}" + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(M.mean(0), M.std(0, ddof=1))))
