# -*- coding: utf-8 -*-
"""Розд. 3.7.2: випадковий ліс на самих відповідях із добраним max_features=4 (вибір - exp_rf_improve.py, генерації 300..303).
Ті самі генерації 200..299 (адитивна модель - 200..249), навчальні й перевірні анкети та пропуски, що в exp_repeat_linear.py;
збіг перевіряється повторним обчисленням R2 лінійної моделі з індикаторами. Запуск: python3 experiments/exp_rf_tuned.py > results/logs/exp_rf_tuned.log"""
from repo_paths import LOGS
import sys
import json
import time
import numpy as np
from scipy.stats import t as student
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import technology_core as tc

K = tc.K_QUESTIONS
RATES = (0.0, 0.1, 0.25, 0.5, 0.75)
OLD = json.load(open(LOGS / "exp_repeat_linear.json"))


def gen_add(rng, N):
    r = rng.beta(2, 2, N)
    V = np.clip(r[:, None] + rng.normal(0, 0.12, (N, K)), 0, 1)
    V[:, 3] = np.clip(1 - r + rng.normal(0, 0.12, N), 0, 1)
    V[:, 8] = np.clip(1 - r + rng.normal(0, 0.15, N), 0, 1)
    return V, np.clip(r + rng.normal(0, 0.05, N), 0, 1)


GEN = {"mult": tc._make_synthetic_dataset, "add": gen_add}
r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / y.var())
quant = lambda s, a=0.1: float(np.sort(s)[int(np.ceil((len(s) + 1) * (1 - a))) - 1])
ind = lambda X: np.hstack([np.where(X < 0, 0, X), X < 0])
need = lambda c, t: next((i + 1 for i, v in enumerate(c) if v >= t), K + 1)


def run(seed, gen, old):
    rng = np.random.default_rng(seed)
    V, C = GEN[gen](rng, 6000)
    tr, ca, te = np.split(np.arange(6000), [3000, 4500])
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng, reps=5, uniform_reps=5)
    mk = {r: (rng.random((1500, K)) < r, rng.random((1500, K)) < r) for r in RATES}
    lm = LinearRegression().fit(ind(Ve), Ce)
    rf = RandomForestRegressor(300, min_samples_leaf=3, max_features=4, n_jobs=-1, random_state=seed).fit(Ve, Ce)
    o = dict(miss={}, q={})
    for r in RATES:
        X = np.where(mk[r][1], -1, V[te])
        assert (
            abs(r2(C[te], np.clip(lm.predict(ind(X)), 0, 1)) - old["miss"][f"ind|{r}"][0]) < 1e-9
        ), "інші анкети або пропуски"
        p = rf.predict(X)
        o["miss"][str(r)] = (r2(C[te], p), float(np.abs(p - C[te]).mean()))
        if r in (0.0, 0.25, 0.5):
            o["q"][str(r)] = quant(np.abs(rf.predict(np.where(mk[r][0], -1, V[ca])) - C[ca]))

    def curve(order):
        X = -np.ones((len(te), K))
        c = []
        for j in order:
            X[:, j] = V[te][:, j]
            c.append(r2(C[te], rf.predict(X)))
        return c

    o["k_own"] = curve(tc.question_order(rf, V[tr], C[tr]))
    o["k_hyb"] = curve(old["order"])
    return o


res = {}
for gen in ("mult", "add"):
    R = []
    for i, old in enumerate(OLD[gen]):
        t = time.time()
        R.append(run(200 + i, gen, old))
        print(gen, 200 + i, f"{time.time()-t:.0f} c", file=sys.stderr, flush=True)
    res[gen] = R
    N = len(R)
    print(f"\n===== {gen}: {N} генерацій; ліс на відповідях, max_features=4, min_samples_leaf=3 =====")
    m = {x: np.array([r["miss"][str(x)][0] for r in R]) for x in RATES}
    print("R2: " + "  ".join(f"{x:.0%}: {m[x].mean():.3f}±{m[x].std(ddof=1):.3f}" for x in RATES))
    print("q90:", {x: round(float(np.mean([r["q"][str(x)] for r in R])), 3) for x in (0.0, 0.25, 0.5)})
    ref = {
        k: {x: np.array([r["miss"][f"{k}|{x}"][0] for r in OLD[gen]]) for x in RATES}
        for k in ("rf", "hyb", "ind", "quad", "avail", "lin_fac", "hyb_wrong")
    }

    def diff(a, b):
        o = []
        for x in RATES:
            d = a[x] - b[x]
            h = student.ppf(0.975, N - 1) * d.std(ddof=1) / N**0.5
            o.append(f"{x:.0%}: {d.mean():+.4f} [{d.mean()-h:+.4f}; {d.mean()+h:+.4f}] {(d>0).sum()}")
        return " | ".join(o)

    print("добраний ліс мінус ліс [2]      ", diff(m, ref["rf"]))
    print("гібридна мінус добраний ліс     ", diff(ref["hyb"], m))
    for k in ("ind", "quad", "avail"):
        print(f"добраний ліс мінус {k:13s}", diff(m, ref[k]))
    print("групи навмання мінус ліс [2]    ", diff(ref["hyb_wrong"], ref["rf"]))
    print("групи навмання мінус добраний ліс", diff(ref["hyb_wrong"], m))
    print(
        "частка приросту R2 гібридної моделі, яку дає добір параметра:",
        {x: round(float((m[x] - ref["rf"][x]).mean() / (ref["hyb"][x] - ref["rf"][x]).mean()), 3) for x in RATES},
    )
    for nm in ("k_own", "k_hyb"):
        print(
            nm,
            "R2 після k відповідей:",
            np.round(np.mean([r[nm] for r in R], 0), 3).tolist(),
            "| питань до R2>=0.75:",
            f"{np.mean([need(r[nm], .75) for r in R]):.2f}±{np.std([need(r[nm], .75) for r in R], ddof=1):.2f}",
        )
    h, l = (np.array([r["k_lin"][k] for r in OLD[gen]]) for k in ("hyb", "lin_fac"))
    d = h - l
    print(
        "гібридна мінус лінійна на тих самих ознаках після k відповідей:",
        [f"{k+1}: {h[:,k].mean():.3f}/{l[:,k].mean():.3f} {d[:,k].mean():+.4f} {(d[:,k]>0).sum()}" for k in range(K)],
    )
    sys.stdout.flush()
json.dump(res, open(LOGS / "exp_rf_tuned.json", "w"))
