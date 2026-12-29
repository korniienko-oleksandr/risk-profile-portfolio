# -*- coding: utf-8 -*-
"""Порядок за приростом точності проти фіксованих анкет, у яких питання двох чинників чергуються (розд. 3.7.2). Ті самі
генерації (200..299), модель і перевірні анкети, що й в exp_repeat_linear.py; криві для порядків imp і fixed звірено з його
результатами. Фіксовані анкети складено наперед за поділом питань на готовність до ризику і фінансову спроможність.
raw - порядок за приростом точності, знайдений за моделлю, якій цей поділ невідомий (12 відповідей та індикатори пропусків).
Запуск: python3 experiments/exp_fixed_orders.py [кількість; для адитивної моделі - половина] > results/logs/exp_fixed_orders.log"""
from repo_paths import LOGS
import sys
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import technology_core as tc

K = tc.K_QUESTIONS
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def rest(o):
    return o + [j for j in range(K) if j not in o]  # решта питань у вихідній послідовності анкети


FIX = {
    "fixed": rest([]),
    "f152": rest([0, 4, 1]),
    "f142": rest([0, 3, 1]),
    "alt": [j for p in zip(tc.WILLINGNESS_IDX, tc.CAPACITY_IDX) for j in p],
}
NAMES = {
    "imp": "за приростом точності",
    "fixed": "вихідна анкета 1, 2, 3, ...",
    "f152": "1, 5, 2, далі за анкетою",
    "f142": "1, 4, 2, далі за анкетою",
    "alt": "повне чергування " + ", ".join(str(j + 1) for j in FIX["alt"]),
    "raw": "за приростом точності, поділ невідомий",
}
OLD = json.load(open(LOGS / "exp_repeat_linear.json"))
CAP = set(tc.CAPACITY_IDX)


def gen_add(rng, N):
    r = rng.beta(2, 2, N)
    V = np.clip(r[:, None] + rng.normal(0, 0.12, (N, K)), 0, 1)
    V[:, 3] = np.clip(1 - r + rng.normal(0, 0.12, N), 0, 1)
    V[:, 8] = np.clip(1 - r + rng.normal(0, 0.15, N), 0, 1)
    return V, np.clip(r + rng.normal(0, 0.05, N), 0, 1)


GEN = {"mult": tc._make_synthetic_dataset, "add": gen_add}


def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / y.var())


def need(c, t):
    return next((i + 1 for i, v in enumerate(c) if v >= t), K + 1)


class RawModel:  # та сама побудова, але без узагальнених ознак чинників
    def __init__(self, seed):
        self.a, self.b = LinearRegression(), RandomForestRegressor(
            300, min_samples_leaf=20, max_features=5, n_jobs=-1, random_state=seed
        )

    def f(self, X):
        return np.hstack([np.where(X < 0, 0, X), X < 0])

    def fit(self, X, C):
        F = self.f(X)
        self.a.fit(F, C)
        self.b.fit(F, C - self.a.predict(F))
        return self

    def predict(self, X):
        F = self.f(X)
        return np.clip(self.a.predict(F) + self.b.predict(F), 0, 1)


def run(seed, gen, i):
    rng = np.random.default_rng(seed)
    V, C = GEN[gen](rng, 6000)
    tr, te = np.arange(3000), np.arange(4500, 6000)
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng, reps=5, uniform_reps=5)
    H = tc.HybridProfileModel(seed).fit(Ve, Ce)
    order = {
        **FIX,
        "imp": tc.question_order(H, V[tr], C[tr]).tolist(),
        "raw": tc.question_order(RawModel(seed).fit(Ve, Ce), V[tr], C[tr]).tolist(),
    }

    def curve(o):
        X = -np.ones((len(te), K))
        c = []
        for j in o:
            X[:, j] = V[te][:, j]
            c.append(r2(C[te], np.clip(H.predict(X), 0, 1)))
        return c

    k = {n: curve(o) for n, o in order.items()}
    for n in ("imp", "fixed"):
        assert np.allclose(k[n], OLD[gen][i]["k"][n], atol=1e-9), (gen, seed, n)
    return dict(k=k, order={n: order[n] for n in ("imp", "raw")})


def ci(x, B=10000):
    b = np.random.default_rng(0).integers(0, len(x), (B, len(x)))
    m = np.asarray(x, float)[b].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


out = {}
for gen in ("mult", "add"):
    n = NS if gen == "mult" else max(NS // 2, 2)
    RR = []
    for i in range(n):
        RR.append(run(200 + i, gen, i))
        print(gen, 200 + i, file=sys.stderr, flush=True)
    out[gen] = RR
    print(
        f"\n===== {gen}: {n} генерацій; криві imp і fixed збіглися з exp_repeat_linear =====\nR2 після k = 1..12 відповідей (середнє)"
    )
    for o, nm in NAMES.items():
        print(f"  {o:6s}", np.round(np.mean([r["k"][o] for r in RR], 0), 4).tolist(), nm)
    print(
        "Різниця R2 (imp мінус інший порядок) після k відповідей: середнє [95% ДІ], у скількох генераціях imp точніший"
    )
    for o in list(NAMES)[1:]:
        s = []
        for k in (1, 2, 3, 4, 5, 6, 8):
            d = np.array([r["k"]["imp"][k - 1] - r["k"][o][k - 1] for r in RR])
            s.append("k=%d %+.4f [%+.4f; %+.4f] %d" % (k, d.mean(), *ci(d), (d > 0).sum()))
        print(f"  {o:6s}", " | ".join(s))
    for t in (0.70, 0.75, 0.80):
        N = {o: np.array([need(r["k"][o], t) for r in RR]) for o in NAMES}
        print(f"-- R2 >= {t}: " + "; ".join(f"{o} {v.mean():.2f} ± {v.std(ddof=1):.2f}" for o, v in N.items()))
        for o in list(NAMES)[1:]:
            d = N[o] - N["imp"]
            sh = 100 * d / N[o]
            print(
                "   проти %-6s: різниця %+.2f питання [%+.2f; %+.2f]; скорочення %.1f%% [%.1f; %.1f], ст. відх. %.1f; менше / так само / більше: %d / %d / %d"
                % (
                    o,
                    d.mean(),
                    *ci(d),
                    sh.mean(),
                    *ci(sh),
                    sh.std(ddof=1),
                    (d > 0).sum(),
                    (d == 0).sum(),
                    (d < 0).sum(),
                )
            )
    for o in ("imp", "raw"):
        print(
            f"{o}: друге питання належить до іншого чинника, ніж перше, у {sum((r['order'][o][0] in CAP) != (r['order'][o][1] in CAP) for r in RR)} із {n} генерацій"
        )
    sys.stdout.flush()
json.dump(out, open(LOGS / "exp_fixed_orders.json", "w"))
