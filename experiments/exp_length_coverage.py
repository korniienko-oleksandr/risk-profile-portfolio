# -*- coding: utf-8 -*-
"""Покриття окремо для кожної довжини анкети (розд. 3.7.1): ті самі 20 генерацій, моделі й правила,
що й у exp_questionnaire.py; радіус визначено за тим самим правилом опитування (рядок "rule").
Запуск: python3 experiments/exp_length_coverage.py > results/logs/exp_length_coverage.log"""
from repo_paths import LOGS
import json
import numpy as np
import technology_core as tc
from working_set import PathEval, build_working_set

K = tc.K_QUESTIONS
ALPHA = 0.10
SEEDS = range(100, 120)
ret = tc.load_returns()
PE = PathEval(build_working_set(ret)["path"])
W, delta = PE.W, PE.bound  # робоча множина A_eps
quant = lambda s: np.sort(s)[int(np.ceil((len(s) + 1) * (1 - ALPHA))) - 1]
acc = {}
tot = {}
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 7000)
    tr, tu, ca, te = np.split(np.arange(7000), [3000, 4000, 5500])
    M = tc.fit_profile_model(V[tr], C[tr], rng, seed)
    imp, pr = M.order_, M.predict

    def steps(idx):
        X = -np.ones((len(idx), K))
        H = np.zeros((len(idx), K + 1))
        for k in range(1, K + 1):
            X[:, imp[k - 1]] = V[idx][:, imp[k - 1]]
            H[:, k] = pr(X)
        return H

    Hu, Hc, Ht = steps(tu), steps(ca), steps(te)
    qk = np.array([np.nan] + [quant(np.abs(Hu[:, k] - C[tu])) for k in range(1, K + 1)])

    def stop(H, target):
        kk = np.full(len(H), K)
        done = np.zeros(len(H), bool)
        for k in range(3, K + 1):
            m = ~done & (delta(H[:, k], np.full(len(H), qk[k])) <= target)
            kk[m] = k
            done |= m
        return kk, H[np.arange(len(H)), kk]

    base = np.where(tc.MU_WEIGHTS >= 0.85)[0]
    rest = np.setdiff1d(np.arange(K), base)

    def trigger(idx):
        X = -np.ones((len(idx), K))
        X[:, base] = V[idx][:, base]
        m = V[idx][:, 1] < 0.5
        X[np.ix_(m, rest)] = V[idx][np.ix_(m, rest)]
        return np.where(m, K, len(base)), pr(X)

    for nm, c, t in [("trigger", trigger(ca), trigger(te))] + [
        (f"stop{g}", stop(Hc, g), stop(Ht, g)) for g in (0.10, 0.11, 0.12)
    ]:
        q = quant(np.abs(c[1] - C[ca]))
        eR = np.abs(t[1] - C[te]) <= q
        eW = np.linalg.norm(W(t[1]) - W(C[te]), axis=1) <= delta(t[1], np.full(len(te), q)) + 1e-12
        tot.setdefault(nm, []).append((float(eR.mean()), float(np.bincount(t[0]).max() / len(te))))
        for k in np.unique(t[0]):
            s = t[0] == k
            acc.setdefault(nm, {}).setdefault(int(k), []).append((int(s.sum()), int(eR[s].sum()), int(eW[s].sum())))
    print("seed", seed, {n: round(v[-1][0], 4) for n, v in tot.items()}, flush=True)
for nm, d in acc.items():
    T = np.array(tot[nm])
    print(
        f"\n{nm}: покриття R {100*T[:,0].mean():.2f}%; частка найпоширенішої довжини в генерації: середня {100*T[:,1].mean():.1f}%, від {100*T[:,1].min():.1f} до {100*T[:,1].max():.1f}%"
    )
    N = sum(x[0] for v in d.values() for x in v)
    for k in sorted(d):
        n, r, w = np.array(d[k]).sum(0)
        print(
            f"  k={k:2d}: анкет {n:5d} ({100*n/N:5.1f}%), генерацій {len(d[k]):2d}, покриття R {100*r/n:.1f}%, покриття delta {100*w/n:.1f}%"
        )
json.dump(dict(acc=acc, tot=tot), open(LOGS / "exp_length_coverage.json", "w"))
