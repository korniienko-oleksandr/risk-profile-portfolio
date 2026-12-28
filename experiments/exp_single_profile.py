# -*- coding: utf-8 -*-
"""Розд. 3.4.1: найкращий єдиний профіль R0, підібраний за навчальною вибіркою (мінімум середнього порушення меж C(R)).
Ті самі 10 генерацій, респонденти й множина A_eps, що й у exp_backtest_eps.py. R0 обирають за цільовими профілями 3000
навчальних анкет на сітці з кроком 0,01; порушення для вибору інтерполюють за R на сітці 0,01, на перевірці - точна задача ЛП.
Запуск: python3 experiments/exp_single_profile.py > results/logs/exp_single_profile.log"""
from repo_paths import LOGS
import json
import numpy as np
from scipy.optimize import linprog
import technology_core as tc
from param_qp import Problem
from working_set import PathEval, build_working_set, full_statistics

ret = tc.load_returns()
ALL = tc.ALL_ASSETS
n = 28
S, m, CL = full_statistics(ret)
F = Problem(S, m, CL)
ws = build_working_set(ret)
E = PathEval(ws["path"])
ix = [ALL.index(a) for a in ws["assets"]]


def emb(R):
    v = np.zeros(n)
    v[ix] = E.W(R)[0]
    return v


I = np.eye(n)
A = np.vstack([np.hstack([F.G, np.zeros((len(F.g0), n))]), np.hstack([I, -I]), np.hstack([-I, -I])])


def repair(v, R):  # min 1/2 ||x - v||_1 за умови x з Omega(R)
    return linprog(
        np.r_[np.zeros(n), np.full(n, 0.5)],
        A_ub=A,
        b_ub=np.r_[F.g0 + F.g1 * R + 1e-9, v, -v],
        A_eq=np.r_[np.ones(n), np.zeros(n)][None],
        b_eq=[1],
        bounds=[(0, None)] * (2 * n),
        method="highs",
    ).fun


g = np.round(np.arange(0, 1.001, 0.01), 2)
T = np.array([[repair(emb(r0), r) for r in g] for r0 in g])  # рядок - R0, стовпець - цільовий профіль
rows = {"середнє навчальної вибірки": [], "найкращий єдиний": []}
best = []
for seed in range(42, 52):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 6000)
    p = rng.permutation(6000)
    a, t = p[:3000], p[4500:4900]
    loss = [np.interp(C[a], g, T[i]).mean() for i in range(len(g))]
    r0 = float(g[int(np.argmin(loss))])
    best.append(r0)
    for k, r in (("середнє навчальної вибірки", C[a].mean()), ("найкращий єдиний", r0)):
        v = emb(r)
        rp = np.array([repair(v, x) for x in C[t]])
        dv = 0.5 * np.abs(E.W(np.full(400, r)) - E.W(C[t])).sum(1)
        rows[k].append(
            [
                np.abs(r - C[t]).mean(),
                rp.mean(),
                np.percentile(rp, 90),
                (rp > 0.05).mean(),
                dv.mean(),
                np.percentile(dv, 90),
                (dv > 0.10).mean(),
            ]
        )
print("обрані R0 за генераціями:", best, "середнє", round(float(np.mean(best)), 3))
for k, v in rows.items():
    M = np.array(v)
    u, s = M.mean(0), M.std(0, ddof=1)
    print(
        f"{k:28s} |R0-R| {u[0]:.3f}; порушення сер. {100*u[1]:.2f}% (±{100*s[1]:.2f}), 90-й проц. {100*u[2]:.1f}%, понад 5% у {100*u[3]:.1f}% (±{100*s[3]:.1f}); відхилення від w(R) сер. {100*u[4]:.1f}% (±{100*s[4]:.2f}), 90-й проц. {100*u[5]:.1f}%, понад 10% у {100*u[6]:.1f}%"
    )
json.dump(dict(best=best, rows=rows), open(LOGS / "exp_single_profile.json", "w"), ensure_ascii=False)
