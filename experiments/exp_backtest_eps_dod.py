# -*- coding: utf-8 -*-
"""Додаткові перевірки до розд. 3.4 і 3.6 на A_eps: порівняння A_eps з A* і з простим розподілом (парний bootstrap),
чутливість до обробки пропусків валютних ОВДП, скасування межі криптоактивів, портфель для R^ = 0,244 і параметри прототипу.
Запуск: python3 experiments/exp_backtest_eps_dod.py > results/logs/exp_backtest_eps_dod.log"""
from repo_paths import DATA
import numpy as np
import pandas as pd
import technology_core as tc
import stability
from working_set import CLASS_OF, PathEval, build_working_set
from param_qp import LOHI

ALL = tc.ALL_ASSETS
ret = tc.load_returns()
tr, te = ret.iloc[:57], ret.iloc[57:]
T = len(te)
RS = (0.2, 0.5, 0.8)
CL = np.array([CLASS_OF[a] for a in ALL])


def emb(a, w):
    v = np.zeros(28)
    v[[ALL.index(x) for x in a]] = w
    return v


def st(v):
    s = tc.perf_stats(v, te)
    return "дох. %.1f%% вол. %.1f%% відн. %.2f просадка %.1f%%" % (
        100 * s["ann_return"],
        100 * s["ann_vol"],
        s["ret_vol"],
        100 * s["max_drawdown"],
    )


def tech(d):
    w = build_working_set(d)
    E = PathEval(w["path"])
    return w["assets"], {R: emb(w["assets"], E.W(R)[0]) for R in RS}


A, P = tech(tr)
As, cl = tc.build_A_star(tr)
S, m = tc.fit_sigma_mu(tr, As)
ST = {R: emb(As, tc.solve_technology(R, S, m, As, cl)[0]) for R in RS}
ix = np.random.default_rng(43).integers(0, T, (20000, T))


def bt(x):
    Z = x[ix]
    v = Z.std(1, ddof=1) * 12**0.5
    a = (1 + Z.mean(1)) ** 12 - 1
    return a, v, a / v


def cmp(n, a, b):
    A_, B_ = bt(te.values @ a), bt(te.values @ b)
    print(
        "  ",
        n,
        *(
            f"{k}: [{np.percentile(x-y, 2.5):+.3f}; {np.percentile(x-y, 97.5):+.3f}]"
            for k, x, y in zip(("дохідність", "волатильність", "відношення"), A_, B_)
        ),
    )


print("1. Парний bootstrap, 95% ДІ різниці")
for R in RS:
    sh = {k: P[R][CL == k].sum() for k in LOHI}
    eq = sum(np.where(CL == k, sh[k] / (CL == k).sum(), 0) for k in LOHI)
    cmp(f"R={R}: A_eps мінус A*", P[R], ST[R])
    cmp(f"R={R}: A_eps мінус рівні ваги всередині класів", P[R], eq)
print("2. Навчання без місяців, у яких не було розміщень доларових ОВДП, та без травня і липня 2020 р.")
o = pd.read_csv(DATA / "ovdp_clean.csv").set_index("month")["usd"]
has = np.array([not np.isnan(o[i[:7]]) for i in tr.index])
for n, d in (
    ("усі 57", tr),
    (f"{has.sum()} міс. з розміщеннями", tr[has]),
    ("без 2020-05 і 2020-07", tr[[i[:7] not in ("2020-05", "2020-07") for i in tr.index]]),
):
    a, p = tech(d)
    F, f = tc.fit_sigma_mu(d, ALL)
    print("  ", n, len(d), "A_eps", a)
    print("      Марковіц:", st(tc.solve_markowitz(F, f)))
    for R in RS:
        print("      технологія R =", R, st(p[R]))
print("   (для порівняння: 1/N, 28 активів:", st(np.full(28, 1 / 28)) + ")")
print("3. Без верхньої межі для криптоактивів (на A):")
F, f = tc.fit_sigma_mu(tr, ALL)
b0 = tc.bounds_at
tc.bounds_at = lambda R: {**b0(R), "crypto": (0.0, 1.0)}
for R in RS:
    w = tc.solve_technology(R, F, f, ALL, CLASS_OF)[0]
    print("   R =", R, st(w), "крипто", round(w[CL == "crypto"].sum(), 3))
tc.bounds_at = b0
print("4. Приклад: R^ = 0,244, повна анкета")
w = build_working_set(ret)
qk = stability.calibrate_by_k(tc.train_questionnaire_model())
r = stability.recommendation(w["path"], 0.244, qk[12])
for i in np.argsort(-r["w"]):
    print(
        f"   {w['assets'][i]:9s} {w['class_of'][w['assets'][i]]:7s} {100*r['w'][i]:5.2f}%  [{100*r['wmin'][i]:.1f}; {100*r['wmax'][i]:.1f}]"
    )
print(
    "   q",
    round(qk[12], 4),
    "інтервал",
    round(r["lo"], 3),
    round(r["hi"], 3),
    "delta",
    round(r["delta"], 4),
    "tau",
    round(r["tau"], 4),
    "межі",
    tc.bounds_at(0.244),
    tc.max_weight(0.244),
    "частки",
    {k: round(sum(x for a, x in zip(w["assets"], r["w"]) if w["class_of"][a] == k), 4) for k in LOHI},
)
qr, L_ = stability.calibrate_by_rule(tc.train_questionnaire_model(), w["path"], qk)
print(
    "5. Прототип: ціль",
    stability.TARGET,
    "радіус за правилом",
    round(qr, 4),
    "середня довжина",
    round(L_.mean(), 2),
    "розподіл",
    np.bincount(L_).tolist(),
)
