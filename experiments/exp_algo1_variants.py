# -*- coding: utf-8 -*-
"""Знак кореляції й правило вибору представника в Алгоритмі 1; незалежність
результату Алгоритму 4 від початкової підмножини (розд. 2.2, 3.2, 3.2.1).
Запуск: python3 experiments/exp_algo1_variants.py > results/logs/exp_algo1_variants.log"""
from repo_paths import LOGS
import json
import numpy as np
import pandas as pd
import technology_core as tc
from param_qp import Problem, build_path, w_at
from reduction_guarantee import exact_loss, reduce_with_guarantee
from working_set import build_working_set, full_statistics

ret = tc.load_returns()
ALL = tc.ALL_ASSETS
U = {"equity": tc.EQUITY_ALL, "bonds": tc.BONDS_ALL, "crypto": tc.CRYPTO_ALL, "anchor": tc.ANCHOR_ALL}


def comps(c, tau, assets, signed):
    s = c.loc[assets, assets]
    s = s if signed else s.abs()
    left, out = list(assets), []
    while left:
        st, k = [left.pop(0)], []
        while st:
            x = st.pop()
            k.append(x)
            nb = [y for y in left if s.loc[x, y] >= tau]
            left = [y for y in left if y not in nb]
            st += nb
        out.append(sorted(k))
    return out


def reps(c, tau, assets, rule, signed=True, mu=None, sd=None):
    r = []
    for k in comps(c, tau, assets, signed):
        s = c.loc[k, k] if signed else c.loc[k, k].abs()
        m = (s.sum(1) - 1) / max(len(k) - 1, 1)
        r.append(
            k[0]
            if len(k) == 1
            else {"min": m.idxmin, "max": m.idxmax, "mu": lambda: mu[k].idxmax(), "var": lambda: sd[k].idxmin()}[rule]()
        )
    return sorted(r)


def offdiag(c):
    v = c.values[np.triu_indices(len(c), 1)]
    return v


print("1. НАЙМЕНША КОРЕЛЯЦІЯ СЕРЕД 378 ПАР І КІЛЬКІСТЬ ПАР З rho <= -0,8")
wins = {"96 міс.": ret, "навчальні 57 міс.": ret.iloc[:57]}
for e in range(36, 85, 12):
    wins[f"розширювальне вікно, перші {e} міс."] = ret.iloc[:e]
for n, d in wins.items():
    c = d.corr()
    v = offdiag(c)
    i = np.argmin(v)
    a, b = [x[i] for x in np.triu_indices(28, 1)]
    print(
        f"  {n}: мін {v.min():.3f} ({ALL[a]}, {ALL[b]}); <=-0.8: {(v<=-.8).sum()}; |rho|>=0.8: {(np.abs(v)>=.8).sum()}"
    )
roll = [offdiag(ret.iloc[s : s + 36].corr()).min() for s in range(61)]
print(f"  усі 61 ковзні вікна по 36 міс.: найменше значення {min(roll):.3f}; пар <=-0.8 немає: {min(roll) > -.8}")
roll24 = [offdiag(ret.iloc[s : s + 24].corr()).min() for s in range(73)]
print(f"  73 ковзні вікна по 24 міс.: найменше {min(roll24):.3f}")
print("2. ЗБІГ ВАРІАНТІВ ЗІ ЗНАКОМ І БЕЗ ЗНАКА")
bad = 0
tot = 0
for n, d in list(wins.items()) + [(f"ковзне {s}", ret.iloc[s : s + 36]) for s in range(61)]:
    c = d.corr()
    for tau in (0.8, 0.85, 0.9, 0.95):
        for assets in list(U.values()) + [ALL]:
            tot += 1
            bad += reps(c, tau, assets, "min", True) != reps(c, tau, assets, "min", False)
print(f"  перевірок {tot}, розбіжностей {bad}")
c = ret.corr()
chk = sorted(sum([reps(c, 0.9, a, "min") for a in U.values()], []))
print("  збіг з technology_core.build_A_star:", chk == tc.build_A_star(ret)[0])

print("3. ПРАВИЛО ВИБОРУ ПРЕДСТАВНИКА (tau=0,9, по класах, 96 міс.)")
Sig, mu, cls = full_statistics(ret)
ix = {a: i for i, a in enumerate(ALL)}
F = Problem(Sig, mu, cls)
fp, _ = build_path(F)
MU, SD = ret.mean(), ret.std()
out = {}


def loss(names):
    I = sorted(ix[a] for a in names)
    p, _ = build_path(Problem(Sig[np.ix_(I, I)], mu[I], cls[I]))
    return 100 * exact_loss(Sig, mu, cls, I, p, fp)[0]


def eps(names, e=0.01):
    r = reduce_with_guarantee(Sig, mu, cls, [ix[a] for a in names], e)
    return (
        [ALL[i] for i in r["I"]],
        100 * r["rel_bound"],
        100 * exact_loss(Sig, mu, cls, r["I"], r["path"], fp)[0],
        r["iters"],
    )


allc = {k: comps(c, 0.9, a, True) for k, a in U.items()}
for nm, rule in (
    ("найменша середня кореляція (прийняте)", "min"),
    ("найбільша середня кореляція (центр групи)", "max"),
    ("найбільша середня дохідність", "mu"),
    ("найменша дисперсія", "var"),
):
    A = sorted(sum([reps(c, 0.9, a, rule, True, MU, SD) for a in U.values()], []))
    e = eps(A)
    # найгірша кореляція вилученого активу з його представником
    w = min(c.loc[x, next(r for r in A if r in k)] for ks in allc.values() for k in ks for x in k)
    av = np.mean(
        [
            c.loc[x, next(r for r in A if r in k)]
            for ks in allc.values()
            for k in ks
            if len(k) > 1
            for x in k
            if x not in A
        ]
    )
    print(
        f"  {nm}: {A}\n     втрата A* до {loss(A):.2f}%; кореляція вилучених із представником: середня {av:.3f}, найменша {w:.3f}; після Алгоритму 4: {e[0]}, повторень {e[3]}, межа {e[1]:.3f}%, втрата {e[2]:.4f}%"
    )
    out[rule] = dict(A=A, loss=loss(A), eps=e)

print("4. АЛГОРИТМ 4 З РІЗНИХ ПОЧАТКОВИХ ПІДМНОЖИН (eps_J = 1%)")
rng = np.random.default_rng(1)
R = []
for t in range(500):
    st = [
        str(x)
        for k, a in U.items()
        for x in (
            rng.choice(a, min(len(a), int(rng.integers(2, 7))), False)
            if k in ("equity", "bonds")
            else a if k == "anchor" else rng.choice(a, 1)
        )
    ]
    l0 = loss(st)
    e = eps(st)
    R.append((l0, tuple(e[0]), e[1], e[2], e[3]))
sets = pd.Series([r[1] for r in R]).value_counts()
print(
    f"  500 випадкових початкових підмножин: втрата до {min(r[0] for r in R):.2f}..{max(r[0] for r in R):.2f}% (медіана {np.median([r[0] for r in R]):.2f}%); після: найбільша межа {max(r[2] for r in R):.3f}%, найбільша втрата {max(r[3] for r in R):.4f}%; повторень {min(r[4] for r in R)}..{max(r[4] for r in R)}; різних підсумкових множин {len(sets)}"
)
for s, k in sets.items():
    print("   ", k, list(s))
W = []
w0 = build_working_set(ret)
for s in sets.index:
    I = [ix[a] for a in s]
    p, _ = build_path(Problem(Sig[np.ix_(I, I)], mu[I], cls[I]))
    d = []
    for r in np.linspace(0, 1, 101):
        a, b = np.zeros(28), np.zeros(28)
        a[I] = w_at(p, r)
        b[w0["I"]] = w_at(w0["path"], r)
        d.append(0.5 * np.abs(a - b).sum())
    W.append(max(d))
print("  найбільша відмінність портфелів від основної A_eps (частка капіталу):", [round(x, 4) for x in W])
for tau in (0.8, 0.85, 0.95):
    e = eps(tc.build_A_star(ret, tau)[0])
    print("  старт з tau", tau, "->", e)

print("5. УМОВНИЙ ПРИКЛАД: хеджувальний актив (rho = -0,95 з QQQ) за двох означень ребра")
q = ret["QQQ"]
z = np.random.default_rng(7).normal(size=96)
z = z - z.mean()
qq = (q - q.mean()) / q.std(ddof=0)
z -= (z @ qq) / 96 * qq
z /= z.std()
h = pd.Series((-0.95 * qq + np.sqrt(1 - 0.95**2) * z) * q.std(ddof=0) + 0.003, index=ret.index)
X = ret.copy()
X["HEDGE"] = h
E2 = tc.EQUITY_ALL + ["HEDGE"]
cc = X[E2].corr()
print(
    "  кореляція з QQQ:",
    round(cc.loc["HEDGE", "QQQ"], 3),
    "| з |rho|:",
    reps(cc, 0.9, E2, "min", False),
    "| зі знаком:",
    reps(cc, 0.9, E2, "min", True),
)
for s in (False, True):
    print(
        "   компонента HEDGE, знак" if s else "   компонента HEDGE, модуль",
        [k for k in comps(cc, 0.9, E2, s) if "HEDGE" in k][0],
    )
json.dump(out, open(LOGS / "exp_algo1_variants.json", "w"), ensure_ascii=False, indent=1, default=float)
