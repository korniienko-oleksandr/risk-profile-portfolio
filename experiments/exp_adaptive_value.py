# -*- coding: utf-8 -*-
"""Розд. 3.4.1: що дає адаптивна довжина анкети. Правило зупинки порівняно з фіксованою довжиною за тієї самої
середньої кількості відповідей (суміш двох сусідніх довжин) для кількох порогів і найменших кількостей відповідей;
покриття інтервалу за довжинами - зі спільним радіусом і з радіусом, каліброваним окремо для кожної довжини.
Генерації, моделі й респонденти ті самі, що в exp_personal_stop.py.
Запуск: python3 experiments/exp_adaptive_value.py > results/logs/exp_adaptive_value.log"""
import sys
from repo_paths import LOGS
import json
import numpy as np
from scipy.optimize import linprog
import technology_core as tc
import stability as st
from param_qp import Problem
from working_set import PathEval, build_working_set, full_statistics

ret = tc.load_returns()
ALL = tc.ALL_ASSETS
n = 28
K = tc.K_QUESTIONS
S, m, CL = full_statistics(ret)
F = Problem(S, m, CL)
ws = build_working_set(ret)
E = PathEval(ws["path"])
ix = [ALL.index(a) for a in ws["assets"]]
I = np.eye(n)
A = np.vstack([np.hstack([F.G, np.zeros((len(F.g0), n))]), np.hstack([I, -I]), np.hstack([-I, -I])])


def repair(R_hat, R):  # min 1/2 ||x - v||_1 за умови x з Omega(R); v = w(R_hat)
    v = np.zeros(n)
    v[ix] = E.W(R_hat)[0]
    return linprog(
        np.r_[np.zeros(n), np.full(n, 0.5)],
        A_ub=A,
        b_ub=np.r_[F.g0 + F.g1 * R + 1e-9, v, -v],
        A_eq=np.r_[np.ones(n), np.zeros(n)][None],
        b_eq=[1],
        bounds=[(0, None)] * (2 * n),
        method="highs",
    ).fun


TAUS = (0.09, 0.10, 0.11, 0.12, 0.13, 0.14)
KMINS = (3, 4, 5)
KS = np.arange(3, K + 1)
N = 400


def predict(M, V):  # прогнози після k = 1..12 відповідей
    X = -np.ones_like(V)
    P = np.zeros((len(V), K + 1))
    for k in range(1, K + 1):
        X[:, M.order_[k - 1]] = V[:, M.order_[k - 1]]
        P[:, k] = np.clip(M.predict(X), 0, 1)
    return P


def bounds(P, qk):
    return np.column_stack([np.zeros(len(P))] + [E.bound(P[:, k], qk[k]) for k in range(1, K + 1)])


def lengths(D, tau, kmin):
    ok = D <= tau
    ok[:, :kmin] = False
    ok[:, K] = True
    return ok.argmax(1)


res = {}
for seed in range(42, 52):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 6000)
    p = rng.permutation(6000)
    a, t = p[:3000], p[4500:4900]
    M = tc.fit_profile_model(V[a], C[a], rng, seed)
    R = C[t]
    P = predict(M, V[t])
    qk = st.calibrate_by_k(M, seed=5000 + seed)
    D = bounds(P, qk)
    Vc, Cc = tc._make_synthetic_dataset(np.random.default_rng(6000 + seed), 1500)
    Pc = predict(M, Vc)
    Dc = bounds(Pc, qk)
    VI = np.zeros((N, K + 1))
    ERR = np.abs(P - R[:, None])
    for i in range(N):
        for k in KS:
            VI[i, k] = repair(P[i, k], R[i])
    idx = np.arange(N)
    for tau in TAUS:
        for kmin in KMINS:
            ln = lengths(D, tau, kmin)
            lc = lengths(Dc, tau, kmin)
            ec = np.abs(Pc[np.arange(1500), lc] - Cc)
            if (tau, kmin) == (0.11, 3):
                assert all(
                    ln[i] == next(k for k in range(1, K + 1) if st.stop_step(ws["path"], qk, k, P[i, k]))
                    for i in range(N)
                )
                assert st.conformal_quantile(ec, 0.1) == st.calibrate_by_rule(M, ws["path"], qk, seed=6000 + seed)[0]
            q = st.conformal_quantile(ec, 0.1)
            qg = {k: st.conformal_quantile(ec[lc == k], 0.1) for k in np.unique(ln)}
            qi = np.array([min(qg[k], 1.0) for k in ln])
            e = ERR[idx, ln]
            v = VI[idx, ln]
            L = ln.mean()
            lo = int(np.floor(L))
            w = L - lo  # фіксовані довжини lo і lo+1 з тією самою середньою
            mix = lambda f: (1 - w) * f(lo) + w * f(min(lo + 1, K))
            r = res.setdefault((tau, kmin), [])
            r.append(
                dict(
                    L=L,
                    viol=v.mean(),
                    viol_f=mix(lambda k: VI[:, k].mean()),
                    bad=(v > 0.05).mean(),
                    bad_f=mix(lambda k: (VI[:, k] > 0.05).mean()),
                    p90=np.percentile(v, 90),
                    err=e.mean(),
                    err_f=mix(lambda k: ERR[:, k].mean()),
                    wide=(D[idx, ln] > tau).mean(),
                    wide_f=mix(lambda k: (D[:, k] > tau).mean()),
                    cov=(e <= q).mean(),
                    covg=(e <= qi).mean(),
                    by={
                        int(k): (
                            int((ln == k).sum()),
                            float((e[ln == k] <= q).mean()),
                            float((e[ln == k] <= qg[k]).mean()),
                            float(np.mean(qg[k])),
                        )
                        for k in np.unique(ln)
                    },
                    delta=E.bound(P[idx, ln], q).mean(),
                    delta_g=E.bound(P[idx, ln], qi).mean(),
                )
            )
    print(seed, file=sys.stderr, flush=True)
print(
    "поріг  мін | довжина | порушення адапт/фікс | понад 5% адапт/фікс | похибка профілю адапт/фікс | попередня delta > порогу адапт/фікс | покриття R: спільний q / q за довжиною"
)
for (tau, kmin), r in res.items():
    u = {k: np.mean([x[k] for x in r]) for k in r[0] if k != "by"}
    d = np.array([x["viol"] - x["viol_f"] for x in r])
    b = np.array([x["bad"] - x["bad_f"] for x in r])
    print(
        f"{tau:.2f}  {kmin} | {u['L']:.2f} | {100*u['viol']:.3f} / {100*u['viol_f']:.3f} (різн. {100*d.mean():+.3f}, краще у {(d<0).sum()} з 10) | {100*u['bad']:.2f} / {100*u['bad_f']:.2f} ({(b<0).sum()} з 10) | {u['err']:.4f} / {u['err_f']:.4f} | {100*u['wide']:.1f} / {100*u['wide_f']:.1f} | {100*u['cov']:.1f} / {100*u['covg']:.1f} | delta {u['delta']:.4f} / {u['delta_g']:.4f}"
    )
for kmin in KMINS:
    r = res[(0.11, kmin)]
    ks = sorted({k for x in r for k in x["by"]})
    print(f"поріг 0.11, мінімум {kmin}: за довжиною (респондентів; покриття зі спільним q; з q своєї довжини)")
    for k in ks:
        z = [x["by"][k] for x in r if k in x["by"]]
        n_ = sum(a[0] for a in z)
        print(f"   k={k}: {n_}; {100*sum(a[0]*a[1] for a in z)/n_:.1f}%; {100*sum(a[0]*a[2] for a in z)/n_:.1f}%")
json.dump({f"{t}_{k}": v for (t, k), v in res.items()}, open(LOGS / "exp_adaptive_value.json", "w"))
