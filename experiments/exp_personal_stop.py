# -*- coding: utf-8 -*-
"""Розд. 3.4.1: персоналізація за правилом зупинки, яке використовує прототип (stability.py): після третьої відповіді
опитування завершують, щойно попередня межа delta не перевищує 0,11. Ті самі 10 генерацій, моделі й респонденти, що й в
exp_backtest_eps.py; анкети з 12 і 5 відповідями пораховано повторно й звірено з його результатами. Радіуси q_k і
остаточний радіус визначено на окремих нових вибірках по 1500 анкет, як у прототипі.
Запуск: python3 experiments/exp_personal_stop.py > results/logs/exp_personal_stop.log"""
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


OLD = json.load(open(LOGS / "exp_backtest_eps.json"))["population"]
rows, per = {}, []
for seed in range(42, 52):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 6000)
    p = rng.permutation(6000)
    a, t = p[:3000], p[4500:4900]
    M = tc.fit_profile_model(V[a], C[a], rng, seed)
    R = C[t]
    qk = st.calibrate_by_k(M, seed=5000 + seed)
    qr, _ = st.calibrate_by_rule(M, ws["path"], qk, seed=6000 + seed)
    X = -np.ones((400, K))
    P = np.zeros((400, K + 1))
    for k in range(1, K + 1):
        X[:, M.order_[k - 1]] = V[t][:, M.order_[k - 1]]
        P[:, k] = np.clip(M.predict(X), 0, 1)
    ln = np.array([next(k for k in range(1, K + 1) if st.stop_step(ws["path"], qk, k, P[i, k])) for i in range(400)])
    for nm, rh, q in (
        ("12 відповідей", P[:, 12], qk[12]),
        ("5 відповідей", P[:, 5], qk[5]),
        ("правило зупинки", P[np.arange(400), ln], qr),
    ):
        rp = np.array([repair(x, r) for x, r in zip(rh, R)])
        D = E.W(rh) - E.W(R)
        d = E.bound(rh, q)
        e = np.abs(rh - R)
        rows.setdefault(nm, []).append(
            [
                e.mean(),
                rp.mean(),
                (rp > 0.05).mean(),
                0.5 * np.abs(D).sum(1).mean(),
                (e <= q).mean(),
                (np.linalg.norm(D, axis=1) <= d + 1e-9).mean(),
                q,
                d.mean(),
                (d > st.TARGET + 1e-12).mean(),
                np.percentile(rp, 90),
            ]
        )
        if nm == "правило зупинки":
            per += [
                dict(
                    seed=seed,
                    k=int(k),
                    prelim=float(st.recommendation(ws["path"], x, qk[k])["delta"]),
                    final=float(f),
                    viol=float(v),
                    covR=bool(c),
                )
                for k, x, f, v, c in zip(ln, rh, d, rp, e <= q)
            ]
for nm, v in rows.items():
    u, s = np.mean(v, 0), np.std(v, 0, ddof=1)
    print(
        f"{nm:16s} похибка {u[0]:.4f}; порушення сер. {100*u[1]:.2f}% (±{100*s[1]:.2f}), 90-й проц. {100*u[9]:.1f}%, понад 5% у {100*u[2]:.1f}% (±{100*s[2]:.1f}); відхилення сер. {100*u[3]:.2f}%; покриття R {100*u[4]:.1f}% (±{100*s[4]:.1f}), delta {100*u[5]:.1f}% (±{100*s[5]:.1f}); q {u[6]:.4f}; середня delta {u[7]:.4f}; delta > 0,11 у {100*u[8]:.1f}% (±{100*s[8]:.1f})"
    )
for a_, b_ in (("12 відповідей", "персональний, 12 відповідей"), ("5 відповідей", "персональний, 5 відповідей")):
    x, y = np.mean(rows[a_], 0), OLD[b_][0]
    assert abs(x[0] - y[6]) < 1e-9 and abs(x[1] - y[0]) < 1e-7 and abs(x[2] - y[2]) < 1e-9, (a_, x[:3], y)
print("рядки для 12 і 5 відповідей збіглися з exp_backtest_eps")
ln = np.array([r["k"] for r in per])
f = np.array([r["final"] for r in per])
pr = np.array([r["prelim"] for r in per])
vi = np.array([r["viol"] for r in per])
print(
    f"правило зупинки: середня довжина {ln.mean():.2f}; розподіл {dict(zip(*[x.tolist() for x in np.unique(ln, return_counts=True)]))}"
)
print(
    f"  попередня delta <= 0,11: {100*(pr <= .11 + 1e-12).mean():.2f}%; остаточна delta > 0,11: {100*(f > .11 + 1e-12).mean():.1f}% респондентів, найбільша {f.max():.4f}; серед них середнє перевищення {np.mean(f[f > .11] - .11):.4f}"
)
for k in np.unique(ln):
    z = ln == k
    print(
        f"  k={k:2d}: {z.sum():4d}, остаточна delta > 0,11 у {100*(f[z] > .11).mean():.1f}%, середнє порушення {100*vi[z].mean():.2f}%, понад 5% у {100*(vi[z] > .05).mean():.1f}%, покриття R {100*np.mean([r['covR'] for r in per if r['k'] == k]):.1f}%"
    )
json.dump(dict(rows=rows, per=per), open(LOGS / "exp_personal_stop.json", "w"), ensure_ascii=False)
