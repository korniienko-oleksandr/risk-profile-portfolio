# -*- coding: utf-8 -*-
"""A* проти A_eps: відрізки, стала Ліпшиця, сертифікат (розд. 3.2.1, 3.10). Ті самі 10 генерацій і
порядок випадкових чисел, що й в exp_certificate_article.py (там модель праці [2]), але гібридна модель профілю.
Запуск: python3 experiments/exp_working_set.py > results/logs/exp_working_set.log; із випадковим лісом праці [2]: python3 experiments/exp_working_set.py forest > results/logs/exp_working_set_forest.log"""
from repo_paths import LOGS
import sys
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import technology_core as tc
from param_qp import Problem, build_path, kkt_residual, lipschitz, merge, w_at
from working_set import PathEval, build_working_set

FOREST = sys.argv[1:] == ["forest"]
ret = tc.load_returns()
ws = build_working_set(ret)
A, cl = tc.build_A_star(ret)
S, m = tc.fit_sigma_mu(ret, A)
ps, _ = build_path(Problem(S, m, [cl[a] for a in A]))
sets = {"A*": (A, ps), "A_eps": (ws["assets"], ws["path"])}
print("A_eps:", ws["assets"], "повторень", ws["iters"], f"межа {100*ws['rel_bound']:.4f}%")
for nm, (a, p) in sets.items():
    print(
        f"{nm}: n={len(a)}, відрізків {len(merge(p))}, злами {[round(x[1],4) for x in merge(p)[:-1]]}, нахили {[round(float(np.linalg.norm(x[3])),4) for x in merge(p)]}, L={lipschitz(p):.4f}"
    )
P = ws["problem"]
g = np.linspace(0, 1, 2001)
print(
    "A_eps: найбільша різниця ваг із SLSQP у 2001 точці %.1e; нев'язка ККТ %.1e"
    % (
        max(
            np.abs(
                w_at(ws["path"], r) - tc.solve_technology(r, ws["Sigma"], ws["mu"], ws["assets"], ws["class_of"])[0]
            ).max()
            for r in g
        ),
        max(kkt_residual(P, next(q for q in ws["path"] if r <= q.hi + 1e-12), r) for r in g),
    )
)
print("ваги A_eps за R=0; 0.2; 0.5; 0.8; 1:")
for r in (0, 0.2, 0.5, 0.8, 1):
    print("  ", r, dict(zip(ws["assets"], np.round(w_at(ws["path"], r), 4))))
E = {k: PathEval(p) for k, (a, p) in sets.items()}


def run(seed):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, n_samples=6000)
    idx = rng.permutation(6000)
    tr, cal, te = idx[:3000], idx[3000:4500], idx[4500:]
    M = (
        RandomForestRegressor(300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
        if FOREST
        else tc.HybridProfileModel(seed)
    ).fit(*tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng))
    out = {}
    for rate in (0.0, 0.25, 0.5):

        def mask(X):
            X = X.copy()
            X[rng.random(X.shape) < rate] = -1.0
            return X

        pc = np.clip(M.predict(mask(V[cal])), 0, 1)
        pt = np.clip(M.predict(mask(V[te])), 0, 1)
        ec, e = np.abs(pc - C[cal]), np.abs(pt - C[te])
        for al in (0.10, 0.05):
            r = int(np.ceil((len(ec) + 1) * (1 - al))) - 1
            q = np.sort(ec)[r]
            for nm, ev in E.items():
                n2 = lambda a, b: np.linalg.norm(ev.W(a) - ev.W(b), axis=1)
                qw = np.sort(n2(pc, C[cal]))[r]
                dw = n2(pt, C[te])
                d = ev.bound(pt, q)
                tau = ev.bound(pt, q, "tau")
                dt = 0.5 * np.abs(ev.W(pt) - ev.W(C[te])).sum(1)
                hi = pt > 0.6
                out[f"{nm}|{rate}|{al}"] = dict(
                    q=q,
                    mae=e.mean(),
                    covR=(e <= q).mean(),
                    covD=(dw <= d + 1e-9).mean(),
                    d=d.mean(),
                    dmin=d.min(),
                    dmax=d.max(),
                    qw=qw,
                    covQw=(dw <= qw).mean(),
                    Lq=ev.L * q,
                    tighter=(d < qw).mean(),
                    ratio=(d / (ev.L * q)).mean(),
                    min_ratio=(d / (ev.L * q)).min(),
                    hitLq=(d >= ev.L * q - 1e-9).mean(),
                    d_in=d[d < qw].mean(),
                    d_out=d[d >= qw].mean(),
                    viol_mae=(dw > ev.L * e.mean()).mean(),
                    tau=tau.mean(),
                    covT=(dt <= tau + 1e-9).mean(),
                    n_hi=hi.mean(),
                    covR_hi=(e[hi] <= q).mean(),
                    covD_hi=(dw[hi] <= d[hi] + 1e-9).mean(),
                    # покриття там, де одна межа вужча за іншу
                    covD_t=(dw <= d + 1e-9)[d < qw].mean(),
                    covQ_t=(dw <= qw)[d < qw].mean(),
                    covD_w=(dw <= d + 1e-9)[d >= qw].mean(),
                    covQ_w=(dw <= qw)[d >= qw].mean(),
                )
    return out


runs = [run(s) for s in range(42, 52)]
res = {
    k: {
        f: (
            float(np.mean([r[k][f] for r in runs])),
            float(np.std([r[k][f] for r in runs], ddof=1)),
            float(min(r[k][f] for r in runs)),
            float(max(r[k][f] for r in runs)),
        )
        for f in runs[0][k]
    }
    for k in runs[0]
}
for k, v in res.items():
    print("\n" + k)
    print("  " + "; ".join(f"{f}={a:.4f}±{b:.4f} [{c:.4f};{d:.4f}]" for f, (a, b, c, d) in v.items()))
json.dump(res, open(LOGS / ("exp_working_set%s.json" % ("_forest" * FOREST)), "w"), indent=1)
q = res["A_eps|0.0|0.1"]["q"][0]
ev = E["A_eps"]
for rh in (0.2, 0.7):
    print("приклад", rh, "q", round(q, 4), "delta", ev.bound(rh, q), "tau", ev.bound(rh, q, "tau"))
