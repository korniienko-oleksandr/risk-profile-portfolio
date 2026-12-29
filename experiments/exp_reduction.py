# -*- coding: utf-8 -*-
"""Експерименти до розд. 3.2.1. Запуск: python3 experiments/exp_reduction.py > results/logs/exp_reduction.log"""
from repo_paths import LOGS
import os
import time
import json

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v_] = "1"  # один потік - порівнянні заміри часу
import numpy as np
from sklearn.covariance import LedoitWolf
import technology_core as tc
from param_qp import LOHI, Problem, build_path, kkt_residual, lipschitz, merge, w_at
from reduction_guarantee import certify, exact_loss, grid_loss, reduce_with_guarantee

ret = tc.load_returns()
ALL = tc.ALL_ASSETS
X = ret[ALL].dropna()
CL = {
    **{a: "equity" for a in tc.EQUITY_ALL},
    **{a: "bonds" for a in tc.BONDS_ALL},
    **{a: "crypto" for a in tc.CRYPTO_ALL},
    **{a: "anchor" for a in tc.ANCHOR_ALL},
}
cls = np.array([CL[a] for a in ALL])
mu = X.mean().values
Sig = LedoitWolf().fit(X.values).covariance_
raw = np.cov(X.values, rowvar=False)
ix = {a: i for i, a in enumerate(ALL)}
out = {}


def sub(I):
    return Problem(Sig[np.ix_(I, I)], mu[I], cls[I])


F = Problem(Sig, mu, cls)
fp, k = build_path(F)
print(f"ПОВНА множина: {len(ALL)} активів, {len(X)} міс.; відрізків {len(merge(fp))}, КП {k}, L={lipschitz(fp):.4f}")
print(
    "  найбільша нев'язка ККТ (2001 точка): %.1e"
    % max(kkt_residual(F, next(q for q in fp if r <= q.hi + 1e-12), r) for r in np.linspace(0, 1, 2001))
)
print(
    "  активи з ненульовою вагою:",
    [ALL[i] for i in range(len(ALL)) if max(max((q.a + q.b * q.lo)[i], (q.a + q.b * q.hi)[i]) for q in fp) > 1e-10],
)

A, clA = tc.build_A_star(ret)
I0 = [ix[a] for a in A]
P0 = Problem(*tc.fit_sigma_mu(ret, A), [clA[a] for a in A])
p0, k0 = build_path(P0)
print(
    f"\nA* (власна матриця Ledoit-Wolf, як у розд. 3.3): злами {[round(q.hi,4) for q in p0[:-1]]}, L={lipschitz(p0):.4f}, КП {k0}"
)
S0, m0 = tc.fit_sigma_mu(ret, A)
print(
    "  найбільша різниця ваг із SLSQP у 2001 точці: %.1e"
    % max(np.abs(w_at(p0, r) - tc.solve_technology(r, S0, m0, A, clA)[0]).max() for r in np.linspace(0, 1, 2001))
)
print(
    "  нев'язка ККТ: %.1e"
    % max(kkt_residual(P0, next(q for q in p0 if r <= q.hi + 1e-12), r) for r in np.linspace(0, 1, 2001))
)


def line(name, I, path, cert=None):
    rel, ab, r_, _ = exact_loss(Sig, mu, cls, I, path, fp)  # точний максимум за R з [0,1]
    gr = grid_loss(Sig, mu, cls, I, path, fp)[:, 1]  # сітка - лише для найменшої втрати
    lm = np.linalg.eigvalsh(Sig[np.ix_(I, I)])[0]
    lr = np.linalg.eigvalsh(raw[np.ix_(I, I)])[0]
    print(
        f"{name:42s} n={len(I):2d} втрата {100*gr.min():.4f}-{100*rel:.4f}% (найбільша за R={r_:.4f}) абс {ab:.2e}"
        + (f" межа {100*cert:.4f}%" if cert is not None else "")
        + f" відр. {len(merge(path))} L={lipschitz(path):.4f} lam_min LW {lm:.3e} сира {lr:.3e}"
    )
    return dict(
        n=len(I),
        min=100 * gr.min(),
        max=100 * rel,
        R_max=r_,
        max_abs=ab,
        bound=None if cert is None else 100 * cert,
        K=len(merge(path)),
        L=lipschitz(path),
        assets=[ALL[i] for i in I],
    )


print("\n--- Реальні дані (спільна матриця Ledoit-Wolf на 28 активах) ---")
pa, _ = build_path(sub(I0))
cA = certify(F.Q, F.c, cls, np.array(I0), sub(I0), pa)
out["A*"] = line("A* (Алгоритм 1, tau=0.9)", I0, pa, max(t[1] for t in cA))
for tau in (0.8, 0.85, 0.95):
    I = [ix[a] for a in tc.build_A_star(ret, tau)[0]]
    p, _ = build_path(sub(I))
    c_ = certify(F.Q, F.c, cls, np.array(I), sub(I), p)
    out[f"tau{tau}"] = line(f"Алгоритм 1, tau={tau}", I, p, max(t[1] for t in c_))
for eps in (0.05, 0.01, 0.001, 1e-9):
    for pr in (False, True):
        t = time.perf_counter()
        r = reduce_with_guarantee(Sig, mu, cls, I0, eps, prune=pr)
        dt = time.perf_counter() - t
        out[f"eps{eps}{'p' if pr else ''}"] = {
            **line(
                f"метод з гарантією eps={eps:g}{' + вилуч. нульових' if pr else ''}", r["I"], r["path"], r["rel_bound"]
            ),
            "iters": r["iters"],
            "ms": 1e3 * dt,
        }
        print(
            "     ",
            f"ітерацій {r['iters']}, КП {r['n_qp']}, {1e3*dt:.1f} мс; додано {[ALL[i] for i in r['I'] if i not in I0]}; лишилось {[ALL[i] for i in r['I']]}",
        )

print("\n--- 200 випадкових підмножин структури 6/1/2/2 ---")
rng = np.random.default_rng(0)
ls, lm, LL = [], [], []
for _ in range(200):
    a = list(rng.choice(tc.EQUITY_ALL, 6, False)) + list(rng.choice(tc.BONDS_ALL, 1)) + tc.CRYPTO_ALL + tc.ANCHOR_ALL
    I = sorted(ix[x] for x in a)
    p, _ = build_path(sub(I))
    v = np.zeros(len(ALL))
    v[I] = w_at(p, 0.5)
    ls.append(100 * (F.J(v) - F.J(w_at(fp, 0.5))) / abs(F.J(w_at(fp, 0.5))))
    lm.append(np.linalg.eigvalsh(Sig[np.ix_(I, I)])[0])
    LL.append(lipschitz(p))
v = np.zeros(len(ALL))
v[I0] = w_at(pa, 0.5)
g0 = 100 * (F.J(v) - F.J(w_at(fp, 0.5))) / abs(F.J(w_at(fp, 0.5)))
out["random"] = dict(median=float(np.median(ls)), share_better=float(np.mean(np.array(ls) < g0)), g0=g0)
print(
    f"втрата за R=0.5: A* {g0:.2f}%, медіана випадкових {np.median(ls):.2f}%, частка кращих за A*: {np.mean(np.array(ls)<g0):.3f}; медіана lam_min {np.median(lm):.3e}; медіана L {np.median(LL):.4f}"
)

print("\n--- Синтетичні множини (факторна модель, T=120) ---")


def synth(n, rng, clusters):
    """6 спільних факторів; якщо clusters - активи утворюють групи по 5 майже однакових."""
    B = rng.normal(0.8, 0.35, (n, 6)) * rng.random(6)
    m = rng.uniform(0.002, 0.015, n)
    s = rng.uniform(0.01, 0.04, n)
    if clusters:
        g = np.arange(n) // 5
        B, m = B[g * 5] + rng.normal(0, 0.02, (n, 6)), m[g * 5] + rng.normal(0, 0.0005, n)
        s = s * 0.25
    X = rng.normal(size=(120, 6)) @ B.T * 0.03 + rng.normal(size=(120, n)) * s + m
    c = np.array(sum([["equity"] * 30, ["bonds"] * 10, ["crypto"] * 5, ["anchor"] * 5], []) * (n // 50))
    return LedoitWolf().fit(X).covariance_, X.mean(0), c


out["synth"] = []
for clusters in (False, True):
    for n in (50, 100, 200, 400):
        rows = []
        fails = 0
        for rep in range(5 if n == 400 else 20):  # n = 400: повна множина рахується близько хвилини
            rng = np.random.default_rng([n, rep, clusters])
            S_, m_, c_ = synth(n, rng, clusters)
            st = sorted(int(i) for k in LOHI for i in rng.choice(np.where(c_ == k)[0], 4, False))
            try:
                t = time.perf_counter()
                r = reduce_with_guarantee(S_, m_, c_, st, 0.01)
                t1 = time.perf_counter() - t
                t = time.perf_counter()
                f, _ = build_path(Problem(S_, m_, c_))
                t2 = time.perf_counter() - t
                rel, ab = exact_loss(S_, m_, c_, r["I"], r["path"], f)[:2]
                kk = max(kkt_residual(r["P"], q, x) for q in r["path"] for x in (q.lo, (q.lo + q.hi) / 2, q.hi))
                rows.append(
                    (
                        r["n_before"],
                        len(r["I"]),
                        r["iters"],
                        100 * r["rel_bound"],
                        100 * rel,
                        len(merge(r["path"])),
                        1e3 * t1,
                        1e3 * t2,
                        kk,
                        ab <= r["abs_bound"] + 1e-12,
                        rel <= 0.01 + 1e-9,
                    )
                )
            except Exception as e:
                fails += 1
                print("   ЗБІЙ", n, rep, clusters, repr(e))
        M = np.array(rows, float)
        d = dict(
            clusters=clusters,
            n=n,
            ok=len(rows),
            fails=fails,
            before=M[:, 0].mean(),
            size=M[:, 1].mean(),
            size_max=M[:, 1].max(),
            iters=M[:, 2].mean(),
            it_max=M[:, 2].max(),
            bound=M[:, 3].mean(),
            true=M[:, 4].mean(),
            true_max=M[:, 4].max(),
            K=M[:, 5].mean(),
            ms=np.median(M[:, 6]),
            ms_full=np.median(M[:, 7]),
            kkt=M[:, 8].max(),
            viol_abs=int((M[:, 9] == 0).sum()),
            viol_eps=int((M[:, 10] == 0).sum()),
        )
        out["synth"].append(d)
        print({k: (round(v, 4) if isinstance(v, float) and k != "kkt" else v) for k, v in d.items()}, flush=True)

print("\n--- Поза вибіркою, лише опис (навчання 57 міс., перевірка 39 міс.) ---")
cut = int(len(ret) * 0.6)
tr, te = ret.iloc[:cut], ret.iloc[cut:]
St = LedoitWolf().fit(tr[ALL].values).covariance_
mt = tr[ALL].mean().values
J0 = sorted(ix[a] for a in tc.build_A_star(tr)[0])
r = reduce_with_guarantee(St, mt, cls, J0, 0.01)
print("A*", len(J0), "-> A_eps", len(r["I"]), [ALL[i] for i in r["I"]])
p, _ = build_path(Problem(St[np.ix_(J0, J0)], mt[J0], cls[J0]))
for R in (0.2, 0.5, 0.8):
    for nm, I, q in (("A*", J0, p), ("A_eps", r["I"], r["path"])):
        print(
            " ", R, nm, {k: round(float(v), 4) for k, v in tc.perf_stats(w_at(q, R), te[[ALL[i] for i in I]]).items()}
        )
json.dump(out, open(LOGS / "exp_reduction.json", "w"), ensure_ascii=False, default=float, indent=1)
