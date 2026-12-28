# -*- coding: utf-8 -*-
"""Перевірка межі відхилення на множині A* для випадкового лісу праці [2] (порівняння до розд. 3.10).
Запуск: python3 experiments/exp_certificate_article.py > results/logs/exp_certificate_article.log"""
from repo_paths import DATA, LOGS
import json
import numpy as np
import pandas as pd
import technology_core as tc
from sklearn.ensemble import RandomForestRegressor
from scipy.optimize import nnls

ret = tc.load_returns()
ret.index = pd.to_datetime(ret.index).to_period("M")
rate = pd.read_csv(DATA / "usduah_monthly.csv", index_col=0, parse_dates=True)["usduah"]
rate.index = rate.index.to_period("M")
chg = rate.pct_change()
# ОВДП: дані з parse_ovdp.py (% річних -> місячний еквівалент)
y = pd.read_csv(DATA / "ovdp_clean.csv", index_col=0)
y.index = pd.PeriodIndex(y.index, freq="M")
assert list(y.index) == list(ret.index)
monthly = lambda v: (1 + v / 100) ** (1 / 12) - 1
ret["ovdp_uah"] = monthly(y["uah"]).values
# місяць без розміщень у доларах: остання відома ставка + фактична зміна курсу (для всіх періодів)
ret["ovdp_fx"] = (1 + monthly(y["usd"].ffill()).values) * (1 + chg.reindex(ret.index).values) - 1
assert not ret[["ovdp_uah", "ovdp_fx"]].isna().any().any()
ret_eval, FX = ret, True
n_no_usd = y["usd"].isna()
A, cls = tc.build_A_star(ret)
Sigma, mu = tc.fit_sigma_mu(ret, A)
n, lam = len(A), 0.5
Q, c = 2 * lam * Sigma, -(1 - lam) * mu

# G w <= g0 + g1 R
rows, g0, g1 = [], [], []


def add(r, a, b):
    rows.append(r)
    g0.append(a)
    g1.append(b)


for i in range(n):
    e = np.eye(n)[i]
    add(-e, 0, 0)
    add(e, 0.35, -0.10)
lohi = {
    "equity": ((0.05, 0.45), (0.30, 0.50)),
    "bonds": ((0, 0.10), (0.25, 0.15)),
    "crypto": ((0, 0), (0, 0.15)),
    "anchor": ((0.60, -0.50), (0.90, -0.40)),
}
for k, (lo, hi) in lohi.items():
    ind = np.array([float(cls[a] == k) for a in A])
    add(ind, hi[0], hi[1])
    if k != "crypto":
        add(-ind, -lo[0], -lo[1])
G, g0, g1 = np.array(rows), np.array(g0, float), np.array(g1, float)


def qp(R):
    """розв'язок задачі методом SLSQP"""
    w, res = tc.solve_technology(R, Sigma, mu, A, cls)
    return w


def segment(R):
    """афінний шматок w=a+bR, чинний навколо R, та його права межа"""
    w = qp(R)
    h = g0 + g1 * R
    act = [i for i in range(len(G)) if h[i] - G[i] @ w < 1e-6]
    base = [np.ones(n)]
    S = []
    for i in act:
        if np.linalg.matrix_rank(np.array(base + [G[i]]), tol=1e-9) > len(base):
            base.append(G[i])
            S.append(i)
    B = np.array(base)
    m = len(B)
    K = np.block([[Q, B.T], [B, np.zeros((m, m))]])
    x0 = np.linalg.solve(K, np.r_[-c, 1, g0[S]])
    x1 = np.linalg.solve(K, np.r_[np.zeros(n), 0, g1[S]])
    a, b = x0[:n], x1[:n]
    # межі: неактивні обмеження та знаки множників
    lo, hi = -np.inf, np.inf
    conds = [(g0[i] - G[i] @ a, g1[i] - G[i] @ b) for i in range(len(G)) if i not in S]
    conds += [(x0[n + 1 + j], x1[n + 1 + j]) for j in range(len(S))]
    for p, s in conds:  # p + s R >= 0
        if s < -1e-10:
            hi = min(hi, -p / s)
        elif s > 1e-10:
            lo = max(lo, -p / s)
    return a, b, lo, hi


segs, R = [], 0.0
while R < 1 - 1e-9:
    for step in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
        a, b, lo, hi = segment(min(R + step, 1 - 1e-7))
        if hi > R + step and lo <= R + 1e-9:
            break  # lo <= R: між відрізками немає пропущених
    else:
        raise SystemExit(f"segment fail at {R}")
    end = min(hi, 1.0)
    segs.append((R, end, a, b))
    R = end

bps = [s[0] for s in segs] + [1.0]


def w_exact(R):
    for l, h, a, b in segs:
        if R <= h + 1e-12:
            return a + b * R
    return segs[-1][2] + segs[-1][3] * R


L = max(np.linalg.norm(s[3]) for s in segs)
grid = np.linspace(0, 1, 2001)
err = max(np.abs(w_exact(r) - qp(r)).max() for r in grid)
jumps = max(
    np.abs((segs[i][2] + segs[i][3] * segs[i][1]) - (segs[i + 1][2] + segs[i + 1][3] * segs[i][1])).max()
    for i in range(len(segs) - 1)
)
print("A*", A, {k: sum(cls[a] == k for a in A) for k in lohi})
print("segments", len(segs), "breakpoints", np.round(bps, 4).tolist())
print("slopes", [round(float(np.linalg.norm(s[3])), 4) for s in segs])
print("L", L, "max|exact-SLSQP|", err, "max jump", jumps)


def kkt_residual(R):
    w = w_exact(R)
    h = g0 + g1 * R
    act = G[h - G @ w < 1e-8]
    M = np.column_stack([np.ones(n), -np.ones(n), act.T])
    z, rnorm = nnls(M, -(Q @ w + c))  # множник бюджету вільного знаку, решта невід'ємні
    return max(rnorm, float((G @ w - h).max()), abs(w.sum() - 1))


kkt = max(kkt_residual(r) for r in np.linspace(0, 1, 2001))
print("KKT residual", kkt)


# ---- ML: split conformal
def run(seed):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, n_samples=6000)
    idx = rng.permutation(6000)
    tr, cal, te = idx[:3000], idx[3000:4500], idx[4500:]
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng)
    M = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Ve, Ce)
    out = {}
    for rate in (0.0, 0.25, 0.5):

        def mask(X):
            X = X.copy()
            X[rng.random(X.shape) < rate] = -1.0
            return X

        ec = np.abs(M.predict(mask(V[cal])) - C[cal])
        pt = np.clip(M.predict(mask(V[te])), 0, 1)
        e = np.abs(pt - C[te])
        pc_ = np.clip(M.predict(mask(V[cal])), 0, 1)
        sc = np.array([np.linalg.norm(w_exact(t) - w_exact(p)) for p, t in zip(pc_, C[cal])])
        for alpha in (0.10, 0.05):
            qw = np.sort(sc)[int(np.ceil((len(sc) + 1) * (1 - alpha))) - 1]
            q = np.sort(ec)[int(np.ceil((len(ec) + 1) * (1 - alpha))) - 1]
            dw, delta, dt, tau = [], [], [], []
            for rh, rt in zip(pt, C[te]):
                w0 = w_exact(rh)
                dw.append(np.linalg.norm(w_exact(rt) - w0))
                lo, hi = max(0, rh - q), min(1, rh + q)
                pts = [lo, hi] + [x for x in bps if lo < x < hi]
                delta.append(max(np.linalg.norm(w_exact(x) - w0) for x in pts))
                # та сама межа в L1: частка капіталу, яку довелося б перерозподілити
                dt.append(np.abs(w_exact(rt) - w0).sum() / 2)
                tau.append(max(np.abs(w_exact(x) - w0).sum() / 2 for x in pts))
            dw, delta, dt, tau = map(np.array, (dw, delta, dt, tau))
            out[f"{rate}|{alpha}"] = dict(
                tau_mean=tau.mean(),
                tau_min=tau.min(),
                tau_max=tau.max(),
                cov_tau=(dt <= tau + 1e-9).mean(),
                mae=e.mean(),
                q=q,
                cov_R=(e <= q).mean(),
                cov_w=(dw <= delta + 1e-9).mean(),
                dw_mean=dw.mean(),
                L_mae=L * e.mean(),
                dw_max=dw.max(),
                delta_mean=delta.mean(),
                delta_med=np.median(delta),
                Lq=L * q,
                viol_mae=(dw > L * e.mean()).mean(),
                qw=qw,
                cov_qw=(dw <= qw).mean(),
                share_Lq=(delta >= L * q - 1e-9).mean(),
                share_tight=(delta < qw).mean(),
                min_ratio=(delta / (L * q)).min(),
                n_hi=int((pt > 0.6).sum()),
                cov_R_hi=(e[pt > 0.6] <= q).mean(),
                cov_w_hi=(dw[pt > 0.6] <= delta[pt > 0.6] + 1e-9).mean(),
            )
    return out


runs = [run(s) for s in range(42, 52)]
for k in runs[0]:
    print(
        k,
        {
            m: (round(float(np.mean([r[k][m] for r in runs])), 4), round(float(np.std([r[k][m] for r in runs])), 4))
            for m in runs[0][k]
        },
    )
# приклад для двох прогнозів: діапазони часток класів на конформному інтервалі
q_ex = float(np.mean([r["0.0|0.1"]["q"] for r in runs]))
examples = []
for rh in (0.2, 0.7):
    lo, hi = max(0, rh - q_ex), min(1, rh + q_ex)
    W = np.array([w_exact(x) for x in [rh, lo, hi] + [x for x in bps if lo < x < hi]])
    ex = dict(rh=rh, lo=lo, hi=hi, tau=float((np.abs(W - W[0]).sum(1) / 2).max()))
    for k in lohi:
        share = W[:, [i for i, a in enumerate(A) if cls[a] == k]].sum(1)
        ex[k] = (float(share[0]), float(share.min()), float(share.max()))
    examples.append(ex)
    print(ex)
cut = int(len(ret) * 0.6)
train, test = ret.iloc[:cut], ret.iloc[cut:]
At, ct = tc.build_A_star(train)
tr = train[At].dropna()
te_ = ret_eval.iloc[cut:][At].dropna()
assert len(te_) == len(test)
St = tc.LedoitWolf().fit(tr.values).covariance_
mt = tr.mean().values
ports = [(R_, tc.solve_technology(R_, St, mt, At, ct)[0]) for R_ in (0.2, 0.5, 0.8)]
ports += [("eq", np.ones(len(At)) / len(At)), ("mv", tc.solve_markowitz(St, mt))]
bt = [dict(name=str(k), **tc.perf_stats(w_, te_)) for k, w_ in ports]
# перевірка причини нижчої волатильності: та сама задача без верхньої межі на криптоактиви
_orig = tc.bounds_at
tc.bounds_at = lambda R: dict(_orig(R), crypto=(0.0, 1.0))
nocap = {str(R_): tc.perf_stats(tc.solve_technology(R_, St, mt, At, ct)[0], te_)["ann_vol"] for R_ in (0.2, 0.5, 0.8)}
tc.bounds_at = _orig
print("без межі на криптоактиви:", nocap)
btinfo = dict(
    n_train=len(train),
    n_test=len(test),
    n_test_full=len(test[At].dropna()),
    n_train_full=len(tr),
    n_filled=int(n_no_usd.iloc[cut:].sum()),
    n_no_usd=int(n_no_usd.sum()),
    test_start=str(ret.index[cut]),
    test_end=str(ret.index[-1]),
    n_assets=len(At),
)
for row in bt:
    print(row)
print(btinfo)
meta = dict(
    fx=FX,
    months=len(ret),
    full=len(ret[A].dropna()),
    n=n,
    per_class={k: sum(cls[a] == k for a in A) for k in lohi},
    kkt=kkt,
    grid_diff=err,
)
json.dump(
    dict(
        examples=examples,
        q_ex=q_ex,
        nocap=nocap,
        bt=bt,
        btinfo=btinfo,
        meta=meta,
        L=L,
        bps=bps,
        A=A,
        runs=runs,
        segs=[(s[0], s[1], s[2].tolist(), s[3].tolist()) for s in segs],
    ),
    open(LOGS / "exp_certificate_article.json", "w"),
    default=float,
    ensure_ascii=False,
)
