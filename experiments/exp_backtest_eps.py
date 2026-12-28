# -*- coding: utf-8 -*-
"""Розд. 3.4 на робочій множині A_eps: (1) навчання 57 / перевірка 39 міс.; (2) парний bootstrap;
(3) п'ять щорічних блоків; (4) bootstrap ваг; (5) чутливість до lambda; (6) внесок персоналізації;
(7) той самий розрахунок у доларах. Запуск: python3 experiments/exp_backtest_eps.py > results/logs/exp_backtest_eps.log"""
from repo_paths import DATA, LOGS
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import technology_core as tc
from param_qp import LOHI, Problem, build_path, lipschitz, merge, solve_qp
from working_set import CLASS_OF, PathEval, build_working_set, full_statistics
from reduction_guarantee import true_loss

ret = tc.load_returns()
ALL = tc.ALL_ASSETS
cut = 57
CL = np.array([CLASS_OF[a] for a in ALL])
RS = (0.2, 0.5, 0.8)
KS = list(LOHI)
fx = pd.read_csv(DATA / "usduah_monthly.csv", index_col=0)["usduah"].pct_change()
fx.index = [i[:7] for i in fx.index]
chg = fx.loc[[i[:7] for i in ret.index]].values


def embed(assets, w):
    v = np.zeros(28)
    v[[ALL.index(a) for a in assets]] = w
    return v


def st(v, te):
    s = tc.perf_stats(v, te)
    return [s["ann_return"], s["ann_vol"], s["sharpe"], s["max_drawdown"]]


def show(n, s):
    print(f"  {n:46s} дох. {100*s[0]:6.2f}%  вол. {100*s[1]:6.2f}%  відн. {s[2]:5.2f}  просадка {100*s[3]:6.2f}%")


def portfolios(tr):
    ws = build_working_set(tr)
    W = PathEval(ws["path"])
    P = {f"R={R}": embed(ws["assets"], W.W(R)[0]) for R in RS}
    S28, m28, _ = full_statistics(tr)
    A, cl = tc.build_A_star(tr)
    SA, mA = tc.fit_sigma_mu(tr, A)
    P["1/N, 28"] = np.full(28, 1 / 28)
    P["Марковіц, 28"] = tc.solve_markowitz(S28, m28)
    P["1/N, A*"] = embed(A, np.full(len(A), 1 / len(A)))
    P["Марковіц, A*"] = embed(A, tc.solve_markowitz(SA, mA))
    P["1/N, A_eps"] = embed(ws["assets"], np.full(len(ws["assets"]), 1 / len(ws["assets"])))
    P["Марковіц, A_eps"] = embed(ws["assets"], tc.solve_markowitz(ws["Sigma"], ws["mu"]))
    for R in RS:
        P[f"A*, R={R}"] = embed(A, tc.solve_technology(R, SA, mA, A, cl)[0])
    return ws, W, P


out = {}


def main_test(ret, title):
    print(f"\n===== 1. {title}: навчання {cut}, перевірка {len(ret)-cut} міс. =====")
    tr, te = ret.iloc[:cut], ret.iloc[cut:]
    ws, W, P = portfolios(tr)
    print("  A_eps:", ws["assets"], "із A*:", ws["start"], f"межа {100*ws['rel_bound']:.3f}%")
    res = {}
    for n, v in P.items():
        res[n] = st(v, te)
        show(n, res[n])
    for R in RS:
        print("   ваги R=", R, {a: round(x, 3) for a, x in zip(ws["assets"], W.W(R)[0]) if x > 1e-6})
    return ws, W, P, tr, te, res


ws, W, P, tr, te, out["uah"] = main_test(ret, "ГРИВНЯ")

print("\n===== 2. Парний bootstrap =====")
T = len(te)
names = [f"R={R}" for R in RS] + ["1/N, 28", "Марковіц, 28"]
X = {n: te.values @ P[n] for n in names}


def boot(B, seed):
    ix = np.random.default_rng(seed).integers(0, T, (B, T))
    V, S = {}, {}
    for n in names:
        Z = X[n][ix]
        V[n] = Z.std(1, ddof=1) * 12**0.5
        S[n] = ((1 + Z.mean(1)) ** 12 - 1) / V[n]
    return V, S


b1, b2 = boot(1000, 42), boot(20000, 43)
pc = np.percentile
for n in names:
    print(
        f"  {n:14s} відн. {out['uah'][n][2]:.2f} [{pc(b1[1][n],2.5):.2f}; {pc(b1[1][n],97.5):.2f}]  вол. {out['uah'][n][1]:.3f} [{pc(b1[0][n],2.5):.3f}; {pc(b1[0][n],97.5):.3f}]"
    )
for lab, k in (("волатильності", 0), ("відношення дохідність/волатильність", 1)):
    print("  різниці", lab)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            d, e = b1[k][a] - b1[k][b], b2[k][a] - b2[k][b]
            l, h, L_, H_ = pc(d, 2.5), pc(d, 97.5), pc(e, 0.25), pc(e, 99.75)
            print(
                f"    {a} - {b}: [{l:+.3f}; {h:+.3f}] {'так' if l*h>0 else 'ні'} | 99,5% [{L_:+.3f}; {H_:+.3f}] {'так' if L_*H_>0 else 'ні'}"
            )


def blocks(ret, title, verbose=True):
    print(f"\n===== 3. П'ять щорічних блоків, {title}, витрати 10 б.п. обороту =====")
    rec = {n: [] for n in names}
    prev = {}
    for s in range(36, 96, 12):
        w_, W_, P_ = portfolios(ret.iloc[:s])
        t_ = ret.iloc[s : s + 12]
        if verbose:
            print("  блок", t_.index[0][:7], t_.index[-1][:7], "A_eps:", w_["assets"])
        for n in names:
            v = P_[n]
            to = np.abs(v - prev[n]).sum() if n in prev else 0.0
            r = t_.values @ v
            r[0] -= to * 0.001
            prev[n] = v
            cum = np.cumprod(1 + r)
            vol = r.std(ddof=1) * 12**0.5
            a = (1 + r.mean()) ** 12 - 1
            rec[n].append((a, vol, a / vol, (cum / np.maximum.accumulate(cum) - 1).min(), to * 0.001))
    for n in names:
        M = np.array(rec[n])
        print(
            f"  {n:14s} сер. відн. {M[:,2].mean():.2f} (ст.відх. {M[:,2].std(ddof=1):.2f}); сер. вол. {M[:,1].mean():.3f}; найгірша просадка {M[:,3].min():.3f}; витрати {100*M[:,4].sum():.2f}% | вол. по блоках {M[:,1].round(3).tolist()} | відн. {M[:,2].round(2).tolist()} | просадки {M[:,3].round(3).tolist()}"
        )
    return {n: np.array(v).tolist() for n, v in rec.items()}


out["blocks"] = blocks(ret, "гривня")

print("\n===== 4. Bootstrap ваг (R = 0,5; 300 повторів на навчальному періоді; множина A_eps фіксована) =====")
np.random.seed(42)
Z = tr[ws["assets"]].values
WB = []
from sklearn.covariance import LedoitWolf

for _ in range(300):
    z = Z[np.random.choice(cut, cut)]
    pr = Problem(LedoitWolf().fit(z).covariance_, z.mean(0), [ws["class_of"][a] for a in ws["assets"]])
    WB.append(solve_qp(pr, 0.5)[0])
WB = np.array(WB)
sd = WB.std(0)
print("  ст.відх. ваг:", dict(zip(ws["assets"], sd.round(3))), f"середнє {sd.mean():.3f}, найбільше {sd.max():.3f}")
w0 = W.W(0.5)[0]
print(
    f"  перерозподіл капіталу відносно базових ваг: середній {(.5*np.abs(WB-w0).sum(1)).mean():.3f}, 90-й процентиль {np.percentile(.5*np.abs(WB-w0).sum(1),90):.3f}"
)
np.save(LOGS / "boot_weights_eps.npy", WB)
out["boot_assets"] = ws["assets"]

print("\n===== 5. Чутливість до lambda (A_eps будується заново для кожного lambda) =====")
G = {}
for lam in np.round(np.arange(0.1, 0.95, 0.1), 1):
    w_ = build_working_set(tr, lam=lam)
    E_ = PathEval(w_["path"])
    G[float(lam)] = [st(embed(w_["assets"], E_.W(R)[0]), te) for R in RS]
    print("  ", lam, len(w_["assets"]), [[round(x, 3) for x in s[:3]] for s in G[float(lam)]])
for i, R in enumerate(RS):
    o = sorted(G, key=lambda l: -G[l][i][2])
    print("  R", R, "місце lambda=0.5:", o.index(0.5) + 1, "найкраще", o[0])
out["lam"] = G

print("\n===== 6. ВНЕСОК ПЕРСОНАЛІЗАЦІЇ =====")
S28, m28, _ = full_statistics(tr)
F = Problem(S28, m28, CL)
ff, _ = build_path(F)


def solve_mod(R, drop):  # та сама задача на A без частини обмежень
    keep = np.ones(len(F.g0), bool)
    for j, (k, sg) in enumerate(F.class_rows):
        if (k, sg) in drop:
            keep[56 + j] = False
    Q = object.__new__(Problem)
    Q.__dict__.update(F.__dict__)
    Q.G, Q.g0, Q.g1 = F.G[keep], F.g0[keep], F.g1[keep]
    return solve_qp(Q, R)[0]


cl_sh = lambda v: {k: v[CL == k].sum() for k in KS}
allr = [(k, s) for k in KS for s in (1, -1)]
variants = {
    "повна модель (на A)": [],
    "без нижньої межі ОВДП": [("anchor", -1)],
    "без жодних меж для ОВДП": [("anchor", -1), ("anchor", 1)],
    "лише нижня межа ОВДП": [x for x in allr if x != ("anchor", -1)],
    "без меж класів": allr,
}
out["ablation"] = {}
for R in RS:
    print(f"  R = {R}")
    show("технологія, A_eps", out["uah"][f"R={R}"])
    for n, d in variants.items():
        v = solve_mod(R, d)
        s = st(v, te)
        out["ablation"][f"{R}|{n}"] = s + [cl_sh(v)]
        show(f"{n}; ОВДП {v[CL=='anchor'].sum():.2f}, крипто {v[CL=='crypto'].sum():.2f}", s)
    a = P[f"R={R}"][CL == "anchor"].sum()
    v = np.where(CL == "anchor", a / 2, (1 - a) / 26)
    s = st(v, te)
    out["ablation"][f"{R}|проста"] = s
    show(f"та сама частка ОВДП ({a:.2f}), решта порівну", s)
    cs = cl_sh(P[f"R={R}"])
    v = sum(np.where(CL == k, cs[k] / (CL == k).sum(), 0) for k in KS)
    s = st(v, te)
    out["ablation"][f"{R}|класи"] = s
    show("ті самі частки класів, усередині порівну", s)
rng = np.random.default_rng(42)
V_, C_ = tc._make_synthetic_dataset(rng, 6000)
print(
    f"  розподіл профілів у синтетичній вибірці: середнє {C_.mean():.3f}, квартилі {np.percentile(C_,[25,50,75]).round(3)}; частка >0,6: {(C_>.6).mean():.3f}"
)
print("  Єдиний профіль для всіх (навчання 57 міс.):")
for R0 in (0.2, round(float(C_.mean()), 2), 0.5, 0.8):
    show(f"усі отримують w(R0), R0={R0}", st(embed(ws["assets"], W.W(R0)[0]), te))


# порушення індивідуальних меж C(R): скільки капіталу треба перемістити, щоб портфель став допустимим для профілю R
def repair(v, R):  # LP: min 1/2 ||x - v||_1, x з Omega(R)
    n = 28
    h = F.g0 + F.g1 * R
    A = np.hstack([F.G, np.zeros((len(h), n))])
    I = np.eye(n)
    r = linprog(
        np.r_[np.zeros(n), np.full(n, 0.5)],
        A_ub=np.vstack([A, np.hstack([I, -I]), np.hstack([-I, -I])]),
        b_ub=np.r_[h + 1e-9, v, -v],
        A_eq=np.r_[np.ones(n), np.zeros(n)][None],
        b_eq=[1],
        bounds=[(0, None)] * (2 * n),
        method="highs",
    )
    return r.fun


wsF = build_working_set(ret)
EF = PathEval(wsF["path"])
emb = lambda R: embed(wsF["assets"], EF.W(R)[0])
JF = lambda v: F0.J(v)
S0, m0, _ = full_statistics(ret)
F0 = Problem(S0, m0, CL)


def pop(seed, full=True):
    rng = np.random.default_rng(seed)
    V, C = tc._make_synthetic_dataset(rng, 6000)
    ix = rng.permutation(6000)
    a, t = ix[:3000], ix[4500:4900]
    M = tc.fit_profile_model(V[a], C[a], rng, seed)
    X12 = V[t]
    o5 = M.order_[:5]
    X5 = np.full((400, 12), -1.0)
    X5[:, o5] = V[t][:, o5]
    R = C[t]
    res = {}
    for n, rh in (
        ("персональний, 12 відповідей", np.clip(M.predict(X12), 0, 1)),
        ("персональний, 5 відповідей", np.clip(M.predict(X5), 0, 1)),
        ("єдиний R0 = середнє навчальної вибірки", np.full(400, C[a].mean())),
        ("єдиний R0 = 0,5", np.full(400, 0.5)),
        (
            "три категорії (0,2; 0,5; 0,8) за прогнозом",
            np.array([0.2, 0.5, 0.8])[np.abs(np.clip(M.predict(X12), 0, 1)[:, None] - [0.2, 0.5, 0.8]).argmin(1)],
        ),
    ):
        rp = np.array([repair(emb(x), r) for x, r in zip(rh, R)])
        dv = 0.5 * np.abs(EF.W(rh) - EF.W(R)).sum(1)
        cr = np.array([emb(x)[CL == "crypto"].sum() - 0.15 * r for x, r in zip(rh, R)])
        an = np.array([0.6 - 0.5 * r - emb(x)[CL == "anchor"].sum() for x, r in zip(rh, R)])
        res[n] = [
            rp.mean(),
            np.percentile(rp, 90),
            (rp > 0.05).mean(),
            dv.mean(),
            np.percentile(dv, 90),
            (dv > 0.10).mean(),
            np.abs(rh - R).mean(),
            np.maximum(cr, 0).mean(),
            np.maximum(an, 0).mean(),
            (rp > 1e-6).mean(),
        ]
    return res


PR = [pop(s) for s in range(42, 52)]
out["population"] = {}
print("  Відповідність індивідуальним обмеженням C(R), 10 генерацій по 400 респондентів, A_eps на 96 міс.:")
for n in PR[0]:
    M = np.array([p[n] for p in PR])
    m, s = M.mean(0), M.std(0, ddof=1)
    out["population"][n] = [m.tolist(), s.tolist()]
    print(
        f"   {n:44s} |R'-R| {m[6]:.3f}; порушення C(R): капітал до переміщення сер. {100*m[0]:.2f}% (±{100*s[0]:.2f}), 90-й проц. {100*m[1]:.1f}%, понад 5% капіталу у {100*m[2]:.1f}% (±{100*s[2]:.1f}), будь-яке порушення {100*m[9]:.0f}%; відстань до w(R): сер. {100*m[3]:.1f}% (±{100*s[3]:.2f}), 90-й проц. {100*m[4]:.1f}%, понад 10% у {100*m[5]:.1f}%"
    )

print("\n===== 7. ВАЛЮТА: ті самі дані в доларах США =====")
usd = (1 + ret).div(1 + chg, axis=0) - 1
_, _, _, _, _, out["usd"] = main_test(usd, "ДОЛАР")
out["blocks_usd"] = blocks(usd, "долар", False)
for nm, d in (("гривня", ret), ("долар", usd)):
    A, cl = tc.build_A_star(d)
    w_ = build_working_set(d)
    S_, m_, c_ = full_statistics(d)
    ix = [ALL.index(a) for a in A]
    p_, _ = build_path(Problem(S_[np.ix_(ix, ix)], m_[ix], c_[ix]))
    f_, _ = build_path(Problem(S_, m_, c_))
    print(
        f"  {nm}: A* {A}; втрата A* до {100*true_loss(S_, m_, c_, ix, p_, f_)[0]:.2f}%, L(A*)={lipschitz(p_):.3f}; A_eps {w_['assets']}, втрата {100*true_loss(S_, m_, c_, w_['I'], w_['path'], f_)[0]:.4f}%, межа {100*w_['rel_bound']:.3f}%, відрізків {len(merge(w_['path']))}, L={lipschitz(w_['path']):.3f}"
    )
    print(
        "    річна волатильність ОВДП: грн %.4f, вал %.4f; річна дохідність %.4f, %.4f; кореляція з VTI %.2f, %.2f"
        % (
            *(d[tc.ANCHOR_ALL].std() * 12**0.5),
            *((1 + d[tc.ANCHOR_ALL].mean()) ** 12 - 1),
            *d[tc.ANCHOR_ALL].corrwith(d["VTI"]),
        )
    )
    out["ws_" + nm] = w_["assets"]
    E_ = PathEval(w_["path"])
    out["W_" + nm] = [embed(w_["assets"], E_.W(r)[0]).tolist() for r in (0, 0.2, 0.5, 0.8, 1)]
print(
    "  перерозподіл капіталу між портфелями, побудованими в гривні й у доларах (R=0; 0,2; 0,5; 0,8; 1):",
    [round(0.5 * float(np.abs(np.array(a) - b).sum()), 3) for a, b in zip(out["W_гривня"], out["W_долар"])],
)
print(
    "  зміна курсу: липень 2022 %.1f%%; березень 2020 %.1f%%; за 57 навчальних міс. %.1f%%, за 39 тестових %.1f%%; ст.відх. за міс. без липня 2022: %.2f%%, з ним %.2f%%"
    % (
        100 * fx["2022-07"],
        100 * fx["2020-03"],
        100 * (np.prod(1 + chg[:cut]) - 1),
        100 * (np.prod(1 + chg[cut:]) - 1),
        100 * np.std(chg[[i[:7] != "2022-07" for i in ret.index]], ddof=1),
        100 * np.std(chg, ddof=1),
    )
)
no = ret[[i[:7] != "2022-07" for i in ret.index]]
w_ = build_working_set(no)
E_ = PathEval(w_["path"])
print(
    "  гривня без липня 2022 р.: A_eps",
    w_["assets"],
    f"L={E_.L:.3f}; відмінність портфелів",
    [
        round(0.5 * float(np.abs(embed(w_["assets"], E_.W(r)[0]) - np.array(b)).sum()), 3)
        for r, b in zip((0, 0.2, 0.5, 0.8, 1), out["W_гривня"])
    ],
)
json.dump(out, open(LOGS / "exp_backtest_eps.json", "w"), ensure_ascii=False, default=float)
