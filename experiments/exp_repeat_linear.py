# -*- coding: utf-8 -*-
"""Розд. 3.7.2: (а) стійкість скорочення анкети за повторного формування вибірок;
(б) точність моделей профілю: ліс праці [2] (rf), лінійні моделі з різним кодуванням пропусків (avail - окрема регресія
для кожного набору наявних відповідей), гібридна модель (hyb) та її складові, теоретична межа (bound). Нові генерації 200..299 (в exp_questionnaire.py - 100..119).
Запуск: python3 experiments/exp_repeat_linear.py [кількість; для адитивної моделі - половина] > results/logs/exp_repeat_linear.log"""
from repo_paths import LOGS
import sys
import json
import time
import numpy as np
from scipy.stats import t as student
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import technology_core as tc
from exp_hybrid_check import bayes

K = tc.K_QUESTIONS
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ORD = ("imp", "fixed", "corr", "rand", "rf_imp")


def gen_add(rng, N):
    r = rng.beta(2, 2, N)
    V = np.clip(r[:, None] + rng.normal(0, 0.12, (N, K)), 0, 1)
    V[:, 3] = np.clip(1 - r + rng.normal(0, 0.12, N), 0, 1)
    V[:, 8] = np.clip(1 - r + rng.normal(0, 0.15, N), 0, 1)
    return V, np.clip(r + rng.normal(0, 0.05, N), 0, 1)


GEN = {"mult": tc._make_synthetic_dataset, "add": gen_add}

# ---- подання пропусків; mean, med оцінено лише за навчальними анкетами ----
ii, jj = np.triu_indices(K)


def feats(kind, X, mean, med):
    M = X < 0
    f = lambda v: np.where(M, v, X)
    if kind == "m1":
        return X
    if kind == "ind":
        return np.hstack([np.where(M, 0, X), M])  # індикатор + нуль: окремий коефіцієнт кожного пропуску
    if kind == "mean":
        return f(mean)
    if kind == "med":
        return f(med)
    if kind == "mean_ind":
        return np.hstack([f(mean), M])
    if kind == "quad":  # центровані відповіді, попарні добутки, індикатори
        Z = f(mean) - mean
        return np.hstack([Z, Z[:, ii] * Z[:, jj], M])


GR = (tc.WILLINGNESS_IDX, tc.CAPACITY_IDX)


def fac(X, g=GR):  # tc.factor_features для довільного поділу питань на дві групи
    O = X >= 0
    Z = X.copy()
    rv = list(tc.REVERSED_QUESTIONS)
    Z[:, rv] = 1 - X[:, rv]
    c, m_ = [], []
    for j in g:
        n = O[:, j].sum(1)
        m = (np.where(O[:, j], Z[:, j], 0).sum(1) + 1.0) / (n + 2)
        c += [m, n]
        m_.append(m)
    return np.column_stack([X] + c + [m_[0] * m_[1]])


def two_stage(f, Ve, Ce, seed):  # лінійна модель на ознаках f + ліс на залишках
    F = f(Ve)
    a = LinearRegression().fit(F, Ce)
    b = RandomForestRegressor(300, min_samples_leaf=20, max_features=5, n_jobs=-1, random_state=seed).fit(
        F, Ce - a.predict(F)
    )
    return lambda X: a.predict(f(X)) + b.predict(f(X))


NEW = ("hyb", "lin_fac", "rf_fac", "hyb_raw", "hyb_wrong")
LIN = ("m1", "mean", "med", "ind", "mean_ind", "quad")
RATES = (0.0, 0.1, 0.25, 0.5, 0.75)
r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / y.var())
quant = lambda s, a=0.1: float(np.sort(s)[int(np.ceil((len(s) + 1) * (1 - a))) - 1])


def run(seed, gen):
    rng = np.random.default_rng(seed)
    V, C = GEN[gen](rng, 6000)
    tr, ca, te = np.split(np.arange(6000), [3000, 4500])
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng, reps=5, uniform_reps=5)
    rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(Ve, Ce)
    mean, med = V[tr].mean(0), np.median(V[tr], 0)
    mods = {"rf": lambda X: rf.predict(X)}
    for k in LIN:
        lm = LinearRegression().fit(feats(k, Ve, mean, med), Ce)
        mods[k] = lambda X, lm=lm, k=k: lm.predict(feats(k, X, mean, med))
    # лінійна регресія за наявними відповідями: окремі оптимальні коефіцієнти для кожного набору пропусків,
    # обчислені з коваріацій повних навчальних анкет (без аугментації)
    Sg = np.cov(np.c_[V[tr], C[tr]], rowvar=False)
    Svv, Svc, mc = Sg[:K, :K], Sg[:K, K], C[tr].mean()

    def avail(X):
        O = X >= 0
        G = Svv[None] * (O[:, :, None] & O[:, None, :]) + np.eye(K)[None] * (~O)[:, :, None]
        b = np.linalg.solve(G, (Svc * O)[:, :, None])[:, :, 0]
        return mc + (np.where(O, X - mean, 0) * b).sum(1)

    mods["avail"] = avail
    # ---- гібридна модель і її складові ----
    H = tc.HybridProfileModel(seed).fit(Ve, Ce)
    assert np.allclose(fac(V[te]), tc.factor_features(V[te]))
    mods["hyb"] = H.predict
    mods["lin_fac"] = lambda X: H.linear.predict(fac(X))  # без лісу: лише лінійна модель на факторних ознаках
    rfac = RandomForestRegressor(300, min_samples_leaf=20, max_features=5, n_jobs=-1, random_state=seed).fit(
        fac(Ve), Ce
    )
    mods["rf_fac"] = lambda X: rfac.predict(fac(X))  # без лінійної частини
    mods["hyb_raw"] = two_stage(lambda X: feats("ind", X, mean, med), Ve, Ce, seed)  # без факторних ознак
    pm = np.random.default_rng(seed + 10**6).permutation(K)
    wg = (sorted(pm[:6]), sorted(pm[6:]))
    mods["hyb_wrong"] = two_stage(lambda X: fac(X, wg), Ve, Ce, seed)  # випадковий поділ на групи
    mods["bound"] = lambda X: bayes(X, gen)
    if gen == "mult" and seed < 210:  # RF із замінами пропусків - контроль, 10 генерацій
        rf2 = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(
            feats("mean_ind", Ve, mean, med), Ce
        )
        mods["rf_mean_ind"] = lambda X: rf2.predict(feats("mean_ind", X, mean, med))
    out = dict(miss={}, k={}, q={})
    mk = {r: (rng.random((1500, K)) < r, rng.random((1500, K)) < r) for r in RATES}
    for nm, p in mods.items():
        for r in RATES:
            pt = np.clip(p(np.where(mk[r][1], -1, V[te])), 0, 1)
            out["miss"][f"{nm}|{r}"] = (r2(C[te], pt), float(np.abs(pt - C[te]).mean()))
            if r in (0.0, 0.25, 0.5):
                out["q"][f"{nm}|{r}"] = quant(np.abs(np.clip(p(np.where(mk[r][0], -1, V[ca])), 0, 1) - C[ca]))

    def curve(o, p):
        X = -np.ones((len(te), K))
        c = []
        for j in o:
            X[:, j] = V[te][:, j]
            c.append(r2(C[te], np.clip(p(X), 0, 1)))
        return c

    imp = tc.question_order(H, V[tr], C[tr])
    rfi = np.argsort(-rf.feature_importances_)
    cor = np.argsort(-np.abs([np.corrcoef(V[tr][:, j], C[tr])[0, 1] for j in range(K)]))
    out["k"] = {
        "imp": curve(imp, H.predict),
        "fixed": curve(range(K), H.predict),
        "corr": curve(cor, H.predict),
        "rf_imp": curve(rfi, mods["rf"]),
        "rand": np.mean([curve(rng.permutation(K), H.predict) for _ in range(10)], 0).tolist(),
    }
    out["k_lin"] = {m: curve(imp, mods[m]) for m in ("rf", "hyb", "lin_fac", "avail")}
    out["order"] = imp.tolist()
    return out


need = lambda c, t: next((i + 1 for i, v in enumerate(c) if v >= t), K + 1)
allr = {}
for gen in ("mult", "add"):
    RR = []
    NG = NS if gen == "mult" else max(NS // 2, 2)  # адитивна модель - половина генерацій
    for s in range(200, 200 + NG):
        t = time.time()
        RR.append(run(s, gen))
        print(gen, s, f"{time.time()-t:.0f} c", file=sys.stderr, flush=True)
    allr[gen] = RR
    print(f"\n===== {gen}: {NG} генерацій =====")
    print("R2 після k відповідей:")
    [print(f"  {o:6s}", np.round(np.mean([r["k"][o] for r in RR], 0), 3).tolist()) for o in ORD]
    for t in (0.70, 0.75, 0.80):
        Kk = {o: np.array([need(r["k"][o], t) for r in RR]) for o in ORD}
        print(
            f"-- ціль R2>={t}: "
            + "; ".join(
                f"{o} {v.mean():.2f}±{v.std(ddof=1):.2f} (мін {v.min()}, макс {v.max()})" for o, v in Kk.items()
            )
        )
        for o in ORD[1:]:
            sh = 100 * (1 - Kk["imp"] / Kk[o])
            d = Kk[o] - Kk["imp"]
            rs = np.random.default_rng(0)
            b = [np.mean(rs.choice(sh, NG)) for _ in range(10000)]
            print(
                f"   проти {o}: скорочення {sh.mean():.1f}% (ст.відх. {sh.std(ddof=1):.1f}; 95% ДІ середнього {np.percentile(b,2.5):.1f}..{np.percentile(b,97.5):.1f}; 5-95-й проц. {np.percentile(sh,5):.0f}..{np.percentile(sh,95):.0f}); менше/порівну/більше питань: {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}"
            )
    print(
        "перші 5 питань за важливістю, к-сть різних порядків:",
        len({tuple(r["order"]) for r in RR}),
        "| перше питання:",
        {tc.QUESTIONS[i]: sum(r["order"][0] == i for r in RR) for i in {r["order"][0] for r in RR}},
    )
    print("R2 (MAE) за частки випадкових пропусків:")
    for m in ("bound",) + NEW + ("rf",) + LIN + ("avail",) + (("rf_mean_ind",) if gen == "mult" else ()):
        g = [r for r in RR if f"{m}|0.0" in r["miss"]]
        print(
            f"  {m:12s}(n={len(g)}) "
            + "  ".join(
                f"{x:.0%}: {np.mean([r['miss'][f'{m}|{x}'][0] for r in g]):.3f}±{np.std([r['miss'][f'{m}|{x}'][0] for r in g], ddof=1):.3f} ({np.mean([r['miss'][f'{m}|{x}'][1] for r in g]):.4f})"
                for x in RATES
            )
            + "  | q90: "
            + " ".join(f"{np.mean([r['q'][f'{m}|{x}'] for r in g]):.3f}" for x in (0.0, 0.25, 0.5))
        )
    print("Парні різниці R2 (hyb мінус модель): середнє [95% ДІ за t-розподілом]; кількість генерацій, де hyb точніша")
    for m in ("rf", "lin_fac", "avail", "rf_fac", "hyb_raw", "hyb_wrong", "bound"):
        o_ = []
        for x in RATES:
            d = np.array([r["miss"][f"hyb|{x}"][0] - r["miss"][f"{m}|{x}"][0] for r in RR])
            h = student.ppf(0.975, NG - 1) * d.std(ddof=1) / NG**0.5
            o_.append(f"{x:.0%}: {d.mean():+.4f} [{d.mean()-h:+.4f}; {d.mean()+h:+.4f}] {(d>0).sum()}")
        print(f"  {m:10s}", " | ".join(o_))
    for m in LIN + ("avail",):
        print(
            f"  генерацій, де {m} не гірша за RF: "
            + " ".join(f"{x:.0%}:{sum(r['miss'][f'{m}|{x}'][0] >= r['miss'][f'rf|{x}'][0] for r in RR)}" for x in RATES)
        )
    print("R2 після k відповідей (той самий порядок за важливістю):")
    [
        print(f"  {m:5s}", np.round(np.mean([r["k_lin"][m] for r in RR], 0), 3).tolist())
        for m in ("rf", "hyb", "lin_fac", "avail")
    ]
    sys.stdout.flush()
json.dump(allr, open(LOGS / "exp_repeat_linear.json", "w"))
