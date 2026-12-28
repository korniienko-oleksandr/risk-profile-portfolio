# -*- coding: utf-8 -*-
"""Експерименти до розд. 3.7 і 3.7.1: порядок питань на 20 генераціях і калібрування
за правилом опитування. Запуск: python3 experiments/exp_questionnaire.py > results/logs/exp_questionnaire.log"""
from repo_paths import LOGS
import json
import time
import numpy as np
import technology_core as tc
from working_set import PathEval, build_working_set

K = tc.K_QUESTIONS
ALPHA = 0.10
SEEDS = range(100, 120)
ret = tc.load_returns()
PE = PathEval(build_working_set(ret)["path"])  # робоча множина A_eps
W = PE.W  # точна w*(R) для масиву профілів
delta = PE.bound  # межа delta: кінці інтервалу і точки зламу


def quant(s):  # порядкова статистика ceil((m+1)(1-alpha))
    return np.sort(s)[int(np.ceil((len(s) + 1) * (1 - ALPHA))) - 1]


def gen_mult(rng, N):
    return tc._make_synthetic_dataset(rng, N)


def gen_add(rng, N):  # адитивна модель, questionnaire_model_reconstruction.py
    r = rng.beta(2, 2, N)
    V = np.clip(r[:, None] + rng.normal(0, 0.12, (N, K)), 0, 1)
    V[:, 3] = np.clip(1 - r + rng.normal(0, 0.12, N), 0, 1)
    V[:, 8] = np.clip(1 - r + rng.normal(0, 0.15, N), 0, 1)
    return V, np.clip(r + rng.normal(0, 0.05, N), 0, 1)


def run(seed, gen, calib):
    rng = np.random.default_rng(seed)
    V, C = gen(rng, 7000)
    tr, tu, ca, te = np.split(np.arange(7000), [3000, 4000, 5500])  # навчання/налаштування/калібрування/тест
    M = tc.fit_profile_model(V[tr], C[tr], rng, seed)
    pr = M.predict

    def steps(idx, o):  # прогнози після k = 1..12 відповідей у порядку o
        X = -np.ones((len(idx), K))
        H = np.zeros((len(idx), K + 1))
        for k in range(1, K + 1):
            X[:, o[k - 1]] = V[idx][:, o[k - 1]]
            H[:, k] = pr(X)
        return H

    r2 = lambda H: [float(1 - np.mean((H[:, k] - C[te]) ** 2) / C[te].var()) for k in range(1, K + 1)]
    imp = M.order_
    cor = np.argsort(-np.abs([np.corrcoef(V[tr][:, j], C[tr])[0, 1] for j in range(K)]))
    Ht = steps(te, imp)
    res = dict(
        r2=dict(
            imp=r2(Ht),
            fixed=r2(steps(te, np.arange(K))),
            corr=r2(steps(te, cor)),
            rand=np.mean([r2(steps(te, rng.permutation(K))) for _ in range(20)], 0).tolist(),
        )
    )
    if not calib:
        return res
    # ---- правила опитування: (кількість відповідей, прогноз, масштаб) для кожної анкети ----
    Hu, Hc = steps(tu, imp), steps(ca, imp)
    qk = np.array(
        [np.nan] + [quant(np.abs(Hu[:, k] - C[tu])) for k in range(1, K + 1)]
    )  # лише з налаштувальної вибірки

    def rule_stop(H, target):
        kk = np.full(len(H), K)
        done = np.zeros(len(H), bool)
        for k in range(3, K + 1):
            m = ~done & (delta(H[:, k], qk[k]) <= target)
            kk[m] = k
            done |= m
        return kk, H[np.arange(len(H)), kk], qk[kk]

    base = np.where(tc.MU_WEIGHTS >= 0.85)[0]
    rest = np.setdiff1d(np.arange(K), base)

    def rule_trigger(idx):  # дворівнева логіка: знання (q1) < 0.5 -> додаткові питання
        X = -np.ones((len(idx), K))
        X[:, base] = V[idx][:, base]
        m = V[idx][:, 1] < 0.5
        X[np.ix_(m, rest)] = V[idx][np.ix_(m, rest)]
        return np.where(m, K, len(base)), pr(X), None

    full_c = np.abs(Hc[:, K] - C[ca])
    q_full = quant(full_c)

    def evaluate(kc, rc, sc, kt, rt, st):
        o = {}
        dw = np.linalg.norm(W(rt) - W(C[te]), axis=1)
        e = np.abs(rt - C[te])

        def rec(nm, rad):
            d = delta(rt, rad)
            o[nm] = dict(R=float((e <= rad).mean()), w=float((dw <= d + 1e-12).mean()), d=float(d.mean()))
            med = np.median(kt)
            s = kt == kt.min() if len(np.unique(kt)) == 2 else kt <= med
            o[nm].update(
                R_short=float((e <= rad)[s].mean()), R_long=float((e <= rad)[~s].mean()) if (~s).any() else None
            )

        rec("full", np.full(len(te), q_full))
        Xm = np.where(rng.random((len(ca), K)) < 1 - kt.mean() / K, -1, V[ca])
        rec("mcar", np.full(len(te), quant(np.abs(pr(Xm) - C[ca]))))
        rec("rule", np.full(len(te), quant(np.abs(rc - C[ca]))))
        if sc is not None:
            rec("rule_scaled", quant(np.abs(rc - C[ca]) / sc) * st)
        o["k"] = float(kt.mean())
        o["k_min"], o["k_max"] = int(kt.min()), int(kt.max())
        return o

    res["trigger"] = evaluate(*rule_trigger(ca), *rule_trigger(te))
    for tg in (0.10, 0.11, 0.12):
        res[f"stop{tg}"] = evaluate(*rule_stop(Hc, tg), *rule_stop(Ht, tg))
    return res


out = {}
for nm, gen, cb in (("мультиплікативна", gen_mult, True), ("адитивна", gen_add, False)):
    RR = []
    for s in SEEDS:
        t = time.time()
        RR.append(run(s, gen, cb))
        print(nm, "seed", s, f"{time.time()-t:.0f} c", flush=True)
    out[nm] = RR
    print(f"\n=== {nm} модель, {len(RR)} генерацій: R2 після k відповідей (середнє)")
    for o in ("imp", "fixed", "corr", "rand"):
        M = np.array([r["r2"][o] for r in RR])
        ks = [int(np.argmax(m >= 0.75)) + 1 if (m >= 0.75).any() else 13 for m in M]
        print(
            f"{o:6s}",
            np.round(M.mean(0), 3).tolist(),
            "| k(R2>=0.75):",
            ks,
            "сер.",
            round(np.mean(ks), 2),
            "ст.відх.",
            round(np.std(ks, ddof=1), 2),
        )
        out[nm + "_" + o] = ks
    if cb:
        for rl in ("trigger", "stop0.1", "stop0.11", "stop0.12"):
            print(
                f"\n--- правило {rl}: середня к-сть питань {np.mean([r[rl]['k'] for r in RR]):.2f} (мін {min(r[rl]['k_min'] for r in RR)}, макс {max(r[rl]['k_max'] for r in RR)})"
            )
            for c in ("full", "mcar", "rule", "rule_scaled"):
                if c not in RR[0][rl]:
                    continue
                g = lambda f: np.array([r[rl][c][f] for r in RR], float)
                print(
                    f"  {c:12s} покриття R {100*g('R').mean():.1f} (ст.відх. {100*g('R').std(ddof=1):.1f}; мін {100*g('R').min():.1f})  покриття ваг {100*g('w').mean():.1f}  сер. delta {g('d').mean():.4f}  R короткі {100*np.nanmean(g('R_short')):.1f} / довгі {100*np.nanmean(g('R_long')):.1f}"
                )
json.dump(out, open(LOGS / "exp_questionnaire.json", "w"), ensure_ascii=False)
