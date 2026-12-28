# -*- coding: utf-8 -*-
"""Вибір правила порядку питань для гібридної моделі (розд. 2.1, 3.7) на генераціях 300..303, які не використано
в перевірках. Порівняно: приріст точності (tc.question_order), зростання похибки після вилучення однієї відповіді
з повної анкети, важливість за лісом праці [2], фіксований порядок. Запуск: python3 experiments/exp_question_order.py > results/logs/exp_question_order.log"""
import repo_paths  # noqa: F401
import numpy as np
import technology_core as tc
from sklearn.ensemble import RandomForestRegressor

K = tc.K_QUESTIONS
R = {}
for s in range(300, 304):
    rng = np.random.default_rng(s)
    V, C = tc._make_synthetic_dataset(rng, 4500)
    tr, te = np.split(np.arange(4500), [3000])
    Ve, Ce = tc._augment(V[tr], C[tr], tc.MU_WEIGHTS, rng)
    M = tc.HybridProfileModel(s).fit(Ve, Ce)
    rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=s).fit(Ve, Ce)
    d = []
    for j in range(K):
        X = V[tr].copy()
        X[:, j] = -1
        d.append(np.mean((M.predict(X) - C[tr]) ** 2))
    for n, o in {
        "приріст точності": tc.question_order(M, V[tr], C[tr]),
        "вилучення з повної анкети": np.argsort(-np.array(d)),
        "важливість за лісом [2]": np.argsort(-rf.feature_importances_),
        "фіксований": np.arange(K),
    }.items():
        X = -np.ones((1500, K))
        c = []
        for j in o:
            X[:, j] = V[te][:, j]
            c.append(1 - np.mean((M.predict(X) - C[te]) ** 2) / C[te].var())
        R.setdefault(n, []).append(c)
        print(s, n, [int(x) for x in o], flush=True)
print("R2 після k = 1..12 відповідей, середнє за 4 генераціями")
for n, c in R.items():
    print(f"{n:28s}", np.round(np.mean(c, 0), 3).tolist())
