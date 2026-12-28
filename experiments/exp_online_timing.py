# -*- coding: utf-8 -*-
"""Час попереднього й оперативного етапів (розд. 3.8). Запуск на вільному комп'ютері:
python3 experiments/exp_online_timing.py > results/logs/exp_online_timing.log"""
import repo_paths  # noqa: F401
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import time
import platform
import numpy as np
import technology_core as tc
import stability
from param_qp import Problem, build_path, solve_qp
from working_set import build_working_set

ret = tc.load_returns()
ws = build_working_set(ret)
A, cl, S, m = ws["assets"], ws["class_of"], ws["Sigma"], ws["mu"]
cls = [cl[a] for a in A]


def med(f, n):
    t = []
    for i in range(n):
        a = time.perf_counter()
        f(i)
        t.append(1e3 * (time.perf_counter() - a))
    return f"{np.median(t):.4f} мс (90-й процентиль {np.percentile(t, 90):.4f}; n={n})"


print(platform.platform(), platform.processor(), os.cpu_count(), "ядер; завантаження", os.getloadavg())
path, k = build_path(Problem(S, m, cls))
print("відрізків", len(path), "задач КП", k)
model = tc.train_questionnaire_model()
t = time.perf_counter()
q = stability.calibrate_by_k(model)
print("калібрування для 12 довжин анкети, с:", round(time.perf_counter() - t, 2))
print("q_k:", {k: round(v, 3) for k, v in q.items()})
print("Попередній етап: Алгоритми 1, 4 і 3 разом (A* -> A_eps -> відрізки)", med(lambda i: build_working_set(ret), 20))
print("Попередній етап: побудова відрізків", med(lambda i: build_path(Problem(S, m, cls)), 200))
rng = np.random.default_rng(1)
R = rng.random(5000)
V, _ = tc._make_synthetic_dataset(rng, 500)
P = Problem(S, m, cls)
print("Готова залежність: ваги + delta + tau", med(lambda i: stability.recommendation(path, R[i], q[12]), 5000))
print("Одна задача КП, метод активного набору", med(lambda i: solve_qp(P, R[i]), 1000))
print("Одна задача КП, SLSQP", med(lambda i: tc.solve_technology(R[i], S, m, A, cl), 200))
B = tc._make_synthetic_dataset(rng, 1000)[0]
for nj in (-1, 1):  # один запис і пакет із 1000 записів
    model.forest.n_jobs = nj
    model.predict(V[:1])
    print(
        f"Прогноз, n_jobs={nj}: один запис",
        med(lambda i: model.predict(V[i : i + 1]), 200),
        "| пакет 1000, на запис",
        med(lambda i: model.predict(B), 30),
        "/ 1000",
    )
a_, b_, c_ = [], [], []
for i in range(330):  # прогноз і межі міряємо в тих самих запитах; перші 30 - розігрів
    t0 = time.perf_counter()
    r = tc.predict_risk_profile(model, V[i])
    t1 = time.perf_counter()
    stability.recommendation(path, r, q[12])
    t2 = time.perf_counter()
    if i >= 30:
        a_.append(1e3 * (t1 - t0))
        b_.append(1e3 * (t2 - t1))
        c_.append(1e3 * (t2 - t0))
print(f"Прогноз моделі, n_jobs=1 {np.median(a_):.4f} мс (90-й процентиль {np.percentile(a_, 90):.4f}; n=300)")
print(
    f"Наскрізно (n_jobs=1): прогноз + ваги + межі {np.median(c_):.4f} мс (90-й процентиль {np.percentile(c_, 90):.4f}; n=300)"
)
d = max(
    np.abs(stability.recommendation(path, r, 0.1)["w"] - tc.solve_technology(r, S, m, A, cl)[0]).max() for r in R[:300]
)
print("найбільша різниця ваг із SLSQP у 300 точках", d)
print("завантаження наприкінці", os.getloadavg())
