# -*- coding: utf-8 -*-
"""Наскрізний приклад розд. 3.6: повна анкета -> прогноз профілю -> портфель із межами.
Запуск: python3 experiments/exp_example.py > results/logs/exp_example.log"""
import repo_paths  # noqa: F401
import numpy as np
import technology_core as tc
import stability
from working_set import build_working_set
from param_qp import LOHI

#          досвід знання ринок втрати горизонт самооц. частка волат. вік стаб. подушка крипто
ANSWERS = [0.20, 0.35, 0.30, 0.25, 0.50, 0.35, 0.25, 0.45, 0.30, 0.70, 0.60, 0.10]
M = tc.train_questionnaire_model()
X = np.array([ANSWERS])
F = tc.factor_features(X)[0]
print(
    "ознаки: готовність m, n =", F[12:14].round(3), "спроможність m, n =", F[14:16].round(3), "добуток", F[16].round(3)
)
R = tc.predict_risk_profile(M, ANSWERS)
print(
    "прогноз",
    round(R, 4),
    "| лінійна частина",
    M.linear.predict(F[None])[0].round(4),
    "поправка лісу",
    M.forest.predict(F[None])[0].round(4),
    "| ліс праці [2]",
    round(tc.predict_risk_profile(tc.train_forest_baseline(), ANSWERS), 4),
)
print("порядок питань:", [tc.QUESTIONS[j] for j in M.order_])
w = build_working_set(tc.load_returns())
qk = stability.calibrate_by_k(M)
r = stability.recommendation(w["path"], R, qk[12])
a = w["assets"]
print("q_k:", {k: round(v, 3) for k, v in qk.items()})
for i in np.argsort(-r["w"]):
    print(
        f"   {a[i]:9s} {w['class_of'][a[i]]:7s} {100*r['w'][i]:5.2f}%  [{100*r['wmin'][i]:.1f}; {100*r['wmax'][i]:.1f}]"
    )
print(
    "q",
    round(qk[12], 4),
    "інтервал",
    round(r["lo"], 3),
    round(r["hi"], 3),
    "delta",
    round(r["delta"], 4),
    "tau",
    round(r["tau"], 4),
)
print(
    "межі класів",
    {k: tuple(np.round(v, 4)) for k, v in tc.bounds_at(R).items()},
    "вага одного активу",
    round(tc.max_weight(R), 4),
    "частки",
    {k: round(sum(x for n, x in zip(a, r["w"]) if w["class_of"][n] == k), 4) for k in LOHI},
)
