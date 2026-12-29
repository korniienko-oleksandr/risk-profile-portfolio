# -*- coding: utf-8 -*-
"""Попередній розрахунок до розд. 3.7 (Додаток В.10) без мультиплікативної
моделі анкет: та ж reveal-top-k процедура (адаптивна/фіксована/випадкова) виконана на іншій, адитивній
генеративній моделі - реконструкції [2] (один латентний r_true, кожна
відповідь - зашумлена оцінка того самого числа)."""
import numpy as np

import questionnaire_model_reconstruction as qmr  # виконує повний скрипт [2] при імпорті

TARGET_R2 = 0.75
N_RANDOM_PERMS = 50

model = qmr.model
V_test, C_test = qmr.V_test_full, qmr.C_test
QUESTIONS = qmr.QUESTIONS
K = qmr.k

importances = model.feature_importances_
adaptive_order = np.argsort(-importances)
fixed_order = np.arange(K)


def r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def reveal_top_k(V, order, k):
    Vk = -np.ones_like(V)
    cols = order[:k]
    Vk[:, cols] = V[:, cols]
    return Vk


def r2_at_k(order, k):
    Vk = reveal_top_k(V_test, order, k)
    return r2(C_test, model.predict(Vk))


rand_rng = np.random.default_rng(2024)
print("=" * 78)
print("Робастність результату 3.7 на адитивній (а не мультиплікативній) моделі [2]")
print("=" * 78)
print(f"{'k':>3} | {'R2_adapt':>9} | {'R2_fixed':>9} | {'R2_rand':>9}")
rows = []
for k in range(1, K + 1):
    r2_a = r2_at_k(adaptive_order, k)
    r2_f = r2_at_k(fixed_order, k)
    r2_rs = [r2_at_k(rand_rng.permutation(K), k) for _ in range(N_RANDOM_PERMS)]
    r2_r = float(np.mean(r2_rs))
    rows.append((k, r2_a, r2_f, r2_r))
    print(f"{k:3d} | {r2_a:9.4f} | {r2_f:9.4f} | {r2_r:9.4f}")


def min_k(col, target):
    for row in rows:
        if row[col] >= target:
            return row[0]
    return None


k_a = min_k(1, TARGET_R2)
k_f = min_k(2, TARGET_R2)
k_r = min_k(3, TARGET_R2)
print()
print(f"Мінімальна k для R2>={TARGET_R2}: адаптивна={k_a}, фіксована={k_f}, випадкова={k_r}")
if k_a and k_f:
    print(f"Скорочення відносно фіксованого порядку: {100*(k_f-k_a)/k_f:.1f}%")
if k_a and k_r:
    print(f"Скорочення відносно випадкового порядку: {100*(k_r-k_a)/k_r:.1f}%")
