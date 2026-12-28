# -*- coding: utf-8 -*-
"""next() (розд. 2.1) проти класичного CAT/IRT-критерію "дискримінації" -
|кореляція| питання з цільовою оцінкою на калібрувальній вибірці, спрощений
аналог параметра 'a' 2PL IRT / індексу дискримінації CTT.

Повна ймовірнісна IRT-модель тут не потрібна (item response функції для
бінарних відповідей не підходять до неперервних відповідей опитувальника) -
порівняння виконано з простим психометричним критерієм (розд. 1.3)."""
import repo_paths  # noqa: F401
import numpy as np
from sklearn.model_selection import train_test_split

import technology_core as tc

TARGET_R2 = 0.75
N_RANDOM_PERMS = 50
SEED_TRAIN = 42
SEED_EVAL = 123
N_EVAL = 1000

# 1. Калібрувальна (навчальна) вибірка - та сама, що й у train_forest_baseline()
rng_train = np.random.default_rng(SEED_TRAIN)
V_full, C_full = tc._make_synthetic_dataset(rng_train)
Vtr, Vte, Ctr, Cte = train_test_split(V_full, C_full, test_size=0.25, random_state=SEED_TRAIN)

# 2. "Дискримінація" питання - |кореляція питання з цільовою оцінкою| на калібрувальній вибірці
discrimination = np.array([abs(np.corrcoef(Vtr[:, i], Ctr)[0, 1]) for i in range(tc.K_QUESTIONS)])
discrimination_order = np.argsort(-discrimination)

print("Індекс дискримінації питань (|corr| з цільовою оцінкою на калібрувальній вибірці):")
for idx in discrimination_order:
    print(f"  {tc.QUESTIONS[idx]:45s} |corr|={discrimination[idx]:.4f}")
print()

# 3. Випадковий ліс праці [2] і його порядок за feature_importances_
model = tc.train_forest_baseline(seed=SEED_TRAIN)
importance_order = np.argsort(-model.feature_importances_)
fixed_order = np.arange(tc.K_QUESTIONS)

# 4. Незалежна оцінка - та сама вибірка (seed=123, n=1000), що й у розд. 3.7
rng_eval = np.random.default_rng(SEED_EVAL)
V_eval, C_eval = tc._make_synthetic_dataset(rng_eval, n_samples=N_EVAL)


def reveal_top_k(V, order, k):
    Vk = -np.ones_like(V)
    Vk[:, order[:k]] = V[:, order[:k]]
    return Vk


def r2_at_k(order, k):
    Vk = reveal_top_k(V_eval, order, k)
    return tc._r2(C_eval, model.predict(Vk))


rand_rng = np.random.default_rng(777)
rows = []
print(
    f"{'k':>3} | {'next() (RF-importance)':>23} | {'CAT/IRT-подібна (дискримінація)':>31} | {'Фіксована':>9} | {'Випадкова':>9}"
)
for k in range(1, tc.K_QUESTIONS + 1):
    r2_rf = r2_at_k(importance_order, k)
    r2_irt = r2_at_k(discrimination_order, k)
    r2_fixed = r2_at_k(fixed_order, k)
    r2_rand = float(np.mean([r2_at_k(rand_rng.permutation(tc.K_QUESTIONS), k) for _ in range(N_RANDOM_PERMS)]))
    rows.append((k, r2_rf, r2_irt, r2_fixed, r2_rand))
    print(f"{k:3d} | {r2_rf:26.4f} | {r2_irt:31.4f} | {r2_fixed:9.4f} | {r2_rand:9.4f}")


def min_k(col, target):
    for row in rows:
        if row[col] >= target:
            return row[0]
    return None


k_rf, k_irt, k_fixed, k_rand = (min_k(c, TARGET_R2) for c in (1, 2, 3, 4))
print()
print(f"Мінімальна k для R2>={TARGET_R2}:")
print(f"  next() (RF-importance):            k={k_rf}")
print(f"  CAT/IRT-подібна (дискримінація):   k={k_irt}")
print(f"  Фіксований порядок:                k={k_fixed}")
print(f"  Випадковий порядок:                k={k_rand}")

# 5. Збіг рангів (Spearman-подібне порівняння порядків) - наскільки схожі два критерії
rank_rf = np.argsort(importance_order)
rank_irt = np.argsort(discrimination_order)
spearman_like = np.corrcoef(rank_rf, rank_irt)[0, 1]
print(f"\nКореляція рангів між порядком RF-importance і дискримінацією: {spearman_like:.3f}")
