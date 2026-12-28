# -*- coding: utf-8 -*-
"""Попередній розрахунок до розд. 3.7 (Додаток В.9): кількість питань до цільового R2 - адаптивний
порядок (за важливістю ознак) vs фіксований vs випадковий. Та ж вибірка
(seed=123), що й у questionnaire_adaptive_eval.py; модель - випадковий ліс праці [2]."""
from repo_paths import FIGURES
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import technology_core as tc

SEED = 123
N_EVAL = 1000
N_RANDOM_PERMS = 50
TARGET_R2 = 0.75

model = tc.train_forest_baseline()
importances = model.feature_importances_
adaptive_order = np.argsort(-importances)  # від найважливішого до найменш важливого
fixed_order = np.arange(tc.K_QUESTIONS)  # порядок анкети "за умовчанням" (QUESTIONS)

rng = np.random.default_rng(SEED)
V, C = tc._make_synthetic_dataset(rng, n_samples=N_EVAL)


def reveal_top_k(V, order, k):
    Vk = -np.ones_like(V)
    cols = order[:k]
    Vk[:, cols] = V[:, cols]
    return Vk


def r2_mae_at_k(order, k):
    Vk = reveal_top_k(V, order, k)
    pred = model.predict(Vk)
    return tc._r2(C, pred), tc._mae(C, pred)


print("Feature importances (сортовано за адаптивним порядком):")
for idx in adaptive_order:
    print(f"  {tc.QUESTIONS[idx]:45s} importance={importances[idx]:.4f}")
print()

rand_rng = np.random.default_rng(777)
rows = []
for k in range(1, tc.K_QUESTIONS + 1):
    r2_a, mae_a = r2_mae_at_k(adaptive_order, k)
    r2_f, mae_f = r2_mae_at_k(fixed_order, k)
    r2_rs, mae_rs = [], []
    for _ in range(N_RANDOM_PERMS):
        perm = rand_rng.permutation(tc.K_QUESTIONS)
        r2_r, mae_r = r2_mae_at_k(perm, k)
        r2_rs.append(r2_r)
        mae_rs.append(mae_r)
    rows.append((k, r2_a, mae_a, r2_f, mae_f, np.mean(r2_rs), np.mean(mae_rs)))

print(
    f"{'k':>3} | {'R2_adapt':>9} {'MAE_adapt':>9} | {'R2_fixed':>9} {'MAE_fixed':>9} | {'R2_rand':>9} {'MAE_rand':>9}"
)
for k, r2_a, mae_a, r2_f, mae_f, r2_r, mae_r in rows:
    print(f"{k:3d} | {r2_a:9.4f} {mae_a:9.4f} | {r2_f:9.4f} {mae_f:9.4f} | {r2_r:9.4f} {mae_r:9.4f}")


def min_k_for_target(col_idx, target):
    for row in rows:
        if row[col_idx] >= target:
            return row[0]
    return None


k_adapt = min_k_for_target(1, TARGET_R2)
k_fixed = min_k_for_target(3, TARGET_R2)
k_rand = min_k_for_target(5, TARGET_R2)
print()
print(f"Мінімальна k для R2>={TARGET_R2}:")
print(f"  Адаптивний порядок (за важливістю ознак): k={k_adapt}")
print(f"  Фіксований порядок анкети:                 k={k_fixed}")
print(f"  Випадковий порядок (усереднено):           k={k_rand}")
if k_adapt and k_fixed:
    reduction = 100.0 * (k_fixed - k_adapt) / k_fixed
    print(f"  Скорочення довжини опитування: {reduction:.1f}% ({k_fixed} -> {k_adapt} питань)")
if k_adapt and k_rand:
    reduction_r = 100.0 * (k_rand - k_adapt) / k_rand
    print(f"  Скорочення відносно випадкового порядку: {reduction_r:.1f}% ({k_rand} -> {k_adapt} питань)")

ks = [r[0] for r in rows]
r2_a_arr = [r[1] for r in rows]
r2_f_arr = [r[3] for r in rows]
r2_r_arr = [r[5] for r in rows]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ks, r2_a_arr, marker="o", linewidth=2, label="Адаптивний порядок (за важливістю ознак)")
ax.plot(ks, r2_f_arr, marker="^", linewidth=2, label="Фіксований порядок анкети")
ax.plot(ks, r2_r_arr, marker="s", linewidth=2, label="Випадковий порядок (усереднено, n=50)")
ax.axhline(TARGET_R2, color="gray", linewidth=0.8, linestyle=":", label=f"Цільовий $R^2$={TARGET_R2}")
ax.set_xlabel("Кількість відповіданих питань $k$")
ax.set_ylabel(r"$R^2$ оцінки ризик-профілю $R(u)$")
ax.set_title("Ефективність адаптивного впорядкування питань опитувальника")
ax.set_xticks(ks)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
out_path = FIGURES / "fig_adaptive_question_efficiency_prelim.png"
fig.savefig(out_path, dpi=150)
print(f"Збережено: {out_path.name}")
