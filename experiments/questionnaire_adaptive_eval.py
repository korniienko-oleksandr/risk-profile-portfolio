# -*- coding: utf-8 -*-
"""Рис. В.2: гібридна модель M, випадковий ліс праці [2], лінійна регресія з кодуванням
пропусків числом -1 і наївне зважене середнє - R2 залежно від частки пропущених відповідей.
Незалежна вибірка (seed=123); моделі навчено на seed=42."""
from repo_paths import FIGURES
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import technology_core as tc

model = tc.train_questionnaire_model()
linear_model = tc.train_linear_baseline()
df = tc.evaluate_missingness_curve(model, linear_model=linear_model)
df["forest_r2"] = tc.evaluate_missingness_curve(tc.train_forest_baseline()).rf_r2

print(df.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(df.missing_rate * 100, df.rf_r2, marker="o", linewidth=2, label="Гібридна модель M")
ax.plot(df.missing_rate * 100, df.forest_r2, marker="d", linewidth=2, label="Випадковий ліс [2]")
ax.plot(df.missing_rate * 100, df.linear_r2, marker="^", linewidth=2, label="Лінійна регресія, пропуск = −1")
ax.plot(df.missing_rate * 100, df.baseline_r2, marker="s", linewidth=2, label="Зважене середнє без навчання")
ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
ax.set_xlabel("Частка пропущених відповідей, %")
ax.set_ylabel(r"$R^2$ на незалежній тестовій вибірці")
ax.set_title("Стійкість оцінки ризик-профілю R(u) до пропущених відповідей")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
out_path = FIGURES / "fig_questionnaire_degradation.png"
fig.savefig(out_path, dpi=150)
print(f"Збережено: {out_path.name}")
