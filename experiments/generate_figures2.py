# -*- coding: utf-8 -*-
"""
Рис. 3.10 (аналітична крива насичення диверсифікації) і Рис. В.1 (важливість ознак
реконструйованої моделі опитувальника, див. questionnaire_model_reconstruction.py).
"""
from repo_paths import FIGURES
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

OUT = FIGURES
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})

# ---------------------------------------------------------------------------
# Рис. 3.10: Крива диверсифікації дохідність/волатильність від n - аналітична формула розд. 3.5
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
n_grid = np.arange(1, 26)
for rho, style in [(0.3, "-"), (0.5, "--"), (0.7, ":")]:
    sigma_p = np.sqrt(rho + (1 - rho) / n_grid)
    ratio_rel = 1.0 / sigma_p  # нормовано відносно mu/sigma=1 для однієї акції
    ax.plot(n_grid, ratio_rel, style, label=f"ρ={rho}", linewidth=1.8)
ax.axvspan(8, 12, color="gray", alpha=0.15, label="Орієнтовний практичний діапазон (8-12)")
ax.set_xlabel("Кількість активів n")
ax.set_ylabel("Відносне значення (нормовано)")
ax.set_title("Аналітична крива насичення диверсифікації")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_diversification_curve.png", dpi=160)
plt.close()
print("Рис. 3.10 збережено: крива диверсифікації")

# ---------------------------------------------------------------------------
# Рис. В.1: Важливість ознак реконструйованої моделі опитувальника
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
QUESTIONS = [
    "досвід інвестування",
    "рівень знань фін. інструментів",
    "самооцінка розуміння ринку",
    "частота значних втрат",
    "горизонт інвестування",
    "самооцінка толерантності до ризику",
    "частка доходу для інвестування",
    "реакція на волатильність -5%",
    "вік",
    "стабільність доходу",
    "фін. подушка безпеки",
    "інтерес до крипто-активів",
]
k = len(QUESTIONS)
mu_q = np.array([0.95, 0.85, 0.75, 0.70, 0.90, 0.95, 0.80, 0.85, 0.60, 0.65, 0.55, 0.50])
N = 4000
r_true = rng.beta(2, 2, size=N)


def make_responses(r):
    noise = rng.normal(0, 0.12, size=k)
    base = np.clip(r + noise, 0, 1)
    base[3] = np.clip((1 - r) + rng.normal(0, 0.12), 0, 1)
    base[8] = np.clip((1 - r) + rng.normal(0, 0.15), 0, 1)
    return base


V_full = np.array([make_responses(r) for r in r_true])
C_full = np.clip(r_true + rng.normal(0, 0.05, size=N), 0, 1)
Vtr, Vte, Ctr, Cte = train_test_split(V_full, C_full, test_size=0.25, random_state=42)


def augment(V, C, reps):
    Ve, Ce = [], []
    for i in range(V.shape[0]):
        Ve.append(V[i].copy())
        Ce.append(C[i])
        for _ in range(reps):
            v = V[i].copy()
            keep = rng.random(k) < mu_q
            v[~keep] = -1.0
            Ve.append(v)
            Ce.append(C[i])
    return np.array(Ve), np.array(Ce)


Ve_tr, Ce_tr = augment(Vtr, Ctr, 5)
model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(Ve_tr, Ce_tr)

fig, ax = plt.subplots(figsize=(9.5, 5.5))
order = np.argsort(model.feature_importances_)
ax.barh([QUESTIONS[i] for i in order], model.feature_importances_[order], color="#4c78a8")
ax.set_xlabel("Важливість ознаки (feature_importances_)")
ax.set_title("Важливість питань опитувальника\n(реконструйована модель)")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_feature_importance.png", dpi=160)
plt.close()
print("Рис. В.1 збережено: важливість ознак")

print("\nУсі рисунки збережено в results/figures")
