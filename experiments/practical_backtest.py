# -*- coding: utf-8 -*-
"""
Практична оцінка персоналізованих портфелів проти еталонних стратегій (розд. 3.4, множина A*).
Out-of-sample (walk-forward): оцінка mu,Sigma на перших 60% місяців (train),
розв'язання w*(R) на train-статистиках, оцінка реальної продуктивності на
решті 40% місяців (test).
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

ret_full = tc.load_returns()


# ---------------------------------------------------------------------------
# Розбиття на train (перші 60%) і test (останні 40%) зі збереженням часового порядку
# ---------------------------------------------------------------------------
T_total = len(ret_full)
split = int(T_total * 0.6)
train, test = ret_full.iloc[:split], ret_full.iloc[split:]
print(
    f"Загалом місяців: {T_total}, train: {len(train)} ({train.index[0]}..{train.index[-1]}), "
    f"test: {len(test)} ({test.index[0]}..{test.index[-1]})"
)

# Алгоритм 1 застосовано лише до train-даних
A_star, class_of = tc.build_A_star(train)
n = len(A_star)
print(f"A* (з train, {n} активів): {A_star}")

train_star = train[A_star].dropna()
test_star = test[A_star].dropna()
assert len(test_star) == len(test)
print(f"Train (повні рядки): {len(train_star)}, Test (повні рядки): {len(test_star)}")

Sigma_train, mu_train = tc.fit_sigma_mu(train, A_star)


print("\n" + "=" * 78)
print("OUT-OF-SAMPLE РЕЗУЛЬТАТИ (ваги порахованi на train, продуктивність - на test)")
print("=" * 78)

results = []
for R in [0.2, 0.5, 0.8]:
    w_tech = tc.solve_technology(R, Sigma_train, mu_train, A_star, class_of)[0]
    stats = tc.perf_stats(w_tech, test_star)
    stats["portfolio"] = f"Технологія (R={R})"
    results.append(stats)

w_eq = np.ones(n) / n
stats_eq = tc.perf_stats(w_eq, test_star)
stats_eq["portfolio"] = "Рівноважний (equal-weight)"
results.append(stats_eq)

w_mvo = tc.solve_markowitz(Sigma_train, mu_train)
stats_mvo = tc.perf_stats(w_mvo, test_star)
stats_mvo["portfolio"] = "Класичний Марковіц (без персоналізації)"
results.append(stats_mvo)

df = pd.DataFrame(results)[["portfolio", "ann_return", "ann_vol", "ret_vol", "max_drawdown"]]
df.columns = ["Портфель", "Річна дохідність", "Річна волатильність", "Дохідність / волатильність", "Макс. просадка"]
for c in df.columns[1:]:
    df[c] = df[c].map(lambda x: f"{x:.4f}")
print(df.to_string(index=False))

print("\n--- Ваги технології при R=0.5 (для ілюстрації) ---")
w05 = tc.solve_technology(0.5, Sigma_train, mu_train, A_star, class_of)[0]
for a, w in zip(A_star, w05):
    if w > 0.001:
        print(f"  {a}: {w:.3f}")

print("\n--- Стабільність ваг: bootstrap-ресемплінг train-періоду (Michaud-стиль) ---")
np.random.seed(42)
B = 300
w_boot = []
train_vals = train_star.values
Tn = train_vals.shape[0]
for b in range(B):
    idx = np.random.choice(Tn, size=Tn, replace=True)
    resample = train_vals[idx]
    Sigma_b = LedoitWolf().fit(resample).covariance_
    mu_b = resample.mean(axis=0)
    w_b = tc.solve_technology(0.5, Sigma_b, mu_b, A_star, class_of)[0]
    w_boot.append(w_b)
w_boot = np.array(w_boot)
w_std = w_boot.std(axis=0)
print(f"Середнє стандартне відхилення ваги (по {B} bootstrap-повторах, R=0.5): {w_std.mean():.4f}")
print(f"Максимальне стандартне відхилення (найчутливіший актив): {w_std.max():.4f} ({A_star[np.argmax(w_std)]})")
