# -*- coding: utf-8 -*-
"""
Повний емпіричний симуляційний експеримент для визначення точки насичення
диверсифікації (розд. 3.5); продовжує пілотне дослідження праці [22].

Набір A ("довга історія"): 17 акцій (equity_all) - найдовша, найстабільніша
історія спостережень.
Набір B (розширений): 24 активи (equity_all + bonds_all).

Методологія: для кожного n від 1 до |набір| випадково обираємо (без повторів)
n активів з набору (200 повторів на кожне n), будуємо РІВНОВАЖНИЙ портфель
(1/n кожному), рахуємо РЕАЛІЗОВАНЕ (не аналітичне) відношення дохідності до волатильності на
реальних місячних дохідностях; звітуємо середнє й 95% довірчий інтервал
(percentile bootstrap за випадковими підмножинами) для кожного n.
Повторюємо на трьох режимних вікнах (повна вибірка, train 60%, test 40%).
"""
from repo_paths import DATA, FIGURES
import numpy as np
import pandas as pd

np.random.seed(42)

returns = pd.read_csv(DATA / "combined_monthly_returns.csv", index_col=0)
equity_all = [
    "VTI",
    "IWM",
    "QQQ",
    "SDY",
    "EFA",
    "VWO",
    "EEM",
    "VNQ",
    "XLF",
    "XLE",
    "XLY",
    "VIG",
    "DVY",
    "XLP",
    "XLI",
    "XLU",
    "EWJ",
]
bonds_all = ["AGG", "SHY", "LQD", "TLT", "IEF", "TIP", "SHV"]
set_A = equity_all  # 17 активів, "довга історія"
set_B = equity_all + bonds_all  # 24 активи, розширений набір

REPS = 200


def realized_ratio(sub_returns):
    port = sub_returns.mean(axis=1)  # equal-weight
    mean_m, std_m = port.mean(), port.std(ddof=1)
    if std_m == 0 or np.isnan(std_m):
        return np.nan
    ann_ret = (1 + mean_m) ** 12 - 1
    ann_vol = std_m * np.sqrt(12)
    return ann_ret / ann_vol


def run_experiment(asset_set, ret_window, label):
    rows = []
    avail = ret_window[asset_set].dropna()
    n_max = len(asset_set)
    for n in range(1, n_max + 1):
        ratios = []
        for _ in range(REPS):
            chosen = np.random.choice(asset_set, size=n, replace=False)
            s = realized_ratio(avail[chosen])
            if not np.isnan(s):
                ratios.append(s)
        ratios = np.array(ratios)
        rows.append(
            dict(
                n=n,
                mean_ratio=ratios.mean(),
                ci_lo=np.percentile(ratios, 2.5),
                ci_hi=np.percentile(ratios, 97.5),
            )
        )
    df = pd.DataFrame(rows)
    # точка насичення: перше n, де приріст mean_ratio до n_max стає <5% від повного приросту (1->n_max)
    total_gain = df["mean_ratio"].iloc[-1] - df["mean_ratio"].iloc[0]
    threshold = df["mean_ratio"].iloc[0] + 0.95 * total_gain
    saturation_n = df.loc[df["mean_ratio"] >= threshold, "n"].min()
    print(f"\n--- {label} (n_max={n_max}) ---")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f">>> Точка насичення (95% приросту відношення дохідність/волатильність досягнуто при n = {saturation_n})")
    return df, saturation_n


T_total = len(returns)
split = int(T_total * 0.6)
windows = {
    "Повна вибірка (96 міс.)": returns,
    "Train (перші 60%, 57 міс.)": returns.iloc[:split],
    "Test (останні 40%, 39 міс.)": returns.iloc[split:],
}

results = {}
for wname, wdata in windows.items():
    print("\n" + "=" * 90)
    print(f"РЕЖИМНЕ ВІКНО: {wname}")
    print("=" * 90)
    dfA, satA = run_experiment(set_A, wdata, f"Набір A (17 активів) - {wname}")
    dfB, satB = run_experiment(set_B, wdata, f"Набір B (24 активи) - {wname}")
    results[wname] = dict(satA=satA, satB=satB, dfA=dfA, dfB=dfB)

print("\n" + "=" * 90)
print("ЗВЕДЕННЯ: точка насичення (95% приросту відношення дохідність/волатильність) по режимних вікнах")
print("=" * 90)
for wname, r in results.items():
    print(f"{wname:35s}  Набір A: n={r['satA']}   Набір B: n={r['satB']}")

# Рис. 3.11 - емпірична крива насичення (повна вибірка), ті самі числа, що й у таблиці
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = results["Повна вибірка (96 міс.)"]
fig, ax = plt.subplots(figsize=(9, 5))
for key, lab, col in (("A", "Набір A (17 акцій)", "#1f77b4"), ("B", "Набір B (24 активи)", "#d62728")):
    df, s = d["df" + key], d["sat" + key]
    ax.plot(df.n, df.mean_ratio, "o-", color=col, ms=4, label=f"{lab}; насичення n = {s}")
    ax.fill_between(df.n, df.ci_lo, df.ci_hi, color=col, alpha=0.15)
    ax.axvline(s, color=col, ls=":", lw=1.2)
ax.set_xlabel("Кількість активів n")
ax.set_ylabel("Дохідність / волатильність")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / "fig_diversification_empirical.png", dpi=160)
plt.close()
