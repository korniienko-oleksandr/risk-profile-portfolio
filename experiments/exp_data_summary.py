# -*- coding: utf-8 -*-
"""Розд. 3.3: описові статистики курсу USD/UAH та дохідностей ОВДП (джерельні ряди).
Запуск: python3 experiments/exp_data_summary.py > results/logs/exp_data_summary.log"""
from repo_paths import DATA
import pandas as pd

r = pd.read_csv(DATA / "combined_monthly_returns.csv", index_col=0)
m = [i[:7] for i in r.index]
fx = pd.read_csv(DATA / "usduah_monthly.csv", index_col=0)["usduah"].pct_change()
fx.index = [i[:7] for i in fx.index]
fx = fx[m]
print(
    f"курс: місяців {len(fx)}, середня зміна {100*fx.mean():.2f}%, ст.відх. {100*fx.std():.2f}%; найбільші:",
    (100 * fx.nlargest(2)).round(1).to_dict(),
)
o = pd.read_csv(DATA / "ovdp_clean.csv").set_index("month").loc[m]
for c in ("uah", "usd"):
    v = o[c].dropna()
    print(f"ОВДП {c}: місяців {len(v)}, середня {v.mean():.2f}%, від {v.min():.2f} до {v.max():.2f}%")
u = (1 + o["uah"] / 100) ** (1 / 12) - 1
d = (1 + o["usd"].ffill() / 100) ** (1 / 12) * (1 + fx) - 1
print(
    "найбільше розходження з рядами в розрахунках:",
    abs(u.values - r["ovdp_uah"].values).max(),
    abs(d.values - r["ovdp_fx"].values).max(),
)
