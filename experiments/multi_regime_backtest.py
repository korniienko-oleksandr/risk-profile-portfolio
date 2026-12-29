# -*- coding: utf-8 -*-
"""
Розширення практичного тестування (розд. 3.4) до багаторежимного walk-forward
бектесту з транзакційними витратами на множині A*. Один поділ 60/40
(practical_backtest.py) охоплює лише один режим ринку в тестовому вікні;
тут розглянуто кілька послідовних режимів
(відновлення після COVID, ведмежий ринок 2022 через підвищення ставок,
відновлення 2023-2025) через щорічне розширювальне (expanding-window)
переоцінювання й ребалансування, з урахуванням витрат на ребалансування.
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

ret_full = tc.load_returns()
T_total = len(ret_full)
print(f"Загалом місяців: {T_total} ({ret_full.index[0]}..{ret_full.index[-1]})")


TCOST_BPS = 10  # 10 базисних пунктів на одиницю обороту (типове консервативне припущення для ліквідних ETF)


def perf_stats(monthly_rets):
    mean_m, std_m = monthly_rets.mean(), monthly_rets.std(ddof=1)
    ann_ret = (1 + mean_m) ** 12 - 1
    ann_vol = std_m * np.sqrt(12)
    ret_vol = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = np.r_[1.0, np.cumprod(1 + monthly_rets)]  # ряд вартості починається з початкового капіталу
    running_max = np.maximum.accumulate(cum)
    max_dd = ((cum - running_max) / running_max).min()
    return dict(ann_return=ann_ret, ann_vol=ann_vol, ret_vol=ret_vol, max_drawdown=max_dd)


# ---------------------------------------------------------------------------
# Розбиття на режимні блоки: перше навчальне вікно - 36 місяців (2017-12..2020-11), яке
# охоплює й обвал ринків через COVID-19 у березні 2020 р.; далі щорічне (12-місячне)
# розширювальне (expanding window) переоцінювання Sigma/mu/A* і ребалансування,
# з тестуванням на наступному році "наперед" (walk-forward, без зазирання в майбутнє).
# ---------------------------------------------------------------------------
INIT_TRAIN = 36
BLOCK = 12
blocks = []
start = INIT_TRAIN
while start < T_total:
    end = min(start + BLOCK, T_total)
    blocks.append((start, end))
    start = end
print(f"Режимні тестові блоки (по {BLOCK} міс., останній може бути коротшим): {len(blocks)}")
for bi, (s, e) in enumerate(blocks):
    print(f"  Блок {bi+1}: {ret_full.index[s]}..{ret_full.index[e-1]} ({e-s} міс.)")

R_LEVELS = [0.2, 0.5, 0.8]
all_rows = {R: [] for R in R_LEVELS}
prev_w = {R: None for R in R_LEVELS}  # ваги технології з попереднього блоку (для transaction cost)
prev_assets = {R: None for R in R_LEVELS}
eq_prev_w, eq_prev_assets = None, None
mvo_prev_w, mvo_prev_assets = None, None
eq_rows, mvo_rows = [], []

for bi, (s, e) in enumerate(blocks):
    train = ret_full.iloc[:s]  # розширювальне вікно: усі дані до початку тестового блоку
    test = ret_full.iloc[s:e]
    A_star, class_of = tc.build_A_star(train)

    test_star = test[A_star].dropna()
    Sigma_train, mu_train = tc.fit_sigma_mu(train, A_star)

    for R in R_LEVELS:
        w = tc.solve_technology(R, Sigma_train, mu_train, A_star, class_of)[0]
        # транзакційні витрати: оборот відносно попереднього блоку (вкладений у спільний
        # простір активів; якщо A* змінився, актив, якого не було раніше, вважається новою позицією)
        turnover = 0.0
        if prev_w[R] is not None:
            prev_map = dict(zip(prev_assets[R], prev_w[R]))
            all_a = set(A_star) | set(prev_assets[R])
            turnover = sum(abs((w[A_star.index(a)] if a in A_star else 0.0) - prev_map.get(a, 0.0)) for a in all_a)
        tcost = turnover * (TCOST_BPS / 10000.0)
        port_ret = test_star.values @ w
        port_ret = port_ret.copy()
        port_ret[0] -= tcost  # витрата на ребалансування списується з першого місяця тестового блоку
        stats = perf_stats(pd.Series(port_ret))
        stats.update(
            dict(
                block=bi + 1,
                period=f"{ret_full.index[s]}..{ret_full.index[e-1]}",
                turnover=turnover,
                tcost=tcost,
                n_assets=len(A_star),
            )
        )
        all_rows[R].append(stats)
        prev_w[R], prev_assets[R] = w, A_star

    # еталони: рівноважний і класичний Марковіц (без класових обмежень), той самий A* технології R=0.5
    A_star_eq = A_star
    n_eq = len(A_star_eq)
    w_eq = np.ones(n_eq) / n_eq
    turnover_eq = 0.0
    if eq_prev_w is not None:
        prev_map = dict(zip(eq_prev_assets, eq_prev_w))
        all_a = set(A_star_eq) | set(eq_prev_assets)
        turnover_eq = sum(abs((1.0 / n_eq if a in A_star_eq else 0.0) - prev_map.get(a, 0.0)) for a in all_a)
    tcost_eq = turnover_eq * (TCOST_BPS / 10000.0)
    port_ret_eq = (test_star.values @ w_eq).copy()
    port_ret_eq[0] -= tcost_eq
    stats_eq = perf_stats(pd.Series(port_ret_eq))
    stats_eq.update(
        dict(block=bi + 1, period=f"{ret_full.index[s]}..{ret_full.index[e-1]}", turnover=turnover_eq, tcost=tcost_eq)
    )
    eq_rows.append(stats_eq)
    eq_prev_w, eq_prev_assets = w_eq, A_star_eq

    w_mvo = tc.solve_markowitz(Sigma_train, mu_train)
    turnover_mvo = 0.0
    if mvo_prev_w is not None:
        prev_map = dict(zip(mvo_prev_assets, mvo_prev_w))
        all_a = set(A_star) | set(mvo_prev_assets)
        turnover_mvo = sum(abs((w_mvo[A_star.index(a)] if a in A_star else 0.0) - prev_map.get(a, 0.0)) for a in all_a)
    tcost_mvo = turnover_mvo * (TCOST_BPS / 10000.0)
    port_ret_mvo = (test_star.values @ w_mvo).copy()
    port_ret_mvo[0] -= tcost_mvo
    stats_mvo = perf_stats(pd.Series(port_ret_mvo))
    stats_mvo.update(
        dict(block=bi + 1, period=f"{ret_full.index[s]}..{ret_full.index[e-1]}", turnover=turnover_mvo, tcost=tcost_mvo)
    )
    mvo_rows.append(stats_mvo)
    mvo_prev_w, mvo_prev_assets = w_mvo, A_star

print("\n" + "=" * 100)
print(f"РЕЗУЛЬТАТИ ПО РЕЖИМНИХ БЛОКАХ (щорічний walk-forward, транзакційні витрати {TCOST_BPS} б.п. обороту)")
print("=" * 100)
for R in R_LEVELS:
    print(f"\n--- Технологія R={R} ---")
    df = pd.DataFrame(all_rows[R])[
        ["block", "period", "n_assets", "ann_return", "ann_vol", "ret_vol", "max_drawdown", "turnover", "tcost"]
    ]
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n--- Рівноважний (equal-weight, на A* технології) ---")
print(
    pd.DataFrame(eq_rows)[
        ["block", "period", "ann_return", "ann_vol", "ret_vol", "max_drawdown", "turnover", "tcost"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n--- Класичний Марковіц (без класових обмежень) ---")
print(
    pd.DataFrame(mvo_rows)[
        ["block", "period", "ann_return", "ann_vol", "ret_vol", "max_drawdown", "turnover", "tcost"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

# ---------------------------------------------------------------------------
# Зведена таблиця: середнє відношення дохідність/волатильність і волатильність по всіх блоках (агрегована
# оцінка стійкості технології до зміни режиму) + сумарний вплив витрат.
# ---------------------------------------------------------------------------
print("\n" + "=" * 100)
print("ЗВЕДЕННЯ ПО ВСІХ РЕЖИМНИХ БЛОКАХ (середнє +/- ст.відхилення відношення дохідність/волатильність по блоках)")
print("=" * 100)
summary = []
for R in R_LEVELS:
    df = pd.DataFrame(all_rows[R])
    summary.append(
        dict(
            portfolio=f"Технологія R={R}",
            mean_ratio=df["ret_vol"].mean(),
            std_ratio=df["ret_vol"].std(),
            mean_ann_vol=df["ann_vol"].mean(),
            total_tcost=df["tcost"].sum(),
            worst_dd=df["max_drawdown"].min(),
        )
    )
df_eq = pd.DataFrame(eq_rows)
summary.append(
    dict(
        portfolio="Рівноважний",
        mean_ratio=df_eq["ret_vol"].mean(),
        std_ratio=df_eq["ret_vol"].std(),
        mean_ann_vol=df_eq["ann_vol"].mean(),
        total_tcost=df_eq["tcost"].sum(),
        worst_dd=df_eq["max_drawdown"].min(),
    )
)
df_mvo = pd.DataFrame(mvo_rows)
summary.append(
    dict(
        portfolio="Класичний Марковіц",
        mean_ratio=df_mvo["ret_vol"].mean(),
        std_ratio=df_mvo["ret_vol"].std(),
        mean_ann_vol=df_mvo["ann_vol"].mean(),
        total_tcost=df_mvo["tcost"].sum(),
        worst_dd=df_mvo["max_drawdown"].min(),
    )
)
print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
