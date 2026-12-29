# -*- coding: utf-8 -*-
"""
Кількісна оцінка довірчих інтервалів відношення дохідність/волатильність для однорозбиттєвого
out-of-sample бектесту на множині A* (розд. 3.4) через bootstrap-
ресемплінг тестового періоду (без повторного навчання ваг - ваги технології,
рівноважного і класичного Марковіца зафіксовані на train, як і в основному
бектесті; варіюється лише те, які місяці test-періоду потрапляють у вибірку
для оцінки цього відношення).
"""
import repo_paths  # noqa: F401
import numpy as np
import pandas as pd

import technology_core as tc

ret_full = tc.load_returns()


T_total = len(ret_full)
split = int(T_total * 0.6)
train, test = ret_full.iloc[:split], ret_full.iloc[split:]
A_star, class_of = tc.build_A_star(train)
n = len(A_star)
test_star = test[A_star].dropna()
assert len(test_star) == len(test)
Sigma_train, mu_train = tc.fit_sigma_mu(train, A_star)


def ret_vol(port_ret):
    m, s = port_ret.mean(), port_ret.std(ddof=1)
    if s == 0:
        return np.nan
    return ((1 + m) ** 12 - 1) / (s * np.sqrt(12))


w_tech = {R: tc.solve_technology(R, Sigma_train, mu_train, A_star, class_of)[0] for R in [0.2, 0.5, 0.8]}
w_eq = np.ones(n) / n
w_mvo = tc.solve_markowitz(Sigma_train, mu_train)
portfolios = {
    "Технологія R=0.2": w_tech[0.2],
    "Технологія R=0.5": w_tech[0.5],
    "Технологія R=0.8": w_tech[0.8],
    "Рівноважний": w_eq,
    "Марковіц": w_mvo,
}

B = 1000
Tn = len(test_star)
names = list(portfolios.keys())
rets = {name: test_star.values @ w for name, w in portfolios.items()}

# Парний bootstrap: в кожній ітерації той самий набір пересемплованих місяців застосовано
# до всіх портфелів, тому ДІ різниці враховує кореляцію їхніх дохідностей.
rng = np.random.default_rng(42)
idx_boot = rng.integers(0, Tn, size=(B, Tn))


def boot_stat(stat_fn):
    """stat_fn: Series -> float. Повертає {ім'я: (точкова оцінка, bootstrap-масив(B,))}."""
    out = {}
    for name in names:
        port_ret = rets[name]
        point = stat_fn(pd.Series(port_ret))
        boots = np.array([stat_fn(pd.Series(port_ret[idx_boot[b]])) for b in range(B)])
        out[name] = (point, boots)
    return out


B_BONF = 20000  # для процентилів 0,25 і 99,75 потрібно більше повторів, ніж B
rng_bonf = np.random.default_rng(43)
idx_boot_bonf = rng_bonf.integers(0, Tn, size=(B_BONF, Tn))


def boot_stat_bonf(stat_fn):
    out = {}
    for name in names:
        port_ret = rets[name]
        boots = np.array([stat_fn(pd.Series(port_ret[idx_boot_bonf[b]])) for b in range(B_BONF)])
        out[name] = boots
    return out


def report_paired(stat_name, stat_fn):
    stats = boot_stat(stat_fn)
    stats_bonf = boot_stat_bonf(stat_fn)
    rows = []
    for name in names:
        point, boots = stats[name]
        lo, hi = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
        rows.append(dict(portfolio=name, value=point, ci_lo=lo, ci_hi=hi))
    df = pd.DataFrame(rows)
    print("=" * 90)
    print(f"Bootstrap 95% ДІ {stat_name} (B={B}, тестовий період {Tn} місяців)")
    print("=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(
        f"\nПарний bootstrap-ДІ різниці {stat_name} між портфелями (той самий ресемпл для обох -"
        f" враховує кореляцію; '*' = ДІ різниці не містить 0, тобто відмінність статистично значуща;"
        f" 'B*' = додатково витримує поправку Бонферроні на 10 порівнянь, рівень 99.5% ДІ, B={B_BONF}):"
    )
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            _, boots_a = stats[a]
            _, boots_b = stats[b]
            diff = boots_a - boots_b
            dlo, dhi = np.percentile(diff, 2.5), np.percentile(diff, 97.5)
            sig = "*" if (dlo > 0 or dhi < 0) else " "
            diff_bonf = stats_bonf[a] - stats_bonf[b]
            dlo_b, dhi_b = np.percentile(diff_bonf, 0.25), np.percentile(diff_bonf, 99.75)
            sig_b = "B*" if (dlo_b > 0 or dhi_b < 0) else "  "
            print(
                f"  {a:20s} - {b:20s} = [{dlo:+.3f}, {dhi:+.3f}] {sig}   "
                f"99.5% ДІ=[{dlo_b:+.3f}, {dhi_b:+.3f}] {sig_b}"
            )
    return stats


stats_ratio = report_paired("відношення дохідність/волатильність", ret_vol)


def ann_vol(port_ret):
    return port_ret.std(ddof=1) * np.sqrt(12)


print()
stats_vol = report_paired("річної волатильності", ann_vol)
