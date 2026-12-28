# -*- coding: utf-8 -*-
"""
Числова перевірка Теореми 2.4.1 (розд. 3.3): кусково-афінність w*(R) на [0,1].
Розв'язує QP на сітці R методом SLSQP.
"""
from repo_paths import FIGURES
import numpy as np
from sklearn.covariance import LedoitWolf

import technology_core as tc

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------------------
# Дані та A*
# ---------------------------------------------------------------------------
ret = tc.load_returns()
Sigma_full_df = ret.cov(min_periods=12)


A_star, class_of = tc.build_A_star(ret)
n = len(A_star)
classes = tc.CLASSES
idx_of_class = {c: [i for i, a in enumerate(A_star) if class_of[a] == c] for c in classes}

print(f"A* ({n} активів): {A_star}")

Sigma_raw = Sigma_full_df.loc[A_star, A_star].values

ret_star = ret[A_star].dropna()
lw = LedoitWolf().fit(ret_star.values)
Sigma_lw = lw.covariance_
DELTA = lw.shrinkage_
print(
    f"Ledoit-Wolf (sklearn): оптимальна інтенсивність shrinkage delta*={DELTA:.4f} "
    f"(на {len(ret_star)} повних спостереженнях, {n} активів)"
)
print(f"cond(Sigma_raw)={np.linalg.cond(Sigma_raw):.2f}  ->  cond(Sigma_LedoitWolf)={np.linalg.cond(Sigma_lw):.2f}")
Sigma = Sigma_lw
mu = ret[A_star].mean().values

# ---------------------------------------------------------------------------
# Сітка по R, перевірка feasibility (A3) і кусково-лінійності
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Розв'язання QP на сітці R in [0,1], крок 0.01")
print("=" * 70)

Rs = np.round(np.arange(0.0, 1.001, 0.01), 2)
W = {}
infeasible = []
for R in Rs:
    _, res = tc.solve_technology(R, Sigma, mu, A_star, class_of)
    if not res.success:
        infeasible.append((R, res.message))
    W[R] = res.x

print(f"Точок на сітці: {len(Rs)}")
print(f"Нездійсненних/невдалих розв'язків: {len(infeasible)}")
for R, msg in infeasible[:10]:
    print(f"  R={R}: {msg}")

# перевірка feasibility незалежно від солвера: сума нижніх/верхніх меж класів
print("\n--- Аналітична перевірка A3 (Omega(R) непорожня) на сітці ---")
bad_A3 = []
for R in Rs:
    b = tc.bounds_at(R)
    lo_sum = sum(b[c][0] for c in classes)
    hi_sum = sum(b[c][1] for c in classes)
    if not (lo_sum <= 1.0 + 1e-9 <= hi_sum):
        bad_A3.append((R, lo_sum, hi_sum))
print(f"Точок де НЕ виконано lo_sum<=1<=hi_sum: {len(bad_A3)}")
for R, lo, hi in bad_A3[:10]:
    print(f"  R={R}: lo_sum={lo:.4f} hi_sum={hi:.4f}")

# ---------------------------------------------------------------------------
# Кусково-лінійність: другі різниці
# ---------------------------------------------------------------------------
print("\n--- Перевірка кусково-лінійності (норма другої різниці ваг) ---")
Wmat = np.array([W[R] for R in Rs])
d2 = Wmat[2:] - 2 * Wmat[1:-1] + Wmat[:-2]
d2norm = np.linalg.norm(d2, axis=1)
breakpoints_idx = np.where(d2norm > 1e-3)[0] + 1  # +1 бо d2 зсунуто
print(f"Максимальна норма другої різниці: {d2norm.max():.6f}")
print(f"Медіанна норма другої різниці:    {np.median(d2norm):.6f}")
print(f"К-сть підозрюваних точок зламу (d2norm > 1e-3): {len(breakpoints_idx)}")
if len(breakpoints_idx) > 0 and len(breakpoints_idx) < 30:
    print(f"R у точках зламу: {Rs[breakpoints_idx]}")

# ---------------------------------------------------------------------------
# Явна перевірка рангової умови [G_S; A] для КОЖНОГО реально знайденого
# активного набору S.
# ---------------------------------------------------------------------------
print("\n--- Явна перевірка LICQ (повний рядковий ранг [G_S; A]) для реальних активних наборів ---")


def build_full_G_rows():
    """Ті самі рядки G, що й у доведенні Теореми 2.4.1"""
    rows, labels = [], []
    for i in range(n):
        r = np.zeros(n)
        r[i] = -1.0
        rows.append(r)
        labels.append(f"w_{A_star[i]}>=0")
    for i in range(n):
        r = np.zeros(n)
        r[i] = 1.0
        rows.append(r)
        labels.append(f"w_{A_star[i]}<=wmax(R)")
    for cls in classes:
        ind = np.array([float(class_of[a] == cls) for a in A_star])
        rows.append(ind.copy())
        labels.append(f"class_{cls}<=upper(R)")
        if cls != "crypto":  # нижня межа crypto дорівнює 0
            rows.append((-ind).copy())
            labels.append(f"class_{cls}>=lower(R)")
    return np.array(rows), labels


G_full, G_labels = build_full_G_rows()
A_row = np.ones((1, n))
TOL = 1e-6

active_sets_seen = {}
for R in Rs:
    w = W[R]
    b = tc.bounds_at(R)
    wmax = tc.max_weight(R)
    active = []
    for i in range(n):
        if w[i] <= TOL:
            active.append(f"w_{A_star[i]}>=0")
        if w[i] >= wmax - TOL:
            active.append(f"w_{A_star[i]}<=wmax(R)")
    for cls in classes:
        lo, hi = b[cls]
        s = sum(w[i] for i in idx_of_class[cls])
        if abs(s - hi) <= TOL:
            active.append(f"class_{cls}<=upper(R)")
        if cls != "crypto" and abs(s - lo) <= TOL:
            active.append(f"class_{cls}>=lower(R)")
    key = tuple(sorted(active))
    active_sets_seen.setdefault(key, []).append(R)

print(f"К-сть УНІКАЛЬНИХ активних наборів, що реально зустрілись на сітці: {len(active_sets_seen)}")
rank_failures = 0
for k, (active_labels, Rlist) in enumerate(active_sets_seen.items()):
    idxs = [G_labels.index(lbl) for lbl in active_labels]
    if idxs:
        G_S = G_full[idxs]
        stacked = np.vstack([G_S, A_row])
    else:
        stacked = A_row
    rank = np.linalg.matrix_rank(stacked)
    full_rank = rank == stacked.shape[0]
    if not full_rank:
        rank_failures += 1
    print(
        f"  Набір #{k+1} (R в [{min(Rlist):.2f},{max(Rlist):.2f}], {len(Rlist)} точок сітки): "
        f"|S|={len(active_labels)}, rank([G_S;A])={rank}/{stacked.shape[0]}  "
        f"{'OK (повний ранг)' if full_rank else 'ПОРУШЕНО!'}"
    )

print(
    f"\nПідсумок: {'ВСІ активні набори мають повний рядковий ранг [G_S;A] -> LICQ підтверджено явно' if rank_failures==0 else f'{rank_failures} наборів НЕ мають повного рангу - потребує додаткового розгляду'}"
)

# ---------------------------------------------------------------------------
# Стала Ліпшиця за сіткою (найбільший нахил)
# ---------------------------------------------------------------------------
print("\n--- Реалізована Ліпшицева константа ---")
diffs = np.linalg.norm(Wmat[1:] - Wmat[:-1], axis=1) / 0.01
print(f"max ||w(R+0.01)-w(R)|| / 0.01 = {diffs.max():.4f}  (емпірична локальна Ліпшиц-константа)")
print(f"mean ||w(R+0.01)-w(R)|| / 0.01 = {diffs.mean():.4f}")

# крок 0.05 (R=0.2 і 0.25)
idx_02 = np.where(np.isclose(Rs, 0.2))[0][0]
idx_025 = np.where(np.isclose(Rs, 0.25))[0][0]
w_02, w_025 = W[Rs[idx_02]], W[Rs[idx_025]]
print(f"\n||w*(0.20)-w*(0.25)|| = {np.linalg.norm(w_025-w_02):.4f}")
print(f"w*(0.20) = {w_02}")
print(f"w*(0.25) = {w_025}")
print(f"Активи A* = {A_star}")

# ---------------------------------------------------------------------------
# Графік w*(R) по кожному активу, з позначеними точками зламу
# ---------------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
colors = plt.cm.tab20(np.linspace(0, 1, n))
for i, asset in enumerate(A_star):
    ax.plot(Rs, Wmat[:, i], label=asset, color=colors[i], linewidth=1.8)

for bp_R in Rs[breakpoints_idx]:
    ax.axvline(bp_R, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)

ax.set_xlabel("Ризик-профіль R", fontsize=11)
ax.set_ylabel("Оптимальна вага активу  w*(R)", fontsize=11)
ax.set_title(
    "Кусково-лінійна залежність оптимального портфеля від ризик-профілю\n"
    "(пунктир — точки зламу активного набору; QP розв'язана на 101 точці сітки)",
    fontsize=11,
)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
ax.set_xlim(0, 1)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIGURES / "fig_w_star_R.png", bbox_inches="tight")
print("\nГрафік збережено: results/figures/fig_w_star_R.png")
