# -*- coding: utf-8 -*-
"""Розд. 3.10: чи залежить співвідношення delta і Lq від складу місяців (без травня і липня 2020 р.).
Запуск: python3 experiments/exp_eps_94.py > results/logs/exp_eps_94.log"""
import repo_paths  # noqa: F401
import numpy as np
import technology_core as tc
from working_set import PathEval, build_working_set

ret = tc.load_returns()
d = ret[[i[:7] not in ("2020-05", "2020-07") for i in ret.index]]
P = {"96 міс.": PathEval(build_working_set(ret)["path"])}
w = build_working_set(d)
P["94 міс."] = PathEval(w["path"])
print("94 міс.: A_eps", w["assets"])
S = {n: [] for n in P}
for s in range(42, 52):
    rng = np.random.default_rng(s)
    V, C = tc._make_synthetic_dataset(rng, 6000)
    M = tc.HybridProfileModel(s).fit(*tc._augment(V[:3000], C[:3000], tc.MU_WEIGHTS, rng))
    h = np.clip(M.predict(V[3000:]), 0, 1)
    q = np.sort(np.abs(h[:1500] - C[3000:4500]))[int(np.ceil(1501 * 0.9)) - 1]
    for n, p in P.items():
        x = p.bound(h[1500:], q)
        S[n].append((np.mean(x > p.L * q - 1e-9), np.mean(x) / (p.L * q)))
for n, p in P.items():
    m = np.mean(S[n], 0)
    print(
        f"{n}: L = {p.L:.3f}, злами {np.round(p.brk[1:-1], 3).tolist()}, частка респондентів з delta = Lq {100*m[0]:.1f}%, середнє delta/(Lq) {m[1]:.3f}"
    )
