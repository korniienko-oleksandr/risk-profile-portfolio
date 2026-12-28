# -*- coding: utf-8 -*-
"""Числа для прикладу R=0,5 (розд. 3.3) та перевірка точних відрізків (розд. 3.3)."""
import repo_paths  # noqa: F401
import numpy as np
import technology_core as tc

r = tc.load_returns()
A, cl = tc.build_A_star(r)
S, m = tc.fit_sigma_mu(r, A)
w = tc.solve_technology(0.5, S, m, A, cl)[0]
i, j = A.index("XLE"), A.index("XLP")
f = w.copy()
f[i] = f[j] = 0
rhs = 0.5 * (m[i] - m[j]) - (S[i] - S[j]) @ f
M = np.array([[S[i, i] - S[j, i], S[i, j] - S[j, j]], [1, 1]])
b = np.array([rhs, 1 - f.sum()])
x = np.linalg.solve(M, b)
ww = f.copy()
ww[i], ww[j] = x
g = S @ ww - 0.5 * m
print("фіксовані", dict(zip(A, f.round(6))), "сума", f.sum())
print("матриця", M, "права", b)
print("розв'язок", x, "SLSQP", w[[i, j]], "різниця", abs(ww - w).max())
print("nu", g[i], g[j])
print("grad", dict(zip(A, g.round(6))))
print("mu", dict(zip(A, m.round(4))))
print("equity", sum(ww[k] for k in range(len(A)) if cl[A[k]] == "equity"))
for a, b_ in ((0.2, 0.25),):
    d = tc.solve_technology(a, S, m, A, cl)[0] - tc.solve_technology(b_, S, m, A, cl)[0]
    print("крок", np.linalg.norm(d))
for R in (0, 1):
    print(R, dict(zip(A, tc.solve_technology(R, S, m, A, cl)[0].round(4))))
W = np.array([tc.solve_technology(R, S, m, A, cl)[0] for R in np.linspace(0, 1, 101)])
print("max ваги", dict(zip(A, W.max(0).round(4))))
# портфелі з доведення леми 2.4.2 (непорожність Omega(R))
per = {"equity": (0.20, 0.55), "bonds": (0.20, 0.20), "crypto": (0, 0.10), "anchor": (0.60, 0.15)}
for k, R in enumerate((0.0, 1.0)):
    v = np.array([per[cl[a]][k] / sum(cl[z] == cl[a] for z in A) for a in A])
    bd = tc.bounds_at(R)
    print(
        "лема R=",
        R,
        v.round(4).tolist(),
        "сума",
        v.sum(),
        "max",
        v.max(),
        "<=",
        tc.max_weight(R),
        all(bd[c][0] - 1e-12 <= sum(v[q] for q in range(len(A)) if cl[A[q]] == c) <= bd[c][1] + 1e-12 for c in per),
    )
