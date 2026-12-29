# -*- coding: utf-8 -*-
"""Контрольні приклади для обчислювального ядра. Запуск: python3 test_checks.py"""
import repo_paths  # noqa: F401
import numpy as np
import technology_core as tc
import reduction_guarantee as rg
from param_qp import Problem, build_path, w_at
from cvar_reformulation import A_STAR, empirical_cvar, solve_cvar
from working_set import build_working_set, full_statistics

ret = tc.load_returns()
Sig, mu, cls = full_statistics(ret)
F = Problem(Sig, mu, cls)
fp, _ = build_path(F)


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} проти {b}"


def test_drawdown():
    close(tc.max_drawdown([-0.10, 0.05]), -0.10, 1e-15, "збиток першого місяця")
    close(tc.max_drawdown([0.10, -0.20, 0.05]), -0.20, 1e-15, "збиток після зростання")
    close(tc.max_drawdown([0.01, 0.02]), 0, 0, "без збитків")


def test_cvar():
    """Емпіричний CVaR оптимуму дорівнює цільовій функції лінійної програми."""
    d = ret[A_STAR]
    for R in (0.0, 0.2, 0.5, 0.8, 1.0):
        w, res, _, _ = solve_cvar(R, d)
        close(empirical_cvar(w, d), res.fun, 1e-9, f"CVaR, R={R}")


def dense(S_, m_, c_, I, p, f, n=20001):
    g = rg.grid_loss(S_, m_, c_, I, p, f, n)
    return g[:, 1].max(), g[:, 2].max()


def test_exact_loss():
    """Точний максимум не менший за максимум на густій сітці й відрізняється від нього не більше, ніж дає крок сітки."""
    ix = [tc.ALL_ASSETS.index(a) for a in tc.build_A_star(ret)[0]]
    ws = build_working_set(ret)
    rng = np.random.default_rng(0)
    cases = [(ix, build_path(Problem(Sig[np.ix_(ix, ix)], mu[ix], cls[ix]))[0]), (ws["I"], ws["path"])]
    for _ in range(20):
        I = sorted(
            int(i)
            for k, m in (("equity", 4), ("bonds", 2), ("crypto", 1), ("anchor", 2))
            for i in rng.choice(np.where(cls == k)[0], m, False)
        )
        cases.append((I, build_path(Problem(Sig[np.ix_(I, I)], mu[I], cls[I]))[0]))
    worst = 0
    for I, p in cases:
        rel, ab, r1, r2 = rg.exact_loss(Sig, mu, cls, I, p, fp)
        gr, ga = dense(Sig, mu, cls, I, p, fp)
        assert rel >= gr - 1e-12 and ab >= ga - 1e-15
        close(rel, gr, 1e-6 + 1e-3 * rel, "відносна")
        close(ab, ga, 1e-9 + 1e-3 * ab, "абсолютна")
        worst = max(worst, rel - gr)
        v = np.zeros(28)
        v[I] = w_at(p, r1)
        close((F.J(v) - F.J(w_at(fp, r1))) / abs(F.J(w_at(fp, r1))), rel, 1e-9, "значення в точці максимуму")
    return f"випадків {len(cases)}, найбільша різниця із сіткою 20001 точка {worst:.1e}"


def test_exact_loss_zero():
    """Нуль J* усередині шкали: зсув дохідностей на сталу не змінює ваг, але робить J*(0,5) = 0."""
    m2 = mu + 2 * F.J(w_at(fp, 0.5))
    f2, _ = build_path(Problem(Sig, m2, cls))  # J* зсувається на -J*(0,5)
    I = sorted(tc.ALL_ASSETS.index(a) for a in tc.build_A_star(ret)[0])
    sub = lambda m: build_path(Problem(Sig[np.ix_(I, I)], m[I], cls[I]))[0]
    rel, ab = rg.exact_loss(Sig, m2, cls, I, sub(m2), f2)[:2]
    close(ab, rg.exact_loss(Sig, mu, cls, I, sub(mu), fp)[1], 1e-12, "абсолютна втрата не залежить від зсуву")
    assert rel > 1e6  # втрата додатна, J* = 0: відсоток не має змісту
    assert rg.exact_loss(Sig, m2, cls, list(range(28)), f2, f2)[:2] == (
        0,
        0,
    )  # та сама множина: втрата нульова і за J* = 0


def test_loss_lambda():
    """Перевірка втрати враховує переданий lambda, а не стале 0,5."""
    ix = [tc.ALL_ASSETS.index(a) for a in tc.build_A_star(ret)[0]]
    for lam in (0.2, 0.8):
        f, _ = build_path(Problem(Sig, mu, cls, lam))
        p, _ = build_path(Problem(Sig[np.ix_(ix, ix)], mu[ix], cls[ix], lam))
        rel, ab = rg.exact_loss(Sig, mu, cls, ix, p, f, lam=lam)[:2]
        g = rg.grid_loss(Sig, mu, cls, ix, p, f, 20001, lam=lam)
        close(ab, g[:, 2].max(), 1e-9 + 1e-3 * ab, f"абсолютна, lambda={lam}")
        close(rel, g[:, 1].max(), 1e-6 + 1e-3 * rel, f"відносна, lambda={lam}")


def test_grid_loss_zero():
    """Нульовий оптимум: дохідності нульові, активи з нульовою дисперсією дають J* = 0."""

    class Zero(Problem):
        def J(self, w):
            return 0.0

    orig = rg.Problem
    try:
        rg.Problem = Zero
        rows = rg.grid_loss(Sig, mu, cls, list(range(28)), fp, fp, 11)
    finally:
        rg.Problem = orig
    assert np.all(rows[:, 1] == 0) and np.all(rows[:, 2] == 0)


def test_certificate():
    """Межу обчислено для остаточної підмножини; вона не менша за точну втрату, також для зростаючої межі ваги."""
    ix = [tc.ALL_ASSETS.index(a) for a in tc.build_A_star(ret)[0]]
    import param_qp as pq

    old = pq.WMAX0, pq.WMAX1
    try:
        for w0, w1 in (old, (0.30, 0.10)):
            pq.WMAX0, pq.WMAX1 = rg.WMAX0, rg.WMAX1 = w0, w1
            f, _ = build_path(Problem(Sig, mu, cls))
            Q, c = Sig, -0.5 * mu
            for eps in (0.05, 0.01, 0.001):
                r = rg.reduce_with_guarantee(Sig, mu, cls, ix, eps)
                rel, ab = rg.exact_loss(Sig, mu, cls, r["I"], r["path"], f)[:2]
                again = rg.certify(Q, c, cls, r["I"], r["P"], r["path"])
                close(max(t[1] for t in again), r["rel_bound"], 0, "межа")
                assert rel <= r["rel_bound"] + 1e-12 and r["rel_bound"] <= eps and ab <= r["abs_bound"] + 1e-15
    finally:
        pq.WMAX0, pq.WMAX1 = rg.WMAX0, rg.WMAX1 = old


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            s = f()
            print("гаразд:", n, s or "")
