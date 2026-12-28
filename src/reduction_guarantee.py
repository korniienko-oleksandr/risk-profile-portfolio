# -*- coding: utf-8 -*-
"""Метод редукції з гарантованою межею втрати (розд. 2.5).

Для початкової підмножини I будується точний w_I(R). Для кожного вилученого активу i
зведена оцінка  z_i(R) = (Q w + c)_i + nu + sum_r G_ri y_r  (r - рядки меж класів)
афінна на відрізку оптимальності. Втрата:
        0 <= J(w_I(R)) - J(w*(R)) <= Phi(R, wmax(R)),
        Phi(R, t) = max{ sum_{i поза I} max(0, -z_i(R)) v_i :  0 <= v_i <= t,  sum v_i <= 1 },
а на відрізку [l,h] втрата не перевищує max(Phi(l, wmax(l)), Phi(h, wmax(l)))."""
import numpy as np
from param_qp import Problem, build_path, solve_qp, w_at, WMAX0, WMAX1


def reduced_costs(Q, c, cls, I, O, P, q):
    """z(R) = z0 + z1 R для вилучених активів O на відрізку q."""
    z0 = Q[np.ix_(O, I)] @ q.a + c[O] + q.na
    z1 = Q[np.ix_(O, I)] @ q.b + q.nb
    first = 2 * P.n
    for j, r in enumerate(q.S):
        if r >= first:
            k, sg = P.class_rows[r - first]
            m = cls[O] == k
            z0 = z0 + sg * m * q.ya[j]
            z1 = z1 + sg * m * q.yb[j]
    return z0, z1


def phi(z, t):
    """Phi: найбільші значення max(0,-z_i) беруться з вагою t, доки сума ваг не дійде до 1."""
    u = np.sort(np.maximum(0, -z))[::-1]
    return float(u @ np.clip(1 - t * np.arange(len(u)), 0, t))


def certify(Q, c, cls, I, P, path):
    """Для кожного відрізка: (абсолютна межа, відносна межа, номер активу-кандидата)."""
    n = len(c)
    O = np.setdiff1d(np.arange(n), I)
    res = []
    for q in path:
        if not len(O):
            res.append((0.0, 0.0, None))
            continue
        z0, z1 = reduced_costs(Q, c, cls, I, O, P, q)
        zl, zh = z0 + z1 * q.lo, z0 + z1 * q.hi
        t = WMAX0 + WMAX1 * q.lo
        sl, sh = phi(zl, t), phi(zh, t)
        B = max(sl, sh)
        jl, jh = P.J(q.a + q.b * q.lo), P.J(q.a + q.b * q.hi)
        # J опукла на відрізку => J <= max(jl, jh); якщо воно < 0, то |J*| >= |J_I| >= min(|jl|,|jh|)
        rel = B / min(-jl, -jh) if max(jl, jh) < 0 else (0.0 if B == 0 else np.inf)
        z = zl if sl >= sh else zh
        res.append((B, rel, int(O[np.argmin(z)])))
    return res


def feasible(Sigma, mu, cls, I):
    P = Problem(Sigma[np.ix_(I, I)], mu[I], cls[I])
    return all(solve_qp(P, R) is not None for R in (0.0, 1.0))


def reduce_with_guarantee(Sigma, mu, cls, start, eps, lam=0.5, prune=True, zero=1e-10):
    """eps - допустима ВІДНОСНА втрата цільової функції для всіх R з [0,1]."""
    cls = np.asarray(cls)
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    I = sorted(start)
    it = 0
    n_qp = 0
    if not feasible(Sigma, mu, cls, I):
        raise ValueError("початкова підмножина недопустима")
    while True:
        it += 1
        P = Problem(Sigma[np.ix_(I, I)], mu[I], cls[I], lam)
        path, k = build_path(P)
        n_qp += k
        cert = certify(Q, c, cls, I, P, path)
        bad = [t for t in cert if t[1] > eps]
        if not bad:
            break
        I = sorted(set(I) | {t[2] for t in bad})
    n_before = len(I)
    if prune:  # вага афінна: нуль на обох кінцях => нуль на відрізку
        W = np.array([q.a + q.b * R for q in path for R in (q.lo, q.hi)])
        I = [i for j, i in enumerate(I) if W[:, j].max() > zero]
        P = Problem(Sigma[np.ix_(I, I)], mu[I], cls[I], lam)
        path, k = build_path(P)
        n_qp += k
    return dict(
        I=I,
        n_before=n_before,
        path=path,
        iters=it,
        n_qp=n_qp,
        abs_bound=max(t[0] for t in cert),
        rel_bound=max(t[1] for t in cert),
        P=P,
    )


def true_loss(Sigma, mu, cls, I, path, full_path=None, grid=101):
    """Найбільша відносна й абсолютна втрата проти точного розв'язку на повній множині:
    у всіх точках зламу обох залежностей і на рівномірній сітці."""
    F = Problem(Sigma, mu, cls)
    if full_path is None:
        full_path, _ = build_path(F)
    R = np.unique(np.r_[np.linspace(0, 1, grid), [q.hi for q in path], [q.hi for q in full_path]])
    rel, ab = 0.0, 0.0
    per = []
    for r in R:
        v = np.zeros(len(mu))
        v[I] = w_at(path, r)
        js, jf = F.J(v), F.J(w_at(full_path, r))
        ab = max(ab, js - jf)
        rel = max(rel, (js - jf) / abs(jf))
        per.append((r, (js - jf) / abs(jf)))
    return rel, ab, per
