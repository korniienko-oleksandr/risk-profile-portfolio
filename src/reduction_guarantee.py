# -*- coding: utf-8 -*-
"""Метод редукції з гарантованою межею втрати (розд. 2.5).

Для початкової підмножини I будується точний w_I(R). На кожному відрізку множники відповідають одному
незалежному набору (piece_for), тому для кожного вилученого активу i зведена оцінка
z_i(R) = (Q w + c)_i + nu + sum_r G_ri y_r  (r - рядки меж класів)  афінна на відрізку. Втрата:
        0 <= J(w_I(R)) - J(w*(R)) <= Phi(R, wmax(R)),
        Phi(R, t) = max{ sum_{i поза I} max(0, -z_i(R)) v_i :  0 <= v_i <= t,  sum v_i <= 1 },
а на відрізку [l,h] втрата не перевищує max(Phi(l, t), Phi(h, t)), t = max(wmax(l), wmax(h)).
Умова: межа ваги wmax(R) афінна й спільна для всіх активів; спадати вона не мусить."""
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
        t = WMAX0 + max(WMAX1 * q.lo, WMAX1 * q.hi)
        sl, sh = phi(zl, t), phi(zh, t)
        B = max(sl, sh)
        jl, jh = P.J(q.a + q.b * q.lo), P.J(q.a + q.b * q.hi)
        # J опукла на відрізку => J <= max(jl, jh); якщо воно < 0, то |J*| >= |J_I| >= min(|jl|,|jh|)
        # B = 0 означає збіг оптимальних значень J, тобто нульову втрату і тоді, коли J* = 0
        rel = B / min(-jl, -jh) if max(jl, jh) < 0 else (0.0 if B == 0 else np.inf)
        z = zl if sl >= sh else zh
        res.append((B, rel, int(O[np.argmin(z)])))
    return res


def feasible(Sigma, mu, cls, I):
    P = Problem(Sigma[np.ix_(I, I)], mu[I], cls[I])
    return all(solve_qp(P, R) is not None for R in (0.0, 1.0))


def reduce_with_guarantee(Sigma, mu, cls, start, eps, lam=0.5, prune=True, zero=1e-10):
    """eps - допустима відносна втрата цільової функції для всіх R з [0,1]."""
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
        I2 = [i for j, i in enumerate(I) if W[:, j].max() > zero]
        P2 = Problem(Sigma[np.ix_(I2, I2)], mu[I2], cls[I2], lam)
        path2, k = build_path(P2)
        n_qp += k
        # "нуль" тут - вага до 1e-10, тому межу обчислено заново вже для остаточної підмножини;
        # якби вона перевищила eps, залишилася б підмножина до вилучення
        cert2 = certify(Q, c, cls, I2, P2, path2)
        if max(t[1] for t in cert2) <= eps:
            I, P, path, cert = I2, P2, path2, cert2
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


def _loss_on_segment(F, a, b, af, bf, H):
    """Найбільша абсолютна й відносна втрата на відрізку довжини H; x - відстань від його лівого кінця.
    a + b x - ваги на підмножині, af + bf x - на повній множині. N(x) = J(a+bx) - J(af+bfx) >= 0 і
    J*(x) = J(af+bfx) - квадратні тричлени; коефіцієнти N взято через різницю ваг, щоб не втрачати точності."""
    d0, d1 = a - af, b - bf
    g0, g1 = F.Q @ af + F.c, F.Q @ bf
    n0, n1, n2 = 0.5 * d0 @ F.Q @ d0 + d0 @ g0, d0 @ F.Q @ d1 + d1 @ g0 + d0 @ g1, 0.5 * d1 @ F.Q @ d1 + d1 @ g1
    j0, j1, j2 = 0.5 * af @ F.Q @ af + F.c @ af, g0 @ bf, 0.5 * bf @ F.Q @ bf

    def N(x):
        return max(n0 + n1 * x + n2 * x * x, 0.0)

    def J(x):
        return j0 + j1 * x + j2 * x * x

    def roots(p2, p1, p0):
        return [float(x.real) for x in np.roots([p2, p1, p0]) if abs(x.imag) <= 1e-9 * abs(x) and 0 < x.real < H]

    ab = max((N(x), x) for x in [0.0, H] + roots(0.0, 2 * n2, n1))
    # точки, де J* = 0: якщо втрата в них додатна, відносна втрата нескінченна; якщо N = J* = 0, втрату в самій
    # точці означено нулем, а поруч ураховано границю відношення
    tiny = 1e-14 * F.scale
    zero = [x for x in [0.0, H] + roots(j2, j1, j0) + roots(0.0, 2 * j2, j1) if abs(J(x)) <= tiny]
    if any(N(x) > tiny for x in zero):
        return ab, (np.inf, zero[0])
    lim = [(abs(n2 / j2) if abs(j1 + 2 * j2 * x) <= tiny and abs(j2) > tiny else 0.0, x) for x in zero]
    # решта: кінці й нулі похідної N/|J*|, тобто корені N'J* - N J*' = 0 (кубічні члени скорочуються)
    cand = [0.0, H] + roots(n2 * j1 - n1 * j2, 2 * (n2 * j0 - n0 * j2), n1 * j0 - n0 * j1)
    return ab, max([(N(x) / abs(J(x)), x) for x in cand if abs(J(x)) > tiny] + lim)


def exact_loss(Sigma, mu, cls, I, path, full_path=None, lam=0.5):
    """Найбільша втрата для всіх R з [0,1] без сітки: шкалу розбито за точками зламу обох залежностей; на кожній
    частині обидва розв'язки афінні, тому максимум досягається в одній зі скінченної кількості точок.
    Повертає (відносна втрата, абсолютна втрата, R найбільшої відносної, R найбільшої абсолютної)."""
    F = Problem(Sigma, mu, cls, lam)
    if full_path is None:
        full_path, _ = build_path(F)
    T = np.unique(np.r_[0, 1, [q.hi for q in path], [q.hi for q in full_path]])
    rel, ab = (-1.0, 0.0), (-1.0, 0.0)

    def piece(P, m):
        return next((q for q in P if m <= q.hi), P[-1])

    for l, h in zip(T[:-1], T[1:]):
        q, f = piece(path, (l + h) / 2), piece(full_path, (l + h) / 2)
        a, b = np.zeros(len(mu)), np.zeros(len(mu))
        a[I], b[I] = q.a + q.b * l, q.b
        A_, R_ = _loss_on_segment(F, a, b, f.a + f.b * l, f.b, h - l)
        ab, rel = max(ab, (A_[0], l + A_[1])), max(rel, (R_[0], l + R_[1]))
    return rel[0], ab[0], rel[1], ab[1]


def grid_loss(Sigma, mu, cls, I, path, full_path, grid=101, lam=0.5):
    """Втрата на рівномірній сітці - для опису й для перевірки exact_loss: рядки (R, відносна, абсолютна)."""
    F = Problem(Sigma, mu, cls, lam)
    res = []
    for r in np.linspace(0, 1, grid):
        v = np.zeros(len(mu))
        v[I] = w_at(path, r)
        js, jf = F.J(v), F.J(w_at(full_path, r))
        rel = (js - jf) / abs(jf) if abs(jf) > 1e-14 * F.scale else (0.0 if js - jf <= 1e-14 * F.scale else np.inf)
        res.append((r, rel, js - jf))
    return np.array(res)
