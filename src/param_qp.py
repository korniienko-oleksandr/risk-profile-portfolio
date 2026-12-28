# -*- coding: utf-8 -*-
"""Точна побудова залежності w*(R) для задачі
        min 1/2 w'Qw + c'w,   1'w = 1,   G w <= g0 + g1*R,   R з [0,1],   Q > 0.

solve_qp   - двоїстий метод активного набору (Goldfarb, Idnani, 1983);
             повертає ЛІНІЙНО НЕЗАЛЕЖНИЙ набір S і множники y_S >= 0.
build_path - покриття [0,1] відрізками оптимальності наборів S.
Жодних пробних зсувів і сіток за R тут немає."""
import numpy as np

LOHI = {  # афінні межі класів, розд. 2.3: ((lo0, lo1), (hi0, hi1))
    "equity": ((0.05, 0.45), (0.30, 0.50)),
    "bonds": ((0, 0.10), (0.25, 0.15)),
    "crypto": ((0, 0), (0, 0.15)),
    "anchor": ((0.60, -0.50), (0.90, -0.40)),
}
WMAX0, WMAX1 = 0.35, -0.10


class Problem:
    """Задача (2.5) для активів із класами cls. Рядки G: -w_i<=0, w_i<=wmax(R), межі класів."""

    def __init__(self, Sigma, mu, cls, lam=0.5):
        n = len(mu)
        self.n = n
        self.cls = np.asarray(cls)
        self.lam = lam
        self.Q = 2 * lam * np.asarray(Sigma, float)
        self.c = -(1 - lam) * np.asarray(mu, float)
        I = np.eye(n)
        rows = [-I, I]
        g0 = [np.zeros(n), np.full(n, WMAX0)]
        g1 = [np.zeros(n), np.full(n, WMAX1)]
        self.class_rows = []  # (клас, знак): +1 верхня межа, -1 нижня
        for k, (lo, hi) in LOHI.items():
            ind = (self.cls == k) * 1.0
            rows.append(ind[None])
            g0.append([hi[0]])
            g1.append([hi[1]])
            self.class_rows.append((k, 1))
            if k != "crypto":  # нижня межа крипто = 0 збігається з w>=0
                rows.append(-ind[None])
                g0.append([-lo[0]])
                g1.append([-lo[1]])
                self.class_rows.append((k, -1))
        self.G = np.vstack(rows)
        self.g0 = np.concatenate(g0).astype(float)
        self.g1 = np.concatenate(g1).astype(float)
        self.scale = max(np.abs(self.Q).max(), np.abs(self.c).max())  # масштаб J: допуски для множників відносні
        self.Qinv = np.linalg.inv(self.Q)
        self.Qinv = (self.Qinv + self.Qinv.T) / 2

    def J(self, w):
        return float(0.5 * w @ self.Q @ w + self.c @ w)


def solve_qp(P, R, tol=1e-11, maxit=20000):
    """Двоїстий метод активного набору. Повертає (w, S, y) або None, якщо Omega(R) порожня."""
    n, H, G, h = P.n, P.Qinv, P.G, P.g0 + P.g1 * R
    e = np.ones(n)
    # старт: мінімум за єдиної умови 1'w = 1 (вона завжди лишається в наборі, її множник nu без знаку)
    w = -H @ P.c
    He = H @ e
    nu = (e @ w - 1) / (e @ He)
    w = w - nu * He
    S, y = [], np.zeros(0)
    for _ in range(maxit):
        viol = G @ w - h
        viol[S] = -np.inf
        p = int(np.argmax(viol))
        if viol[p] <= tol:
            return w, S, y
        yp = 0.0
        while True:
            B = np.vstack([e[None], G[S]]) if S else e[None]
            HB = H @ B.T
            r = np.linalg.solve(B @ HB, HB.T @ G[p])  # зміна множників
            z = H @ G[p] - HB @ r  # напрям у просторі w
            gz = G[p] @ z
            rS = r[1:]
            pos = np.where(rS > 1e-12)[0]
            t1, l = (np.inf, -1)
            if len(pos):
                q = y[pos] / rS[pos]
                j = int(np.argmin(q))
                t1, l = float(q[j]), int(pos[j])
            dep = gz <= 1e-12 * (G[p] @ H @ G[p])  # g_p лежить у лінійній оболонці набору
            t2 = np.inf if dep else (G[p] @ w - h[p]) / gz
            t = min(t1, t2)
            if not np.isfinite(t):
                return None  # несумісні обмеження
            y = y - t * rS
            yp += t
            if not dep:
                w = w - t * z
            if t == t2 and t2 <= t1:  # повний крок: p входить до набору
                S = S + [p]
                y = np.append(np.maximum(y, 0), yp)
                break
            S = S[:l] + S[l + 1 :]
            y = np.maximum(np.delete(y, l), 0)  # частковий крок: l виходить
    raise RuntimeError("перевищено кількість ітерацій")


class Piece:
    """w(R)=a+bR, y_S(R)=ya+yb R, nu(R)=na+nb R на [lo,hi]."""

    __slots__ = ("lo", "hi", "a", "b", "S", "ya", "yb", "na", "nb")


def piece_for(P, S, tol=1e-10):
    """Афінний розв'язок системи ККТ для набору S і точний відрізок, де він оптимальний."""
    n = P.n
    e = np.ones(n)
    B = np.vstack([e[None], P.G[S]])
    HB = P.Qinv @ B.T
    M = B @ HB
    Hc = P.Qinv @ P.c
    v0 = np.linalg.solve(M, -np.r_[1.0, P.g0[S]] - B @ Hc)
    v1 = np.linalg.solve(M, -np.r_[0.0, P.g1[S]])
    q = Piece()
    q.S = list(S)
    q.a, q.b = -Hc - HB @ v0, -HB @ v1
    q.na, q.nb, q.ya, q.yb = v0[0], v1[0], v0[1:], v1[1:]
    N = np.setdiff1d(np.arange(len(P.g0)), S)
    p = np.r_[P.g0[N] - P.G[N] @ q.a, q.ya / P.scale]
    s = np.r_[P.g1[N] - P.G[N] @ q.b, q.yb / P.scale]  # p + s R >= 0
    up, dn = s < -tol, s > tol
    q.hi = min(1.0, float((-p[up] / s[up]).min())) if up.any() else 1.0
    q.lo = max(0.0, float((-p[dn] / s[dn]).max())) if dn.any() else 0.0
    return q


def build_path(P, gap_tol=1e-10, kkt_tol=1e-7):
    """Покриває [0,1] відрізками оптимальності. Повертає (відрізки, кількість розв'язаних КП).
    Результат перевіряється за умовами ККТ у кінцях і середині кожного відрізка; якщо через погану
    обумовленість матриці точності не досягнуто, видається помилка, а не неправильний результат."""
    todo, out, n_qp = [(0.0, 1.0)], [], 0
    while todo:
        l, h = todo.pop()
        if h - l <= gap_tol:
            continue
        m = (l + h) / 2
        r = solve_qp(P, m)
        n_qp += 1
        if r is None:
            raise ValueError(f"R={m}: допустимого розв'язку не знайдено (Omega порожня або матриця погано обумовлена)")
        q = piece_for(P, r[1])
        lo, hi = min(q.lo, m), max(q.hi, m)  # точка m належить відрізку за побудовою
        q.lo, q.hi = max(lo, l), min(hi, h)
        if q.hi - q.lo > gap_tol:
            out.append(q)
        else:
            q.lo = q.hi = m  # вироджений набір: оптимальний лише в точці
        todo += [(l, q.lo), (q.hi, h)]
        if n_qp > 5000:
            raise RuntimeError("забагато відрізків")
    out.sort(key=lambda q: q.lo)
    if max(kkt_residual(P, q, R) for q in out for R in (q.lo, (q.lo + q.hi) / 2, q.hi)) > kkt_tol:
        raise ArithmeticError("умови ККТ не виконано із заданою точністю: перевірте обумовленість матриці")
    return out, n_qp


def merge(path, tol=1e-9):
    """Об'єднує сусідні відрізки з однаковою афінною формулою (різні S, та сама w)."""
    res = [(path[0].lo, path[0].hi, path[0].a, path[0].b)]
    for q in path[1:]:
        l, h, a, b = res[-1]
        if np.abs(b - q.b).max() < tol:
            res[-1] = (l, q.hi, a, b)
        else:
            res.append((q.lo, q.hi, q.a, q.b))
    return res


def w_at(path, R):
    for q in path:
        if R <= q.hi + 1e-12:
            return q.a + q.b * R
    return path[-1].a + path[-1].b * R


def lipschitz(path):
    return max(float(np.linalg.norm(q.b)) for q in path)


def kkt_residual(P, q, R):
    """Найбільше порушення умов ККТ у точці R: стаціонарність і знак y (відносно масштабу J), допустимість, доповняльність."""
    w = q.a + q.b * R
    y = q.ya + q.yb * R
    nu = q.na + q.nb * R
    s = P.g0 + P.g1 * R - P.G @ w
    st = P.Q @ w + P.c + nu + (P.G[q.S].T @ y if q.S else 0)
    return max(
        np.abs(st).max() / P.scale,
        max(0, -s.min()),
        abs(w.sum() - 1),
        max(0, -y.min()) / P.scale if len(y) else 0,
        np.abs(s[q.S]).max() if q.S else 0,
    )
