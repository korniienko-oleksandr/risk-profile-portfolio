# -*- coding: utf-8 -*-
"""Робоча множина технології: A* (Алгоритм 1) -> A_eps (Алгоритм 4) -> відрізки w(R) (Алгоритм 3).

build_working_set - єдина точка, з якої множину A_eps беруть прототип і всі розрахунки;
PathEval          - векторні обчислення за готовою залежністю: ваги, межі delta і tau."""
import numpy as np
from sklearn.covariance import LedoitWolf
import technology_core as tc
from param_qp import lipschitz
from reduction_guarantee import reduce_with_guarantee

EPS_J = 0.01  # допустима відносна втрата цільової функції
CLASS_OF = {
    **{a: "equity" for a in tc.EQUITY_ALL},
    **{a: "bonds" for a in tc.BONDS_ALL},
    **{a: "crypto" for a in tc.CRYPTO_ALL},
    **{a: "anchor" for a in tc.ANCHOR_ALL},
}


def full_statistics(ret):
    """Оцінки mu, Sigma на повній множині A: межа втрати рахується відносно неї."""
    X = ret[tc.ALL_ASSETS].dropna().values
    return LedoitWolf().fit(X).covariance_, X.mean(0), np.array([CLASS_OF[a] for a in tc.ALL_ASSETS])


def build_working_set(ret, eps=EPS_J, tau=0.9, start=None, lam=0.5):
    """Повертає словник: assets, class_of, Sigma, mu (підматриця й підвектор повних оцінок), path, межі втрати."""
    Sig, mu, cls = full_statistics(ret)
    ix = {a: i for i, a in enumerate(tc.ALL_ASSETS)}
    start = tc.build_A_star(ret, tau)[0] if start is None else start
    r = reduce_with_guarantee(Sig, mu, cls, [ix[a] for a in start], eps, lam)
    I = r["I"]
    assets = [tc.ALL_ASSETS[i] for i in I]
    return dict(
        assets=assets,
        class_of={a: CLASS_OF[a] for a in assets},
        Sigma=Sig[np.ix_(I, I)],
        mu=mu[I],
        path=r["path"],
        problem=r["P"],
        rel_bound=r["rel_bound"],
        abs_bound=r["abs_bound"],
        iters=r["iters"],
        start=list(start),
        I=I,
    )


class PathEval:
    def __init__(self, path):
        self.brk = np.r_[0, [q.hi for q in path]]
        self.A = np.array([q.a for q in path])
        self.B = np.array([q.b for q in path])
        self.L = lipschitz(path)

    def W(self, R):
        R = np.clip(np.atleast_1d(R), 0, 1)
        j = np.clip(np.searchsorted(self.brk, R, side="left") - 1, 0, len(self.A) - 1)
        return self.A[j] + self.B[j] * R[:, None]

    def bound(self, rh, q, norm="l2"):
        """delta (norm='l2') або tau (norm='tau'): найбільше відхилення за кінцями інтервалу й точками зламу."""
        f = (lambda D: np.linalg.norm(D, axis=1)) if norm == "l2" else (lambda D: 0.5 * np.abs(D).sum(1))
        rh = np.atleast_1d(rh)
        w0 = self.W(rh)
        lo, hi = np.clip(rh - q, 0, 1), np.clip(rh + q, 0, 1)
        d = np.maximum(f(self.W(lo) - w0), f(self.W(hi) - w0))
        for b in self.brk[1:-1]:
            d = np.where((lo < b) & (b < hi), np.maximum(d, f(self.W(b) - w0)), d)
        return d
