"""
technology_core.py - спільний, повторно використовуваний модуль інформаційної
технології IT=<D,M,Algo,C,V>: Алгоритм 1 (редукція активів), Алгоритм 2
(параметризація C(R)), розв'язання QP w*(R), гібридна модель ризик-профілю M
та моделі для порівняння. Модуль використовують і розрахунки розділу 3
(experiments/), і прототип застосунку (app/app.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Незмінний 96-місячний зріз (грудень 2017 - листопад 2025); застосунок і всі
# розрахунки розділу 3 використовують той самий файл.
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "combined_monthly_returns.csv"

EQUITY_ALL = [
    "VTI",
    "IWM",
    "QQQ",
    "SDY",
    "EFA",
    "VWO",
    "EEM",
    "VNQ",
    "XLF",
    "XLE",
    "XLY",
    "VIG",
    "DVY",
    "XLP",
    "XLI",
    "XLU",
    "EWJ",
]
BONDS_ALL = ["AGG", "SHY", "LQD", "TLT", "IEF", "TIP", "SHV"]
CRYPTO_ALL = ["BTC-USD", "ETH-USD"]
ANCHOR_ALL = ["ovdp_uah", "ovdp_fx"]
ALL_ASSETS = EQUITY_ALL + BONDS_ALL + CRYPTO_ALL + ANCHOR_ALL
CLASSES = ["equity", "bonds", "crypto", "anchor"]
LAM = 0.5  # лямбда - розд. 2.4, обґрунтовано незалежно від даних (A=2)

# Назви активів для інтерфейсу застосунку.
ASSET_NAMES = {
    "VTI": "Акції всього ринку США (Vanguard Total Stock Market)",
    "IWM": "Акції малих компаній США (Russell 2000)",
    "QQQ": "Технологічні акції США (Nasdaq-100)",
    "SDY": "Дивідендні акції США (високі й стабільні дивіденди)",
    "EFA": "Акції розвинених країн поза США й Канадою (Європа, Японія тощо)",
    "VWO": "Акції ринків, що розвиваються (Китай, Індія, Бразилія тощо)",
    "EEM": "Акції ринків, що розвиваються (інший постачальник, той самий сегмент)",
    "VNQ": "Нерухомість США (фонди нерухомості, REIT)",
    "XLF": "Фінансовий сектор США (банки, страхові компанії)",
    "XLE": "Енергетичний сектор США (нафта, газ)",
    "XLY": "Споживчі товари не першої необхідності США (роздрібна торгівля, авто тощо)",
    "VIG": "Акції США зі стабільним зростанням дивідендів",
    "DVY": "Дивідендні акції США (інший постачальник, той самий сегмент)",
    "XLP": "Споживчі товари першої необхідності США (продукти, побутова хімія)",
    "XLI": "Промисловий сектор США (виробництво, транспорт)",
    "XLU": "Комунальний сектор США (електроенергія, водопостачання)",
    "EWJ": "Акції Японії",
    "AGG": "Широкий ринок облігацій США (державні + корпоративні)",
    "SHY": "Короткострокові державні облігації США (1-3 роки)",
    "LQD": "Корпоративні облігації США високої надійності",
    "TLT": "Довгострокові державні облігації США (20+ років)",
    "IEF": "Середньострокові державні облігації США (7-10 років)",
    "TIP": "Державні облігації США, захищені від інфляції (TIPS)",
    "SHV": "Короткострокові казначейські векселі США (майже готівка)",
    "BTC-USD": "Bitcoin (криптовалюта)",
    "ETH-USD": "Ethereum (криптовалюта)",
    "ovdp_uah": "ОВДП України в гривні (державні облігації)",
    "ovdp_fx": "ОВДП України у валюті (державні облігації)",
}


# ---------------------------------------------------------------------------
# Алгоритм 1 (розд. 2.2): пороговий кореляційний граф -> зв'язні компоненти
# -> центральний представник
# ---------------------------------------------------------------------------
def algo1_reduce(corr, tau, assets):
    assets = list(assets)
    adj = {a: set() for a in assets}
    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            a, b = assets[i], assets[j]
            c = corr.loc[a, b]
            if pd.notna(c) and c >= tau:
                adj[a].add(b)
                adj[b].add(a)
    seen, components = set(), []
    for a in assets:
        if a in seen:
            continue
        stack, comp = [a], []
        seen.add(a)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        components.append(sorted(comp))

    def choose_rep(comp):
        if len(comp) == 1:
            return comp[0]
        sub = corr.loc[comp, comp].copy()
        np.fill_diagonal(sub.values, np.nan)
        return sub.mean(axis=1, skipna=True).idxmin()

    return sorted(choose_rep(c) for c in components), components


# ---------------------------------------------------------------------------
# Алгоритм 2 (розд. 2.3): явні афінні межі C(R)
# ---------------------------------------------------------------------------
def bounds_at(R):
    R = min(max(R, 0.0), 1.0)
    return dict(
        equity=(0.05 + 0.45 * R, 0.30 + 0.50 * R),
        bonds=(0.00 + 0.10 * R, 0.25 + 0.15 * R),
        crypto=(0.00, 0.15 * R),
        anchor=(0.60 - 0.50 * R, 0.90 - 0.40 * R),
    )


def max_weight(R):
    return 0.35 - 0.10 * R


# ---------------------------------------------------------------------------
# Дані й побудова A* (той самий підхід, що й у розд. 3.3: попарно-повна
# кореляція без попереднього спільного dropna, tau=0.9) - кешується один раз.
# ---------------------------------------------------------------------------
def load_returns(path=DATA_PATH):
    return pd.read_csv(path, index_col=0)[ALL_ASSETS]


def build_A_star(ret, tau=0.9):
    corr_full = ret.corr(min_periods=12)
    equity_star, _ = algo1_reduce(corr_full, tau, EQUITY_ALL)
    bonds_star, _ = algo1_reduce(corr_full, tau, BONDS_ALL)
    crypto_star, _ = algo1_reduce(corr_full, tau, CRYPTO_ALL)
    anchor_star, _ = algo1_reduce(corr_full, tau, ANCHOR_ALL)
    A_star = sorted(equity_star + bonds_star + crypto_star + anchor_star)
    class_of = {}
    for a in equity_star:
        class_of[a] = "equity"
    for a in bonds_star:
        class_of[a] = "bonds"
    for a in crypto_star:
        class_of[a] = "crypto"
    for a in anchor_star:
        class_of[a] = "anchor"
    return A_star, class_of


def get_reduction_clusters(ret, tau=0.9):
    """Для наочної демонстрації Алгоритму 1: повертає для кожного класу активів
    список кластерів порогового кореляційного графа (компонент зв'язності при
    corr>=tau) із позначенням обраного представника кожного кластера."""
    corr_full = ret.corr(min_periods=12)
    result = {}
    for cls, universe in [("equity", EQUITY_ALL), ("bonds", BONDS_ALL), ("crypto", CRYPTO_ALL), ("anchor", ANCHOR_ALL)]:
        reps, components = algo1_reduce(corr_full, tau, universe)
        reps_set = set(reps)
        clusters = []
        for comp in components:
            rep = next(a for a in comp if a in reps_set)
            entry = dict(representative=rep, members=comp)
            if len(comp) > 1:
                # Середня |кореляція| кожного члена з рештою кластера - критерій
                # вибору представника (найменше значення = найменш "дублюючий"
                # член, обирається саме він - choose_rep() в algo1_reduce).
                sub = corr_full.loc[comp, comp].copy()
                np.fill_diagonal(sub.values, np.nan)
                avg = sub.mean(axis=1, skipna=True).sort_values()
                entry["avg_corr"] = [(a, float(v)) for a, v in avg.items()]
            clusters.append(entry)
        result[cls] = clusters
    return result


def fit_sigma_mu(ret, A_star):
    ret_star = ret[A_star].dropna()
    Sigma = LedoitWolf().fit(ret_star.values).covariance_
    mu = ret[A_star].mean().values
    return Sigma, mu


# ---------------------------------------------------------------------------
# Розв'язання персоналізованої задачі w*(R) = argmin J(w) (розд. 2.1, 2.4)
# ---------------------------------------------------------------------------
def solve_technology(R, Sigma, mu, A_star, class_of, lam=LAM):
    n = len(A_star)
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    b = bounds_at(R)
    wmax = max_weight(R)

    def class_indicator(cls):
        v = np.zeros(n)
        for i, a in enumerate(A_star):
            if class_of[a] == cls:
                v[i] = 1.0
        return v

    cons = [LinearConstraint(np.ones(n), 1.0, 1.0)]
    for cls in CLASSES:
        lo, hi = b[cls]
        ind = class_indicator(cls)
        if ind.sum() == 0:
            continue
        cons.append(LinearConstraint(ind, lo, hi))
    bnds = [(0.0, wmax) for _ in range(n)]
    res = minimize(
        lambda w: 0.5 * w @ Q @ w + c @ w,
        np.ones(n) / n,
        jac=lambda w: Q @ w + c,
        method="SLSQP",
        bounds=bnds,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    return res.x, res


def solve_technology_with_turnover(R, Sigma, mu, A_star, class_of, w_current, kappa, lam=LAM):
    """Ребалансування НАЯВНОГО портфеля (а не побудова з нуля): додає до цільової
    функції штраф за оборот kappa*||w - w_current||_1, що моделює транзакційні
    витрати/податки на реалізацію прибутку при продажу активу. При kappa=0
    еквівалентно solve_technology(); зі зростанням kappa оптимізатор дедалі
    менше змінює наявну позицію. L1-норма реалізована точно (без
    згладжування) через допоміжні змінні plus/minus: w - w_current = plus - minus,
    plus,minus >= 0, штраф = kappa*sum(plus+minus).

    Повертає (w_new, turnover, res), де turnover = sum(|w_new - w_current|)."""
    n = len(A_star)
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    b = bounds_at(R)
    wmax = max_weight(R)

    def class_indicator(cls):
        v = np.zeros(n)
        for i, a in enumerate(A_star):
            if class_of[a] == cls:
                v[i] = 1.0
        return v

    def unpack(x):
        return x[:n], x[n : 2 * n], x[2 * n : 3 * n]

    def objective(x):
        w, plus, minus = unpack(x)
        return 0.5 * w @ Q @ w + c @ w + kappa * np.sum(plus + minus)

    def objective_grad(x):
        w, _, _ = unpack(x)
        return np.concatenate([Q @ w + c, kappa * np.ones(n), kappa * np.ones(n)])

    cons = []
    A_sum = np.zeros(3 * n)
    A_sum[:n] = 1.0
    cons.append(LinearConstraint(A_sum, 1.0, 1.0))
    for cls in CLASSES:
        lo, hi = b[cls]
        ind = class_indicator(cls)
        if ind.sum() == 0:
            continue
        A_cls = np.zeros(3 * n)
        A_cls[:n] = ind
        cons.append(LinearConstraint(A_cls, lo, hi))
    # w_i - plus_i + minus_i = w_current_i  (точна лінеаризація |w - w_current|)
    for i in range(n):
        A_eq = np.zeros(3 * n)
        A_eq[i] = 1.0
        A_eq[n + i] = -1.0
        A_eq[2 * n + i] = 1.0
        cons.append(LinearConstraint(A_eq, w_current[i], w_current[i]))

    bnds = [(0.0, wmax)] * n + [(0.0, None)] * n + [(0.0, None)] * n
    x0 = np.concatenate([w_current, np.zeros(n), np.zeros(n)])
    res = minimize(
        objective,
        x0,
        jac=objective_grad,
        method="SLSQP",
        bounds=bnds,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    w_new, plus, minus = unpack(res.x)
    turnover = float(np.sum(plus + minus))
    return w_new, turnover, res


def solve_markowitz(Sigma, mu, lam=LAM):
    """Класичний Марковіц без персоналізації - лише sum(w)=1, w>=0 (еталон)."""
    n = len(mu)
    Q = 2 * lam * Sigma
    c = -(1 - lam) * mu
    cons = [LinearConstraint(np.ones(n), 1.0, 1.0)]
    bnds = [(0.0, 1.0) for _ in range(n)]
    res = minimize(
        lambda w: 0.5 * w @ Q @ w + c @ w,
        np.ones(n) / n,
        jac=lambda w: Q @ w + c,
        method="SLSQP",
        bounds=bnds,
        constraints=cons,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x


def max_drawdown(port_ret):
    """Найбільша просадка (від'ємне число або 0). Ряд вартості починається з початкового
    капіталу 1, тому збиток першого місяця теж ураховано."""
    wealth = np.r_[1.0, np.cumprod(1.0 + np.asarray(port_ret, float))]
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def perf_stats(weights, test_returns):
    """ann_return = (1 + середня місячна дохідність)^12 - 1; ann_vol = ст. відхилення * sqrt(12);
    ret_vol = ann_return / ann_vol (безризикову ставку не віднято, тому це не коефіцієнт Шарпа)."""
    port_ret = test_returns.values @ weights
    mean_m, std_m = port_ret.mean(), port_ret.std(ddof=1)
    ann_ret = (1 + mean_m) ** 12 - 1
    ann_vol = std_m * np.sqrt(12)
    ret_vol = ann_ret / ann_vol if ann_vol > 0 else np.nan
    return dict(ann_return=ann_ret, ann_vol=ann_vol, ret_vol=ret_vol, max_drawdown=max_drawdown(port_ret))


# ---------------------------------------------------------------------------
# Модель опитувальника M (розд. 2.1, Додаток В): гібридна модель профілю
# HybridProfileModel; для порівняння - випадковий ліс праці [2] із кодуванням
# пропусків числом -1 (реконструкція - questionnaire_model_reconstruction.py).
# ---------------------------------------------------------------------------
QUESTIONS = [
    "Досвід інвестування",
    "Рівень знань фін. інструментів",
    "Розуміння ринку",
    "Частота значних втрат у минулому",
    "Горизонт інвестування",
    "Самооцінка толерантності до ризику",
    "Частка доходу для інвестування",
    "Реакція на волатильність -5%",
    "Вік (обернено до толерантності)",
    "Стабільність доходу",
    "Фін. подушка безпеки",
    "Інтерес до крипто-активів",
]
MU_WEIGHTS = np.array([0.95, 0.85, 0.75, 0.70, 0.90, 0.95, 0.80, 0.85, 0.60, 0.65, 0.55, 0.50])
K_QUESTIONS = len(QUESTIONS)
REVERSED_QUESTIONS = {3, 8}  # питання, де більше "сире" значення = НИЖЧА толерантність до ризику

# Питання поділено на дві групи за визнаною у ризик-профілюванні моделлю
# "готовність до ризику" (risk willingness, суб'єктивна психологічна установка)
# і "спроможність нести ризик" (risk capacity, об'єктивна фінансова здатність:
# горизонт, стабільність доходу, подушка безпеки тощо).
WILLINGNESS_IDX = [0, 1, 2, 5, 7, 11]  # досвід, знання, розуміння ринку, самооцінка, реакція на волатильність, крипто
CAPACITY_IDX = [3, 4, 6, 8, 9, 10]  # втрати в минулому, горизонт, частка доходу, вік, стабільність доходу, подушка


def _make_synthetic_dataset(rng, n_samples=4000):
    """Синтетична вибірка на основі двофакторної моделі risk willingness x
    risk capacity (стандартна концепція ризик-профілювання, напр. CFA Institute
    Investment Risk Profiling), а не єдиного адитивного показника. Спроможність
    ПРИДУШУЄ ефективний ризик-профіль незалежно від заявленої готовності
    (низький горизонт/нестабільний дохід стримують ризик навіть за високої
    суб'єктивної готовності) - це мультиплікативна, нелінійна взаємодія, яку
    зважена сума з фіксованими вагами mu_i (baseline) не відтворює. Регресія з
    належною обробкою пропусків наближає її не гірше за випадковий ліс (розд. 3.7.2)."""
    w_true = rng.beta(2, 2, size=n_samples)  # ризик-готовність
    cap_true = rng.beta(2, 2, size=n_samples)  # ризик-спроможність
    r_true = w_true * (0.3 + 0.7 * cap_true)

    V = np.zeros((n_samples, K_QUESTIONS))
    for i in range(n_samples):
        noise = rng.normal(0, 0.12, size=K_QUESTIONS)
        for qi in WILLINGNESS_IDX:
            V[i, qi] = np.clip(w_true[i] + noise[qi], 0, 1)
        for qi in CAPACITY_IDX:
            latent = (1.0 - cap_true[i]) if qi in REVERSED_QUESTIONS else cap_true[i]
            V[i, qi] = np.clip(latent + noise[qi], 0, 1)
    C = np.clip(r_true + rng.normal(0, 0.05, size=n_samples), 0, 1)
    return V, C


def _augment(V, C, mu, rng, reps=5, uniform_reps=5):
    """Аугментація пропусків: `reps` копій із питання-специфічним рівнем
    пропуску (1-mu_i, як описано в [2]), плюс `uniform_reps` копій із
    рівномірно випадковим ЗАГАЛЬНИМ рівнем пропуску U(0, 0.9) на всі ознаки
    одразу - це потрібно, щоб модель бачила під час навчання й режими з
    високою часткою пропусків (напр., на початку адаптивного опитування,
    коли відповіли лише на 1-2 з 12 питань), а не лише помірні ~5-50%,
    які дає питання-специфічна схема."""
    k = V.shape[1]
    Ve, Ce = [], []
    for i in range(V.shape[0]):
        Ve.append(V[i].copy())
        Ce.append(C[i])
        for _ in range(reps):
            v = V[i].copy()
            keep = rng.random(k) < mu
            v[~keep] = -1.0
            Ve.append(v)
            Ce.append(C[i])
        for _ in range(uniform_reps):
            v = V[i].copy()
            rate = rng.uniform(0.0, 0.9)
            drop = rng.random(k) < rate
            v[drop] = -1.0
            Ve.append(v)
            Ce.append(C[i])
    return np.array(Ve), np.array(Ce)


def factor_features(X):
    """Ознаки гібридної моделі: 12 відповідей (пропуск = -1); для груп "готовність" і
    "спроможність" - згладжене середнє наявних відповідей (обернені питання інвертовано;
    без відповідей воно дорівнює 0,5) і їх кількість; добуток двох середніх."""
    X = np.asarray(X, float)
    O = X >= 0
    Z = X.copy()
    rev = list(REVERSED_QUESTIONS)
    Z[:, rev] = 1 - X[:, rev]
    cols, means = [], []
    for g in (WILLINGNESS_IDX, CAPACITY_IDX):
        n = O[:, g].sum(1)
        m = (np.where(O[:, g], Z[:, g], 0).sum(1) + 1.0) / (n + 2)
        cols += [m, n]
        means.append(m)
    return np.column_stack([X] + cols + [means[0] * means[1]])


class HybridProfileModel:
    """Модель профілю f (розд. 2.1): лінійна регресія на факторних ознаках і випадковий ліс,
    навчений на її залишках. Прогноз - їх сума, обмежена відрізком [0, 1]."""

    def __init__(self, seed=42, n_jobs=-1):
        self.linear = LinearRegression()
        self.forest = RandomForestRegressor(300, min_samples_leaf=20, max_features=5, random_state=seed, n_jobs=n_jobs)

    def fit(self, X, C):
        F = factor_features(X)
        self.linear.fit(F, C)
        self.forest.fit(F, C - self.linear.predict(F))
        return self

    def predict(self, X):
        F = factor_features(X)
        return np.clip(self.linear.predict(F) + self.forest.predict(F), 0, 1)


def question_order(model, V, C):
    """Порядок питань, однаковий для всіх: наступним стає питання, відповідь на яке найбільше
    зменшує середньоквадратичну похибку моделі на повних навчальних анкетах (V, C)."""
    order, X = [], -np.ones_like(V)
    while len(order) < V.shape[1]:
        best = (np.inf, None)
        for j in set(range(V.shape[1])) - set(order):
            Xj = X.copy()
            Xj[:, j] = V[:, j]
            best = min(best, (np.mean((model.predict(Xj) - C) ** 2), j))
        order.append(best[1])
        X[:, best[1]] = V[:, best[1]]
    return np.array(order)


def fit_profile_model(V, C, rng, seed):
    """Навчання моделі f на анкетах (V, C) із доданими пропусками і порядок питань для неї."""
    model = HybridProfileModel(seed).fit(*_augment(V, C, MU_WEIGHTS, rng))
    model.order_ = question_order(model, V, C)
    return model


def _training_part(seed):
    rng = np.random.default_rng(seed)
    V, C = _make_synthetic_dataset(rng)
    Vtr, _, Ctr, _ = train_test_split(V, C, test_size=0.25, random_state=seed)
    return rng, Vtr, Ctr


def train_questionnaire_model(seed=42):
    """Модель M прототипу: гібридна модель профілю з порядком питань order_."""
    rng, Vtr, Ctr = _training_part(seed)
    return fit_profile_model(Vtr, Ctr, rng, seed)


def train_forest_baseline(seed=42):
    """Випадковий ліс праці [2] (лише 12 відповідей, пропуск = -1) на тих самих анкетах - для порівняння."""
    rng, Vtr, Ctr = _training_part(seed)
    return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=3).fit(
        *_augment(Vtr, Ctr, MU_WEIGHTS, rng)
    )


def train_linear_baseline(seed=42):
    """Лінійний baseline із кодуванням пропусків числом -1: звичайна лінійна
    регресія (OLS), навчена на ТІЙ САМІЙ аугментованій вибірці (з тими самими
    пропусками/сентинелами -1), що й модель у
    train_questionnaire_model(). На відміну від baseline_weighted_score (фіксовані
    ваги mu_i без вільного члена), ця модель сама підбирає ваги й intercept,
    що усуває систематичне зміщення (порівн. з наївним baseline). Це не
    найсильніший лінійний конкурент: кодування -1 погіршує саме лінійну модель
    (порівняння з індикаторами пропусків - exp_repeat_linear.py, розд. 3.7.2)."""
    rng = np.random.default_rng(seed)
    V, C = _make_synthetic_dataset(rng)
    Vtr, Vte, Ctr, Cte = train_test_split(V, C, test_size=0.25, random_state=seed)
    Ve_tr, Ce_tr = _augment(Vtr, Ctr, MU_WEIGHTS, rng, reps=5, uniform_reps=5)
    model = LinearRegression()
    model.fit(Ve_tr, Ce_tr)
    return model


def predict_risk_profile(model, answers):
    """answers: масив довжини K_QUESTIONS у [0,1], або -1 для пропущеного питання."""
    x = np.array(answers, dtype=float).reshape(1, -1)
    R = float(model.predict(x)[0])
    return min(max(R, 0.0), 1.0)


# ---------------------------------------------------------------------------
# Оцінка якості моделі M: порівняння з наївним базовим методом (baseline) та
# крива деградації якості залежно від частки пропущених відповідей.
# ---------------------------------------------------------------------------
def baseline_weighted_score(answers):
    """Наївний базовий метод: зважене середнє відповідей (ваги mu_i), без ML.
    Питання з оберненою шкалою (REVERSED_QUESTIONS) інвертуються перед усередненням."""
    answers = np.asarray(answers, dtype=float)
    adj = answers.copy()
    for i in REVERSED_QUESTIONS:
        if adj[i] >= 0:
            adj[i] = 1.0 - adj[i]
    mask = adj >= 0
    if not mask.any():
        return 0.5
    return float(np.clip(np.average(adj[mask], weights=MU_WEIGHTS[mask]), 0.0, 1.0))


def _r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def _mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


def evaluate_missingness_curve(
    model, seed=123, n_eval=1000, missing_rates=(0.0, 0.1, 0.25, 0.5, 0.75), linear_model=None
):
    """Незалежна (інша seed, поза навчальною вибіркою) синтетична вибірка;
    для кожного рівня рівномірних пропусків рахує R2/MAE моделі M,
    наївного baseline (фіксовані ваги mu_i, без вільного члена) і, якщо передано
    `linear_model` (train_linear_baseline()), - лінійної регресії, навченої
    на тих самих аугментованих даних, що й модель M."""
    rng = np.random.default_rng(seed)
    V, C = _make_synthetic_dataset(rng, n_samples=n_eval)
    rows = []
    for rate in missing_rates:
        Vm = V.copy()
        if rate > 0:
            mask = rng.random(Vm.shape) < rate
            Vm[mask] = -1.0
        rf_pred = model.predict(Vm)
        base_pred = np.array([baseline_weighted_score(row) for row in Vm])
        row = dict(
            missing_rate=rate,
            rf_r2=_r2(C, rf_pred),
            rf_mae=_mae(C, rf_pred),
            baseline_r2=_r2(C, base_pred),
            baseline_mae=_mae(C, base_pred),
        )
        if linear_model is not None:
            lin_pred = linear_model.predict(Vm)
            row["linear_r2"] = _r2(C, lin_pred)
            row["linear_mae"] = _mae(C, lin_pred)
        rows.append(row)
    return pd.DataFrame(rows)
