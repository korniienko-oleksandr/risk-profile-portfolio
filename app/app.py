# -*- coding: utf-8 -*-
"""Streamlit-демонстрація технології: опитувальник -> оцінка профілю R^ та інтервал ->
робоча множина A_eps (Алгоритми 1 і 4) -> готова залежність w*(R) (Алгоритм 3) ->
портфель із межами delta і tau, плюс порівняння з еталонними стратегіями (розд. 3.4).
Обчислення - у technology_core.py, working_set.py, stability.py; тут лише інтерфейс.

Запуск із кореня репозиторію: streamlit run app/app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import technology_core as tc
import stability
from working_set import EPS_J, PathEval, build_working_set

st.set_page_config(page_title="Персоналізована оптимізація портфеля", layout="wide")

# Приховує стандартний футер Streamlit.
st.markdown("<style>footer {visibility: hidden;}</style>", unsafe_allow_html=True)

# Пояснення країв шкали 0 і 1 для кожного питання. Два питання обернені: вища
# відповідь означає нижчу толерантність до ризику.
QUESTION_HELP = {
    "Досвід інвестування": "0 = ніколи не інвестував(-ла); 1 = багаторічний активний досвід інвестування.",
    "Рівень знань фін. інструментів": "0 = не знайомий(-а) з фінансовими інструментами; 1 = добре розуміється на акціях, облігаціях, деривативах тощо.",
    "Розуміння ринку": "0 = не стежить за фондовим ринком; 1 = добре орієнтується й регулярно стежить за ринком.",
    "Частота значних втрат у минулому": "0 = ніколи не зазнавав(-ла) значних втрат; 1 = часто зазнавав(-ла) значних втрат. Обернене питання: вища відповідь означає НИЖЧУ толерантність до ризику.",
    "Горизонт інвестування": "0 = дуже короткий горизонт (менше року); 1 = дуже довгий горизонт (10+ років).",
    "Самооцінка толерантності до ризику": "0 = вважає себе вкрай обережним(-ою) інвестором; 1 = вважає себе схильним(-ою) до ризику.",
    "Частка доходу для інвестування": "0 = інвестує мізерну частку доходу; 1 = інвестує значну частку доходу.",
    "Реакція на волатильність -5%": "0 = панікує й продає при падінні на 5%; 1 = спокійно тримає позицію або докуповує.",
    "Вік (обернено до толерантності)": "0 = молодий вік; 1 = похилий вік. Обернене питання: вищий вік означає НИЖЧУ толерантність до ризику.",
    "Стабільність доходу": "0 = дуже нестабільний дохід; 1 = дуже стабільний, передбачуваний дохід.",
    "Фін. подушка безпеки": "0 = немає фінансової подушки безпеки; 1 = велика подушка (напр., витрати на 12+ місяців).",
    "Інтерес до крипто-активів": "0 = не цікавиться крипто-активами; 1 = активно цікавиться крипто-активами.",
}


@st.cache(allow_output_mutation=True)
def get_data():
    """Попередній етап: дані та робоча множина A_eps з усіма відрізками w*(R)."""
    ret = tc.load_returns()
    return ret, build_working_set(ret)


@st.cache(allow_output_mutation=True)
def get_train_test():
    """Та сама побудова лише за першими 60% місяців (розд. 3.4)."""
    ret, _ = get_data()
    split = int(len(ret) * 0.6)
    train, test = ret.iloc[:split], ret.iloc[split:]
    ws_tr = build_working_set(train)
    Sig_full, mu_full = tc.fit_sigma_mu(train, tc.ALL_ASSETS)
    return test, ws_tr, tc.solve_markowitz(Sig_full, mu_full)


@st.cache(allow_output_mutation=True)
def get_questionnaire_model():
    return tc.train_questionnaire_model()


@st.cache(allow_output_mutation=True)
def get_radii():
    """Попередній етап: проміжні радіуси q_k і радіус для правила зупинки (розд. 2.4.6)."""
    model, path = get_questionnaire_model(), get_data()[1]["path"]
    qk = stability.calibrate_by_k(model)
    return qk, stability.calibrate_by_rule(model, path, qk)[0]


ret, WS = get_data()
A_eps, class_of, Sigma, mu, path = WS["assets"], WS["class_of"], WS["Sigma"], WS["mu"], WS["path"]
model = get_questionnaire_model()
qk, q_rule = get_radii()

st.title("Інформаційна технологія персоналізованої оптимізації портфеля")
st.caption(
    f"Прототип конвеєра IT = ⟨D, M, Algo, C, V⟩ — демонстрація роботи технології "
    f"на реальних ринкових даних (28 фінансових інструментів, {ret.index[0][:7]} – {ret.index[-1][:7]})."
)
st.caption("Застосунок використовує ті самі дані, що й розрахунки розділу 3 дисертації (усі дохідності — у гривні).")

# ---------------------------------------------------------------------------
# Крок 1 (M): оцінка ризик-профілю
# ---------------------------------------------------------------------------
st.header("1. Оцінка ризик-профілю інвестора R̂(u)")
mode = st.radio("Спосіб визначення профілю:", ["Опитувальник (модуль M)", "Задати R напряму"], horizontal=True)
finished = True  # чи завершено опитування за правилом зупинки

if mode == "Опитувальник (модуль M)":
    if "step" not in st.session_state:
        st.session_state.step = 1

    # Порядок питань однаковий для всіх: кожне наступне найбільше підвищує точність моделі M
    # (technology_core.question_order, розд. 2.1).
    # Індивідуальною є довжина анкети: після третьої відповіді опитування завершується,
    # щойно попередня межа delta не перевищує цілі (stability.stop_step, розд. 2.4.6).
    order = [int(j) for j in model.order_]
    st.write(
        "Кожен повзунок — шкала від 0 до 1; наведіть курсор на значок **?** біля питання, щоб побачити, "
        "що означають краї шкали. Порядок питань однаковий для всіх: кожне наступне найбільше підвищує точність "
        "оцінки. Кількість питань індивідуальна: опитування завершується, коли межа можливої зміни "
        f"портфеля δ стає не більшою за {stability.TARGET:.2f} (не раніше ніж після {stability.K_MIN} відповідей)."
    )

    answers = [-1.0] * tc.K_QUESTIONS
    cols = st.columns(3)
    n_answers, finished = 0, False
    for k in range(1, min(st.session_state.step, tc.K_QUESTIONS) + 1):
        qi = order[k - 1]
        q_text = tc.QUESTIONS[qi]
        with cols[(k - 1) % 3]:
            value = st.slider(q_text, 0.0, 1.0, 0.5, 0.05, key=f"q{qi}", help=QUESTION_HELP.get(q_text))
        if k == st.session_state.step:  # ще не підтверджено: початкове положення повзунка - не відповідь
            break
        answers[qi], n_answers = value, k
        R = tc.predict_risk_profile(model, answers)
        finished = stability.stop_step(path, qk, k, R)
        if finished:  # правило спрацювало: подальші відповіді не використовуються
            break

    b1, b2, _ = st.columns([1, 1, 3])
    with b1:
        if not finished:
            st.button("Відповісти", on_click=lambda: st.session_state.update(step=n_answers + 2))
            st.caption("Відповідь зараховується після натискання кнопки.")
    with b2:
        st.button("Почати спочатку", on_click=lambda: st.session_state.update(step=1))

    if not n_answers:
        st.info("Дайте відповідь на перше питання й натисніть «Відповісти».")
        st.stop()
    state = "Опитування завершено за правилом зупинки" if finished else "Попередня оцінка"
    st.success(f"{state}: за {n_answers} з {tc.K_QUESTIONS} відповідями **R̂(u) = {R:.3f}**")
    q_radius = q_rule if finished else qk[n_answers]
else:
    R = st.slider("Ризик-профіль R", 0.0, 1.0, 0.5, 0.01)
    q_radius = None  # профіль задано вручну, похибки моделі немає

# ---------------------------------------------------------------------------
# Крок 2 (Algo/C): побудова портфеля w*(R)
# ---------------------------------------------------------------------------
st.header("2. Персоналізований портфель w*(R̂)")

with st.expander(f"Як із 28 активів відібрано {len(A_eps)} (Алгоритми 1 і 4)"):
    st.write(
        f"**Крок 1 (Алгоритм 1).** Активи, що рухаються майже синхронно (кореляція ρ ≥ 0,9, прямо або через ланцюжок), "
        f"об'єднано в групи, від кожної взято одного представника: {len(WS['start'])} активів. "
        "Цей крок не враховує дохідності, тому сам по собі не обмежує втрати цільової функції."
    )
    st.write(
        f"**Крок 2 (Алгоритм 4).** Для кожного вилученого активу обчислено зведену оцінку — чи покращив би він цільову "
        f"функцію. Потрібні активи повернуто, активи з нульовою вагою за всіх R вилучено. Залишилося {len(A_eps)}: "
        f"{', '.join(A_eps)}. Втрата цільової функції порівняно з усіма 28 активами не перевищує "
        f"**{WS['rel_bound']:.2%}** для кожного R від 0 до 1 (задано допустиму межу {EPS_J:.0%})."
    )
    clusters = tc.get_reduction_clusters(ret)
    rows = []
    for cls in tc.CLASSES:
        for c in clusters[cls]:
            others = [m for m in c["members"] if m != c["representative"]]
            back = [m for m in others if m in A_eps]
            rows.append(
                {
                    "Представник групи": c["representative"],
                    "Клас": cls,
                    "Інші активи групи": ", ".join(others) or "—",
                    "Повернуто Алгоритмом 4": ", ".join(back) or "—",
                    "Представник у робочій множині": "так" if c["representative"] in A_eps else "ні",
                }
            )
    st.table(pd.DataFrame(rows).set_index("Представник групи"))

rec = stability.recommendation(path, R, q_radius or 0.0)
w = np.where(np.abs(rec["w"]) < 1e-9, 0.0, rec["w"])  # значення готової залежності, без розв'язання задачі
if q_radius is not None:
    if finished:
        st.info(
            f"**Наскільки може змінитися рекомендація.** Профіль із рівнем покриття 90% лежить в інтервалі "
            f"[{rec['lo']:.2f}; {rec['hi']:.2f}]. Якби він був відомий точно, у портфелі довелося б перерозподілити "
            f"не більше **{rec['tau']:.1%}** капіталу (межа відхилення ваг δ = {rec['delta']:.3f}). Радіус інтервалу "
            "визначено за анкетами, скороченими за тим самим правилом зупинки. Рівень 90% є середнім для всіх "
            "користувачів і отриманий на синтетичних анкетах."
        )
    else:
        st.warning(
            f"**Попередній результат.** Орієнтовний інтервал профілю [{rec['lo']:.2f}; {rec['hi']:.2f}], "
            f"межа зміни ваг δ = {rec['delta']:.3f}, перерозподіл до {rec['tau']:.1%} капіталу. Заданий рівень "
            "покриття стосується лише завершеного опитування."
        )

col1, col2 = st.columns([2, 1])
with col1:
    order = np.argsort(w)[::-1]
    labels = [A_eps[i] for i in order]
    values = [w[i] for i in order]
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"equity": "#1f77b4", "bonds": "#2ca02c", "crypto": "#d62728", "anchor": "#9467bd"}
    bar_colors = [colors[class_of[a]] for a in labels]
    ax.bar(labels, values, color=bar_colors)
    ax.set_ylabel("Вага в портфелі")
    ax.set_title(f"w*({R:.2f})")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)
    st.caption(
        f"Показано всі {len(A_eps)} активів робочої множини. Нульова вага за поточного профілю означає, що актив "
        "потрібен для інших значень R."
    )

    st.write(f"**Розшифровка тікерів і повні ваги ({len(A_eps)} активів робочої множини):**")
    ticker_rows = [
        dict(
            Тікер=a,
            Назва=tc.ASSET_NAMES.get(a, "—"),
            Вага=f"{w[i]:.1%}",
            Діапазон=f"{max(rec['wmin'][i], 0):.1%} – {max(rec['wmax'][i], 0):.1%}",
            Клас=class_of[a],
        )
        for i, a in sorted(enumerate(A_eps), key=lambda x: -w[x[0]])
    ]
    st.table(pd.DataFrame(ticker_rows).set_index(pd.DataFrame(ticker_rows).columns[0]))
with col2:
    st.write("**Частки за класами активів:**")
    b = tc.bounds_at(R)
    rows = []
    for cls in tc.CLASSES:
        idx = [i for i, a in enumerate(A_eps) if class_of[a] == cls]
        share = sum(w[i] for i in idx)
        lo, hi = b[cls]
        rows.append(dict(Клас=cls, Частка=f"{share:.1%}", Межі_C_R=f"[{lo:.1%}; {hi:.1%}]"))
    st.table(pd.DataFrame(rows).set_index(pd.DataFrame(rows).columns[0]))
    st.caption(f"Максимальна вага одного активу w̄(R) = {tc.max_weight(R):.1%}")
    st.caption(f"Робоча множина: {len(A_eps)} активів із 28; межа втрати цільової функції {WS['rel_bound']:.2%}")
    st.caption(f"Ваги взято з наперед побудованої залежності (відрізків: {len(path)}, Алгоритм 3)")

# ---------------------------------------------------------------------------
# Крок 3 (V): практична перевірка — out-of-sample порівняння з еталонами
# ---------------------------------------------------------------------------
st.header("3. Практична перевірка: out-of-sample порівняння (розд. 3.4)")
st.caption(
    "Ваги розраховано на перших 60% місяців (train), продуктивність оцінено на решті 40% (test) — "
    "без підглядання в майбутнє. **Просадка** (maximum drawdown) — найбільше падіння вартості "
    "портфеля від попереднього піку до наступного мінімуму протягом тестового періоду; чим менша "
    "просадка за модулем, тим м'якіше портфель переживав спади ринку."
)

test, ws_tr, w_mvo = get_train_test()
w_tech = np.zeros(len(tc.ALL_ASSETS))  # ваги робочої множини, вкладені у повний набір
w_tech[[tc.ALL_ASSETS.index(a) for a in ws_tr["assets"]]] = PathEval(ws_tr["path"]).W(R)[0]
w_eq = np.full(len(tc.ALL_ASSETS), 1 / len(tc.ALL_ASSETS))

rows = []
for name, weights in [
    (f"Технологія (R={R:.2f})", w_tech),
    ("Рівноважний, 28 активів", w_eq),
    ("Марковіц без C(R), 28 активів", w_mvo),
]:
    stats = tc.perf_stats(weights, test)
    rows.append(
        dict(
            Портфель=name,
            Дохідність=f"{stats['ann_return']:.1%}",
            Волатильність=f"{stats['ann_vol']:.1%}",
            **{"Дох./волат.": f"{stats['ret_vol']:.2f}"},
            Просадка=f"{stats['max_drawdown']:.1%}",
        )
    )
st.table(pd.DataFrame(rows).set_index(pd.DataFrame(rows).columns[0]))
st.caption(f"Тестовий період: {test.index[0]} — {test.index[-1]} ({len(test)} місяців)")

# ---------------------------------------------------------------------------
# Крок 4: ребалансування НАЯВНОГО портфеля з урахуванням обороту (податки/комісії)
# ---------------------------------------------------------------------------
st.header("4. Ребалансування наявного портфеля (з урахуванням обороту)")
st.write(
    "Розділ 2 будує портфель $w^*(R)$ **з нуля**. Але якщо у користувача вже є позиція, "
    'повна заміна на статистично "кращий" (часто майже ідентичний) актив може бути невигідною '
    "через комісії й податок на реалізований прибуток. Нижче — демонстрація ребалансування з "
    "додатковим штрафом за оборот $\\kappa\\|w-w_{\\text{поточний}}\\|_1$ у цільовій функції: чим "
    "вищий $\\kappa$, тим дорожчою вважається кожна одиниця торгового обороту, і тим менше "
    "оптимізатор змінює наявну позицію без вагомої причини. Це наближений проксі транзакційних "
    "витрат, **не повна податкова модель** — не враховує ціну придбання чи реалізований "
    "прибуток/збиток конкретної позиції."
)
st.info(
    f"Ціль ребалансування — той самий $w^*(\\hat R)$ з кроків 1–2 вище, для поточного "
    f"R̂ = **{R:.3f}**. Якщо змінити відповіді опитувальника вище, оцінка й ціль тут теж зміняться."
)

has_portfolio = st.radio(
    "Чи є у вас уже існуючий портфель?",
    ["Ні — показати на умовному прикладі", "Так — введу свої поточні частки"],
    horizontal=True,
)

if has_portfolio == "Ні — показати на умовному прикладі":
    demo_current = st.selectbox(
        "Умовний наявний портфель користувача (для демонстрації):",
        ["Рівна вага між активами робочої множини", "Попередній оптимум w*(R) за R на 0.2 менше поточного"],
        help=(
            "«Рівна вага між активами робочої множини» — умовний портфель, що ще не персоналізований (однакова частка "
            "кожного активу). «Попередній оптимум... на 0.2 менше» — умовний приклад: портфель, "
            "побудований раніше для консервативнішого профілю (R на 0.2 нижче поточного), і користувач "
            "відтоді став толерантнішим до ризику."
        ),
    )
    if demo_current == "Рівна вага між активами робочої множини":
        w_current_demo = np.ones(len(A_eps)) / len(A_eps)
    else:
        w_current_demo = stability.w_at(path, max(R - 0.2, 0.0))
else:
    st.write(
        f"Введіть, яку частку (у %) кожен з {len(A_eps)} активів робочої множини зараз займає у вашому портфелі "
        f"(інші активи тут не враховуються, розд. 2.5). "
        f"Сума не обов'язково має дорівнювати 100% — нормалізуємо автоматично."
    )
    cols = st.columns(4)
    user_pct = {}
    for i, a in enumerate(A_eps):
        with cols[i % 4]:
            user_pct[a] = st.number_input(
                a, min_value=0.0, max_value=100.0, value=0.0, step=1.0, format="%.1f", key=f"uw_{a}"
            )
    total_pct = sum(user_pct.values())
    if total_pct <= 0:
        st.warning("Введіть хоча б один ненульовий актив — поки що використано рівну вагу як тимчасову заглушку.")
        w_current_demo = np.ones(len(A_eps)) / len(A_eps)
    else:
        w_current_demo = np.array([user_pct[a] / total_pct for a in A_eps])
        if abs(total_pct - 100) > 0.5:
            st.caption(f"Сума введених часток: {total_pct:.1f}% → нормалізовано до 100%.")

kappa = st.slider(
    "Штраф за оборот κ (0 = ігнорувати податки/комісії, як у розд. 2):", 0.0, 0.02, 0.005, 0.001, format="%.3f"
)

w_no_penalty = w
turnover_no_penalty = float(np.sum(np.abs(w_no_penalty - w_current_demo)))
w_aware, turnover_aware, res_aware = tc.solve_technology_with_turnover(
    R, Sigma, mu, A_eps, class_of, w_current_demo, kappa
)

col3, col4 = st.columns(2)
with col3:
    st.metric("Оборот БЕЗ урахування податків/комісій (розд. 2)", f"{turnover_no_penalty:.1%}")
with col4:
    pp_drop = (turnover_no_penalty - turnover_aware) * 100
    rel_drop = (turnover_no_penalty - turnover_aware) / turnover_no_penalty * 100 if turnover_no_penalty > 0 else 0
    st.metric(
        f"Оборот З урахуванням (κ={kappa:.3f})",
        f"{turnover_aware:.1%}",
        delta=f"-{pp_drop:.1f} в.п. (-{rel_drop:.0f}% відносно)",
        delta_color="inverse",
    )

reb_rows = []
for i, a in enumerate(A_eps):
    if max(w_current_demo[i], w_no_penalty[i], w_aware[i]) > 0.001:
        reb_rows.append(
            dict(
                Актив=a,
                Поточна=f"{w_current_demo[i]:.1%}",
                **{"Без штрафу (розд. 2)": f"{w_no_penalty[i]:.1%}", f"Зі штрафом κ={kappa:.3f}": f"{w_aware[i]:.1%}"},
            )
        )
st.table(pd.DataFrame(reb_rows).set_index(pd.DataFrame(reb_rows).columns[0]))
st.caption(
    'Оборот не завжди спадає до нуля зі зростанням κ: якщо "поточний" портфель сам порушує '
    "обмеження C(R) (напр., недостатньо anchor-активів), мінімальний оборот потрібен просто для "
    "дотримання обмежень — незалежно від податкових міркувань."
)
