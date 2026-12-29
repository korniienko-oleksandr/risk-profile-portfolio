# Формування інвестиційних портфелів із застосуванням ризик-профілювання

Код, дані й журнали розрахунків до дисертаційного дослідження О. С. Корнієнка «Інформаційна технологія формування інвестиційних портфелів із застосуванням ризик-профілювання» (спеціальність 122 «Комп'ютерні науки»).

Технологія оцінює ризик-профіль $R\in[0,1]$ за анкетою, скорочує множину активів, заздалегідь будує точну залежність оптимальних ваг $w^*(R)$ і для кожного прогнозу повертає портфель разом із межею його можливого відхилення.

**English summary.** Research code for a PhD project in Computer Science (Ukraine) on risk-profile-based portfolio construction. It includes the core algorithms (correlation-graph asset reduction, exact piecewise-affine path of a constrained mean–variance problem, reduction with a guaranteed loss bound, conformal stability bounds), a Streamlit prototype, the frozen monthly data (December 2017 – November 2025) and the scripts and logs behind the reported tables and figures. All questionnaires are synthetic. This is not investment advice.

## Структура

| Каталог | Вміст |
|---|---|
| `src/` | обчислювальне ядро |
| `app/` | прототип застосунку (Streamlit) |
| `experiments/` | розрахунки, по одному скрипту на експеримент |
| `data/` | місячні дані; походження описано в [data/README.md](data/README.md) |
| `results/logs/` | журнали розрахунків (`.log`) і докладні результати (`.json`) |
| `results/figures/` | рисунки, побудовані скриптами |

Модулі ядра:

| Модуль | Призначення | Розділ |
|---|---|---|
| `technology_core.py` | Алгоритми 1 і 2, задача для $w^*(R)$, модель ризик-профілю, ребалансування | 2.1–2.4 |
| `param_qp.py` | Алгоритм 3: точна побудова відрізків $w^*(R)$ | 2.4.4 |
| `reduction_guarantee.py` | Алгоритм 4: редукція з гарантованою межею втрати | 2.5 |
| `stability.py` | калібрування за правилом опитування, межі $\delta$ і $\tau$ | 2.4.5, 2.4.6 |
| `working_set.py` | робоча множина $A_{\varepsilon}$ та обчислення меж на ній | 2.5, 3.2.1 |

## Встановлення

Потрібен Python 3.9 (перевірено на 3.9.7, macOS):

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск

Застосунок:

```bash
streamlit run app/app.py
```

Окремий розрахунок:

```bash
python3 experiments/exp_reduction.py > results/logs/exp_reduction.log
```

Скрипти можна запускати з будь-якого каталогу. Файли `.json` і рисунки вони записують у `results/`, замінюючи наявні. Частина скриптів використовує результати інших:

- `extra_figs.py` — журнал `tau_sensitivity.log`;
- `fig_eps.py` — результати `exp_backtest_eps.py`;
- `fig_questionnaire_v2.py` — результати `exp_questionnaire.py`;
- `exp_rf_tuned.py` і `exp_fixed_orders.py` — результати `exp_repeat_linear.py`;
- `exp_personal_stop.py` — результати `exp_backtest_eps.py`.

Контрольні приклади для найбільшої просадки, CVaR, точного максимуму втрати й обчисленої межі:

```bash
python3 experiments/test_checks.py
```

## Відповідність розділам дисертації

Час орієнтовний, для одного запуску на Apple M4 (10 ядер). Журнал має ту саму назву, що й скрипт, якщо не вказано інше.

| Розділ | Таблиці та рисунки | Скрипт | Час |
|---|---|---|---|
| 2.1 | рис. 2.1 | `fig_architecture_v2.py` | до 10 с |
| 2.1, 3.7 | вибір правила порядку питань | `exp_question_order.py` | 2 хв |
| 2.2, 2.3, 3.1, 3.3 | рис. 2.2, 2.3, 3.1, 3.5 | `generate_figures.py` | до 10 с |
| 3.1 | табл. 3.1 | `hrp_mst_comparison.py` | до 10 с |
| 3.1–3.3 | рис. 3.2, 3.3, 3.4, 3.6 | `extra_figs.py` | до 10 с |
| 3.2 | табл. 3.1а | `error_bound_A_to_Astar.py` | до 2 хв |
| 3.2 | табл. 3.1б | `tau_sensitivity.py` | до 10 с |
| 3.2.1 | табл. 3.1в–3.1д | `exp_reduction.py` | 18 хв |
| 3.2.1, 3.10 | табл. 3.1е, 3.8а | `exp_working_set.py` | до 2 хв; `forest`: 2 хв |
| 3.2, 3.2.1 | табл. 3.1ж, знак кореляції | `exp_algo1_variants.py` | до 1 хв |
| 3.3 | описова статистика курсу й ОВДП | `exp_data_summary.py` | до 1 хв |
| 3.3 | найменше власне значення, обумовленість | `theorem2_verification.py` | до 10 с |
| 3.3 | кусково-афінна залежність $w^*(R)$ на $A^*$ | `theorem2_v3_piecewise_linear.py` | до 10 с |
| 3.3 | приклад для $R=0{,}5$ | `pryklad_R05.py` | до 10 с |
| 3.4, 3.4.1, 3.4.2 | табл. 3.2, 3.2а–3.2д, 3.2є | `exp_backtest_eps.py` | 2 хв |
| 3.4 | додаткові числа до табл. 3.2–3.2д, 3.2є | `exp_backtest_eps_dod.py` | до 1 хв |
| 3.3, 3.4 | рис. 3.5а, 3.7–3.9 | `fig_eps.py` | до 10 с |
| 3.4.1 | табл. 3.2д: найкращий єдиний профіль | `exp_single_profile.py` | до 1 хв |
| 3.4.1 | табл. 3.2д: правило зупинки прототипу | `exp_personal_stop.py` | до 2 хв |
| 3.4.1 | табл. 3.2е: правило зупинки й наперед задана довжина | `exp_adaptive_value.py` | до 2 хв |
| 3.4 | розрахунок на $A^*$ | `practical_backtest.py` | до 10 с |
| 3.4 | bootstrap-інтервали на $A^*$ | `backtest_confidence_intervals.py` | до 1 хв |
| 3.4 | чутливість до $\lambda$ на $A^*$ | `lambda_calibration.py` | до 10 с |
| 3.4 | щорічні блоки на $A^*$ | `multi_regime_backtest.py` | до 10 с |
| 3.5 | табл. 3.3, рис. 3.11 | `diversification_saturation_full.py` | до 1 хв |
| 3.5, Додаток В | рис. 3.10, В.1 | `generate_figures2.py` | до 1 хв |
| 3.6 | табл. 3.4 | `exp_example.py` | до 1 хв |
| 3.7 | табл. 3.5, 3.5а, 3.5б | `exp_questionnaire.py` | 17 хв |
| 3.7 | рис. 3.12, 3.12а | `fig_questionnaire_v2.py` | до 10 с |
| 3.7.1 | табл. 3.5в | `exp_length_coverage.py` | 4 хв |
| 3.7.2 | табл. 3.5г–3.5е | `exp_repeat_linear.py` | 1,0 год |
| 3.7.2 | табл. 3.5е: фіксовані анкети з чергуванням чинників | `exp_fixed_orders.py` | 35 хв |
| 3.7.2 | порівняння з лісом із добраним параметром | `exp_rf_tuned.py` | 25 хв |
| 3.7.2 | вибір варіанта моделі | `exp_rf_improve.py` | `dev`: 4 хв; `test`: 25 хв |
| 3.7.2 | теоретична межа точності | `exp_hybrid_check.py` | до 1 хв |
| 3.8 | табл. 3.6, 3.7, рис. 3.13 | `performance_benchmark.py` | до 1 хв |
| 3.8 | табл. 3.7а | `exp_online_timing.py` | до 1 хв |
| 3.9 | табл. 3.8, рис. 3.14 | `cvar_reformulation.py` | до 10 с |
| 3.10 | варіант без двох місяців 2020 р. | `exp_eps_94.py` | до 2 хв |
| 3.10 | порівняння: ліс праці [2], множина $A^*$ | `exp_certificate_article.py` | 2 хв |
| Додаток В | реконструкція моделі опитувальника | `questionnaire_model_reconstruction.py` | до 10 с |
| Додаток В | рис. В.2 | `questionnaire_adaptive_eval.py` | до 1 хв |
| Додаток В | порядок питань, попередні розрахунки | `adaptive_query_efficiency.py` | до 1 хв |
| Додаток В | те саме, адитивна модель | `adaptive_query_efficiency_robustness.py` | до 1 хв |
| Додаток В | порядок питань за кореляцією | `cat_irt_comparison.py` | до 1 хв |
| 3.3 | дохідність ОВДП із PDF | `parse_ovdp.py` | до 1 хв |

Скрипти `practical_backtest.py`, `backtest_confidence_intervals.py`, `lambda_calibration.py` і `multi_regime_backtest.py` виконують розрахунки розд. 3.4 на проміжній множині $A^*$; у таблицях розділу наведено результати для робочої множини $A_{\varepsilon}$ з `exp_backtest_eps.py`.

У лістингах Додатка В ті самі файли позначено шляхом `study/`: модулі ядра (В.1–В.5, В.14–В.17) містяться в `src/`, застосунок (В.6) — в `app/`, решта (В.7–В.13) — в `experiments/`.

## Відтворюваність

Початкові значення генераторів випадкових чисел зафіксовано. Журнали в `results/logs/` отримано в Anaconda (Python 3.9.7) з тими самими версіями бібліотек. У середовищі, встановленому через `pip`, частина чисел відрізняється в останніх знаках: у пакетах використано інші збірки бібліотек лінійної алгебри. Час виконання (`performance_benchmark`, `exp_online_timing`, `cvar_reformulation`) залежить від комп'ютера та його завантаження.

## Обмеження

- Усі анкети синтетичні. Відповіді реальних респондентів не використано, тому показники точності моделі профілю стосуються лише прийнятого способу генерування анкет.
- Дохідності історичні, у гривні, за 96 місяців; вони не є прогнозом.
- `parse_ovdp.py` потребує PDF-копії таблиці Національного банку України, якої в репозиторії немає (джерело вказано в [data/README.md](data/README.md)); результат його роботи — `data/ovdp_clean.csv`.
- Код призначено для дослідження. Він не є інвестиційною порадою.

## Публікації

- Korniienko O. S., Kozub N. O., Dorenskyi O. P. Method and Technological Solution of an AI-Based Adaptive Investor Survey Service for Determining an Individual Risk Profile. *Central Ukrainian Scientific Bulletin. Technical Sciences*. 2025. Вип. 11(42), ч. II. С. 3–10. DOI: https://doi.org/10.32515/2664-262X.2025.11(42).2.3-10
- Kozub N. O., Korniienko O. S. Models and Algorithms of an Intelligent Information Technology for Personalized Investment Portfolio Optimization Based on Adaptive Risk Profiling. *Прикладні питання математичного моделювання*. 2026. Т. 9, № 1. С. 178–190. DOI: https://doi.org/10.32782/mathematical-modelling/2026-9-1-16

У коментарях до коду перша з цих праць позначена [2], друга — [18], за списком джерел дисертації.
