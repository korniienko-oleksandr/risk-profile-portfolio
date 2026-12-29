# -*- coding: utf-8 -*-
"""Зчитує таблицю Національного банку України «Інформація щодо розміщення ОВДП» (OVDP_mis.xlsx.pdf) за номерами стовпців і пише ovdp_clean.csv (% річних).
Стовпці таблиці (з 1): 4-5 гривневі на аукціонах (сума, дохідність), 6-13 за строками
(гривня має чотири групи строків, валюти – три); 16-17 долар США, 18-23 за строками;
26-27 євро, 28-33 за строками.
Потребує pdfplumber. Вихідний PDF до репозиторію не входить; для перерахунку його слід покласти в data/."""
from repo_paths import DATA
import re
import logging
import numpy as np
import pandas as pd
import pdfplumber

logging.disable(50)
PDF = DATA / "OVDP_mis.xlsx.pdf"
M = "січень лютий березень квітень травень червень липень серпень вересень жовтень листопад грудень".split()


def num(c):
    """число з клітинки; тире й залишки 'грн.' навколо числа знаком мінус не є"""
    x = re.findall(r"\d[\d,]*\.?\d*", (c or "").replace(" ", ""))
    return float(x[0].replace(",", "")) if x else np.nan


rows, checked, bad = {}, 0, []
with pdfplumber.open(PDF) as pdf:
    for page in pdf.pages[:9]:  # помісячні таблиці; далі інші форми
        y = re.search(r"у\s+(\d{4})\s+році", page.extract_text() or "")
        table = page.extract_table()
        if not y or not table:
            continue
        assert len(table[0]) == 35, len(table[0])
        for r in table:
            name = (r[0] or "").strip()
            if name not in M:
                continue
            key = f"{y.group(1)}-{M.index(name)+1:02d}"
            rows[key] = dict(uah=num(r[4]), usd=num(r[16]))
            # перевірка: підсумкова дохідність = зважена за строками
            for tot in (5, 17, 27):
                parts = [(num(r[a - 1]), num(r[a])) for a in range(tot + 1, tot + (8 if tot == 5 else 6), 2)]
                parts = [(s, v) for s, v in parts if s == s]
                if parts:
                    diff = sum(s * v for s, v in parts) / sum(s for s, _ in parts) - num(r[tot - 1])
                    checked += 1
                    if abs(diff) > 0.03:
                        bad.append((key, tot, round(diff, 3)))
T = pd.DataFrame(rows).T.sort_index()
T.index.name = "month"
T = T.loc["2017-12":"2025-11"]
assert len(T) == 96 and T.uah.notna().all()
assert T.uah.between(5, 25).all() and T.usd.dropna().between(1, 9).all()
T.to_csv(DATA / "ovdp_clean.csv")
print("місяців", len(T), "| без доларових розміщень:", T.index[T.usd.isna()].tolist())
print("перевірено підсумків", checked, "| розбіжності > 0,03 в. п.:", bad)
