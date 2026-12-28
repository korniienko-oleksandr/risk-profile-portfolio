# -*- coding: utf-8 -*-
"""Шляхи репозиторію. Скрипти імпортують цей модуль першим: він додає src/ до шляху пошуку модулів,
тому їх можна запускати з будь-якого каталогу."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, LOGS, FIGURES = ROOT / "data", ROOT / "results" / "logs", ROOT / "results" / "figures"
sys.path.insert(0, str(ROOT / "src"))
for _folder in (LOGS, FIGURES):
    _folder.mkdir(parents=True, exist_ok=True)
