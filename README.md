# Университетское портфолио: большие данные

Учебные проекты по анализу данных, машинному обучению и поиску по тексту.
Репозиторий объединяет работы двух преподавателей и показывает путь от
первичного анализа таблиц до векторного поиска и RAG-прототипов.

## Проекты

| Направление | Что сделано | Материалы |
|---|---|---|
| Анализ данных | Чтение и очистка таблиц, визуализация, статистики и преобразование временных рядов | [Практикум pandas](instructors/teacher_1_game_ai/docs/README.md) |
| NLP | Классификация эмоций и тем текстов, кластеризация сообщений Reddit | [ЛР 2](instructors/teacher_1_game_ai/lab2/README.md), [ЛР 3](instructors/teacher_1_game_ai/lab3/README.md) |
| Игровой ИИ | Кластеризация игровых ситуаций, прогнозирование напряжённости, многовекторный поиск и RAG-демо | [ЛР 4](instructors/teacher_1_game_ai/lab4/README.md), [ЛР 5](instructors/teacher_1_game_ai/lab5/README.md), [ЛР 6](instructors/teacher_1_game_ai/lab6_web/README.md), [ЛР 7](instructors/teacher_1_game_ai/lab7/README.md) |
| Финансовые данные | Регрессия объёма облигаций, кластеризация выпусков, метрики классификации, ансамблевые модели и ассоциативные правила | [ЛР 3](instructors/teacher_2_bonds/lab3/README.md), [ЛР 4](instructors/teacher_2_bonds/lab4/README.md), [ЛР 5](instructors/teacher_2_bonds/lab5/README.md), [ЛР 6](instructors/teacher_2_bonds/lab6/README.md), [ЛР 7](instructors/teacher_2_bonds/lab7/README.md) |
| Базовые методы | Графики Matplotlib и пример кластеризации Iris | [ЛР 1](instructors/teacher_2_bonds/lab1/README.md) |

## Технологии

Python, Jupyter, NumPy, pandas, Polars, scikit-learn, SciPy, NLTK,
Sentence Transformers, Hugging Face Datasets, Qdrant, Flet, XGBoost, LightGBM
и CatBoost.

## Быстрый старт

Для воспроизводимости у каждого преподавателя отдельное виртуальное окружение.
Рекомендуется Python 3.12. Подробные инструкции для macOS/Linux и Windows
PowerShell — ниже; полный перечень работ и их содержание описаны в README
соответствующих лабораторных.

### macOS / Linux

```bash
python3.12 -m venv .venv-game-ai
source .venv-game-ai/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-game-ai.txt
python -m ipykernel install --user --name bigdata-game-ai --display-name "Big Data — игровой ИИ"
deactivate

python3.12 -m venv .venv-bonds
source .venv-bonds/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-bonds.txt
python -m ipykernel install --user --name bigdata-bonds --display-name "Big Data — облигации"
deactivate
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv-game-ai
.\.venv-game-ai\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-game-ai.txt
python -m ipykernel install --user --name bigdata-game-ai --display-name "Big Data — игровой ИИ"
deactivate

py -3.12 -m venv .venv-bonds
.\.venv-bonds\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-bonds.txt
python -m ipykernel install --user --name bigdata-bonds --display-name "Big Data — облигации"
deactivate
```

Выберите соответствующее окружению ядро Python в Jupyter или VS Code. Чтобы
установить зависимости сразу для обоих направлений, используйте
`python -m pip install -r requirements.txt`.

## Запуск приложений

Активируйте `.venv-game-ai`, затем запускайте приложение из его каталога:

```bash
source .venv-game-ai/bin/activate
# PowerShell: .\.venv-game-ai\Scripts\Activate.ps1
cd instructors/teacher_1_game_ai/lab6_web
python game-dialogue-search-app.py
```

Для RAG-приложения задайте `LLM_API_KEY` в окружении и запустите:

```bash
source .venv-game-ai/bin/activate
# PowerShell: .\.venv-game-ai\Scripts\Activate.ps1
export LLM_API_KEY="ваш-ключ"
# PowerShell: $env:LLM_API_KEY = "ваш-ключ"
cd instructors/teacher_1_game_ai/lab7
python game-dialogue-rag-app.py
```

Приложения и некоторые ноутбуки при первом запуске скачивают модель или данные.
Ключи API задаются только через переменные окружения и не хранятся в Git.

## О структуре и воспроизводимости

- `instructors/teacher_1_game_ai/` — Jupyter/pandas, NLP и игровой ИИ.
- `instructors/teacher_2_bonds/` — базовые методы и финансовые данные.
- `requirements-common.txt` содержит общие библиотеки; отдельные файлы
  зависимостей добавляют пакеты соответствующего направления.
- Датасеты и результаты находятся в каталогах лабораторных; файлы с одинаковым
  содержанием могут дублироваться, чтобы каждую работу можно было открыть
  независимо.
- Часть наборов данных загружается из Hugging Face или по ссылке из ноутбука.
  Для полного запуска таких заданий нужен доступ в интернет.
- Это учебное портфолио: ноутбуки демонстрируют ход анализа, но не являются
  промышленными сервисами. Метрики и выводы следует сверять с конкретным
  запуском и версией данных.
