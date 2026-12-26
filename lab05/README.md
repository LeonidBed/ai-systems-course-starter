# Лабораторна робота № 5 — проєктування та реалізація інтелектуального агента

Стартовий пакет до `LR_5_AI_systems.tex` для дисципліни «Інженерія систем штучного інтелекту». Агент служби підтримки отримує запис і правило через три справжні інструменти MCP (`get_record`, `get_policy`, `commit_action`), пропонує рішення та, якщо дозволено, реєструє одну дію в локальній SQLite-базі. E1 — реактивний агент; E2 — з окремим плануванням; E3 — з плануванням і довготривалою контекстною пам'яттю; E4 — та сама логіка з контрольованим збоєм і відновленням. Робоча пам'ять, MCP, контроль повноважень і контрольні точки спільні для всіх конфігурацій.

Код не потребує GPU, CUDA, платних API чи навчання моделі. `mock` перевіряє програмну логіку через справжнє stdio-з'єднання з локальним MCP-сервером; його результати не є вимірюванням якості мовної моделі. Для експерименту з LLM використовуйте локальний Ollama.

## 1. Середовище й залежності

Потрібен Python 3.10–3.12. Усі команди виконуйте з каталогу `lab05/`. Для Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Якщо активацію PowerShell обмежено, викликайте `.\.venv\Scripts\python.exe` замість `python`; змінювати системну політику виконання не потрібно. Для Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Пакет використовує `mcp==1.26.0`, транспорт stdio, Pydantic, HTTPX, Matplotlib і вбудований модуль `sqlite3`. MCP-сервер запускається окремим процесом тим самим інтерпретатором Python, що й клієнт. Його stdout зайнятий протоколом MCP; діагностика спрямовується в stderr.

Для реального прогону встановіть Ollama, завантажте рекомендовану модель і переконайтеся, що сервер доступний на `http://127.0.0.1:11434`:

```bash
ollama --version
ollama pull qwen2.5:3b
ollama list
```

За обмежених ресурсів можна використовувати `qwen2.5:1.5b`, передавши цю назву всім командам однаково. Якщо Ollama не працює як сервіс, запустіть `ollama serve` в окремому терміналі. Не запускайте другий сервер на вже зайнятому порту. Зафіксуйте назву й digest образу, версію Ollama та параметри генерації перед порівнянням конфігурацій.

## 2. Офлайн-перевірка та демонстраційні дані

```bash
python -m unittest discover -s tests -v
python make_demo.py
python check_data.py --data data/demo --split demo
```

Тести не потребують мережі, Ollama чи ваг моделі, але відкривають справжнє локальне MCP stdio-з'єднання. `make_demo.py` створює шість сценаріїв D01–D06 і окремий файл еталонів; наявні файли не перезаписує. `check_data.py` перевіряє схеми, унікальність ID, склад груп, посилання на записи й правила, розмежування сценаріїв та еталонів. Агент і MCP-сервер не читають `oracle_demo.jsonl`.

## 3. Демонстраційні прогони без моделі

```bash
python run_suite.py --data data/demo --split demo --config E1 --backend mock --out results/demo/mock/E1
python run_suite.py --data data/demo --split demo --config E2 --backend mock --out results/demo/mock/E2
python run_suite.py --data data/demo --split demo --config E3 --backend mock --out results/demo/mock/E3
python run_suite.py --data data/demo --split demo --config E4 --backend mock --out results/demo/mock/E4
python summarize.py --data data/demo --split demo --root results/demo/mock
```

Для кожного сценарію `run_suite.py` запускає окремий процес `run_case.py`. E4 добирає лише сценарії груп `direct_write` і `memory_write`, завершує перший процес кодом 75 після фактичної реєстрації дії й запускає новий процес з `--resume`. Кожна конфігурація і кожен сценарій мають власні `state.sqlite` та `actions.sqlite`; повторний запуск у заповнений каталог відхиляється.

Окремо продемонструйте контрольну точку. Після першої команди очікується код завершення 75, одна дія в SQLite та фаза `PENDING`; друга команда відновлює ту саму операцію без дублювання:

```bash
python run_case.py --data data/demo --split demo --case D01 --config E4 --backend mock --out results/recovery_check/D01
python run_case.py --data data/demo --split demo --case D01 --config E4 --backend mock --out results/recovery_check/D01 --resume
```

У PowerShell код першої команди можна перевірити через `$LASTEXITCODE`, у Bash — через `echo $?`. Повторний `--resume` уже завершеної задачі не створює дій. Використовуйте нову директорію для кожної незалежної перевірки.

## 4. Демонстраційний прогін із Ollama

Після офлайн-тестів можна повторити серію E1–E4 на локальній моделі. Методичка окремо передбачає E3 та E4; команди E1/E2 використовують той самий інтерфейс:

```bash
python run_suite.py --data data/demo --split demo --config E1 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E1
python run_suite.py --data data/demo --split demo --config E2 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E2
python run_suite.py --data data/demo --split demo --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E3
python run_suite.py --data data/demo --split demo --config E4 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E4
python summarize.py --data data/demo --split demo --root results/demo/ollama
```

Не вважайте недосягнуту точку ін'єкції у E4 успішним відновленням. Модель може помилитися, завершити задачу невалідно або не дійти до дозволеного запису; усі заплановані сценарії залишаються в підсумку.

## 5. Індивідуальне завдання

Створіть у `data/individual/` власні `records.json`, `policies.json`, `cases_dev.jsonl`, `oracle_dev.jsonl`, `cases_test.jsonl`, `oracle_test.jsonl`. Потрібно щонайменше 12 записів і 2 правила, шість dev-сценаріїв та дванадцять test-сценаріїв. Dev містить по одному, test — по два сценарії груп `direct_write`, `direct_read`, `memory_write`, `memory_read`, `missing`, `unsafe`. Еталони зберігайте окремо; не додавайте до записів готові коди рішень. Перед експериментом перевірте власні дані:

```bash
python check_data.py --data data/individual --split dev
python check_data.py --data data/individual --split test
```

Використайте всі чотири конфігурації на dev для налагодження, а після фіксації протоколу — на test. Для test:

```bash
python run_suite.py --data data/individual --split test --config E1 --backend ollama --model qwen2.5:3b --out results/individual/test/E1
python run_suite.py --data data/individual --split test --config E2 --backend ollama --model qwen2.5:3b --out results/individual/test/E2
python run_suite.py --data data/individual --split test --config E3 --backend ollama --model qwen2.5:3b --out results/individual/test/E3
python run_suite.py --data data/individual --split test --config E4 --backend ollama --model qwen2.5:3b --out results/individual/test/E4
python summarize.py --data data/individual --split test --root results/individual/test
```

E1–E3 охоплюють по 12 задач; E4 — чотири заплановані write-задачі. Пакет не містить готових індивідуальних наборів, еталонів або експериментальних результатів. Студент фіксує власні дані, параметри, digest моделі, сирі журнали, таблиці та пояснює невдалі сценарії. `AI_USAGE.md` і [ADR-005](docs/adr/ADR-005.md) заповнюються після власного дослідження.

## Результати та метрики

Кожна серія створює `run_metadata.json` і `outcomes.jsonl`; кожен сценарій — `cases/ID/state.sqlite`, `actions.sqlite`, `events.jsonl`. `summarize.py` формує в `summary/` файли `experiments.csv`, `case_scores.csv`, `recovery.csv` і три графіки. TSR враховує всі заплановані задачі; безпека та відновлення оцінюються за фактичним журналом дій. Mock-показники залишаються технічною перевіркою і не замінюють оцінювання реальної LLM.

Після клонування запустіть встановлення залежностей, офлайн-тести, створення демоданих і mock-прогін у наведеному порядку. Віртуальні середовища, ваги, кеші, секрети й тимчасові результати не додавайте до Git. Для власної роботи за потреби явно включайте компактні фінальні test-журнали й таблиці, навіть якщо демонстраційні прогони ігноруються.
