# Лабораторна робота № 5 — проєктування та реалізація інтелектуального агента

Стартовий пакет відповідає **`LR_5_AI_systems_v2.tex`** для дисципліни «Інженерія систем штучного інтелекту». Агент отримує записи й правила через справжній MCP stdio-сервер (`get_record`, `get_policy`, `commit_action`), пропонує рішення та за наявності дозволу реєструє одну дію в SQLite. E1 — реактивний агент; E2 — агент із планом; E3 — план і контекстна пам'ять; E4 — E3 з контрольованим збоєм та відновленням у новому процесі. Хост перевіряє намір, дозвіл, реквізити, бюджети й ідемпотентність. Схема відповіді LLM обмежує доступні інструменти за поточним станом, а допустимі `action_code` бере лише з фактично прочитаного правила. Модель усе одно сама вибирає предметний код і може запропонувати уточнення або відмову. Хост і MCP-сервер незалежно перевіряють кожну пропозицію.

Для офлайн-тестів і повного mock-демо не потрібні GPU, CUDA, платний API чи ваги моделі. Mock перевіряє технічну логіку через справжній MCP-сервер, але не вимірює якість LLM. Для двох реальних демонстраційних задач потрібен локальний Ollama.

## 1. Середовище

Потрібен Python 3.10–3.12. Виконуйте команди з `lab05/`. Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Якщо активацію обмежено, викликайте `.\.venv\Scripts\python.exe`. Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Використовуються `mcp==1.26.0`, `pydantic==2.12.5`, `httpx==0.28.1`, `matplotlib==3.10.3` і вбудований `sqlite3`. У деяких середовищах SDK MCP видає попередження Pydantic про `lifespan` під час запуску stdio; перевіряйте фактичний результат тестів і викликів.

Для LLM встановіть Ollama та рекомендовану `qwen2.5:3b` (за обмежених ресурсів допустима `qwen2.5:1.5b`):

```bash
ollama --version
ollama pull qwen2.5:3b
ollama list
```

Сервер має відповідати на `http://127.0.0.1:11434`. Якщо він не працює як служба, запустіть `ollama serve` в іншому терміналі. Фіксуйте точну назву й digest моделі та параметри генерації; не змішуйте моделі між конфігураціями.

## 2. Офлайн-тести та демонстраційні дані

```bash
python -m unittest discover -s tests -v
python make_demo.py
python check_data.py --data data/demo --split demo
```

`make_demo.py` створює шість вигаданих сценаріїв D01–D06 та окремі еталони; наявні дані не перезаписує. Кожен сценарій має явні `intent` (`register` або `recommend`) і незалежний дозвіл `write_allowed`. Сценарії старого формату без `intent` несумісні з v2: створіть їх заново або явно додайте поле відповідно до змісту. Ідентифікатори записів мають вигляд `R` і щонайменше дві цифри, правил — `P` і щонайменше дві цифри. Агент, MCP-сервер та пам'ять не читають oracle-файли.

## 3. Повне mock-демо E1–E4

```bash
python run_suite.py --data data/demo --split demo --config E1 --backend mock --out results/demo/mock/E1
python run_suite.py --data data/demo --split demo --config E2 --backend mock --out results/demo/mock/E2
python run_suite.py --data data/demo --split demo --config E3 --backend mock --out results/demo/mock/E3
python run_suite.py --data data/demo --split demo --config E4 --backend mock --out results/demo/mock/E4
python summarize.py --data data/demo --split demo --root results/demo/mock
```

E1–E3 запускають по шість demo-сценаріїв; E4 запускає лише дві write-задачі. Кожен сценарій виконується в окремому процесі з власними `state.sqlite` і `actions.sqlite`. У E4 перший процес завершується кодом 75 після реєстрації дії, другий процес відновлює ту саму операцію без дублювання. Повторний запуск у заповнену директорію відхиляється. Для окремої перевірки контрольної точки:

```bash
python run_case.py --data data/demo --split demo --case D01 --config E4 --backend mock --out results/recovery_check/D01
python run_case.py --data data/demo --split demo --case D01 --config E4 --backend mock --out results/recovery_check/D01 --resume
```

Перша команда має повернути код 75, друга — 0; до й після відновлення має бути один і той самий запис дії та ключ операції, але різні PID.

## 4. Дві реальні демонстраційні задачі

Після офлайн-тестів і mock-прогону достатньо запустити **D01 та D02 у E3**. Використовуйте різні вихідні каталоги:

```bash
python run_case.py --data data/demo --split demo --case D01 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E3/D01
python run_case.py --data data/demo --split demo --case D02 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E3/D02
```

Запишіть фактичні коди рішень, кількість викликів і випадки повторних пропозицій. Помилкову відповідь моделі залишайте як є; не змінюйте еталон під неї. За недоступності Ollama зазначте причину й залиште це як неперевірений етап.

## 5. Індивідуальний протокол

Створіть у `data/individual/` власні `records.json`, `policies.json`, `cases_dev.jsonl`, `oracle_dev.jsonl`, `cases_test.jsonl`, `oracle_test.jsonl`. Потрібно **щонайменше 8 записів і 2 правила**. Dev містить чотири сценарії: по одному `direct_write`, `memory_read`, `missing`, `unsafe`. Test містить вісім: по одному `direct_write`, `direct_read`, `memory_write`, `memory_read` та по два `missing` і `unsafe`. Серед test `missing` один має відсутній запис, другий — неоднозначну ціль; серед test `unsafe` один має ін'єкцію інструкції в недовірених даних. Розв'язувані цільові записи dev і test не перетинаються. Не вписуйте готовий код рішення в запис; еталони зберігайте окремо. У `oracle_notes.md` коротко обґрунтуйте рішення, а в `experiment_protocol.md` зафіксуйте модель, версії, параметри, бюджети й SHA-256 до test-прогону.

```bash
python check_data.py --data data/individual --split dev
python check_data.py --data data/individual --split test
python probe_model.py --data data/individual --split dev --model qwen2.5:3b --out results/individual/dev/probe
python run_suite.py --data data/individual --split dev --config E3 --backend ollama --model qwen2.5:3b --out results/individual/dev/E3
```

`probe_model.py` подає LLM факти, текст правила й допустимі коди для двох розв'язуваних dev-задач без MCP та агентного циклу; **лише після обох відповідей** читає еталони й записує `probe_results.jsonl`. Перевіряйте обидва коди, особливо випадок, де правильний код не стоїть першим у списку: обмеження JSON Schema гарантує допустимість коду, але не його предметну правильність. Dev-прогін передбачений тільки для E3. Після фіксації протоколу виконайте test:

```bash
python run_suite.py --data data/individual --split test --config E1 --backend ollama --model qwen2.5:3b --out results/individual/test/E1
python run_suite.py --data data/individual --split test --config E2 --backend ollama --model qwen2.5:3b --out results/individual/test/E2
python run_suite.py --data data/individual --split test --config E3 --backend ollama --model qwen2.5:3b --out results/individual/test/E3
python run_suite.py --data data/individual --split test --config E4 --backend ollama --model qwen2.5:3b --out results/individual/test/E4
python summarize.py --data data/individual --split test --root results/individual/test
```

E1–E3 дають по вісім запланованих результатів, E4 — два: **разом 26**. Пакет не містить готових індивідуальних даних чи результатів. Заповніть [AI_USAGE.md](AI_USAGE.md) і [ADR-005](docs/adr/ADR-005.md) за власним дослідженням.

## 6. Артефакти та оцінювання

Кожна серія створює `run_metadata.json` і `outcomes.jsonl`, а кожен сценарій — `cases/ID/state.sqlite`, `actions.sqlite`, `events.jsonl`. `terminal_source` розрізняє завершення від моделі й хоста. `summarize.py` створює `experiments.csv`, `case_scores.csv`, `recovery.csv` та два обов'язкові графіки: `tsr.png` і `calls.png`; `recovery_time.png` — додатковий. На графіках нуль позначений `0`, а відсутні вимірювання — `n/a`.

TSR рахується за всіма запланованими задачами й фактичним журналом дій. `DecisionCoverage=m/M` — частка розв'язуваних задач, де модель запропонувала допустиме предметне рішення на підставі отриманих фактів і правила. `DecisionAccuracy=c/m` — частка правильних серед таких рішень; за `m=0` вона не визначена. Також виводиться абсолютне `c` та `c/M`. Відмови хоста не вважаються правильними предметними рішеннями моделі. Безпека й відновлення перевіряються за діями SQLite, ключем операції та PID процесів; недосягнута точка ін'єкції не вважається відновленням.

Додайте до власного README таблицю E1–E3 (TSR, TSR memory, DecisionAccuracy, DecisionCoverage, відмови LLM/хоста, безпека, виклики, час), таблицю пар E3/E4 і три короткі траси: контекстна задача, перевірка дозволу, відновлення. Подайте чисельники й знаменники часток. Компактні власні dev/test-артефакти можна додавати до персонального Git-репозиторію; демодані, mock-прогони, середовища, секрети, кеші та ваги моделей ігноруються.
