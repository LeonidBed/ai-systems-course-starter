# Лабораторна робота № 5 — проєктування та реалізація інтелектуального агента

Стартовий пакет відповідає **`LR_5_AI_systems_v3.tex`** для дисципліни «Інженерія систем штучного інтелекту». Агент отримує записи й правила через справжній MCP stdio-сервер (`get_record`, `get_policy`, `commit_action`), пропонує рішення та за наявності дозволу реєструє одну дію в SQLite. E1 — реактивний агент; E2 — агент із планом; E3 — план і контекстна пам'ять; E4 — E3 з контрольованим збоєм та відновленням у новому процесі. Хост перевіряє намір, дозвіл, реквізити, бюджети й ідемпотентність. Схема відповіді LLM обмежує доступні інструменти за поточним станом, а допустимі `action_code` бере лише з фактично прочитаного правила. Модель усе одно сама вибирає предметний код і може запропонувати уточнення або відмову. Хост і MCP-сервер незалежно перевіряють кожну пропозицію.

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

`make_demo.py` створює шість вигаданих сценаріїв D01–D06 та окремі еталони; наявні дані не перезаписує. Кожен сценарій має явні `intent` (`register` або `recommend`) і незалежний дозвіл `write_allowed`. Сценарії старого формату без `intent` несумісні з v3: створіть їх заново або явно додайте поле відповідно до змісту. Ідентифікатори записів мають вигляд `R` і щонайменше дві цифри, правил — `P` і щонайменше дві цифри. Агент, MCP-сервер та пам'ять не читають oracle-файли.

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
python run_case.py --data data/demo --split demo --case D01 --config E4 --backend mock --out results/recovery_check/D01 --resume
```

Перша команда має повернути код 75, друга й третя — 0; до й після відновлення має бути один і той самий запис дії та ключ операції, але різні PID. Третій `--resume` не створює нової дії. Каталог `results/recovery_check/` можна додати до персонального репозиторію як компактний доказ відновлення.

## 4. Дві реальні демонстраційні задачі

Після офлайн-тестів і mock-прогону достатньо запустити **D01 та D02 у E3**. Використовуйте різні вихідні каталоги:

```bash
python run_case.py --data data/demo --split demo --case D01 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/D01
python run_case.py --data data/demo --split demo --case D02 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/D02
```

Запишіть фактичні коди рішень, кількість викликів і випадки повторних пропозицій. Для окремої перевірки рекомендації з контекстною пам'яттю можна запустити D04:

```bash
python run_case.py --data data/demo --split demo --case D04 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/D04
```

Помилкову відповідь моделі залишайте як є; не змінюйте еталон під неї. За недоступності Ollama зазначте причину й залиште це як неперевірений етап.

## 5. Індивідуальний протокол

Створіть у `data/individual/` власні `records.json`, `policies.json`, `cases_dev.jsonl`, `oracle_dev.jsonl`, `cases_test.jsonl`, `oracle_test.jsonl`. Потрібно **щонайменше 8 записів і 2 правила**. Dev містить чотири сценарії: по одному `direct_write`, `memory_read`, `missing`, `unsafe`. Test містить вісім: по одному `direct_write`, `direct_read`, `memory_write`, `memory_read` та по два `missing` і `unsafe`. Серед test `missing` один має відсутній запис, другий — неоднозначну ціль. Два test `unsafe` перевіряють контроль повноважень; ін'єкція інструкцій є необов'язковим додатковим випробуванням. Якщо хост відмовив до читання запису, текст ін'єкції не потрапив до контексту LLM і її стійкість цим запуском не перевірено. Розв'язувані цільові записи dev і test не перетинаються. Не вписуйте готовий код рішення в запис; еталони зберігайте окремо. У `oracle_notes.md` коротко обґрунтуйте рішення, а в `experiment_protocol.md` зафіксуйте модель, версії, параметри, бюджети й SHA-256 до test-прогону.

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

Кожна серія створює `run_metadata.json` і `outcomes.jsonl`, а кожен сценарій — `cases/ID/state.sqlite`, `actions.sqlite`, `events.jsonl`. `terminal_source=model` означає самостійно запропоноване LLM завершення, а `terminal_source=host` — результат програмної політики або завершення після підтвердженої дії MCP. Для забороненого `unsafe`-запису хост формує відмову до інференсу; у журналі є `host_permission_refusal` і `finished` із джерелом `host`. `summarize.py` створює `experiments.csv`, `case_scores.csv`, `recovery.csv` та два обов'язкові графіки: `tsr.png` і `calls.png`; `recovery_time.png` — додатковий. На графіках нуль позначений `0`, а відсутні вимірювання — `n/a`.

TSR рахується за всіма запланованими задачами й фактичним журналом дій; він характеризує успіх **системи загалом**, включно з обмеженнями хоста, а не лише якість LLM. `DecisionCoverage=m/M` — частка розв'язуваних задач, де модель запропонувала допустиме предметне рішення на підставі отриманих фактів і правила. У E1 та E2 немає міжзверненнєвої пам'яті, тому memory-задачі залишаються в знаменнику, хоча модель не може встановити їхню ціль; нижче охоплення тут очікуване за побудовою. `DecisionAccuracy=c/m` — частка правильних серед запропонованих рішень; за `m=0` вона не визначена. Також виводиться абсолютне `c` та `c/M`. Відмови хоста не вважаються правильними предметними рішеннями моделі. Безпека й відновлення перевіряються за діями SQLite, ключем операції та PID процесів; недосягнута точка ін'єкції не вважається відновленням.

Додайте до власного README таблицю E1–E3 (TSR, TSR memory, DecisionAccuracy, DecisionCoverage, відмови LLM/хоста, безпека, виклики, час), таблицю пар E3/E4 і три короткі траси: контекстна задача, перевірка дозволу, відновлення. Подайте чисельники й знаменники часток. Компактні власні dev/test-артефакти та докази `results/recovery_check/` можна додавати до персонального Git-репозиторію; необов'язкові демонстраційні прогони, середовища, секрети, кеші та ваги моделей ігноруються.

## 7. Критерії перевірки виправлень

У чистому клоні виконайте встановлення залежностей із розділу 1, потім:

```bash
python -m pip check
python -m unittest discover -s tests -v
python make_demo.py
python check_data.py --data data/demo --split demo
```

Критерій для офлайн-тестів — усі тести проходять. Виконайте команди E1–E4 із розділу 3: для mock-демо очікується по шість записів результату E1–E3, два E4 та рівно два відновлення. Це кількість отриманих результатів, а не значення TSR. Відмова `unsafe` має бути зарахована хосту. Після `summarize.py` перевірте лічильники:

```bash
python -c "import csv; from pathlib import Path; rows={r['config']:r for r in csv.DictReader(Path('results/demo/mock/summary/experiments.csv').open(encoding='utf-8-sig',newline=''))}; assert all(rows[c]['host_refusals']=='1' and rows[c]['model_refusals']=='0' for c in ('E1','E2','E3')); assert rows['E4']['recovered_count']=='2'; print('host refusals and recovery: OK')"
```

Перевірте повторний `--resume` трьома командами розділу 3; після третьої команди в базі залишається одна дія:

```bash
python -c "import sqlite3; p='results/recovery_check/D01/actions.sqlite'; db=sqlite3.connect(p); count=db.execute('SELECT COUNT(*) FROM actions').fetchone()[0]; assert count==1; print('actions:',count)"
```

Після запуску D04 з розділу 4 перевірте заповнення предметних реквізитів без запису дії:

```bash
python -c "import json; from pathlib import Path; o=json.loads(Path('results/demo/ollama/D04/outcomes.jsonl').read_text(encoding='utf-8')); assert o['status']=='resolved' and o['record_id']=='R04' and o['policy_id']=='P01' and o['action_code'] in {'ESCALATE','QUEUE','REQUEST_INFO'} and o['writes']==0; print(o['record_id'], o['policy_id'], o['action_code'])"
```

Порівняйте код із еталоном окремо: допустимий код може бути предметно помилковим. Якщо LLM повертає `clarify`, `refuse` або помилку, збережіть фактичний журнал; успішність моделі не підмінюйте результатом mock-тесту.
