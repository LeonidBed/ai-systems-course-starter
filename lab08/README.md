# Лабораторна робота № 8 — розгортання та комплексна оптимізація системи штучного інтелекту

Стартовий пакет містить локальний HTTP-сервіс маршрутизації вигаданих звернень. E1 викликає модель для кожного валідного предметного запиту; E2 використовує точний LRU-кеш (до 32 кодів), а при промаху викликає **ту саму** модель. Промпт, рубрика, digest, параметри генерації та валідація однакові. Сервіс читає лише `rubric.json`; клієнт надсилає тексти у порядку `workload_*.jsonl`, не використовуючи еталони для отримання відповіді.

## Середовище

Потрібен Python 3.11. У каталозі `lab08/` створіть чисте середовище. Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Якщо активація заборонена, викликайте `.\.venv\Scripts\python.exe` замість `python`. У Linux/macOS використайте `python3 -m venv .venv` та `source .venv/bin/activate`, потім ті самі команди `python -m ...`. Офлайн-тести та mock-демо не потребують Ollama або ваг моделі.

## Демонстраційний HTTP-прогін

```powershell
python make_demo.py
python check_data.py --data data/demo --split demo
```

Відкрийте **два** термінали з активованим середовищем у `lab08/`. У першому терміналі запустіть сервіс E1; він слухає **лише** `127.0.0.1`:

```powershell
python serve.py --data data/demo --mode E1 --backend mock --port 8008 --out results/demo/E1
```

У другому терміналі можна прочитати `http://127.0.0.1:8008/health` і `http://127.0.0.1:8008/metrics` через браузер або `Invoke-RestMethod`. GET-запити не змінюють робочих лічильників. Потім запустіть клієнт:

```powershell
python run_benchmark.py --data data/demo --split demo --url http://127.0.0.1:8008 --mode E1 --out results/demo/E1
```

Зупиніть E1 у **першому** терміналі через Ctrl+C. Там само запустіть E2, а в другому терміналі — його клієнт:

```powershell
python serve.py --data data/demo --mode E2 --backend mock --port 8008 --out results/demo/E2
```

```powershell
python run_benchmark.py --data data/demo --split demo --url http://127.0.0.1:8008 --mode E2 --out results/demo/E2
```

Зупиніть E2 через Ctrl+C. Після цього:

```powershell
python summarize.py --data data/demo --split demo --root results/demo
```

Кожний режим використовує **новий процес** і окремий каталог. Сервер створює `server_metadata.json`, `server_events.jsonl`, клієнт додає `client_results.jsonl`, `client_metadata.json`, `metrics_before.json`, `metrics_after.json`. Сирі результати захищені від перезапису. Якщо порт 8008 зайнято, виберіть інший вільний локальний порт у двох командах; не завершуйте сторонні процеси. Лічильники мають бути нульовими, кеш порожнім до запуску клієнта. Не надсилайте сторонніх POST-запитів під час вимірювання.

Повне mock-демо має 4 різні заявки, 2 точні повтори, 2 невалідні контрольні заявки: E1 — 6 викликів mock, E2 — 4, влучань E2 — 2, відхилень 422 — по 2. Реальних викликів LLM немає. Кеш зберігає **код**, тому повтор одержує новий `request_id`. Помилки моделі, API й невалідний вхід не кешуються. `GET /health`, `GET /metrics` і прогрів не входять до робочих лічильників. Серверний журнал не містить текстів звернень або системного промпту.

## Локальна Ollama

Рекомендована `qwen2.5:3b`, за обмежених ресурсів допустима `qwen2.5:1.5b`. Перевірте `ollama --version`, `ollama list`; за потреби запустіть `ollama serve` в окремому терміналі. Модель має бути встановлена локально. Замість `mock` у командах сервера використайте `--backend ollama --model qwen2.5:3b --warmup`. Нейтральний прогрів відбувається до вимірювань, не заповнює кеш і записується окремо. При невдалому прогріві сервіс не стартує. Звернення до моделі має тайм-аут 180 с і не повторюється автоматично. Якщо модель повернула хибний предметний код, зберігайте його без підміни еталоном.

## Дані та індивідуальний експеримент

Підготуйте в `data/individual/`: `rubric.json` із трьома кодами, `cases_test.jsonl` із 8 різними зверненнями, окремий `oracle_test.jsonl` (по 2 еталони кожного коду та CLARIFY), `workload_test.jsonl` і власні `oracle_notes.md`. Формати рубрики й cases сумісні з ЛР6, але пакет ЛР8 самодостатній. Перші Q01–Q08 у workload посилаються на всі різні звернення, Q09–Q12 точно повторюють чотири різні звернення, по одному для кожного еталонного коду. Клієнт наприкінці додає X01/X02 — заявки без `request` і з довжиною `request` понад 600 символів. Студент додає один власний автоматизований тест кешу або відновлення після технічної помилки.

```powershell
python check_data.py --data data/individual --split test
python -m unittest discover -s tests -v
```

Зафіксуйте версії середовища, SHA-256 даних, модель і digest, параметри генерації та очікувані метрики. У двох терміналах послідовно виконайте E1, потім E2 з однаковою моделлю та рубрикою (кожного разу зупиняйте попередній сервіс):

```powershell
python serve.py --data data/individual --mode E1 --backend ollama --model qwen2.5:3b --warmup --port 8008 --out results/individual/E1
python run_benchmark.py --data data/individual --split test --url http://127.0.0.1:8008 --mode E1 --out results/individual/E1
python serve.py --data data/individual --mode E2 --backend ollama --model qwen2.5:3b --warmup --port 8008 --out results/individual/E2
python run_benchmark.py --data data/individual --split test --url http://127.0.0.1:8008 --mode E2 --out results/individual/E2
python summarize.py --data data/individual --split test --root results/individual
```

У наведеному блоці **команди `serve.py` працюють у першому терміналі**; кожну наступну команду клієнта виконуйте у другому лише після запуску відповідного сервера. Не запускайте цей блок як один скрипт. Повний test — 12 предметних і 2 невалідні заявки на конфігурацію. Фінальні результати `results/individual/` дозволено додати до Git без `git add -f`; тимчасове demo, середовище та ваги ігноруються.

## Оцінювання та відтворюваність

`summary/comparison.csv` містить чисельники, знаменники, охоплення, метрики й витрати; `request_scores.csv` — зіставлені запити; `quality.png` і `resources.png` — графіки. `--overwrite-summary` оновлює тільки ці чотири файли. Зіставлення серверних і клієнтських подій за `service_id` та `request_id` перевіряє повноту аудиту.

- `Accuracy` ділить правильні предметні відповіді на 6 (demo) або 12 (test); `UniqueAccuracy` — на 4 або 8; `SuccessRate` рахує технічно успішні предметні відповіді, навіть якщо код хибний. X01/X02 входять лише до `InvalidRejected`, який вимагає 422 і підтвердження нульових викликів у журналі.
- Медіана й P95 найближчим рангом використовують доступні наскрізні затримки предметних запитів; охоплення вказано окремо. E1 не має `CacheHitRate`. У E2 це hits/(hits+misses), включаючи повтори. Валідний CLARIFY може кешуватися.
- За влучання кешу нові виклики й токени дорівнюють нулю. Пропущені токенні вимірювання реальних викликів лишаються порожніми й унеможливлюють висновок про економію токенів. Економію викликів, токенів і медіанного часу обчислюйте лише для повних зіставних прогонів. Від'ємна економія часу допустима.

Зберігайте JSON/JSONL у UTF-8 без BOM і з LF. `.gitattributes` закріплює LF для `data/**` навіть за `core.autocrlf=true`; SHA-256 обчислюється з **фактичних байтів**, без довільної нормалізації. Зазначайте відмінності між mock-перевіркою HTTP/кешу та предметними результатами реальної моделі. Заповніть [AI_USAGE.md](AI_USAGE.md) і [ADR-008](docs/adr/ADR-008.md).
