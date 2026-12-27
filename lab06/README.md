# Лабораторна робота № 6 — порівняльне дослідження архітектур агентних систем

Стартовий пакет порівнює три способи маршрутизації звернень: **E1** — фіксований словниковий процес, **E2** — один агент з вибором `inspect` або `decide`, **E3** — той самий виконавець та окремий перевіряльник. Для E1 LLM не потрібна. E2/E3 працюють з локальною Ollama (`qwen2.5:3b`, за браку ресурсів — `qwen2.5:1.5b`) або з офлайн-бекендом `mock`. GPU, платний API та агентні фреймворки не потрібні.

## Середовище

Потрібні Python 3.11 і достатньо місця для встановлення залежностей. Для реальних E2/E3 потрібні окремо запущена Ollama та завантажена модель. Без Ollama доступні тести, E1 і `mock`.

У PowerShell, перебуваючи в `lab06/`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Якщо активація заборонена, викликайте `.\.venv\Scripts\python.exe` замість `python`. У Linux/macOS створіть середовище командою `python3 -m venv .venv`, активуйте `source .venv/bin/activate` і виконайте ті самі три команди `python -m ...`.

## Демонстрація

Команди відповідають інтерфейсу методички. `make_demo.py` створює чотири синтетичні сценарії й не перезаписує наявні файли. Еталон `oracle_demo.jsonl` зберігається окремо від звернень і читається лише перевіркою даних та підсумковою оцінкою.

```shell
python make_demo.py
python check_data.py --data data/demo --split demo
python run_suite.py --data data/demo --split demo --config E1 --backend rules --out results/demo/mock/E1
python run_suite.py --data data/demo --split demo --config E2 --backend mock --out results/demo/mock/E2
python run_suite.py --data data/demo --split demo --config E3 --backend mock --out results/demo/mock/E3
python summarize.py --data data/demo --split demo --root results/demo/mock
```

Каталог окремого прогону має бути новим: старі результати захищено від перезапису. `mock` повертає контрольовані структуровані відповіді, але проходить через справжні вибір дії, валідацію, інструмент, оркестратор та метрики. Він не вимірює якість реальної моделі.

Для цільової перевірки D02 з реальною моделлю перевірте `ollama --version` і `ollama list`. Якщо модель уже встановлена, повторно її не завантажуйте. За потреби запустіть `ollama serve` в іншому терміналі, а відсутню модель завантажте через `ollama pull qwen2.5:3b` після перевірки вільного місця:

```shell
python run_suite.py --data data/demo --split demo --case D02 --config E2 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E2
python run_suite.py --data data/demo --split demo --case D02 --config E3 --backend ollama --model qwen2.5:3b --out results/demo/ollama/E3
```

Порівняйте `label` з еталоном D02 (`INCIDENT`). Цільовий прогін однієї задачі неповний і не замінює індивідуальний експеримент.

## Формати

У `data/demo/` або `data/individual/` розміщують `rubric.json` з трьома об'єктами `labels` (`code`, `description`, 2–5 `keywords`); `cases_<split>.jsonl` з `id`, `request`, `detail` (непорожній текст або `null`); `oracle_<split>.jsonl` з `id`, `label`. Кожний фізичний рядок JSONL — окремий об'єкт UTF-8. Код `CLARIFY` додає каркас, його не вписують у три предметні категорії. Агент бачить лише опис категорій, запит, доступність `detail` та вже отримане спостереження. Еталонні файли до нього не передаються.

Кожний прогін зберігає `run_metadata.json`, `outcomes.jsonl`, `events.jsonl`. Останній містить дії, спостереження і помилки. `summarize.py` читає еталони після прогону та створює `summary/experiments.csv`, `case_scores.csv`, `review.csv`, `quality.png`, `resources.png`. Метрики враховують усі заплановані задачі; відсутні рішення вважаються невдачами, а невиміряні токени не підмінюються нулем.

| Архітектура | Accuracy | DetailAcc. | ValidRate | Час, с | LLM / інстр. |
| --- | --- | --- | --- | --- | --- |
| E1 | — | — | — | — | — |
| E2 | — | — | — | — | — |
| E3 | — | — | — | — | — |

Після індивідуального запуску впишіть фактичні чисельники й знаменники, медіану часу, середні виклики, виправлення/погіршення перевіряльника, fallback і токени.

## Індивідуальне завдання

Створіть у `data/individual/` власний словник та 4 dev і 8 test сценаріїв за методичкою. Підготуйте еталони й короткі пояснення до тесту заздалегідь. Перевірте `python check_data.py --data data/individual --split dev` і аналогічно `--split test`. Спочатку виконайте E1–E3 на dev. Зафіксуйте модель, digest, параметри, версії, SHA-256 даних і код перед фінальним test. Для фінального прогону використайте ті самі команди, що в демонстрації, із `--data data/individual --split test` та окремими каталогами `results/individual/test/E1`–`E3`; для E2/E3 вкажіть `--backend ollama`. Після цього виконайте `summarize.py --data data/individual --split test --root results/individual/test`. Заповніть [AI_USAGE.md](AI_USAGE.md) та [ADR-006](docs/adr/ADR-006.md). Не налаштовуйте систему за test-відповідями.

## Типові помилки

- `FileExistsError`: оберіть новий каталог прогону; наявні результати не перезаписуються.
- `Connection refused` від Ollama: запустіть локальний сервер. `model not found`: перевірте назву в `ollama list`.
- Невалідний JSON, код поза `enum`, збій інструмента або тайм-аут: це технічна помилка, а не `CLARIFY`. Перегляньте `events.jsonl` та `outcomes.jsonl`.
- `CLARIFY` є предметним рішенням, коли даних бракує або неоднозначність лишається навіть після `inspect`.
