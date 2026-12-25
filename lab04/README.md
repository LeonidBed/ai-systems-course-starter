# Лабораторна робота № 4 — адаптація та ресурсна оптимізація моделей штучного інтелекту

Стартовий пакет до `LR_4_AI_systems_v2.tex`. Обов'язкові конфігурації: **E1** — Qwen2.5-0.5B-Instruct без прикладів, **E2** — та сама базова модель з одним навчальним прикладом на клас у промпті, **E3** — незалежно навчений адаптер LoRA рангу 4, **E4** — незалежно навчений адаптер LoRA рангу 8. E5 є необов'язковим і тут не реалізований. Усі чотири конфігурації оцінюються на одній незмінній тестовій вибірці. Стартовий пакет не містить ваг моделі, адаптерів, готових індивідуальних даних або результатів експериментів.

## Середовище

Потрібні 64-бітовий Python 3.10–3.12, вільна пам'ять для FP32 моделі й доступ до Інтернету для першого завантаження ваг. Працюйте з каталогу `lab04/`. Виберіть збірку PyTorch для свого CPU або GPU за [офіційними вказівками](https://pytorch.org/get-started/locally/); решта пакетів і версії експериментального стеку задані в `requirements.txt`.

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# Встановіть відповідну збірку PyTorch за офіційною інструкцією.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# Встановіть відповідну збірку PyTorch за офіційною інструкцією.
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
```

Далі `python` означає інтерпретатор активованого середовища або повний шлях до нього. Перевірте `python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.is_available())"`. Для CPU передавайте `--device cpu`; для CUDA — `--device cuda`; `--device auto` вибирає доступний пристрій. Використовуйте той самий пристрій для E1–E4, якщо порівнюєте час і пам'ять. CPU-навчання може бути тривалим.

**Google Colab:** виберіть GPU у налаштуваннях середовища виконання, якщо він доступний. У власному ноутбуку виконайте:

```python
!git clone https://github.com/LeonidBed/ai-systems-course-starter.git
%cd /content/ai-systems-course-starter/lab04
!python -m pip install -r requirements.txt
!python -m pip check
!python -m unittest discover -s tests -v
!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Не замінюйте встановлену в Colab CUDA-збірку PyTorch без потреби. Якщо змінено вже імпортовані бібліотеки, перезапустіть середовище. Збережіть результати поза тимчасовим диском Colab після кожного етапу.

## Демонстраційний прогін

Виконуйте кроки в такому порядку з каталогу `lab04/`:

1. Підготуйте середовище для Windows, Linux або Colab за інструкцією вище.
2. Встановіть залежності та виконайте `python -m pip check`.
3. Запустіть офлайн-тести: `python -m unittest discover -s tests -v`. Вони не завантажують ваги моделі.
4. Створіть і перевірте демонстраційні дані: `python make_demo.py`, потім `python -m src.data --data data/demo`.
5. Зафіксуйте ревізію й завантажте базову модель: `python prepare_model.py`.
6. Навчіть незалежні адаптери E3 та E4.
7. Оцініть E1–E4 на тій самій тестовій вибірці.
8. Створіть підсумкові таблиці й графіки командою `python summarize.py --data data/demo --run results/demo`.

```bash
python make_demo.py
python -m src.data --data data/demo
python prepare_model.py
python train_lora.py --data data/demo --run results/demo --config E3 --epochs 1 --device auto
python train_lora.py --data data/demo --run results/demo --config E4 --epochs 1 --device auto
python evaluate.py --data data/demo --run results/demo --config E1 --device auto
python evaluate.py --data data/demo --run results/demo --config E2 --device auto
python evaluate.py --data data/demo --run results/demo --config E3 --device auto
python evaluate.py --data data/demo --run results/demo --config E4 --device auto
python summarize.py --data data/demo --run results/demo
```

`make_demo.py` створює 40 навчальних, 8 валідаційних і 12 тестових записів. `prepare_model.py` фіксує фактичний commit моделі в `model_ref.json` та завантажує ваги в кеш Hugging Face. Цю саму команду запускайте повторно в чистому клоні, де `model_ref.json` уже є, а ваг у кеші немає: програма прочитає зафіксовану ревізію й завантажить саме її. Не видаляйте `model_ref.json` для такого відтворення. Якщо задано `--revision`, вона має збігатися із записаним SHA; іншу ревізію досліджуйте в окремому експерименті. Перше завантаження в новому середовищі потребує мережі й місця на диску. Збережіть `model_ref.json` у власному репозиторії з індивідуальним завданням. Навчайте E3 і E4 окремими командами з однаковими параметрами; E4 не продовжує E3. Демонстраційний прогін має утворити 48 тестових передбачень загалом. Підсумок міститься в `results/demo/summary_test/` і містить `prediction_distribution.csv` з розподілом передбачених класів, включно з невалідними відповідями.

## Індивідуальне завдання

У `data/individual/` самостійно створіть `labels.json`, `train.jsonl`, `dev.jsonl`, `test.jsonl` за схемою демонстраційних файлів. Для 4–6 категорій передбачено 30–40 навчальних, 6–8 валідаційних і 10 тестових прикладів **на клас**. Ідентифікатори та нормалізовані тексти мають бути унікальними між вибірками; перевірте дані командою `python -m src.data --data data/individual`. Автоматична перевірка виявляє точні дублікати після нормалізації, але близькі за змістом приклади потребують ручного огляду. Не підбирайте тестові приклади за відповідями вже адаптованої моделі.

Для налагодження E1/E2 використовуйте окрему директорію `results/pilot/` і `--split dev`. Після фіксації даних і протоколу запустіть:

```bash
python train_lora.py --data data/individual --run results/individual --config E3 --device auto
python train_lora.py --data data/individual --run results/individual --config E4 --device auto
python evaluate.py --data data/individual --run results/individual --config E1 --device auto
python evaluate.py --data data/individual --run results/individual --config E2 --device auto
python evaluate.py --data data/individual --run results/individual --config E3 --device auto
python evaluate.py --data data/individual --run results/individual --config E4 --device auto
python summarize.py --data data/individual --run results/individual
```

Для фінального навчання типовою є дві епохи. Не змішуйте запуски на CPU і GPU в одному порівнянні ресурсів.

`train_lora.py` зберігає метадані, журнал `loss.csv` і адаптер окремо для E3/E4. `evaluate.py` зберігає повні передбачення й повну конфігурацію генерації в метаданих кожної конфігурації. `summarize.py` перевіряє повноту прогонів і узгодженість конфігурацій генерації, формує `experiments.csv`, `per_class.csv`, `prediction_distribution.csv` та графіки якості, матриць помилок, втрат і ресурсів у `summary_test/`. Не приписуйте результатам автоматичних тестів якості реального навчання. Зафіксуйте фактичні дані, ревізію, параметри й результати власного досліду у своєму репозиторії; не додавайте ваги базової моделі, секрети, кеші або незавершені прогони.

Заповніть [AI_USAGE.md](AI_USAGE.md) та [ADR-004](docs/ADR-004-model-adaptation.md) після виконання власного експерименту.
