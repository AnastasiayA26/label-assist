# Annotation Lab — разметка текстов с подсказками LLM

Приложение для классификации текстов и выделения именованных сущностей на русском и английском. Qwen предлагает черновую разметку, люди проверяют её и разрешают разногласия. Результат можно выгрузить в JSONL, CSV, Parquet или CoNLL.

[Запуск](#запуск) · [Результаты](#качество-на-данных) · [Руководство по проекту](docs/PROJECT_GUIDE_RU.md) · [Docker-образ](https://github.com/users/AnastasiayA26/packages/container/package/label-assist)

## Запуск

Нужны Docker с Compose v2, около 6 ГБ свободного места и 8 ГБ оперативной памяти. GPU не нужен.

```bash
git clone https://github.com/AnastasiayA26/label-assist.git
cd label-assist
APP_IMAGE=ghcr.io/anastasiaya26/label-assist:latest docker compose pull app
APP_IMAGE=ghcr.io/anastasiaya26/label-assist:latest docker compose up --no-build
```

Откройте <http://127.0.0.1:8501>. При первом запуске Ollama скачает веса `qwen2.5:1.5b` (~1 ГБ). Они сохраняются в томе `ollama_models`, разметка — в `annotation_data`.

Для сборки из исходников вместо двух последних команд выполните `docker compose up --build`.

Настройки модели и портов — в [.env.example](.env.example). Скопируйте его в `.env`, если нужны свои значения. Логи: `docker compose logs app`.

## Как пользоваться

1. В **«Быстром демо»** выберите задачу и пример или вставьте свой текст.
2. Получите подсказку и исправьте тему либо выделенные сущности.
3. Сохраните ответ и скачайте JSONL.

Для совместной работы используйте **«Разметку»**: два аннотатора независимо проверяют текст, а арбитр разбирает различающиеся ответы в **«Разногласиях»**. **«Статистика»** показывает согласие и качество разметки, **«Экспорт»** выгружает согласованный датасет.

В проекте «Демо — 20 новостей RU/EN» уже есть подсказки Qwen и подготовленные учебные ответы. [Пошаговый сценарий](docs/TESTING.md).

## Архитектура

![Streamlit и CLI обращаются к предразметке и хранилищу. Предразметка получает ответы Qwen через HTTP, а разметка и отчёты используют SQLite.](docs/images/architecture.svg)

Интерфейс и CLI используют общие модули в `annotator/`. Модель вызывается через OpenAI-совместимый HTTP API. В NER она возвращает текст сущности и тип, а код находит позиции в исходной строке и проверяет ответ. Подсказки, ответы людей и решения арбитра сохраняются отдельными записями в SQLite.

Разбор модулей и пример «текст → подсказка → исправление → экспорт» — в [руководстве](docs/PROJECT_GUIDE_RU.md#3-читайте-код-в-порядке-прохождения-данных).

## Качество на данных

Основная оценка выполнена с Qwen2.5-1.5B (Q4_K_M) в Ollama при `temperature=0`, через тот же клиент, что и в приложении. Невалидный ответ считается ошибкой.

### Классификация (тема текста)

SIB-200: 500 пар английских и русских текстов, семь тем.

| Язык | Текстов | Валидных ответов | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| EN | 500 | 486 | **75,0%** | 72,8% |
| RU | 500 | 492 | **78,8%** | 77,4% |

### Именованные сущности (NER)

WikiNEuRal: по 500 предложений на язык, по 125 в каждой из четырёх групп длины. Прогон от 6 декабря 2026 года, модель `qwen2.5:1.5b-lowcpu` — те же веса с двумя потоками CPU.

| Язык | Валидных ответов | Precision | Recall | Strict micro-F1 |
|---|---:|---:|---:|---:|
| EN | 500/500 | 60,6% | 64,6% | **62,5%** |
| RU | 500/500 | 48,6% | 47,4% | **48,0%** |

Strict micro-F1 требует точного совпадения начала, конца и типа сущности. Валидность означает правильный формат ответа, а не правильную разметку. Эталон WikiNEuRal создан автоматически; выборка для его ручной проверки описана в [сценариях проверки](docs/TESTING.md#проверка-эталона-wikineural).

Экономия времени реальных аннотаторов пока не измерялась. Методика оценки и протокол такого эксперимента — в [docs/EXPERIMENT.md](docs/EXPERIMENT.md).

### Как воспроизвести

Команды запускают новую оценку на тех же текстах со стандартным тегом `qwen2.5:1.5b`.

```bash
docker compose up -d ollama
docker compose run --rm model-init
uv sync --locked
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=qwen2.5:1.5b
B=data/examples/corpora/benchmarks
uv run --locked python scripts/restore_benchmark_inputs.py
uv run --locked python scripts/benchmark_topics.py "$B/sib200.jsonl" \
  --project "$B/sib200.yaml" --output data/metrics/sib200.json
uv run --locked python scripts/benchmark_ner.py "$B/wikineural.jsonl" \
  --project "$B/wikineural.yaml" --output data/metrics/wikineural-eval.json
```

Скрипт восстановления получает тексты из зафиксированных ревизий и проверяет SHA-256. Ответы и метрики сохраняются локально в `data/metrics/`. Для пакетной обработки добавьте `--max-texts 50 --pause 0.5`: код завершения 3 означает паузу между пакетами, повтор команды продолжает прогон. Для нового прогона нужен новый путь вывода. Пересчёт готовых предсказаний без модели: `uv run --locked python scripts/benchmark_ner.py --rescore data/metrics/wikineural-eval.json`.

## Командная строка

```bash
docker compose exec app label init project/news.yaml
docker compose exec app label import news-cpu data/examples/ru-news.csv
docker compose exec app label prelabel news-cpu --limit 20
docker compose exec app label report news-cpu --output /data/report.json
docker compose exec app label export news-cpu /data/out.jsonl --format jsonl
```

Отчёт и выгрузка сохраняются в томе данных. Скачать выгрузку на компьютер: `docker compose cp app:/data/out.jsonl ./out.jsonl`. Все команды — в `docker compose exec app label --help`, форматы данных — в [описании схемы](docs/SCHEMA.md).

## Проверки

Для запуска проверок вне Docker нужны Python 3.11+ и [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --locked --group dev
uv run --locked pytest -m 'not slow'
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

159 тестов проходят без сервера модели; ещё четыре интеграционных теста запускаются отдельно. Покрытие `annotator/` — 95%. [Инструкции по тестированию](docs/TESTING.md).

[GitHub Actions](https://github.com/AnastasiayA26/label-assist/actions/workflows/ci.yml) проверяет Python 3.11–3.13 и публикует Docker-образ для AMD64 и ARM64 после успешных проверок в `main`. Доступны теги `latest` и `sha-<коммит>`.

## Данные и лицензии

В Git хранятся только короткие авторские примеры, нужные для офлайн-демо, и метаданные: списки выбранных записей, манифесты и лицензии. Для сторонних наборов приведены ссылки на первоисточники. Бенчмарки восстанавливаются скриптами со сверкой SHA-256, практикум собирается локально; результаты оценки остаются локально.

| Данные | Где | Источник | Лицензия | Как получить |
|---|---|---|---|---|
| Короткие примеры RU/EN для демо и тестов (`news.jsonl`, `ner.jsonl`, `documents-*.jsonl`, `ru-*.csv`, `ru-eval-*.jsonl`) | в репозитории, [data/examples/](data/examples/) | авторские | материалы проекта | — |
| Демо «20 новостей»: пересказы, подсказки Qwen, учебные ответы (`news20/`) | в репозитории | авторские пересказы новостей ТАСС и The Guardian, ссылки на оригиналы — в [news.jsonl](data/examples/news20/news.jsonl) | материалы проекта | — |
| SIB-200: 500 пар EN/RU | скачивается | [dadelani/sib-200](https://github.com/dadelani/sib-200), ревизия `efad32e` | CC BY-SA 4.0 | `scripts/restore_benchmark_inputs.py` |
| WikiNEuRal: 500 EN + 500 RU | скачивается | [Babelscape/wikineural](https://huggingface.co/datasets/Babelscape/wikineural), ревизия `74c9b9d` | CC BY-NC-SA 4.0 | `scripts/restore_benchmark_inputs.py` |
| AG News: 200 текстов | скачивается | [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news), ревизия `eb185aa` | по карточке набора | `uv run --locked --extra data python scripts/fetch_dataset.py --dataset ag_news --limit 200 --revision eb185aade064a813bc0b7f42de02595523103ca4 --output data/ag_news_200.jsonl` |
| Практикум NER: Wikipedia и Wikivoyage | локальная выборка | [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), [дампы RU](https://dumps.wikimedia.org/ruwikivoyage/) и [EN](https://dumps.wikimedia.org/enwikivoyage/) | CC BY-SA 3.0 / 4.0 | [Подготовка и импорт текстов](data/examples/corpora/practice/README.md) |
| Выборка для ручной проверки эталона: 200 текстов WikiNEuRal | создаётся локально | из восстановленного WikiNEuRal | CC BY-NC-SA 4.0 | `scripts/make_gold_check_sample.py` |
| Ответы модели и метрики | локально, `data/metrics/` | прогоны оценки | — | команды из раздела [«Как воспроизвести»](#как-воспроизвести) |

Скрипты запускаются из корня проекта через `uv run --locked python scripts/<имя>.py`; для AG News команда выше также устанавливает дополнительную зависимость `datasets`. Авторы, ревизии и условия использования бенчмарков — в [ATTRIBUTION.md](data/examples/corpora/benchmarks/sources/ATTRIBUTION.md). Лицензии в таблице относятся к данным, а не к коду.

## Документация

- [Как разобраться в проекте и коде](docs/PROJECT_GUIDE_RU.md)
- [Сценарий демонстрации](docs/PRESENTATION.md)
- [Эксперименты и метрики](docs/EXPERIMENT.md)
- [Схема базы](docs/SCHEMA.md) и [правила проверки разметки](docs/CONTRACT.md)
