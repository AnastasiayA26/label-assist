# Annotation Lab

Разметка текстов на русском и английском: **20 тем новостей и 102 типа сущностей**. Qwen предлагает подсказки, люди проверяют их и разрешают разногласия. Свои метки можно добавлять в интерфейсе.

## Запуск

Нужны Docker с Compose v2 и около 6 ГБ места; рекомендуется 16 ГБ оперативной памяти. GPU не нужен. После клонирования запуск выполняется одной командой Compose:

```bash
git clone https://github.com/AnastasiayA26/label-assist.git
cd label-assist
APP_IMAGE=fansic04/label-assist:latest docker compose up --pull always --no-build
```

В PowerShell после клонирования и перехода в `label-assist`:

```powershell
$env:APP_IMAGE = "fansic04/label-assist:latest"
docker compose up --pull always --no-build
```

Откройте <http://127.0.0.1:8501>. При первом запуске Ollama скачает `qwen2.5:1.5b` (~1 ГБ). Модель и разметка сохраняются в Docker-томах. Для сборки из исходников: `docker compose up --build`. Настройки — в [.env.example](.env.example), логи — `docker compose logs app`.

**Модель:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), квантизация Q4_K_M, [тег Ollama `qwen2.5:1.5b`](https://ollama.com/library/qwen2.5:1.5b). Готовая модель работает на CPU в отдельном контейнере Ollama, обучение не используется. Приложение обращается только к OpenAI-совместимому HTTP API `/v1/chat/completions`; адрес и модель задаются через `OPENAI_BASE_URL` и `OPENAI_MODEL`. Для внешнего сервера задайте также `OPENAI_API_KEY` и запустите `docker compose up --build --no-deps app`. В оценке использован локальный тег `qwen2.5:1.5b-2t`: те же веса с `num_thread=2`.

Первый запуск требует интернета для загрузки образов и весов; затем локальная модель работает без облачного API. Compose ограничивает приложение 4 ГБ, Ollama — 8 ГБ. Классификация читает первые 6000 символов, NER обрабатывает длинные тексты частями. PDF должен содержать текстовый слой; OCR не поддерживается. Подсказки требуют проверки человеком; вход по имени рассчитан на доверенную учебную группу.

## Работа с текстами

На чистом запуске проекты пустые. Вставьте свои тексты или загрузите TXT, Word (`.docx`), PDF с текстовым слоем, JSONL или CSV; лимит файла в интерфейсе — 25 МБ.

1. В «Разметке» выберите задачу и проект, войдите под именем и добавьте тексты в очередь.
2. В «Предразметке» получите подсказки для загруженных текстов: до трёх тем или найденные сущности с подробными типами.
3. Два аннотатора независимо проверяют подсказки и сохраняют свои ответы.
4. В «Разногласиях» арбитр выбирает итог для спорных текстов; исходные ответы сохраняются.
5. В «Экспорте» скачайте согласованный датасет в JSONL, CSV, Parquet или CoNLL.

Для одного текста используйте «Быстрое демо»: вставьте текст или загрузите TXT/DOCX/PDF → получите подсказку → исправьте и подтвердите → скачайте JSONL. Этот режим не сохраняет ответы в базу.

[Проверка работы](docs/TESTING.md) · [Форматы данных](docs/SCHEMA.md) · [Метрики по 20 темам](docs/METRICS.md) · [Методика эксперимента](docs/EXPERIMENT.md)

## Устройство

![Архитектура Annotation Lab](docs/images/architecture.svg)

Streamlit и CLI используют общий код `annotator/`, чтобы правила проверки и экспорта совпадали. SQLite не требует отдельного сервера и хранит подсказки, ответы людей и арбитраж раздельно. HTTP API позволяет менять сервер модели без изменения кода. В NER модель возвращает текст имени и тип, а позиции вычисляет код, чтобы проверять границы по исходной строке.

## Качество модели

| Проверка | Результат |
|---|---|
| SIB-200, 459 текстов EN + 459 RU, первая предложенная тема | EN **55,3%**, RU **54,9%** |
| Та же выборка, верная тема среди трёх предложенных | EN **63,8%**, RU **62,1%** |
| NER, 17 локальных примеров и 34 эталонные сущности | F1 с точными границами и подробным типом **46,6%** |
| NER, WikiNEuRal, 500 текстов EN + 500 RU | Строгий micro-F1 по четырём группам: EN **63,9%**, RU **49,1%**, вместе **56,7%** |

Эталон SIB-200 сопоставлен с 9 из 20 тем; остальные 11 не оценивались. WikiNEuRal оценивает точные границы и группу сущности. Подробные типы проверены отдельно на небольшой авторской выборке. [Метрики по категориям и методика подсчёта](docs/METRICS.md); тексты и ответы модели в репозиторий не включены.

## Откуда скачать данные

Тексты, готовые подсказки, демонстрационные базы и выборки не входят в Git и Docker-образ. Данные можно скачать у авторов; TSV и Parquet перед импортом преобразуйте в JSONL или CSV по [схеме](docs/SCHEMA.md).

| Источник | Скачать |
|---|---|
| [SIB-200](https://github.com/dadelani/sib-200) | тестовые TSV: [EN](https://raw.githubusercontent.com/dadelani/sib-200/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/eng_Latn/test.tsv), [RU](https://raw.githubusercontent.com/dadelani/sib-200/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/rus_Cyrl/test.tsv) |
| [WikiNEuRal](https://huggingface.co/datasets/Babelscape/wikineural) | тестовые Parquet: [EN](https://huggingface.co/datasets/Babelscape/wikineural/resolve/74c9b9dca034bb1606a6769457983904bd976803/data/test_en-00000-of-00001.parquet), [RU](https://huggingface.co/datasets/Babelscape/wikineural/resolve/74c9b9dca034bb1606a6769457983904bd976803/data/test_ru-00000-of-00001.parquet) |
| AG News | [Файлы набора](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4) |
| Wikipedia | [Файлы набора](https://huggingface.co/datasets/wikimedia/wikipedia/tree/main) |
| Wikivoyage | дампы: [EN](https://dumps.wikimedia.org/enwikivoyage/latest/), [RU](https://dumps.wikimedia.org/ruwikivoyage/latest/) |

## Проверки

```bash
uv sync --locked --group dev
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

243 теста проходят без сервера модели, ещё 4 интеграционных запускаются отдельно; покрытие `annotator/` — 95,6%. [GitHub Actions](https://github.com/AnastasiayA26/label-assist/actions/workflows/ci.yml) проверяет код и собирает образ. Готовый образ — [Docker Hub `fansic04/label-assist:latest`](https://hub.docker.com/r/fansic04/label-assist).
