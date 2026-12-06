# Annotation Lab

Разметка текстов на русском и английском: **20 тем новостей и 102 типа сущностей**. Qwen предлагает подсказки, люди проверяют их и разрешают разногласия. Свои метки можно добавлять в интерфейсе.

## Запуск

Нужны Docker с Compose v2, около 6 ГБ места и 8 ГБ оперативной памяти. GPU не нужен.

```bash
git clone https://github.com/AnastasiayA26/label-assist.git
cd label-assist
APP_IMAGE=ghcr.io/anastasiaya26/label-assist:latest docker compose pull app
APP_IMAGE=ghcr.io/anastasiaya26/label-assist:latest docker compose up --no-build
```

Откройте <http://127.0.0.1:8501>. При первом запуске Ollama скачает `qwen2.5:1.5b` (~1 ГБ). Модель и разметка сохраняются в Docker-томах. Для сборки из исходников: `docker compose up --build`. Настройки — в [.env.example](.env.example), логи — `docker compose logs app`.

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

Streamlit и CLI используют общий код `annotator/`, SQLite хранит подсказки и ответы раздельно, модель вызывается через OpenAI-совместимый HTTP API. В NER модель возвращает текст имени и тип, а позиции вычисляет код.

## Откуда скачать данные

Тексты, готовые подсказки, демонстрационные базы и выборки не входят в Git и Docker-образ. Данные можно скачать у авторов; TSV и Parquet перед импортом преобразуйте в JSONL или CSV по [схеме](docs/SCHEMA.md).

| Источник | Скачать | Лицензия данных |
|---|---|---|
| [SIB-200](https://github.com/dadelani/sib-200) | тестовые TSV: [EN](https://raw.githubusercontent.com/dadelani/sib-200/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/eng_Latn/test.tsv), [RU](https://raw.githubusercontent.com/dadelani/sib-200/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/rus_Cyrl/test.tsv) | CC BY-SA 4.0 |
| [WikiNEuRal](https://huggingface.co/datasets/Babelscape/wikineural) | тестовые Parquet: [EN](https://huggingface.co/datasets/Babelscape/wikineural/resolve/74c9b9dca034bb1606a6769457983904bd976803/data/test_en-00000-of-00001.parquet), [RU](https://huggingface.co/datasets/Babelscape/wikineural/resolve/74c9b9dca034bb1606a6769457983904bd976803/data/test_ru-00000-of-00001.parquet) | CC BY-NC-SA 4.0 |
| AG News | [Файлы набора](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4) | в карточке не указана; см. условия первоисточника |
| Wikipedia | [Файлы набора](https://huggingface.co/datasets/wikimedia/wikipedia/tree/main) | CC BY-SA 3.0 / GFDL |
| Wikivoyage | дампы: [EN](https://dumps.wikimedia.org/enwikivoyage/latest/), [RU](https://dumps.wikimedia.org/ruwikivoyage/latest/) | CC BY-SA; версия — по источнику |

## Проверки

```bash
uv sync --locked --group dev
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

242 теста проходят без сервера модели, ещё 4 интеграционных запускаются отдельно; покрытие `annotator/` — 95,6%. [GitHub Actions](https://github.com/AnastasiayA26/label-assist/actions/workflows/ci.yml) проверяет код и публикует [Docker-образ](https://github.com/AnastasiayA26/label-assist/pkgs/container/label-assist) с тегами `latest` и `sha-<коммит>`.
