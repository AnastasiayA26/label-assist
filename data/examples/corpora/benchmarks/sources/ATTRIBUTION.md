# Источники и условия использования выборок

## SIB-200 и FLORES-200

Данные SIB-200 2024 года подготовили David Ifeoluwa Adelani, Hannah Liu, Xiaoyu Shen, Nikita Vassilyev, Jesujoba O. Alabi, Yanke Mao, Haonan Gao и Annie En-Shiun Lee. Тематические метки относятся к предложениям и переводам FLORES-200, созданным командой NLLB и участниками FLORES. Официальная карточка SIB-200 и репозиторий создателей FLORES-200 указывают лицензию **CC BY-SA 4.0** для данных. Данная выборка распространяется на тех же условиях. [Публикация SIB-200](https://aclanthology.org/2024.eacl-long.14/) · [Карточка и лицензия SIB-200](https://huggingface.co/datasets/Davlan/sib200) · [Лицензии FLORES](https://github.com/facebookresearch/flores#licenses) · [Текст лицензии](CC-BY-SA-4.0.txt)

Исходные шесть таблиц взяты из ревизии `efad32e0fc601cfbfdf5ca80672f29697f6f401f` репозитория авторов. Из них отобраны 500 пар английских и русских предложений, объединены переводы и эталонная метка, добавлены длина и группа. Индекс и исходный split сохранены в каждой записи. Список URL и SHA-256 исходных файлов восстанавливается по ревизии и путям в `sib200-manifest.json`. [Версия источника](https://github.com/dadelani/sib-200/tree/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated)

## WikiNEuRal

Авторы WikiNEuRal — Simone Tedeschi, Valentino Maiorca, Niccolò Campolungo, Francesco Cecconi и Roberto Navigli (2021). Авторы создали машинную NER-разметку для текстов из Википедии. Набор и основанная на нём выборка распространяются по **CC BY-NC-SA 4.0**. [Публикация WikiNEuRal](https://aclanthology.org/2021.findings-emnlp.215/) · [Версия и лицензия исходных данных](https://huggingface.co/datasets/Babelscape/wikineural/blob/74c9b9dca034bb1606a6769457983904bd976803/README.md) · [Текст лицензии](CC-BY-NC-SA-4.0.txt)

Из `test_en` и `test_ru` в ревизии `74c9b9dca034bb1606a6769457983904bd976803` отобраны по 500 записей. Между исходными токенами вставлен один пробел, метки BIO2 преобразованы в диапазоны символов, добавлены язык, длина и группа. Для каждой строки сохранён исходный индекс. Контрольные суммы обеих исходных таблиц и выборок приведены в `wikineural-manifest.json`.

При подготовке файлов для Label Assist каждая пара SIB-200 разделена на две записи с одним pair_id и общий для переводов эталон упакован в поле gold. В WikiNEuRal явно записан split. Записи внутри каждого файла чередуются по языку.

Тексты и эталонные метки в репозиторий не входят: `scripts/restore_benchmark_inputs.py` скачивает их из указанных ревизий и отбирает те же записи по манифестам в этой папке. Результаты оценки сохраняются локально в `data/metrics/` и тоже не попадают в Git. К записям SIB-200 применяется CC BY-SA 4.0, к записям WikiNEuRal — CC BY-NC-SA 4.0.
