# Классификация отходов по фотографии

Лабораторная работа по курсу «Разработка и внедрение моделей машинного обучения».

Задача — определить по фотографии одну из шести категорий TrashNet: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

Модель — ResNet18 с весами ImageNet, вход 224×224, экспорт в ONNX FP32.

## Результаты

Обучение выполнено в Google Colab на Tesla T4: 5 эпох frozen backbone и 12 эпох fine-tuning, около 3.6 минуты.

| Показатель | Значение |
|---|---:|
| Лучшая стратегия | fine-tuning |
| Frozen backbone: validation macro-F1 | 0.6687 |
| Fine-tuning: validation macro-F1 | 0.8934 |
| Test accuracy | 0.9289 (353 из 380) |
| Test macro-F1 | 0.9289 |
| Размер ONNX | 42.64 MiB |
| Расхождение logits PyTorch/ONNX | 5.36e-07 |

Fine-tuning заметно лучше frozen backbone. F1 по классам — от 0.918 (`glass`) до 0.947 (`cardboard`). Основные ошибки: `cardboard → paper`, `glass → plastic`, `glass → metal`.

Метрики, confusion matrix и графики находятся в выводах ноутбука.

## Данные

[TrashNet](https://github.com/garythung/trashnet) — 2527 изображений 512×384:

| Класс | Изображений |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |

Изображения в Git не хранятся. Ноутбук скачивает архив, проверяет SHA256 и сохраняет разбиение в `data/splits.csv`: 1768 train, 379 validation, 380 test.

## Структура

```text
trashnet-classification/
├── README.md
├── requirements.txt
├── requirements-app.txt
├── trashnet_classification.ipynb   # обучение, метрики, графики
├── app.py                          # Streamlit-демо
├── data/
│   └── splits.csv
└── artifacts/
    ├── model.onnx
    └── metadata.json
```

`metadata.json` содержит порядок классов, размер входа, mean/std, метрики и SHA256 модели.

## Запуск

Ноутбук:

```bash
python -m pip install -r requirements.txt
jupyter lab trashnet_classification.ipynb
```

Приложение:

```bash
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Ноутбук можно выполнить в Jupyter или Colab. Приложению нужны только `artifacts/model.onnx` и `artifacts/metadata.json`; PyTorch для него не требуется.

## Ограничения

- TrashNet снят на белом фоне; на бытовых фотографиях возможен domain shift.
- Класс `trash` малочислен — 137 изображений.
- Тестовая выборка небольшая, метрики зависят от seed.
- В датасете есть 3 пары точных дубликатов с разными метками; в test дубликатов нет.
- Модель рассчитана на один объект в кадре.
- Вероятности ONNX-модели не откалиброваны.

## Цитирование

Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status*. Stanford CS229 project.

Репозиторий датасета: <https://github.com/garythung/trashnet>
