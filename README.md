# Классификация отходов по фотографии
Задача - определить по фотографии одну из шести категорий TrashNet: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
Модель - ResNet18 с весами ImageNet, вход 224×224, экспорт в ONNX FP32.

## Демо

Streamlit-приложение загружает фотографию, показывает превью, предсказанный класс, уверенность и top-3

![Streamlit-демо](docs/app.png)

## Результаты

Обучение выполнено в Google Colab на Tesla T4: 5 эпох frozen backbone, 12 эпох fine-tuning

| Показатель | Значение |
|---|---:|
| Лучшая стратегия | fine-tuning |
| Frozen backbone: validation macro-F1 | 0.6687 |
| Fine-tuning: validation macro-F1 | 0.8934 |
| Test accuracy | 0.9289 (353 из 380) |
| Test macro-F1 | 0.9289 |
| Размер ONNX | 42.64 MiB |
| Расхождение logits PyTorch/ONNX | 5.36e-07 |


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

## Метрики по классам

| Класс | F1 |
|---|---:|
| cardboard | 0.9474 |
| glass | 0.9178 |
| metal | 0.9313 |
| paper | 0.9290 |
| plastic | 0.9252 |
| trash | 0.9231 |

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

app:

```bash
python -m pip install -r requirements-app.txt
streamlit run app.py
```

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Ноутбук можно выполнить Colab. Приложению нужны только `artifacts/model.onnx` и `artifacts/metadata.json`

## Ограничения

- TrashNet снят на белом фоне; на бытовых фотографиях возможен domain shift.
- Тестовая выборка небольшая, метрики зависят от seed.
- Модель рассчитана на один объект в кадре.


Репозиторий датасета: <https://github.com/garythung/trashnet>
