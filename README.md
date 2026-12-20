# Классификация отходов по фотографии

Лабораторная работа по курсу «Разработка и внедрение моделей машинного обучения».

Задача — по фотографии определить одну из шести категорий отходов TrashNet: `cardboard` (картон), `glass` (стекло), `metal` (металл), `paper` (бумага), `plastic` (пластик), `trash` (прочие отходы).

**Модель:** ResNet18 с весами ImageNet и transfer learning. **Вход:** 224×224, нормализация ImageNet. **Выход:** ONNX FP32 без квантизации.

## Что сделано

- [`trashnet_classification.ipynb`](trashnet_classification.ipynb) — основной файл проекта. В одном ноутбуке: настройка окружения, автоматическая загрузка TrashNet с проверкой SHA256, EDA, stratified split 70/15/15, `Dataset`/`DataLoader`, аугментации, class weights, обучение, сравнение стратегий, оценка качества и экспорт модели.
- Сравниваются две стратегии transfer learning: **frozen backbone** (обучается только новый классификатор) и **fine-tuning** (дообучается вся сеть с меньшим learning rate). Лучшая модель выбирается по **macro-F1 на validation**, тест используется один раз.
- Все метрики, таблицы и графики остаются в выводах ячеек ноутбука: распределение классов, примеры изображений и аугментаций, кривые обучения, сравнение экспериментов, classification report, confusion matrix, примеры ошибок и предсказания ONNX.
- Ноутбук сохраняет только нужные артефакты: `data/splits.csv`, `artifacts/model.onnx` и `artifacts/metadata.json`.

## Результаты

Обучение в Colab ещё не запускалось, поэтому реальных метрик в репозитории пока нет — они не выдумываются. После запуска ноутбука таблица заполняется по значениям из итоговых ячеек:

| Показатель | Значение |
|---|---|
| Лучшая стратегия | — |
| Best validation macro-F1 | — |
| Test accuracy | — |
| Test macro-F1 | — |
| Размер ONNX, MiB | — |

Подробности смотрите в выводах ноутбука:

- раздел 6 — сравнение `frozen` и `finetune`;
- раздел 7 — метрики на test, classification report, confusion matrix и ошибки;
- раздел 8 — экспорт в ONNX, размер модели и максимальное расхождение с PyTorch;
- раздел 9 — предсказания ONNX и top-3 вероятностей.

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

Изображения **не хранятся в GitHub**. Ноутбук скачивает официальный архив `dataset-resized.zip`, проверяет SHA256 и количество файлов по классам. Из данных в репозитории после запуска остаётся только `data/splits.csv` — фиксированное разбиение.

## Структура репозитория

```text
trashnet-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── trashnet_classification.ipynb   # код, метрики и графики в выводах
├── data/
│   ├── splits.csv                  # создаётся ноутбуком
│   └── raw/                        # датасет, в Git не попадает
└── artifacts/
    ├── model.onnx                  # создаётся ноутбуком
    └── metadata.json               # создаётся ноутбуком
```

`artifacts/metadata.json` хранит порядок классов, размер входа, mean/std, метрики и SHA256 ONNX-файла — этого достаточно для корректного инференса.

## Запуск в Google Colab

1. Загрузите репозиторий на GitHub или откройте `trashnet_classification.ipynb` в Colab через **File → Upload notebook**.
2. Выберите **Runtime → Change runtime type → T4 GPU**.
3. Выполните **Runtime → Run all**. Ноутбук скачает датасет, обучит обе стратегии, посчитает метрики, экспортирует ONNX и скачает `trashnet_results.zip` с артефактами.
4. Скачайте сам ноутбук с выводами: **File → Download → Download .ipynb**.
5. Распакуйте `trashnet_results.zip` в локальную копию репозитория и закоммитьте:
   - `trashnet_classification.ipynb` (с выводами и графиками);
   - `data/splits.csv`;
   - `artifacts/model.onnx`;
   - `artifacts/metadata.json`.
6. Перенесите итоговые цифры в таблицу «Результаты» выше.

`data/raw/` и `trashnet_results.zip` в Git не добавляются. Google Drive не используется: сессия Colab временная, при необходимости датасет скачается заново.

ResNet18 в ONNX занимает около 45 МБ — это меньше лимита GitHub в 100 МБ на файл, поэтому модель можно хранить прямо в репозитории.

### Локальный запуск

Нужен Python 3.11/3.12 и GPU; на CPU ноутбук тоже работает, но обучение идёт медленнее.

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
python -m pip install -r requirements.txt
jupyter lab trashnet_classification.ipynb
```

## Ограничения

- TrashNet снят на белом фоне, поэтому на бытовых фотографиях возможно падение качества.
- Класс `trash` самый маленький (137 изображений), его метрики обычно ниже остальных.
- Тестовая выборка небольшая, поэтому метрики чувствительны к выбранному seed и разбиению.
- Модель рассчитана на один объект в кадре и не решает задачу детекции.
- Вероятности ONNX-модели не откалиброваны, уверенность может быть завышена.

## Цитирование

Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status*. Stanford CS229 project.

Репозиторий датасета: <https://github.com/garythung/trashnet>
