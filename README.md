# Классификация отходов по фотографии

Лабораторная работа по курсу «Разработка и внедрение моделей машинного обучения».

Задача — по фотографии определить одну из шести категорий отходов TrashNet: `cardboard` (картон), `glass` (стекло), `metal` (металл), `paper` (бумага), `plastic` (пластик), `trash` (прочие отходы).

**Модель:** ResNet18 с весами ImageNet и transfer learning. **Вход:** 224×224, нормализация ImageNet. **Выход:** ONNX FP32 без квантизации.

## Что сделано

- [`trashnet_classification.ipynb`](trashnet_classification.ipynb) — основной файл проекта. В одном ноутбуке: настройка окружения, автоматическая загрузка TrashNet с проверкой SHA256, EDA, stratified split 70/15/15, `Dataset`/`DataLoader`, аугментации, class weights, обучение, сравнение стратегий, оценка качества и экспорт модели.
- Сравниваются две стратегии transfer learning: **frozen backbone** (обучается только новый классификатор) и **fine-tuning** (дообучается вся сеть с меньшим learning rate). Лучшая модель выбирается по **macro-F1 на validation**, тест используется один раз.
- Все метрики, таблицы и графики остаются в выводах ячеек ноутбука: распределение классов, примеры изображений и аугментаций, кривые обучения, сравнение экспериментов, classification report, confusion matrix, примеры ошибок и предсказания ONNX.
- Ноутбук сохраняет только нужные артефакты: `data/splits.csv`, `artifacts/model.onnx` и `artifacts/metadata.json`.
- [`app.py`](app.py) — минимальное Streamlit-демо: загрузка фотографии, превью, ONNX-инференс, уверенность и top-3 класса.

## Результаты

Обучение выполнено в Google Colab на Tesla T4. Обе стратегии вместе обучались около 3.6 минуты: 5 эпох frozen backbone и 12 эпох fine-tuning.

| Показатель | Значение |
|---|---:|
| Лучшая стратегия | fine-tuning (ResNet18) |
| Frozen backbone: best validation macro-F1 | 0.6687 (эпоха 3) |
| Fine-tuning: best validation macro-F1 | 0.8934 (эпоха 12) |
| Validation accuracy выбранной модели | 0.9024 |
| Test accuracy | 0.9289 (353 из 380) |
| Test macro-F1 | 0.9289 |
| Ошибок на test | 27 из 380 |
| Размер ONNX, MiB | 42.64 |
| Максимальное расхождение logits PyTorch/ONNX | 5.36e-07 |

Fine-tuning заметно превзошёл frozen backbone: 0.8934 против 0.6687 по validation macro-F1. На test F1 по классам: `cardboard` — 0.9474, `glass` — 0.9178, `metal` — 0.9313, `paper` — 0.9290, `plastic` — 0.9252, `trash` — 0.9231.

Основные ошибки на test:

- `cardboard` → `paper` — 5 изображений;
- `glass` → `plastic` — 5 и `glass` → `metal` — 4;
- `plastic` → `metal` — 2 и `plastic` → `paper` — 2;
- `trash` → `paper` — 2.

Fine-tuning показал лучший результат на последней, 12-й эпохе, поэтому early stopping не сработал; при большем числе эпох возможен небольшой прирост. ONNX-модель проверена на тестовом изображении: расхождение с PyTorch составило 5.36e-07, предсказанный класс совпал.

Полные таблицы и графики — в выводах ноутбука:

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

Изображения **не хранятся в GitHub**. Ноутбук скачивает официальный архив `dataset-resized.zip`, проверяет SHA256 и количество файлов по классам. Из данных в репозитории после запуска остаётся только `data/splits.csv` — фиксированное разбиение: 1768 train, 379 validation, 380 test.

## Структура репозитория

```text
trashnet-classification/
├── README.md
├── requirements.txt
├── requirements-app.txt
├── .gitignore
├── trashnet_classification.ipynb   # код, метрики и графики в выводах
├── app.py                          # Streamlit-демо
├── data/
│   ├── splits.csv                  # фиксированное разбиение
│   └── raw/                        # датасет, в Git не попадает
└── artifacts/
    ├── model.onnx                  # ONNX FP32
    └── metadata.json               # классы, вход, метрики, SHA256
```

`artifacts/metadata.json` хранит порядок классов, размер входа, mean/std, метрики и SHA256 ONNX-файла — этого достаточно для корректного инференса.

## Демонстрация (Streamlit)

Приложение показывает, как использовать готовую ONNX-модель: пользователь загружает фотографию, видит превью, предсказанный класс, уверенность и top-3 наиболее вероятных класса. Инференс идёт через `onnxruntime` на CPU, PyTorch для запуска приложения не нужен.

Запуск из корня репозитория:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Streamlit откроет приложение в браузере (обычно <http://localhost:8501>). Приложению нужны только `app.py`, `artifacts/model.onnx` и `artifacts/metadata.json`; перед инференсом оно проверяет SHA256 модели.

Это демонстрационный интерфейс, а не промышленный сервис: Docker и отдельный API не используются.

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
- В TrashNet есть 3 пары точных дубликатов с разными метками; две пары разделены между train и val, но в test дубликатов нет.
- Модель рассчитана на один объект в кадре и не решает задачу детекции.
- Вероятности ONNX-модели не откалиброваны, уверенность может быть завышена.

## Цитирование

Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status*. Stanford CS229 project.

Репозиторий датасета: <https://github.com/garythung/trashnet>
