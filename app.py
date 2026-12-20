"""Минимальное Streamlit-демо классификатора TrashNet.

Запуск из корня репозитория:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.onnx"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

# Должно совпадать с eval_transform в ноутбуке: Resize(256) -> CenterCrop(224).
RESIZE_SIZE = 256
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
CLASS_NAMES_RU = {
    "cardboard": "Картон",
    "glass": "Стекло",
    "metal": "Металл",
    "paper": "Бумага",
    "plastic": "Пластик",
    "trash": "Прочие отходы",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_resource(show_spinner="Загружаем ONNX-модель...")
def load_bundle():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Не найдены `artifacts/model.onnx` или `artifacts/metadata.json`. "
            "Сначала выполните ноутбук `trashnet_classification.ipynb`."
        )
        st.stop()

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    expected_sha256 = metadata.get("onnx_sha256")
    if expected_sha256 and sha256_file(MODEL_PATH) != expected_sha256:
        st.error("SHA256 `artifacts/model.onnx` не совпадает с `metadata.json`.")
        st.stop()

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    return session, metadata


def preprocess_image(image: Image.Image, metadata: dict) -> np.ndarray:
    """Повторяет eval_transform из ноутбука без зависимости от torch/torchvision."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Некорректный размер изображения")

    image_size = int(metadata["image_size"])
    scale = RESIZE_SIZE / min(width, height)
    resized = image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.BILINEAR,
    )

    left = (resized.width - image_size) // 2
    top = (resized.height - image_size) // 2
    cropped = resized.crop((left, top, left + image_size, top + image_size))

    array = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(metadata["mean"], dtype=np.float32)
    std = np.asarray(metadata["std"], dtype=np.float32)
    array = (array - mean) / std
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)


def predict_top3(image: Image.Image, session, metadata: dict) -> list[dict]:
    batch = preprocess_image(image, metadata)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: batch})[0][0].astype(np.float64)

    classes = list(metadata["classes"])
    if len(logits) != len(classes):
        raise RuntimeError("Число выходов ONNX-модели не совпадает с числом классов")

    logits = logits - logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()

    names_ru = metadata.get("class_names_ru", CLASS_NAMES_RU)
    order = np.argsort(probabilities)[::-1][:3]
    return [
        {
            "class": classes[int(index)],
            "label_ru": names_ru.get(classes[int(index)], classes[int(index)]),
            "probability": float(probabilities[int(index)]),
        }
        for index in order
    ]


def main() -> None:
    st.set_page_config(
        page_title="Классификация отходов",
        page_icon="♻️",
        layout="wide",
    )

    session, metadata = load_bundle()
    classes = list(metadata["classes"])
    names_ru = metadata.get("class_names_ru", CLASS_NAMES_RU)

    with st.sidebar:
        st.header("О модели")
        st.write("**Архитектура:** ResNet18")
        st.write("**Формат:** ONNX FP32")
        st.write(f"**Вход:** {metadata['image_size']}×{metadata['image_size']}")
        if "test_accuracy" in metadata:
            st.metric("Test accuracy", f"{metadata['test_accuracy']:.1%}")
        if "test_macro_f1" in metadata:
            st.metric("Test macro-F1", f"{metadata['test_macro_f1']:.4f}")
        st.divider()
        st.caption("Классы: " + ", ".join(names_ru.get(name, name) for name in classes))
        st.warning(
            "TrashNet снят на белом фоне. На бытовых фотографиях "
            "качество может быть ниже, чем на тестовой выборке."
        )

    st.title("♻️ Классификация отходов по фотографии")
    st.markdown(
        "Загрузите фотографию одного предмета — модель определит одну из шести "
        "категорий отходов и покажет три наиболее вероятных класса."
    )

    uploaded = st.file_uploader(
        "Фотография отхода",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Поддерживаются JPG, PNG, WebP и BMP. Максимальный размер — 8 МБ.",
    )

    if uploaded is None:
        st.info("Загрузите изображение, чтобы получить предсказание модели.")
        return

    raw = uploaded.getvalue()
    if len(raw) > MAX_UPLOAD_BYTES:
        st.error("Файл больше 8 МБ. Загрузите изображение меньшего размера.")
        return

    try:
        with Image.open(BytesIO(raw)) as image:
            preview = ImageOps.exif_transpose(image).convert("RGB")
            top3 = predict_top3(preview, session, metadata)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"Не удалось прочитать изображение: {error}")
        return

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.subheader("Изображение")
        st.image(preview, caption=uploaded.name, width=460)

    with right:
        st.subheader("Предсказание")
        best = top3[0]
        metric_left, metric_right = st.columns(2)
        metric_left.metric("Класс", best["label_ru"])
        metric_right.metric("Уверенность", f"{best['probability']:.1%}")

        st.markdown("**Top-3 класса:**")
        for place, item in enumerate(top3, start=1):
            st.write(
                f"{place}. **{item['label_ru']}** "
                f"(`{item['class']}`) — {item['probability']:.1%}"
            )
            st.progress(min(max(item["probability"], 0.0), 1.0))

        if best["probability"] < 0.6:
            st.warning(
                "Модель не уверена в ответе. Проверьте, что в кадре один предмет "
                "и он хорошо освещён."
            )

        with st.expander("Ограничения модели"):
            st.markdown(
                "- Обучение шло на TrashNet: белый фон, один предмет в кадре.\n"
                "- На бытовых фотографиях возможен domain shift.\n"
                "- Модель не решает задачу детекции и не откалибрована по вероятностям."
            )


if __name__ == "__main__":
    main()
