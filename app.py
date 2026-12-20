"""Streamlit-демо классификатора TrashNet.

Запуск:
    streamlit run app.py
"""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.onnx"
METADATA_PATH = BASE_DIR / "artifacts" / "metadata.json"

RESIZE_SIZE = 256


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Не найдены model.onnx или metadata.json в папке artifacts.")
        st.stop()

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    return session, metadata


def preprocess(image: Image.Image, metadata: dict) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = RESIZE_SIZE / min(width, height)
    image = image.resize(
        (round(width * scale), round(height * scale)),
        Image.Resampling.BILINEAR,
    )

    size = int(metadata["image_size"])
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(metadata["mean"], dtype=np.float32)) / np.asarray(
        metadata["std"], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]


def predict(image: Image.Image, session, metadata: dict) -> list[dict]:
    batch = preprocess(image, metadata)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: batch})[0][0].astype(np.float64)

    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()

    classes = metadata["classes"]
    names = metadata.get("class_names_ru", {})
    order = np.argsort(probabilities)[::-1][:3]
    return [
        {
            "class": classes[index],
            "label": names.get(classes[index], classes[index]),
            "probability": float(probabilities[index]),
        }
        for index in order
    ]


def main() -> None:
    st.set_page_config(page_title="Классификация отходов", page_icon="♻️")
    st.title("Классификация отходов")

    session, metadata = load_model()
    uploaded = st.file_uploader("Фото", type=["jpg", "jpeg", "png", "webp", "bmp"])

    if uploaded is None:
        return

    try:
        with Image.open(BytesIO(uploaded.getvalue())) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            top3 = predict(image, session, metadata)
    except (UnidentifiedImageError, OSError):
        st.error("Не удалось прочитать изображение.")
        return

    left, right = st.columns(2)
    with left:
        st.image(image, caption=uploaded.name)
    with right:
        st.subheader(top3[0]["label"])
        st.write(f"Уверенность: {top3[0]['probability']:.1%}")
        st.write("**Top-3**")
        for item in top3:
            st.write(f"{item['label']} — {item['probability']:.1%}")


if __name__ == "__main__":
    main()
