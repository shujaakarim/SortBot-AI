"""Model loading, prediction, and recycling recommendation utilities for SortBot AI."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import tensorflow as tf

from utils.preprocessing import preprocess_image

RECYCLING_BINS: Dict[str, str] = {
    "Cardboard": "Cardboard Recycling Bin",
    "Glass": "Glass Recycling Bin",
    "Metal": "Metal Recycling Bin",
    "Plastic": "Plastic Recycling Bin",
}

CONFIDENCE_THRESHOLD = 60.0


def load_class_names(config_path: Path) -> List[str]:
    """Load ordered class names from JSON configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "class_names" in data:
        return [str(name) for name in data["class_names"]]
    if isinstance(data, list):
        return [str(name) for name in data]
    raise ValueError(f"Invalid class names format in {config_path}")


def load_sortbot_model(model_path: Path) -> tf.keras.Model:
    """Load the saved Keras MobileNetV2 model."""
    return tf.keras.models.load_model(model_path)


def get_recycling_bin(category: str) -> str:
    """Map a predicted waste category to its recommended recycling bin."""
    normalized = category.strip().title()
    return RECYCLING_BINS.get(normalized, f"{normalized} Recycling Bin")


def predict_waste(
    model: tf.keras.Model,
    image: Image.Image,
    class_names: List[str],
) -> Tuple[str, float, str, Dict[str, float]]:
    """
    Classify a waste image and return category, confidence (%), bin, and all probabilities.

    Args:
        model: Loaded Keras model.
        image: Input PIL Image.
        class_names: Ordered list of class names matching model output indices.

    Returns:
        Tuple of (predicted_category, confidence_percent, recommended_bin, class_probabilities).
    """
    processed = preprocess_image(image)
    predictions = model.predict(processed, verbose=0)[0]

    predicted_idx = int(np.argmax(predictions))
    raw_label = class_names[predicted_idx]
    predicted_category = raw_label.strip().title()
    confidence_percent = float(predictions[predicted_idx]) * 100.0
    recommended_bin = get_recycling_bin(predicted_category)

    class_probabilities = {
        name.strip().title(): float(prob) * 100.0
        for name, prob in zip(class_names, predictions)
    }

    return predicted_category, confidence_percent, recommended_bin, class_probabilities
