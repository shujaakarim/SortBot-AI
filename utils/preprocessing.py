"""Image preprocessing utilities for SortBot AI."""

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

IMAGE_SIZE = (224, 224)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocess a PIL image for MobileNetV2 inference.

    Applies EXIF orientation correction, converts to RGB, resizes to 224x224,
    adds a batch dimension, and applies MobileNetV2 preprocessing.

    Args:
        image: Input PIL Image.

    Returns:
        Preprocessed numpy array of shape (1, 224, 224, 3).
    """
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
