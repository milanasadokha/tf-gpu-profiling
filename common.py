"""Wspólny kod: konfiguracje wariantów, dane CIFAR-10, pipeline tf.data, model MobileNetV2."""
import os

import numpy as np
import tensorflow as tf

IMG_SIZE = 224
NUM_CLASSES = 10

# Każdy wariant to jedna "iteracja" cyklu: pomiar -> hipoteza -> poprawka -> pomiar.
VARIANTS = {
    # Celowo nieoptymalny: ciężka augmentacja na CPU, 1 wątek, brak prefetch.
    "baseline": dict(preproc="cpu", parallel=False, prefetch=False, mixed=False, xla=False),
    # Klasyczna poprawka tf.data: równoległe map() + prefetch.
    "tfdata_opt": dict(preproc="cpu", parallel=True, prefetch=True, mixed=False, xla=False),
    # Resize i augmentacja przeniesione na GPU (warstwy w modelu), surowe dane w cache.
    "gpu_preproc": dict(preproc="gpu", parallel=True, prefetch=True, mixed=False, xla=False),
    # + mixed precision (fp16) -> kernele mogą używać Tensor Cores.
    "gpu_preproc_amp": dict(preproc="gpu", parallel=True, prefetch=True, mixed=True, xla=False),
    # + XLA (jit_compile) -> fuzja kerneli.
    "gpu_preproc_amp_xla": dict(preproc="gpu", parallel=True, prefetch=True, mixed=True, xla=True),
}


def _load_hf(num_samples):
    """CIFAR-10 z Hugging Face (szybki CDN); serwer toronto.edu bywa bardzo wolny."""
    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10", split=f"train[:{num_samples}]")
    x = np.stack([np.asarray(im.convert("RGB")) for im in ds["img"]]).astype("uint8")
    y = np.asarray(ds["label"], dtype="int32")
    return x, y


def load_cifar(num_samples):
    if os.environ.get("SYNTHETIC_DATA") == "1":  # tylko do testów bez internetu
        rng = np.random.default_rng(0)
        return (rng.integers(0, 256, (num_samples, 32, 32, 3), dtype=np.uint8),
                rng.integers(0, NUM_CLASSES, num_samples).astype("int32"))
    if os.environ.get("CIFAR_SOURCE", "hf") == "hf":
        try:
            return _load_hf(num_samples)
        except Exception as e:  # brak pakietu datasets / brak sieci -> stara ścieżka
            print(f"[common] Hugging Face niedostępny ({type(e).__name__}), używam keras.datasets")
    (x, y), _ = tf.keras.datasets.cifar10.load_data()
    return x[:num_samples], y[:num_samples].astype("int32")


def cpu_preprocess(image, label):
    """Ciężka obróbka na CPU: resize 32->224 (bicubic) + augmentacje + normalizacja."""
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE), method="bicubic")
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2 * 255)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = image / 127.5 - 1.0
    return image, label


def build_dataset(x, y, cfg, batch_size):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if cfg["preproc"] == "cpu":
        ds = ds.shuffle(len(x))
        ds = ds.map(cpu_preprocess,
                    num_parallel_calls=tf.data.AUTOTUNE if cfg["parallel"] else 1)
        ds = ds.batch(batch_size)
    else:
        # Dane 32x32 uint8 są małe -> cache w RAM; reszta dzieje się w modelu na GPU.
        ds = ds.cache().shuffle(len(x)).batch(batch_size)
    ds = ds.repeat()
    if cfg["prefetch"]:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(cfg):
    keras = tf.keras
    layers = keras.layers
    if cfg["preproc"] == "gpu":
        inputs = keras.Input((32, 32, 3), dtype="uint8")
        h = layers.Resizing(IMG_SIZE, IMG_SIZE, interpolation="bilinear")(inputs)
        h = layers.RandomFlip("horizontal")(h)
        h = layers.Rescaling(1 / 127.5, offset=-1.0)(h)
    else:
        inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
        h = inputs
    backbone = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    h = backbone(h)
    h = layers.GlobalAveragePooling2D()(h)
    # Wyjście zawsze w float32 (dobra praktyka przy mixed precision).
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(h)
    return keras.Model(inputs, outputs, name="mobilenetv2_cifar10")


def set_precision(cfg):
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if cfg["mixed"] else "float32")


def compile_model(model, cfg):
    # Brak metryk celowo: mniej pracy na hoście między krokami.
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  jit_compile=cfg["xla"])
