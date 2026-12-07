"""Własna pętla treningowa + tf.profiler.experimental (start/stop + Trace).

To jest przykład z dokumentacji TF rozszerzony o dane i model z tego projektu.
Zwróć uwagę: iterator datasetu jest WEWNĄTRZ kontekstu Trace, bo tylko wtedy
Input pipeline analyzer poprawnie liczy czas pobierania danych.
"""
import argparse

import tensorflow as tf

from common import VARIANTS, build_dataset, build_model, load_cifar, set_precision

p = argparse.ArgumentParser()
p.add_argument("--variant", choices=[k for k, v in VARIANTS.items() if not v["mixed"]],
               default="baseline")
p.add_argument("--steps", type=int, default=40)
p.add_argument("--logdir", default="logs/custom_loop")
p.add_argument("--batch_size", type=int, default=64)
args = p.parse_args()

cfg = VARIANTS[args.variant]
set_precision(cfg)
x, y = load_cifar(10000)
it = iter(build_dataset(x, y, cfg, args.batch_size))
model = build_model(cfg)
opt = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()


@tf.function(jit_compile=cfg["xla"])
def train_step(images, labels):
    with tf.GradientTape() as tape:
        loss = loss_fn(labels, model(images, training=True))
    grads = tape.gradient(loss, model.trainable_variables)
    opt.apply_gradients(zip(grads, model.trainable_variables))
    return loss


START, STOP = 10, 20  # pomijamy pierwsze kroki (inicjalizacja), profilujemy 10 kroków
for step in range(max(args.steps, STOP + 1)):
    if step == START:
        tf.profiler.experimental.start(args.logdir)
    with tf.profiler.experimental.Trace("train", step_num=step, _r=1):
        images, labels = next(it)
        loss = train_step(images, labels)
    if step == STOP:
        tf.profiler.experimental.stop()
print("Gotowe. Zobacz:  tensorboard --logdir", args.logdir)
