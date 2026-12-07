"""Trening MobileNetV2 na CIFAR-10 (skalowanym do 224x224) z opcjonalnym TF Profilerem.

Przykłady:
  python train.py --variant baseline --profile --logdir logs/baseline
  python train.py --variant gpu_preproc_amp_xla --out results/gpu_preproc_amp_xla.json
"""
import argparse
import json
import os
import time

import tensorflow as tf

from common import (VARIANTS, build_dataset, build_model, compile_model, load_cifar,
                    set_precision)
from gpu_monitor import GpuSampler


class Throughput(tf.keras.callbacks.Callback):
    """Mierzy czas po kroku rozgrzewkowym (pierwsze kroki = tracing/XLA/cuDNN autotune)."""

    def __init__(self, warmup):
        super().__init__()
        self.warmup, self.t_start, self.t_end, self.n = warmup, None, None, 0

    def on_train_batch_end(self, batch, logs=None):
        self.n = batch + 1
        if batch + 1 == self.warmup:
            self.t_start = time.time()

    def on_train_end(self, logs=None):
        self.t_end = time.time()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, default="baseline")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps", type=int, default=100, help="liczba kroków treningu")
    p.add_argument("--warmup", type=int, default=10, help="kroki pomijane w pomiarze")
    p.add_argument("--num_samples", type=int, default=10000)
    p.add_argument("--profile", action="store_true", help="włącz TF Profiler (TensorBoard callback)")
    p.add_argument("--profile_steps", default="20,30", help="zakres kroków profilowanych, np. 20,30")
    p.add_argument("--logdir", default=None)
    p.add_argument("--out", default=None, help="plik JSON z wynikami")
    args = p.parse_args()

    cfg = VARIANTS[args.variant]
    tf.keras.utils.set_random_seed(0)
    set_precision(cfg)

    x, y = load_cifar(args.num_samples)
    ds = build_dataset(x, y, cfg, args.batch_size)
    model = build_model(cfg)
    compile_model(model, cfg)

    callbacks, timer = [], Throughput(args.warmup)
    callbacks.append(timer)
    if args.profile:
        logdir = args.logdir or os.path.join("logs", args.variant)
        a, b = (int(v) for v in args.profile_steps.split(","))
        # Wskazówka z dokumentacji: pomijamy pierwsze kroki i profilujemy ~10 kroków.
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=logdir, profile_batch=(a, b)))

    sampler = GpuSampler()
    sampler.start()
    model.fit(ds, steps_per_epoch=args.steps, epochs=1, callbacks=callbacks, verbose=2)
    sampler.stop()

    timed_steps = args.steps - args.warmup
    elapsed = timer.t_end - timer.t_start
    res = {
        "variant": args.variant,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "profiled": args.profile,
        "step_ms": round(1000 * elapsed / timed_steps, 2),
        "images_per_sec": round(timed_steps * args.batch_size / elapsed, 1),
        "gpu_name": sampler.gpu_name,
        "tf_version": tf.__version__,
        "gpus_visible": len(tf.config.list_physical_devices("GPU")),
        **sampler.summary(since=timer.t_start),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
