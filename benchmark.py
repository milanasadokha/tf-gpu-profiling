"""Uruchamia wszystkie warianty (osobne procesy) BEZ profilera i zbiera wyniki.

Wynik: results/summary.csv + results/summary.png. Profiler spowalnia kroki, więc
liczby przepustowości zbieramy w osobnych przebiegach niż profile do TensorBoarda.
"""
import argparse
import csv
import json
import subprocess
import sys

from common import VARIANTS

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=100)
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--variants", nargs="*", default=list(VARIANTS))
args = p.parse_args()

rows = []
for v in args.variants:
    out = f"results/{v}.json"
    print(f"\n=== {v} ===", flush=True)
    r = subprocess.run([sys.executable, "train.py", "--variant", v, "--steps", str(args.steps),
                        "--batch_size", str(args.batch_size), "--out", out])
    if r.returncode != 0:
        print(f"!! wariant {v} zakończył się błędem, pomijam")
        continue
    rows.append(json.load(open(out)))

if not rows:
    sys.exit("Brak wyników.")
base = rows[0]["images_per_sec"]
for r in rows:
    r["speedup_vs_first"] = round(r["images_per_sec"] / base, 2)

cols = ["variant", "step_ms", "images_per_sec", "speedup_vs_first", "gpu_util_mean",
        "gpu_mem_max_mb", "gpu_name", "tf_version"]
with open("results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = [r["variant"] for r in rows]
ax[0].bar(names, [r["images_per_sec"] for r in rows], color="#3b6fb6")
ax[0].set_title("Przepustowość treningu [obrazy/s]")
ax[1].bar(names, [r["gpu_util_mean"] or 0 for r in rows], color="#4aa36c")
ax[1].set_title("Średnie wykorzystanie GPU [%] (nvidia-smi)")
ax[1].set_ylim(0, 100)
for a in ax:
    a.tick_params(axis="x", rotation=30)
    for lbl in a.get_xticklabels():
        lbl.set_ha("right")
plt.tight_layout()
plt.savefig("results/summary.png", dpi=150)
print("\nZapisano results/summary.csv i results/summary.png")
for r in rows:
    print(r["variant"], r["images_per_sec"], "img/s", r["gpu_util_mean"], "% GPU")
