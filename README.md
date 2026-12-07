# Profilowanie modeli TensorFlow na GPU — demo MobileNetV2

Projekt zaliczeniowy z przedmiotu *Przetwarzanie danych z wykorzystaniem GPU*.
Pokazuje pełny cykl optymalizacji: **pomiar (TF Profiler) → hipoteza → poprawka → ponowny pomiar**
na treningu MobileNetV2 (CIFAR-10 skalowany do 224×224).

## Szybki start (Google Colab, zalecane)
1. Otwórz `notebooks/demo_colab.ipynb` w Colabie (Plik → Otwórz notatnik → GitHub).
2. Środowisko wykonawcze → GPU (T4).
3. W komórce 1 wpisz swój login GitHub w adresie `git clone` i uruchamiaj komórki po kolei.

## Uruchomienie lokalnie (karta NVIDIA + CUDA + CUPTI)
```bash
pip install -r requirements.txt
python train.py --variant baseline --profile --logdir logs/baseline
tensorboard --logdir logs      # zakładka Profile
```
> Natywny Windows nie wspiera GPU w nowych TF — użyj WSL2 lub Colaba.
> CIFAR-10 jest pobierany z Hugging Face (`datasets`); gdy to się nie uda, `keras.datasets` (serwer toronto.edu bywa bardzo wolny). `CIFAR_SOURCE=keras` wymusza starą ścieżkę.
> Test bez internetu: `SYNTHETIC_DATA=1` podstawia losowe dane zamiast CIFAR-10.

## Warianty (`common.py`)
| Wariant | Co się zmienia |
|---|---|
| `baseline` | augmentacja i resize na CPU, `num_parallel_calls=1`, brak `prefetch` |
| `tfdata_opt` | `AUTOTUNE` + `prefetch` |
| `gpu_preproc` | resize/flip/normalizacja jako warstwy modelu (na GPU), `cache` surowych danych |
| `gpu_preproc_amp` | + `mixed_float16` |
| `gpu_preproc_amp_xla` | + XLA (`jit_compile=True`) |

## Pliki
- `train.py` — trening + opcjonalny profil (`--profile`) + pomiar img/s i wykorzystania GPU
- `custom_loop_profiling.py` — własna pętla, `tf.profiler.experimental.start/stop` i `Trace`
- `benchmark.py` — wszystkie warianty po kolei → `results/summary.csv`, `results/summary.png`
- `gpu_monitor.py` — sampler `nvidia-smi` w tle (wkład własny)
- `docs/` — scenariusz demo, lista pytań QA, miejsce na zrzuty ekranu
- `results/` — wyniki z Twojego przebiegu (uzupełnij po uruchomieniu)

## Jak czytać profil
1. **Overview page** — czy trening jest *input-bound*? ile % kroku to realna praca urządzenia?
2. **Input pipeline analyzer** — czas czytania i przetwarzania danych na hoście.
3. **Trace viewer** — przerwy między krokami na osi GPU = GPU czeka.
4. **GPU kernel stats** — czy kernele korzystają z Tensor Cores?

## Wyniki
Uzupełnij po uruchomieniu na Colabie: wklej `results/summary.csv` i zrzuty z TensorBoarda do `docs/screenshots/`.

## Źródła
- https://www.tensorflow.org/guide/profiler
- https://www.tensorflow.org/guide/gpu_performance_analysis
- Sandler i in., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, 2018
