# Scenariusz demo (ok. 5,5 min) i nagrania awaryjnego (max 3 min)

## Przed prezentacją (obowiązkowo)
- Colab: GPU włączone, komórki 0–1 już wykonane (instalacja, klon repo), CIFAR-10 pobrany.
- Zrób próbny przebieg całości i **zrób zrzuty ekranu** do `docs/screenshots/`.
- Ustaw `--steps 60` (jedno uruchomienie ≈ pół minuty–minuta); wyniki benchmarku miej gotowe z wcześniejszego przebiegu.
- Karta może się zmienić między sesjami Colaba (T4/L4...), więc zapisz `gpu_name` w wynikach.

## Przebieg na żywo
1. (0:30) Pokaż `!nvidia-smi` i kod `build_dataset` w wariancie `baseline`: „celowo wolny pipeline".
2. (1:00) Uruchom profil baseline (komórka 2). Podczas treningu opowiedz, co mierzymy.
3. (1:30) TensorBoard → Profile → Overview page (input-bound?), Input pipeline analyzer, Trace viewer (przerwy).
4. (1:00) Uruchom `gpu_preproc_amp` z profilem, odśwież TensorBoard, porównaj Trace viewer.
5. (1:00) GPU kernel stats (Tensor Cores) + tabela benchmarku z `results/summary.png`.
6. (0:30) Wniosek: co było wąskim gardłem, co dało największy zysk.

## Nagranie awaryjne (max 3 min) — plan
0:00–0:20 cel i kod · 0:20–1:20 profil baseline w TensorBoardzie · 1:20–2:20 profil po poprawkach · 2:20–3:00 tabela wyników.
Zapisz jako `docs/demo_backup.mp4` (lub dodaj link, jeśli plik jest za duży dla GitHuba).

## Plan B na żywo
Jeśli Colab nie da GPU: pokaż gotowe zrzuty i nagranie, a kod uruchom na CPU z `SYNTHETIC_DATA=1` (bez GPU nie ma profilu GPU — powiedz to wprost).
