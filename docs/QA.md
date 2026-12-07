# Przygotowanie do pytań (QA)

1. **Czym różni się `tf.profiler.experimental.start/stop` od callbacku TensorBoard?** — Callback profiluje wskazane batche w `model.fit`; start/stop działa w dowolnym kodzie (np. własna pętla). Oba zapisują ten sam format do TensorBoarda.
2. **Dlaczego pomijamy pierwsze kroki?** — Pierwsze kroki zawierają tracing `tf.function`, autotuning cuDNN i kompilację XLA; zaburzają obraz stanu ustalonego. Dokumentacja radzi też profilować maks. ok. 10 kroków naraz.
3. **Skąd wiesz, że trening jest input-bound?** — Overview page to flaguje, Input pipeline analyzer pokazuje czas po stronie hosta, a w Trace viewer widać przerwy między krokami na GPU. Dodatkowo test z danymi syntetycznymi: jeśli prędkość wyraźnie rośnie, to pipeline był wąskim gardłem.
4. **Co to jest CUPTI i po co?** — Interfejs NVIDIA do zbierania zdarzeń GPU (kernele, kopiowanie); profiler TF go używa do danych o urządzeniu.
5. **Czemu `nvidia-smi` pokazuje wysokie użycie, a trening jest wolny?** — „Utilization" mówi tylko, że jakiś kernel działał w próbce czasu, a nie jak efektywnie; dlatego patrzymy też na kernel stats i Tensor Cores.
6. **Czemu mixed precision pomaga?** — fp16 pozwala użyć Tensor Cores (na GPU od Volty wzwyż) i zmniejsza ruch pamięci; wymaga loss scalingu i wyjścia w fp32.
7. **Kiedy XLA nie pomaga?** — Przy zmiennych kształtach wejścia (rekompilacje) i gdy wąskie gardło jest gdzie indziej (np. wejście danych).
8. **Dlaczego MobileNetV2 słabo wykorzystuje GPU?** — Sieć jest lekka i używa konwolucji depthwise, które są bardziej ograniczone przepustowością pamięci i liczbą małych kerneli niż mocą obliczeniową — sprawdź to w kernel stats na swoim przebiegu.
9. **Czy profilowanie zmienia wyniki?** — Tak, profiler dodaje narzut, dlatego przepustowość mierzymy w osobnych przebiegach (`benchmark.py`), a profile służą do diagnozy.
10. **Dlaczego Colab, a nie Windows?** — TF 2.10 był ostatnim wydaniem z GPU na natywnym Windowsie; nowsze wymagają WSL2 lub Linuksa.
11. **Co dalej / ograniczenia?** — Jedna karta, mały zbiór, losowe wagi (bez pretrainingu); można dodać multi-GPU (`MirroredStrategy`) i porównanie z Nsight Systems.
12. **Czym jest `Trace` w własnej pętli?** — Oznacza granice kroku, żeby narzędzia (Overview, Input pipeline analyzer) wiedziały, co jest krokiem.
