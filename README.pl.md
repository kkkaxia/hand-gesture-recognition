<a id="readme-top"></a>

<p align="right"><a href="README.md">English</a> | <b>Polski</b></p>

<img src="docs/banner.png" alt="Rozpoznawanie gestów dłoni: 13 gestów na wideo, 88,3% poprawnych odpowiedzi u 13 nowych osób. Dłoń narysowana ze stawów w ramce z odpowiedzią throw right 0.78" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/hand-gesture-recognition/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/hand-gesture-recognition/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![Licencja: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# Rozpoznawanie gestów dłoni

Sieć ogląda krótkie nagranie i nazywa jeden z 13 gestów dłoni. U 13 osób, których nigdy nie widziała, ma rację w **88,3%** z 1101 przypadków.
Przedział 95%, liczony przez ponowne losowanie osób, to 83,4% do 92,6%. Podawanie zawsze najczęstszego gestu daje 24,1%.

<img src="docs/gestures.gif" alt="Ruch dłoni narysowanej z 21 punktów, obok trzy najbardziej prawdopodobne odpowiedzi sieci po każdej klatce. Machnięcie w lewo, powiększanie i podwójne otwarcie dłoni kończą się poprawną odpowiedzią. Podwójne kliknięcie dwoma palcami kończy się błędną: pojedyncze kliknięcie" width="100%">

Sieć ogląda wideo. Dłoń na animacji jest narysowana z punktów znalezionych przez MediaPipe, bo nagrania z ludźmi nie są publikowane.

[Wyniki](#wyniki) | [Gesty w lustrze](#machnięcie-w-lewo-w-lustrze) | [Znalezione błędy](#błędy-znalezione-przy-przepisywaniu) | [Uruchomienie](#uruchomienie) | [Struktura](#struktura)

<img src="docs/figures/gestures.png" alt="Trzynaście gestów narysowanych jako szkielet dłoni ze śladem palca wskazującego: wskazywanie, kliknięcia, machnięcia w cztery strony, otwarcie dłoni, powiększanie i pomniejszanie" width="100%">

## Wyniki

| Metoda | Poprawne odpowiedzi | Przedział 95% |
|---|---:|---:|
| **sieć wideo, jedno uruchomienie** | **88,3%** | **83,4% do 92,6%** |
| lekka sieć na 21 punktach dłoni, średnia z 5 uruchomień | 88,8% | 84,2% do 92,7% |
| średnia odpowiedzi tych dwóch sieci, po pierwszym uruchomieniu | 91,1% | 86,7% do 94,5% |
| zgadywanie na podstawie długości gestu | 27,6% | |
| najczęstszy gest | 24,1% | |
| publikacja: ResNet-50, C3D, ResNeXt-101 na wideo | 73,1%, 77,75%, 83,59% | |
| publikacja: ResNeXt-101 na wideo i przepływie optycznym | 86,32% | |

Przedział powstaje z ponownego losowania 13 osób, a nie pojedynczych gestów, bo gesty jednej osoby są do siebie podobne. Sieć wideo to 3D
ResNet-18. Uczyła się na 30 osobach, siedem innych posłużyło do wyboru epoki, a test został otwarty raz, po zapisaniu wszystkich ustawień.

[Opublikowane wyniki](https://gibranbenitez.github.io/IPN_Hand/Results) korzystają z tych samych oficjalnych list: 37 osób do uczenia oraz
tych samych 13 osób i 1101 gestów w teście. Dwa najlepsze, 83,59% i 86,32%, mieszczą się w podanym przedziale, a testy się różnią, więc
nie można powiedzieć, że wynik tutaj jest lepszy. W [publicznym kodzie autorów](https://github.com/GibranBenitez/IPN-hand) test bierze 32
kolejne klatki ze środka gestu, czyli około sekundy. Tutaj 32 klatki są rozłożone na cały gest, a 95% gestów testowych trwa dłużej niż 32
klatki. Tamten skrypt dotyczy sieci z przepływem optycznym, więc dla pozostałych wierszy nie jest to pewne. Sieci autorów zaczynały też od zbioru gestów Jester, a ta od Kinetics-400, zbioru
codziennych czynności.

Jeszcze przed testem zapadła decyzja, że średnia dwóch sieci nie będzie głównym wynikiem. Z czterema pozostałymi uruchomieniami sieci na
punktach dłoni wynosi od 90,3% do 91,5%.

<img src="docs/figures/people.png" alt="Dokładność dla każdej z 13 osób, po dwa punkty na osobę: sieć wideo od 73,8% do 96,5%, punkty dłoni od 67,9% do 99,1%" width="100%">

Lekka sieć ma 0,33 miliona parametrów zamiast 33,2 miliona. Odpowiada w mniej niż 1 ms, ale znalezienie dłoni na 32 klatkach zajmuje około
230 ms na procesorze Apple M5. Sieć wideo potrzebuje 42 ms na jego układzie graficznym. Różnica dokładności między nimi mieści się w granicach
przypadkowych wahań. Tabele dla każdego gestu i każdej osoby zawiera [`results/README.md`](results/README.md).

Test na nowych osobach ma znaczenie. Lekka sieć sprawdzana na nagraniach osób, które już widziała, miała 93,4%, a na nowych osobach 88,2%
(średnia z pięciu losowych podziałów 37 osób ze zbioru uczącego).

## Machnięcie w lewo w lustrze

Podczas uczenia każdy klip jest losowo zmieniany: przycięty, ze zmienionymi kolorami, odbity w lustrze. Pierwsza wersja miała tu dwa
błędy. Losowała zmiany od nowa dla każdej klatki, więc w jednym klipie około połowy klatek było odbitych. Zostawiała też etykietę, choć machnięcie w lewo
staje się w lustrze machnięciem w prawo. Żeby sprawdzić, ile to kosztuje, te same sieci uczyły się jeszcze raz z przywróconymi błędami.

<img src="docs/figures/mistakes.png" alt="Słupki dla trzech sposobów zmieniania klipów. Sieć wideo: 88,3%, 89,9% ze starą etykietą, 77,1% przy zmianach osobno dla każdej klatki. Punkty dłoni: 88,8%, 88,1%, 87,9%" width="100%">

- **Zmiany osobno dla każdej klatki**, ze starą etykietą jak w pierwszej wersji, kosztują sieć wideo 11,2 punktu (przedział 95% od 7,9 do
  14,1, po jednym uruchomieniu każdego wariantu). Obie sieci uczyły się przez 8 epok z zamrożonymi pierwszymi warstwami. Pierwsza wersja uczyła
  wszystkie warstwy przez 20 epok, więc 77,1% to nie jest jej dokładność, a koszt mógł być tam inny.
- **Sama zła etykieta** nie daje mierzalnej różnicy w sieci wideo: 1,6 punktu na korzyść błędu, czyli w granicach przypadkowych wahań
  (within noise), też po jednym uruchomieniu.
- Przy punktach dłoni, po pięć uruchomień każdego wariantu, zła etykieta kosztuje 5,8 punktu na machnięciach w bok (od 0,8 do 12,7). Na
  wszystkich gestach różnica jest w granicach przypadkowych wahań.

Zła etykieta kosztuje mniej, niż można się spodziewać, bo prawie wszyscy na nagraniach używają prawej ręki. Odbity klip pokazuje
lewą rękę, więc sieć uczona ze złą etykietą uczy się odwracać kierunek dla lewych rąk. Pokazuje to [notatnik](notebooks/tour.ipynb) na punktach
dłoni: jedynej leworęcznej osobie wśród siedmiu walidacyjnych taka sieć zamienia oba machnięcia.

## Błędy znalezione przy przepisywaniu

Koszt jest zmierzony na 1101 gestach testowych, a numeracja klatek na nagraniach 37 osób z listy do uczenia.

| Pierwsza wersja | Skutek | Teraz |
|---|---|---|
| losowe zmiany osobno dla każdej klatki | 77,1% zamiast 88,3%, po jednym uruchomieniu, obie liczby z nowego uczenia | jedno losowanie na klip |
| odbite machnięcie zachowuje etykietę | w granicach przypadkowych wahań na wideo, 5,8 punktu na machnięciach w bok przy punktach dłoni | lewo i prawo zamieniają się miejscami |
| najlepsza epoka wybrana na osobach testowych | wynik jest zbyt optymistyczny dla nowych osób | wybór na 7 osobach ze zbioru uczącego |
| lista liczy klatki od 1, a OpenCV od 0 | początek o klatkę za późno w 418 z 421 gestów z 20 nagrań | odejmowana jest jedynka |
| jeden sposób liczenia klatek dla wszystkich nagrań | 4 nagrania liczą inaczej: 65 z 84 gestów wyciętych o 44 lub 45 klatek za wcześnie | odczytany z listy każdego nagrania |
| obrazy normalizowane jak dla ImageNet | nie zmierzono | wartości z Kinetics-400 |
| klatka, której nie da się odczytać, trafia do `cvtColor` w złym typie | uczenie przerywa się przy wczytywaniu klipu | wszystkie klatki gestu są w jednym pliku, sprawdzanym przed uczeniem |

## Uruchomienie

```bash
git clone https://github.com/kkkaxia/hand-gesture-recognition.git
cd hand-gesture-recognition
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
python -m gestures report
```

Polecenie `report` liczy wszystkie powyższe liczby z zapisanych odpowiedzi i rysuje wykresy. `python -m gestures train-points` uczy lekką sieć na
punktach dłoni z folderu `data/`. Do obu nie trzeba nagrań.

Nagrań i wag wytrenowanej sieci nie ma w repozytorium. Do uczenia sieci wideo trzeba pobrać 5 GB nagrań ze strony
[IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) do folderu `data/videos/` i utworzyć drugie środowisko, bo MediaPipe
instaluje własne OpenCV:

```bash
python3 -m venv .venv-video && source .venv-video/bin/activate
pip install -e ".[video]"
python -m gestures prepare
python -m gestures train --run clip --seed 0    # około 50 minut na Apple M5, można przerwać i wznowić
python -m gestures live                         # kamera, niesprawdzone
```

Testy: `pytest`. Liczą wyniki od nowa z zapisanych odpowiedzi, a resztę sprawdzają na małych, sztucznych nagraniach.

## Struktura

```text
src/gestures/
  annotations.py   listy gestów, podział osób na uczenie, walidację i test
  prepare.py       klatki i punkty dłoni z nagrań
  clips.py         losowe zmiany klipu
  network.py       3D ResNet-18, splot 3D liczony jako splot 2D
  training.py      uczenie po jednej epoce, można je przerwać
  points.py        lekka sieć na punktach dłoni
  metrics.py       dokładność, przedziały losowane po osobach
  report.py        liczby, a page.py, figures.py i replay.py robią z nich tabele, wykresy i animację
  live.py          kamera
data/              listy gestów, punkty dłoni, źródło i licencja
results/           wszystkie odpowiedzi dla osób testowych, przebieg uczenia, podsumowanie
notebooks/         gesty w lustrze krok po kroku
tests/             sztuczne nagrania i tabele ze znanymi odpowiedziami
```

## Ograniczenia

- Sieć nie zna odpowiedzi „brak gestu”. Była sprawdzana na gestach wyciętych ręcznie, więc przy obrazie na żywo nazwałaby też ruchy, które nic nie znaczą.
- Tryb `live` nie był uruchamiany z kamerą.
- W 11 nagraniach, w tym w 8 testowych, lista gestów kończy się od 6 do 133 klatek przed końcem pliku, więc gesty mogą być wycięte w złym miejscu.
  Nagrania te zostają w głównym wyniku. Bez nich dokładność wynosi 90,8%. Reguła zapisana przed testem pomijała 6 z nich i daje 90,7%. Została
  poprawiona po teście, gdy okazało się, że w dwóch z tych nagrań sieć rozpoznaje tylko połowę gestów.
- 13 osób to mało. Wynik pojedynczej osoby waha się od 73,8% do 96,5%, a podany przedział obejmuje tylko tę część niepewności.
- Pierwsze warstwy sieci wideo są zamrożone, a uczenie trwało 8 epok. Dłuższe uczenie wszystkich warstw może dać więcej.

## O projekcie

Część pracy inżynierskiej na Politechnice Lubelskiej, jesień 2025: projekt w parze, aplikacja do sterowania dźwiękiem za pomocą gestów. Tutaj jest
tylko rozpoznawanie gestów. Pierwszą wersję można znaleźć w [historii repozytorium](https://github.com/kkkaxia/hand-gesture-recognition/commits/main), kod został
przepisany w grudniu 2026.

Dane: [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/), G. Benitez-Garcia, J. Olivares-Mercado, G. Sanchez-Perez, K. Yanai, ICPR 2020,
CC BY 4.0. Listy gestów i punkty dłoni w `data/` mają tę samą licencję, a licencja MIT obejmuje tylko kod. Szczegóły opisuje
 [`data/README.md`](data/README.md).

Kontakt: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">do góry</a>)</p>
