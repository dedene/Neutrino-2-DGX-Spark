# Wat kost de prefill buiten de matrixproducten?

Powered by Neutrino, Fermion Research

Op 26 december 2026 vergeleken we twee meetmethodes op één GB10.
We gebruikten de kernels van r68 met 28.920 synthetische tokens vanaf
positie nul, blokken van 4.096, FP16-cache en geen draft. De proef
begint na het laden en opwarmen. Ze meet de engine zonder HTTP,
tokenisatie of een eerder opgeslagen voorvoegsel.

De belangrijkste vaststelling voor de tensorstand is dat **118,31 µs
per token** buiten de vier groepen matrixproducten valt. In de
[eerdere schatting](prefill.md#grenzen-bij-deze-lengte) rekenden we
met 81,83 µs. Toen vervingen we hele stappen door hun rekenpiek.
Zo verdween ook het werk van andere kernels in die stappen, onder
meer bij het samenvoegen van attention en bij de activatie van de experts.

## Twee onafhankelijke tijdmetingen

In proef r74 registreert [de timer](../tools/kernel_timer.h) twee
CUDA-events per aanroep op dezelfde stream. Pas na elk invoerblok
leest hij de tijden uit. Ter controle maten we vóór en na de twee
metingen dezelfde invoer zonder extra events.

In proef r78 registreert Nsight Systems de GPU-tijden tussen
`cuProfilerStart` en `cuProfilerStop`. De [controle van de trace](../tools/cuda_trace.py)
gebruikt de namen, tijden en aantallen van de kernels. Ze leest geen
modeluitvoer. Voor beide methodes kloppen de aantallen per functie
over alle 44 functies. Het gaat om 70.375 aanroepen voor exact en
35.239 voor tensor. Alle tijden in deze tabel zijn µs per invoertoken.

| Stand en methode | Q, K, V en O | Attention | Gate en up | Down | Overige tijd | Totaal |
|---|---:|---:|---:|---:|---:|---:|
| Exact, events 1 | 184,12 | 233,31 | 54,57 | 44,51 | 127,85 | 644,37 |
| Exact, events 2 | 187,34 | 233,70 | 55,02 | 43,53 | 130,35 | 649,95 |
| Exact, Nsight | 185,62 | 231,26 | 54,52 | 42,80 | 126,51 | 640,72 |
| Tensor, events 1 | 94,39 | 70,42 | 55,31 | 43,41 | 117,29 | 380,81 |
| Tensor, events 2 | 94,99 | 70,63 | 55,68 | 45,45 | 118,17 | 384,92 |
| Tensor, Nsight | 93,46 | 70,74 | 55,29 | 42,99 | 118,31 | 380,79 |

Zonder extra events maten we 643,52 en 650,03 µs voor exact en
378,62 en 379,82 µs voor tensor. De overige tijd omvat ook alles
tussen de kernels. Bij Nsight bedroeg dat deel 10,33 en 8,68 µs.
Zelfs als we alle tussenpozen konden wegnemen, zou de tensorstand
daarmee maar 2,3 % meer tokens per seconde verwerken.

De grootste kostenpost in de exacte stand is de volledige attention
vanaf positie 2.048 (135,7 µs). Daarna volgen de projectie van de
query, de poort en de relatieve positie (102,5 µs) en de attention met
een verschuivend venster (91,2 µs). In de tensorstand zijn de eerste
expertprojectie (55,3 µs), de globale attention (44,4 µs) en de
tweede expertprojectie (43,0 µs) het duurst.

## Een optimistisch scenario voor r68

De [berekening](../tools/kernel_budget.py) houdt de overige gemeten
tijd vast. Ze telt de werkelijk gekozen experts en de opvulling van
de tegels mee. Bij de eerste expertprojectie was 95,27 % van de rijen
gevuld. Bij de tweede was dat 86,26 % voor exact en 86,25 % voor
tensor. De eerste groepeert de tokens per blok van 4.096. De tweede
werkt in stukken van 1.024 om minder tussenresultaten tegelijk in
het geheugen te houden.

We rekenen voor elk van de twee expertprojecties afzonderlijk.
We rekenen op één lezing van de geselecteerde gewichten per groep
met 228,13 GB/s. Voor de invoer en de uitvoer rekenen we telkens één
overdracht met 213,91 GB/s. Binnen elke projectie nemen we de grootste
van de tijd voor dat verkeer en de tijd voor de opgevulde producten
op de gemeten rekenpiek. De eerste projectie vraagt dan ongeveer
18,14 µs aan rekenwerk en 12,58 µs aan verkeer. Bij de tweede vraagt
het verkeer meer tijd (24,73 µs) dan het rekenwerk (10,02 µs).

| Scenario met de overige tijd uit Nsight | Exact | Tensor |
|---|---:|---:|
| Overige tijd | 126,51 µs | 118,31 µs |
| Inclusief opgevulde producten op pieksnelheid | 313,49 µs | 231,07 µs |
| Ook met het geraamde verkeer van de experts | 328,20 µs | 245,78 µs |
| Omgerekend naar invoertokens per seconde | 3.047 | 4.069 |
| Zelfde berekening met de twee eventmetingen | 3.012–3.034 | 4.071–4.086 |

De bereiken geven de twee metingen weer. We hebben geen DRAM-tellers
uitgelezen. Hergebruik in de cache, het uitpakken van gewichten,
synchronisatie en de softmax beïnvloeden de tijd binnen de kernels.
We veronderstellen bovendien dat het overige werk onveranderd blijft
en de vier groepen elkaar opvolgen. Een andere indeling kan die
aannames veranderen. Deze getallen zijn dus geen hard plafond.
De [API-metingen](speed.md#vijf-snelheidsproeven-met-r68)
omvatten wel de tijd vanaf de aanvraag tot het eerste token.

## Herhalen

Bouw de meetprogramma’s met `N2_PROBES=1` zoals in de [README](../README.md).
De metingen hierboven zijn reproduceerbaar met commit `5d8421e`.
Gebruik de daar ingestelde paden voor `bin` en `weights`. De twee
metingen gebruiken dezelfde pseudo-willekeurige invoer (seed 4811).
De opdracht maakt een privéwerkmap buiten het recept. Gebruik een
vrije GPU en meet de standen na elkaar.

```sh
work=$(mktemp -d)
export N2_MMA=32 N2_GROUP=8 N2_TC_MIN=1024
for mode in exact tensor; do
    export N2_PREFILL="$mode"
    python3 -B tools/expert_usage.py "$weights" "$bin" \
        --mode "$mode" --case 28920,4096 > "$work/$mode.json"
    "$bin/measure_prefill" "$weights" 28920 4096 2 > "$work/$mode.log"
    python3 -B tools/kernel_budget.py "$weights" --usage "$work/$mode.json" \
        < "$work/$mode.log"
done
```

Met Nsight Systems kan dezelfde controle voor de CUDA-trace.
De opname is beperkt tot dit meetprogramma.

```sh
for mode in exact tensor; do
    env -i HOME="$HOME" LANG=C PATH="$PATH" N2_MMA=32 N2_GROUP=8 \
        N2_TC_MIN=1024 N2_PREFILL="$mode" nsys profile \
        --trace=cuda --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --export=sqlite --output="$work/$mode" \
        "$bin/measure_prefill" "$weights" 28920 4096 3 \
        > "$work/$mode.trace" 2>&1
    python3 -B tools/cuda_trace.py "$work/$mode.sqlite" "$work/$mode.trace" |
        python3 -B tools/kernel_budget.py "$weights" --usage "$work/$mode.json"
done
```
