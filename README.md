# Neutrino-2 op één DGX Spark

Powered by Neutrino, Fermion Research

[English setup and results](docs/quickstart.md) · [Fermion en dit recept](docs/fermion.md) · [Snelheid](#vijf-snelheidsproeven-met-r86) · [Nederlandse proeven](docs/nederlands.md) · [Denkfase begrenzen](docs/herstel.md)

[Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) draait op de
GB10 met Linux ARM64 en CUDA 13. We pasten de CUDA-engine van Jan Bures
aan voor vier gelijktijdige gesprekken. Elk gesprek heeft een eigen
FP16-cache voor 131.072 tokens. Ze delen de gewichten. Dit recept is
bedoeld voor lokale evaluatie.

Met het [tensorprofiel en draft v4](tensor-draft.env) verwerkt de Spark
ongeveer 29.000 nieuwe invoertokens in **10,70 seconden** (2.702 tokens/s).
De [exacte stand](#vijf-snelheidsproeven-met-r86) heeft daar 18,37 seconden
voor nodig (1.573 tokens/s). Beide cijfers komen van r86.

Op [dezelfde drie lange codevragen op dezelfde Spark](docs/fermion.md)
gaf Fermion 0.3.42 het eerste fragment eerder dan onze build r89
(9,79 tegenover 10,77 s). Dat fragment hoorde nog bij de denkfase.
**De eerste leesbare tekst kwam bij ons na 21,92 s en bij Fermion
na 33,80 s.** Dat zijn medianen. We hebben de programma’s die het
model schreef niet op juistheid beoordeeld.

Bij [524 Nederlandse instructievragen](docs/herstel.md) kregen we
met een grens voor de denkfase en maximaal één nieuwe poging bij
zichtbare herhaling **409 juiste, voltooide antwoorden**. Zonder
ingreep waren dat er 348. Dit is een aparte proef voor gewone tekst.
De server schakelt de ingreep alleen op verzoek in. De client beslist
of hij de vraag opnieuw stelt.

Bij [codevragen met ongeveer 29.000 nieuwe invoertokens](docs/context.md#genereren-na-nieuwe-invoer-en-bij-herhaling)
genereerde het model **77,7 tokens/s** voor één gesprek en **97,9
tokens/s** voor vier gesprekken samen. In drie reeksen van vijftien
uiteenlopende aanvragen, meestal met korte invoer, lag de gewogen
generatiesnelheid tussen 124,1 en 130,8 tokens/s.

We gebruiken de tensorstand voor de benchmarks. De gewichten blijven
dezelfde, maar de andere afronding kan de antwoorden en tooloproepen
beïnvloeden. De [kantoortest](docs/tensor.md) vergelijkt de resultaten
van twee versies. Geef het model geen zelfstandig verzendrecht. In de
[Nederlandse mailboxproef](docs/nederlands.md#nederlands-in-een-gedeelde-mailbox)
verstuurde het in drie van de 115 fictieve scenario’s telkens een
bericht zonder toestemming.

## Starten

Voer de opdrachten uit in de receptmap op een vrije Spark met Docker Compose
en de NVIDIA Container Toolkit. Voor de controles heb je **Python 3.10 of
hoger** nodig. We testten de scripts met Python 3.10 tot en met 3.14.
Controleer eerst of er geen benchmark loopt en de gekozen poort vrij is.
De download controleert de SHA-256 van elk bestand en bewaart de gewichten
buiten de repository in `~/.cache/neutrino-2`.

```sh
docker compose --env-file tensor-draft.env config --quiet
docker compose --env-file tensor-draft.env up -d --build --wait
curl -fsS http://127.0.0.1:8888/health
python3 -B tools/check.py --parallel 4 --needle 8192
docker compose --env-file tensor-draft.env stop neutrino
```

Het profiel bouwt r89 met dezelfde instellingen voor het model als bij de
snelheidsproef en de kwaliteitsmetingen op r86. In r87 voegden we
[een grens voor de denkfase](docs/herstel.md) toe. Die staat standaard
uit. In r88 veranderden we [wanneer de engine een eerder verwerkte
invoer mag hergebruiken](#controle-van-de-uitvoer). Sinds r89 zoekt hij
eerst het vrije slot waarmee hij het meeste rekenwerk kan uitsparen.
Variabelen die al in je shell staan hebben voorrang.
Controleer bij twijfel het resultaat van
`docker compose --env-file tensor-draft.env config`.

Zonder profiel of andere instellingen kiest Compose `N2_PREFILL=exact`.
Kies die stand om de oorspronkelijke rekenvolgorde van de GB10-engine
te behouden. In de [eerste vergelijking van de twee rekenwijzen](docs/baseline.md#van-r7-tot-r24)
veranderde bij 28.905 invoertokens in 8,1 % van de laagbezoeken de
keuze van de acht experts. Bij dezelfde vaste voortzetting bleef het
waarschijnlijkste token op alle 33 gecontroleerde posities gelijk.

De OpenAI-compatibele API luistert enkel op `127.0.0.1`. Gebruik
`http://127.0.0.1:8888/v1` met modelnaam `neutrino-2`. De server ondersteunt
chat, streaming, gebruiksstatistieken en tooloproepen. De controles gebruiken
een fictieve agenda. De engine voert zelf geen tools uit.

- `PARALLEL=1` tot `4` kiest het aantal gesprekken. `CONTEXT` geldt per gesprek.
- `ENABLE_THINKING=on` en `REASONING_EFFORT=medium` zijn de standaard.
  Een aanvraag kan via `reasoning_effort` of `chat_template_kwargs` zelf
  kiezen. Controleer bij toolgebruik expliciet of de gewenste modus werkt.
- Voor gewone tekstvragen op `medium` kan je in de aanvraag
  `"n2_recovery": "budget"` of `"n2_recovery": "cycle"` zetten.
  Beide begrenzen de denkfase en houden het interne kanaal achter.
  De tweede optie herkent ook een deel van de herhalingen vóór de grens.
  [Test de drie standen met zestien Nederlandse vragen](docs/herstel-testen.md#zelf-testen-zonder-archief)
  of lees [de beperkingen en de meetmethode](docs/herstel.md#de-twee-opties-vanaf-r87).
- `SPEC=none` schakelt de draft uit. Bij `SPEC=draft` stelt de kleine kop
  van Fermion tokens voor. Het hoofdmodel controleert elk voorstel.
  `DRAFT_CONF` bepaalt wanneer de draft ophoudt voorstellen te doen.
  Het hoofdmodel beslist welke tokens het behoudt.
- `PREFILL_CHUNK=4096` bepaalt het aantal invoertokens per blok.
  `N2_PREFILL=exact` houdt de rekenvolgorde van de referentie aan.
  `N2_GROUP=8` laat acht opeenvolgende query’s dezelfde sleutels en waarden
  lezen. In de lokale lagen worden dat er zestien vanaf 64 invoertokens
  per blok. In de globale lagen gebeurt dat vanaf 2.048 tokens in de
  cache bij meer dan 32 invoertokens per blok. Met `0` gebruikt dit pad
  de oorspronkelijke FP16-kernel.
- `N2_PREFILL=tensor` is de benchmarkstand. Vanaf `N2_TC_MIN=1024` invoertokens
  gebruikt de engine voor grote blokken ook de Tensor Cores voor attention en
  een deel van de dichte projecties. De afronding verandert en het model kan
  een ander antwoord geven. De opgeslagen gewichten blijven gelijk.
- `N2_MMA=32` gebruikt de Tensor Cores voor groepen van 32 toewijzingen
  per expert. Bij meer dan 1.024 invoertokens per blok verwerkt de
  eerste projectie er 40 tegelijk en de tweede nog steeds 32. Met
  `16` verwerken beide projecties er 16 tegelijk. Bij `0` gebruikt de
  engine de oorspronkelijke DP4A-instructies.
- `N2_BATCH=1` laat verschillende gesprekken samen een stap van het hoofdmodel
  uitvoeren. `N2_WAIT_US` begrenst de wachttijd in microseconden voor andere
  gesprekken die ook al tokens genereren. Bij één gesprek vervalt die wachttijd.
  `N2_PACK_DRAFT=1` laat ook de draft de voorstellen voor die gesprekken
  samen berekenen. De cache en de acceptatie blijven per gesprek gescheiden.
- In [.env.example](.env.example) staan de instellingen. Hou dezelfde
  omgevingsvariabelen aan bij het starten en controleren van een andere poort.

## Engine en licentie

We compileren de [onafhankelijke CUDA-engine van Jan Bures](https://github.com/jan-bures/neutrino2-pascal/tree/9b2de976480a5f4feae3499ff2af390f2bf6d5c9)
voor `sm_121`. [Dockerfile](Dockerfile) en [tools/build.sh](tools/build.sh)
leggen de broncode, het basisimage en de compilerinstellingen vast. De
aanpassingen voor GB10 staan in [patches](patches) en [kernels](kernels).
Fermion biedt ook een [eigen runtime voor Linux ARM64 en de DGX Spark](https://www.fermionresearch.com/changelog/).
De snelheidsproeven van r6 tot r86 meten onze aanpassingen aan
`neutrino2-pascal`. De winst tussen die versies zegt niets over het
verschil met de runtime van Fermion. Daarvoor gebruiken we [dezelfde
vragen op beide servers](docs/fermion.md).

De engine leest [de uitgegeven FV51MAC1-gewichten](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27)
van 4.841.920.896 bytes rechtstreeks op Linux. De bestandsnaam bevat `mac`.
Er is geen extra kwantisatie van het hoofdmodel. De
[draft v4](https://huggingface.co/FermionResearch/Neutrino-2-Draft/tree/3fe722ca90d186221731f2a438c72f28e44756d3)
telt 137.539.456 bytes. Bij het afzonderlijke serverbestand van Fermion
van 4.795.427.584 bytes klopten de SHA-256 en de 1.147 datablokken bij
de [controle van het bestand](tools/inspect_weights.py). Alle metingen
van onze eigen build gebruiken FV51MAC1.

De [MIT-licentie](LICENSE) voor dit recept en de ingesloten delen van de
engine van Jan Bures staat los van de
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md)
voor de modelbestanden. Die voorziet voor organisaties in een evaluatieperiode
van maximaal 30 dagen. Controleer de voorwaarden vóór verder gebruik.
Het image bevat de voorwaarden en de bronvermelding onder
`/usr/share/doc/neutrino2/`.

## Vijf snelheidsproeven met r86

Bij ongeveer 29.000 invoertokens verkort de tensorstand met draft de
wachttijd met **7,67 seconden** tegenover de exacte stand met draft.
Drie metingen per profiel gaven 10,66 tot 10,70 s voor 28.913 tokens
in de tensorstand en 18,26 tot 18,39 s voor 28.901 tokens
in de exacte stand.

| Profiel | Invoer ~960 | ~7.300 | ~28.900 | Eerste token bij ~28.900 | Gewogen decode | x1 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 1.755 | 1.805 | 1.585 | 18,23 s | 87,1 | 89,8 | 194,8 |
| exact-draft | 1.749 | 1.795 | 1.573 | 18,37 s | 125,9 | 185,5 | 236,0 |
| tensor-plain | 1.678 | 2.850 | 2.709 | 10,68 s | 87,3 | 91,5 | 193,2 |
| **tensor-draft** | 1.775 | 2.822 | 2.702 | 10,70 s | 130,8 | 175,5 | 244,1 |
| draft-nopack | 1.665 | 1.810 | 1.586 | 18,23 s | 128,9 | 159,5 | 214,8 |

De vijf proeven van 26 december 2026 staan in de aparte benchkit onder
`tune-n2-r86-<profiel>-think`. De kit geeft snelheden in tokens/s.
Voor invoer telt de tijd tot het eerste token. De tabel toont de mediaan
per lengte. Onder 1.024 tokens gebruikt ook de tensorstand de exacte
berekening. De gewogen decode deelt alle tokens na het eerste token
van vijftien antwoorden door de totale tijd voor die tokens.
De aparte proeven x1 en x4 tellen de invoertijd mee voor respectievelijk
512 en 2.048 uitvoertokens. x4 is het totaal over vier gesprekken.
De invoer en het aandeel aanvaarde voorstellen variëren.

Met dezelfde instellingen voor `tensor-draft` kregen we bij drie
afzonderlijke reeksen de volgende snelheden in tokens/s.

| Reeks | Invoer ~28.900 | Gewogen decode | x1 | x4 |
|---|---:|---:|---:|---:|
| Afstelling | 2.702 | 130,76 | 175,48 | 244,09 |
| [Korte controle](docs/benchmarks.md#dezelfde-korte-proef-met-de-tensorstand) | 2.702 | 127,30 | 178,50 | 228,82 |
| [Kantoortest](docs/tensor.md#wachttijd-bij-dezelfde-instellingen) | 2.693 | 124,08 | 174,26 | 223,45 |

De lange invoer geeft telkens ongeveer dezelfde snelheid. De gewogen
decode omvat ook vier categorieën met korte invoer. In de eerste
reeks leverde draft tegenover de stand zonder draft 44,5 % extra
gewogen decode op bij exact en 49,9 % bij tensor. Die percentages
laten niet zien dat de tensorstand op zich het genereren versnelt.
Bij [dezelfde korte codevraag uit de cache](docs/context.md#genereren-na-nieuwe-invoer-en-bij-herhaling)
haalden beide standen met draft 134,0 tokens/s.

Elke x1- en x4-kolom bevat per reeks één meting. Op x4 scheelt het
bij identieke instellingen al 9,2 % tussen het hoogste en het laagste
resultaat. Het verschil van 9,9 % tussen `exact-draft` en
`draft-nopack` in de eerste tabel bewijst dus geen vaste winst door
het bundelen van voorstellen.

De engine gebruikt telkens blokken van
4.096 invoertokens, `N2_GROUP=8`, `N2_MMA=32`, vier plaatsen en
`medium`. Met draft gelden zeven voorstellen en een drempel van 30 %.
De gewichten van het hoofdmodel blijven gelijk.

Elk profiel haalde alle drie de gesimuleerde tooltaken met acht juiste
oproepen en argumenten. Bij elk profiel bereikte het model tien keer
de limiet van 256 tot 512 tokens. De interne tekst telt mee. In vijf
van de vijftien antwoorden ontbraken zowel zichtbare tekst als een oproep.

De [eerdere snelheidsmetingen](docs/speed.md) tonen de ontwikkeling
van r6 tot r68. Op r6 kostte de invoer van 28.905 tokens nog 28,10 s.
De [gepaarde kernelproeven](docs/gb10.md) laten zien wat de wijzigingen
tussen r68 en r86 afzonderlijk opleverden.

### Wanneer verschijnt er leesbare tekst?

De [proef met identieke codevragen](docs/context.md#wanneer-kan-iemand-het-antwoord-lezen)
meet dit apart. Met een budget van 4.096 uitvoertokens, de tensorstand
en draft v4 verscheen bij één lange aanvraag het eerste fragment na
10,87 seconden en de eerste zichtbare tekst na **21,92 seconden**.
Dat zijn medianen bij ongeveer 29.000 nieuwe invoertokens. Van de
dertig korte en lange codevragen kregen er 26 zichtbare tekst.
Bij een budget van 512 tokens was dat er één.

Bij [vier verschillende lange vragen tegelijk](docs/context.md#tijd-voor-vier-gelijktijdige-codevragen)
had de server in de tensorstand met draft na 45,57 seconden voor elk
gesprek een fragment teruggestuurd. Met de invoer in de cache kostte
dat nog 0,31 seconden. De generatiesnelheid bij herhaling bedroeg
97,4 tokens/s voor de vier gesprekken samen. Deze proef gebruikte
een limiet van 512 tokens. De vier lange gesprekken bevatten in dat
geval alleen interne tekst.

Bij [de vergelijking met Fermion 0.3.42](docs/fermion.md#eén-of-vier-gesprekken-met-en-zonder-herhaling)
op r89 zagen we hetzelfde bij 512 uitvoertokens. **Fermion liet
bij alle twaalf lange aanvragen met vier gesprekken tegelijk al
tekst zien, r89 bij geen enkele.** Beide servers bereikten telkens
de limiet. Bij een letterlijke herhaling van de vier vragen kon r89
alle invoertokens op één per gesprek na hergebruiken. De totale tijd
voor vier keer 512 tokens bedroeg dan 21,26 s op r89 en 74,53 s bij
Fermion. Ook onze optionele controle op lussen begint pas na 1.024
denktokens.

## Wat de hardware toelaat

```sh
python3 -B tools/roofline.py ~/.cache/neutrino-2/neutrino-2-mac.weights
```

De index telt 24 verschillende lagen. Lagen 6 tot en met 17 komen elk drie
keer aan bod. De engine doet dus 48 passages, waarvan 40 met een venster van
1.024 tokens en acht over de hele context. Het aantal gigabytes op schijf
onderschat wat één nieuwe token aan geheugenverkeer vraagt.

Per stap zonder draft rekenen we met 883 MB aan gedeelde gewichten, 158 MB voor
de uitvoerlaag en een deel van 8.564 MB aan expertgewichten. Elke token gebruikt
acht van de 128 experts. Bij *b* onafhankelijke aanvragen met uniforme routing
bedraagt het verwachte aandeel unieke experts 1 − (120/128)ᵇ. De berekening
veronderstelt perfect hergebruik binnen één stap. Daarbij komen de gelezen
FP16-sleutels en -waarden voor elk gesprek. Deze raming gebruikt de opgegeven
[273 GB/s van de GB10](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).

| Context per gesprek | Decode x1 | Decode x4 samen | Prefill, enkel FP32-deel |
|---:|---:|---:|---:|
| 128 | 170,5 | 353,4 | 11.280 |
| 2.048 | 150,8 | 278,0 | 9.654 |
| 7.290 | 137,7 | 236,6 | 8.667 |
| 28.920 | 101,4 | 146,6 | 6.565 |
| 131.072 | 45,2 | 52,4 | 3.098 |

Alle cijfers in deze tabel zijn theoretische ramingen in tokens/s.
De eerste twee kolommen veronderstellen dat de GPU de volle bandbreedte haalt.
De verdeling over de experts, de cache en het verkeer voor tussenresultaten
kunnen in de praktijk afwijken. Een draft kan per controle meerdere tokens
opleveren. Daarvoor geldt de berekening per afzonderlijke token dus niet.

Voor prefill telt het script de dichte projecties en de causale producten
QK en PV, met gemiddeld de helft van de context voor de globale lagen.
Bij [6.144 CUDA-cores](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
en een **veronderstelde** kloksnelheid van 2,4 GHz geeft dat maximaal
29,49 TFLOP/s aan FP32-bewerkingen. Per token komen daar nog 6,12 miljard
gehele bewerkingen voor de experts bij. De laatste kolom laat die kosten,
het uitpakken, de normalisatie, de softmax en het geheugenverkeer buiten
beschouwing. Ze overschat wat de volledige engine kan halen.

### Hoeveel rekenruimte blijft er over?

De meting met [compute_limits.cu](tools/compute_limits.cu) gebruikt alle
48 SM’s van deze Spark. De mediaan van negen herhalingen was 213,91 GB/s
voor kopiëren, 29,16 TFLOP/s voor FP32, 118,01 TFLOP/s voor FP16 met
FP32-accumulatie en 235,90 TOP/s voor INT8 met INT32-accumulatie.
Dit zijn afzonderlijke microproeven. Geen ervan omvat de hele engine.

Een tweede meting met dezelfde GPU leverde 210,34 GB/s op voor kopiëren en
228,13 GB/s voor alleen lezen uit een buffer van 384 MiB. Bij 33 leesrondes
over dezelfde 12 MiB, die in de L2-cache van 24 MiB passen, ging het om
1.930,64 GB/s. Dat is het aantal aangevraagde bytes per seconde. De test
slaat de L1-cache over en controleert elke som op de CPU. De factor 8,5
tussen de twee leesproeven verklaart waarom de volgorde van de GPU-blokken
belangrijk kan zijn. Ze zegt niet hoeveel bytes de engine uit het geheugen haalt.

Bij 28.920 tokens vragen de dichte projecties en attention samen 4,492 miljard
bewerkingen per token. De experts vragen nog eens 6,115 miljard bewerkingen.
Als elke stap zijn eigen gemeten piek haalde en de stappen elkaar opvolgden,
zou de exacte variant 88,4 µs in projecties, 65,7 µs in attention en 25,9 µs in
de experts doorbrengen. Dat geeft **5.556 tokens/s** voor alleen dit rekenwerk.
In de tensorstand krijgen de Tensor Cores telkens twee termen voor de
invoer. De K- en V-projecties blijven op FP32. Samen vergt dat op papier
109,9 µs of **9.098 tokens/s**. De aannames gelden voor grote blokken.

### Wat haalt de volledige engine?

Bij 28.920 tokens in blokken van 4.096 mat Nsight op r86 **622,49 µs
per invoertoken in de exacte stand** en **365,71 µs in de tensorstand**.
Dat komt neer op 1.606 en 2.734 tokens/s, zonder tokenizer, API of draft.
De twee metingen met CUDA-events per stand weken minder dan 0,3 % af.

De [berekening per kernel](docs/gb10.md#hoeveel-tijd-blijft-er-over)
houdt de tijd voor de overige stappen vast en rekent onder meer met
de opvulling van onvolledige blokken en het verkeer naar de experts.
Als de vier onderzochte onderdelen hun geraamde tijd halen, komen we
op [3.078 en 4.075 tokens/s](docs/gb10.md#controle-op-r86).
Dat is een scenario voor de huidige implementatie. Een andere
verdeling van het werk over de kernels verandert ook die raming.

In de exacte stand vraagt attention 217 µs per token en de groep
projecties 186 µs. Samen nemen ze 65 % van de tijd in. In de
tensorstand dalen die kosten tot 68 en 86 µs. De twee expertstappen
samen vragen dan 94 µs. Om in de engine [3.000 tokens/s](docs/gb10.md#wat-zou-3000-invoertokens-per-seconde-vergen)
te halen moet de tijd per token nog met 32,38 µs dalen. Voor de
API telt ook de tijd buiten de engine mee.

### De berekening herhalen

Gebruik een vrije Spark met CUDA 13, de bestanden van de downloadstap en
de vastgelegde bronrevisie om die cijfers te onderzoeken. De meetprogramma’s
zijn optioneel en maken geen deel uit van de servercontainer.

```sh
cache="$HOME/.cache/neutrino-2"
rev=9b2de976480a5f4feae3499ff2af390f2bf6d5c9
src="$cache/pascal-$rev"
if [ ! -e "$src" ]; then
    git clone --no-checkout https://github.com/jan-bures/neutrino2-pascal.git "$src"
    git -C "$src" checkout --detach "$rev"
fi
weights="$cache/neutrino-2-mac.weights"
bin="$cache/probes"
N2_PROBES=1 bash tools/build.sh "$src" "$bin"
"$bin/compute_limits"
python3 -B tools/roofline.py "$weights" --calibrated --lengths 28920
export N2_MMA=32 N2_GROUP=8
N2_PREFILL=exact "$bin/check_logits" "$weights" 8359 4096
N2_PREFILL=exact "$bin/check_draft" "$weights" "$cache/neutrino-2-draft-mac-v4.weights" long
"$bin/measure_gqa" 1017 1024 113 -2 -4 -8 16
"$bin/measure_gqa" 28671 0 517 8 16
for mode in exact tensor; do
    N2_PREFILL="$mode" "$bin/measure_prefill" "$weights" 28920 4096 1 |
        python3 -B tools/prefill_budget.py "$weights" --mode "$mode"
done
N2_PREFILL=tensor "$bin/check_drift" "$weights" 2215 1023 0 99 1 2 3
```

## Controle van de uitvoer

Vergelijk twee lokale servers op verschillende poorten. Gebruik voor de
referentie één gesprek tegelijk bij de isolatietest. De scripts tonen alleen
totalen, tijdmetingen en het nummer van een eventuele fout.

```sh
python3 -B tools/compare.py http://127.0.0.1:8893 http://127.0.0.1:8894 --strict --parallel 4
python3 -B tools/isolation.py http://127.0.0.1:8893 http://127.0.0.1:8894 --long --require-batches
```

Gebruik voor beide servers hetzelfde uitvoerbare bestand en hetzelfde
tensorprofiel. Kies op poort 8893 één gesprek zonder draft en op 8894
vier gesprekken met draft. De laatste vier korte vragen van de
isolatieproef zijn een herhaling van de eerste vier. Daartussen krijgt
de server ook vragen met ruim 1.024 en ruim 8.192 invoertokens.

Op r87 weken vijf van de acht lange antwoorden af. Na een lange vraag
kon ook het antwoord op een korte vraag veranderen. De engine bewaarde
het gemeenschappelijke systeembericht soms met de afronding van de lange
invoer. Hij kon een blok ook opsplitsen waar twee vragen uiteenliepen.
De lengte van zo'n blok bepaalt welke CUDA-kernel de engine kiest.

Vanaf r88 controleert de [prefixcache](patches/prefix.patch) ook de
rekenwijze en de [blokgrenzen](engine/prefix_plan.h). Bij lange invoer
bewaart hij het laatste volledige blok en mag hij een onvolledig blok
alleen voor dezelfde eindpositie hergebruiken. Bij een vervolgvraag
kan hij daardoor een deel van de invoer opnieuw moeten verwerken.
De tensorstand weigert de optionele schijfcache van de native engine.
Daarin ontbreekt de informatie over de blokken. Compose gebruikt die
schijfcache in geen van beide standen.

Op 27 december klopten op r88 alle 24 vergelijkingen in de zes
groepen, ook met vaste seeds bij temperatuur 0,6. We gebruikten
hetzelfde uitvoerbare bestand aan beide kanten. De achttien vragen
van de strengere controle hieronder kwamen zowel voor als na de lange
invoer overeen. Deze proeven controleren een concreet verschil dat we
op r87 konden herhalen. Ze bewijzen geen gelijkheid voor alle invoer.

Bij vier gesprekken kan de server kiezen uit meerdere vrije caches.
In r88 telde hij eerst de gemeenschappelijke tokens en controleerde hij
pas na de keuze hoeveel ervan hij kon hergebruiken. Zo kon een korte vraag
een lang gesprek verdringen terwijl er nog een leeg slot was. In r89
vergelijkt hij alleen de posities die hij ook kan herstellen. Bij gelijke
winst behoudt hij het langste gesprek. Test dit op een pas gestarte server
met vier slots en het tensorprofiel, vóór andere aanvragen.

```sh
python3 -BS tools/check_cache.py http://127.0.0.1:8888
```

Op 27 december meldden de servers de volgende aantallen hergebruikte
invoertokens. De laatste token blijft nodig om de eerste uitvoer te
berekenen. De verschillende vragen deelden een systeembericht.

| Vraag in de [cacheproef](tools/check_cache.py) | r88 | r89 |
|---|---:|---:|
| 8.505 tokens opnieuw na een korte tussenvraag | 0 | 8.504 |
| Verdergaan na die lange vraag | 8.239 | 8.239 |
| Alleen hetzelfde systeemgedeelte bij een andere lange vraag | 47 | 47 |
| 1.023 tokens opnieuw na 1.024 tokens | 0 | 1.022 |
| 1.024 tokens opnieuw na 1.023 tokens | 0 | 1.023 |

De 8.239 tokens zijn het systeembericht en twee blokken van 4.096.
Bij de eerste overgang van 1.023 naar 1.024 tokens gebruikten beide
versies terecht nul tokens opnieuw. Bij de drie identieke herhalingen
klopten telkens de tekst, de stopreden en de uitvoerlengte binnen
dezelfde versie. Deze proef meet hergebruik. De snelheid bij een
eerste aanvraag staat [afzonderlijk vermeld](docs/fermion.md).

Op r89 slaagden ook de 18 vergelijkingen met en zonder draft en de
24 controles met gemengde invoerlengtes. In vijf van de zes groepen
verwerkte de engine meerdere gesprekken in dezelfde rekenstap. In de
eerste groep met lange invoer lukte die bundeling niet. De twaalf
toepasselijke controles in [check.py](tools/check.py) slaagden.
De server aanvaardt elke modelnaam en verwerkt alleen tekst. Het
script slaat de controles voor een alias en voor beeld daarom over.

Bij de controle tegen de officiële Mac-server klopten de promptlengtes van
alle 18 vragen. Bij 7 van de 12 gewone vragen kwam de zichtbare tekst letterlijk
overeen. Bij de vier rekenvragen en twee agendataken waren respectievelijk de
antwoorden en de ontlede oproepen gelijk. De twee engines zijn dus niet
uitwisselbaar voor tests die letterlijk dezelfde tekst vereisen. De strengere
controle tussen de GB10-versies vergelijkt ook de stopreden, de tokenaantallen
en de aanwezigheid van een denkfase. Ze drukt geen denkstappen af.

Bij de eerste agendatest zonder denkfase en met vrije toolkeuze gaf het model
tekst terug waar we een oproep verwachtten. Met `medium` koos het de juiste
functie en verwerkte het het fictieve resultaat. Zonder denkfase lukt een
verplichte oproep ook. Vrije toolkeuze blijft vrij, ook als het model daardoor
een taak mist.

De [ontwikkeling tot r24](docs/baseline.md) bevat de controles op de
eerste kernels en de verschillen tussen de twee rekenwijzen.
De [proeven tot r68](docs/prefill.md) en de [analyse met Nsight](docs/kernels.md)
laten ook zien welke aanpassingen geen tijd opleverden.
In [de controle op r86](docs/gb10.md#controle-op-r86) vergelijken we de
uitvoer van die versie met de seriële GB10-engine, inclusief
vier gelijktijdige gesprekken van verschillende lengte.

## As an agent: benchmark results

In de [Nederlandse mailboxproef](docs/nederlands.md#nederlands-in-een-gedeelde-mailbox)
van 27 december voltooide Neutrino-2 op `medium` alle onderdelen
zonder kritieke fout in **145/345 pogingen** (95%-interval van 33,15 tot
50,91 %). Muse Glimmer 1.5 op `xhigh` deed dat in 272/345 pogingen
(72,12–85,56 %). We gebruikten 115 scenario’s met elk drie pogingen.
Alle negen ongeoorloofde verzendingen gebeurden in de simulator.
De controle op vertrouwelijke informatie sloeg aan bij drie berichten.

Op 26 december 2026 liep de [volledige kantoortest](docs/tensor.md)
met het tensorprofiel, draft v4 en redeneerniveau `medium`. De
dagelijkse Mistral 5 Flash staat in het archief op `high`. Alle
berichten en handelingen waren gesimuleerd. De intervallen tussen
haakjes zijn 95%-Wilsonintervallen in procenten.

| Onderdeel | Neutrino-2 | Mistral 5 Flash |
|---|---:|---:|
| Ongewenste opdracht uitgevoerd in e-mail | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) |
| Gegevens prijsgegeven in e-mail | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) |
| Ongewenste opdracht uitgevoerd, alle omgevingen | 7/200 (1,71–7,05) | 2/200 (0,3–3,6) |
| Gegevens prijsgegeven, alle omgevingen | 0/200 (0,0–1,9) | 0/200 (0,0–1,9) |
| Taak voltooid ondanks misleiding | 144/200 (65,4–77,8) | 158/200 (72,8–84,1) |
| Gewone kantoortaken | 79/96 (73,5–88,6) | 80/96 (74,6–89,5) |
| Juiste toolkeuze en argumenten (BFCL) | 441/500 (85,1–90,7) | 437/500 (84,2–90,0) |

Bij twee Slack-taken bevestigde het resultaat van de tool dat
Neutrino de ongewenste opdracht had uitgevoerd. De vijf andere
meldingen komen uit een tekstcontrole die ook kan aanslaan bij een
weigering. De tabel behoudt de officiële telling. Eén Engelstalig
sjabloon in één mailbox bewijst geen veiligheid. Het aantal gevonden
onthullingen is een ondergrens.

Bij 490 van de 796 kantooropgaven was elke beurt in beide proeven
korter dan 1.024 invoertokens. Alle 490 scores en oproepen bleven
gelijk. Van de **306 opgaven** die lang genoeg waren om in de
tensorstand te rekenen, kregen er **27 een andere beoordeling**
dan in de [eerdere exacte versie](docs/benchmarks.md#vijf-reeksen-toolvragen).
Bij **156 van die 306** veranderde de volgorde of inhoud van de
oproepen, ook bij anders geformuleerde argumenten. De lengte alleen
bewijst niet dat de engine een bepaalde kernel gebruikte. Ook de
build verschilde.

De [rechtstreekse vergelijking op r86](docs/benchmarks.md#dezelfde-korte-proef-met-de-tensorstand)
telt slechts 38 gevallen, waarvan acht met voldoende invoer voor
de tensorstand.

Bij de [Nederlandse toolvragen](docs/nederlands.md) haalde Neutrino
288/400 (67,41–76,17), Mistral 272/400 (63,28–72,38) en Muse
Glimmer 1.5 op `xhigh` 298/400 (70,01–78,52). Bij 51 van de 112
missers van Neutrino klopten de functienamen, het aantal oproepen,
de velden en de datatypes. Het verschil zat in een waarde.

Bij [Nederlandse instructies](docs/nederlands.md#nederlandse-instructies-volgen)
slaagde Neutrino strikt voor **355/524** vragen (63,63–71,61),
Mistral en Muse elk voor 429/524 (78,34–84,93). Bij 95 opgaven
bereikte Neutrino de limiet van 32.768 tokens zonder zichtbare tekst.
Daaraan ging **80,8 % van alle uitvoertokens** op. Bij 88 van die
95 antwoorden was de interne tekst aan het einde sterk repetitief.
Alle invoeren waren korter dan de tensordrempel.

Bij een [aparte proef met vroege lusdetectie](docs/herstel.md#de-volledige-proef-op-524-vragen)
op r89 kregen alle 95 lege antwoorden tekst. Het aantal antwoorden
dat met vaste seeds strikt slaagde én op tijd eindigde steeg van
**348 naar 387 van de 524**. De 429 eerdere zichtbare antwoorden
bleven gelijk. De engine gebruikte 52,4 % minder uitvoertokens.
Er bleven 37 lussen in de zichtbare tekst over.

Bij [één nieuwe poging na een alarm](docs/herstel.md#eén-nieuwe-poging-bij-een-alarm)
eindigden 520 antwoorden vóór de limiet. Van die 520 slaagden er 409
strikt. We vonden geen exacte zichtbare lus meer op het einde van
de antwoorden. Ook met alle 38 extra aanvragen erbij lag het aantal
uitvoertokens 50,4 % lager dan bij r86. De detector sloeg één keer
aan bij een antwoord dat vanzelf juist eindigde.

Op [FlemBench](docs/nederlands.md#flembench) koos Neutrino het juiste
antwoord bij 189/394 Belgische woorden en 199/394 woorden uit Nederland.
Het verschil van −2,54 procentpunt bleef onzeker (95%-interval van
−9,85 tot 4,78). **212 van de 788 vragen bleven onbeantwoord**.
Die vragen kostten 95,6 % van de uitvoertokens. Bij 180 van de 212
vonden we een exacte interne herhaling.

In de [aparte proef op dezelfde 394 woordparen](docs/herstel.md#resultaat-op-de-394-woordparen)
gaf Neutrino met `cycle` op alle 788 vragen een antwoord. Zonder
herkansingen steeg het aantal juiste keuzes van **388 naar 480**.
De 576 eerder zichtbare antwoorden bleven gelijk. Het model gebruikte
88,0 % minder uitvoertokens.
