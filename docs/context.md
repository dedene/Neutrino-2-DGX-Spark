# Wat verandert er bij één of vier gesprekken?

Powered by Neutrino, Fermion Research

## Nauwkeurigheid met dezelfde lange invoer

Op 26 december 2026 kreeg elke stand van r86 dezelfde 36 opdrachten.
Beide haalden **36/36**. Bij elk van de drie lengtes stonden de
relevante gegevens op ongeveer 12, 51 of 87 % van de invoer. In de
optelsom stonden twee getallen op gespiegelde posities.

| Invoertokens | Exact, medium | Tensor, medium |
|---|---:|---:|
| 1.321–1.455 | 12/12 | 12/12 |
| 8.040–8.175 | 12/12 | 12/12 |
| 28.340–28.475 | 12/12 | 12/12 |

Per stand klopten negen opgezochte nummers, negen sommen en negen
agendaoproepen met de juiste datum en titel. In de negen overige
gevallen gaf het model enkel de datum zonder een afspraak te plannen.
[check_context.py](../tools/check_context.py) vergeleek het antwoord of
de oproep met de verwachte uitkomst en controleerde ook de stopreden.
Geen antwoord bleef leeg of bereikte de limiet van 2.048 tokens.
De agenda is fictief. Het script voert de voorstellen niet uit.

De verzoeken liepen na elkaar, zonder draft, bij temperatuur nul.
Beide servers kregen evenveel tokens per vraag. De resultaten gelden
voor deze vier eenvoudige opdrachten. Het 95%-Wilsoninterval voor
36/36 is 90,4–100 % per stand, als we de voorbeelden onafhankelijk
beschouwen. De vragen delen sjablonen. Ook de
[oude proef](baseline.md#kwaliteit-op-gepaarde-lange-invoer) gebruikte
dezelfde voorbeelden. Een gelijk resultaat hier biedt geen garantie
dat vrij geschreven tekst of een langere reeks handelingen gelijk blijft.
De [vergelijking van de rekenstappen](baseline.md#van-r7-tot-r24)
toont verschillen in de keuze van experts bij de andere afronding.

## Tijd voor vier gelijktijdige codevragen

De [standaardproef van de benchkit](../README.md#vijf-snelheidsproeven-met-r86)
varieert de vragen per profiel. In deze afzonderlijke controle krijgen
alle profielen precies dezelfde codevragen. Kort betekent 213 tot
219 invoertokens per gesprek. Lang betekent 28.957 tot 29.006.

Met `tensor-draft` begon één lange aanvraag na **10,83 s** te streamen.
Vier lange aanvragen samen vergden **45,57 s** tot elk gesprek een
eerste fragment ontving. Met `exact-draft` was dat 18,36 en 79,85 s.
Vier gesprekken tegelijk betekenen hier ook vier keer zoveel invoer.

### Hoe de klok loopt

[context.py](../tools/context.py) laat één of vier gesprekken tegelijk
beginnen. Het model krijgt per gesprek vier of 948 fictieve logregels.
Het schrijft code om fouten per proces te tellen. De vier gesprekken
vragen respectievelijk Python, TypeScript, Rust en Go. Elk begint met
een eigen identificatiecode. Dezelfde opdracht gaat onmiddellijk een
tweede keer naar de server. We doen dat met drie reeksen per lengte,
telkens in dezelfde volgorde voor de vier profielen.

- **Eerste** is de tijd tot het eerste antwoordfragment van de groep.
  **Alle** is de tijd tot ook het laatste gesprek zo’n fragment ontving.
  Het verschil is de spreiding binnen de groep. Het eerste fragment kan
  al meerdere tokens bevatten en kan volledig uit interne tekst bestaan.
- **Invoer/s** deelt het aantal nieuw verwerkte invoertokens door de
  tijd tot alle gesprekken een fragment ontvingen. **Uitvoer/s incl.
  invoer** deelt *alle* gegenereerde tokens door de volledige looptijd.
- **Decode/s** telt vanaf het eerste fragment in de groep tot het
  laatste fragment en trekt één token per gesprek af. Bij x4 kan het
  ene gesprek al tokens genereren terwijl de server voor een ander
  nog invoer verwerkt. De spreiding laat zien hoe groot die overlap
  kan zijn. Bij de herhaling controleren we hoeveel van de invoer de
  server hergebruikt.
- **Met tekst** telt aanvragen met minstens één zichtbaar teken.
  Een antwoord kan de limiet van 512 tokens halen en toch tekst
  bevatten. De proef beoordeelt de gegenereerde programma’s niet.

De tabellen tonen de mediaan van drie groepsmetingen per kolom.
De mediaan van de verschillen kan afwijken van het verschil tussen de
medianen. Aantallen zijn totalen.
Bij x4 staat de snelheid voor alle vier
gesprekken samen. De engine gebruikt dezelfde gewichten, `medium`, vier
plaatsen, 131.072 tokens per plaats en blokken van 4.096 tokens.
`plain` gebruikt `SPEC=none`. Bij `draft` stelt het hulpmodel hoogstens
zeven tokens voor. Een nieuwe server start per profiel.

### Nieuwe invoer met een budget van 512 tokens

Geen van de 1.751.852 invoertokens kwam uit de cache. De 120 aanvragen
bereikten allemaal de uitvoerlimiet. Per profiel kwam er bij één van
de vijftien korte opdrachten tekst tevoorschijn en bij geen van de
vijftien lange. De tijd tot het eerste fragment is hier dus zelden
de wachttijd tot iemand iets kan lezen.

| Invoer | Aantal | Profiel | Eerste (s) | Alle (s) | Invoer/s | Uitvoer/s incl. invoer | Met tekst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kort | x1 | exact-plain | 0,34 | 0,34 | 629 | 86,6 | 1/3 |
| Kort | x1 | exact-draft | 0,30 | 0,30 | 728 | 123,1 | 1/3 |
| Kort | x1 | tensor-plain | 0,27 | 0,27 | 810 | 87,1 | 1/3 |
| Kort | x1 | tensor-draft | 0,28 | 0,28 | 775 | 124,3 | 1/3 |
| Kort | x4 | exact-plain | 0,63 | 0,68 | 1.275 | 186,0 | 0/12 |
| Kort | x4 | exact-draft | 0,67 | 0,77 | 1.133 | 225,7 | 0/12 |
| Kort | x4 | tensor-plain | 0,68 | 0,72 | 1.203 | 184,2 | 0/12 |
| Kort | x4 | tensor-draft | 0,66 | 0,75 | 1.151 | 225,3 | 0/12 |
| Lang | x1 | exact-plain | 18,15 | 18,15 | 1.596 | 19,4 | 0/3 |
| Lang | x1 | exact-draft | 18,36 | 18,36 | 1.579 | 20,4 | 0/3 |
| Lang | x1 | tensor-plain | 10,71 | 10,71 | 2.704 | 26,9 | 0/3 |
| Lang | x1 | tensor-draft | 10,83 | 10,83 | 2.677 | 29,5 | 0/3 |
| Lang | x4 | exact-plain | 79,01 | 79,18 | 1.464 | 20,4 | 0/12 |
| Lang | x4 | exact-draft | 79,67 | 79,85 | 1.452 | 20,3 | 0/12 |
| Lang | x4 | tensor-plain | 45,04 | 45,09 | 2.571 | 30,8 | 0/12 |
| Lang | x4 | tensor-draft | 45,43 | 45,57 | 2.544 | 30,9 | 0/12 |

### Genereren na nieuwe invoer en bij herhaling

In elk van de 48 herhaalde groepen hoefde de server maar één token per
gesprek opnieuw te verwerken. De cache leverde de overige 1.751.732.
De kolommen voor nieuwe invoer en herhaling tonen de generatiesnelheid
in tokens/s vanaf het eerste fragment. Bij de herhalingen bleef het
aantal aanvragen met zichtbare tekst gelijk en bereikten alle
antwoorden opnieuw de limiet.

| Invoer | Aantal | Profiel | Nieuwe invoer | Herhaling | Bereik bij herhaling | Alle bij herhaling (s) |
|---|---|---|---:|---:|---:|---:|
| Kort | x1 | exact-plain | 91,8 | 92,0 | 91,7–92,7 | 0,070 |
| Kort | x1 | exact-draft | 132,3 | 134,0 | 134,0–135,3 | 0,088 |
| Kort | x1 | tensor-plain | 91,8 | 92,2 | 91,9–92,6 | 0,087 |
| Kort | x1 | tensor-draft | 132,6 | 134,0 | 133,4–134,4 | 0,067 |
| Kort | x4 | exact-plain | 196,6 | 196,7 | 195,0–198,3 | 0,147 |
| Kort | x4 | exact-draft | 242,3 | 240,3 | 228,7–250,0 | 0,179 |
| Kort | x4 | tensor-plain | 196,6 | 197,0 | 195,9–197,0 | 0,122 |
| Kort | x4 | tensor-draft | 242,4 | 244,1 | 228,3–244,9 | 0,187 |
| Lang | x1 | exact-plain | 61,5 | 61,7 | 61,4–61,9 | 0,081 |
| Lang | x1 | exact-draft | 75,2 | 72,7 | 72,5–76,1 | 0,121 |
| Lang | x1 | tensor-plain | 61,7 | 61,7 | 61,6–61,8 | 0,101 |
| Lang | x1 | tensor-draft | 77,7 | 76,8 | 74,5–77,1 | 0,121 |
| Lang | x4 | exact-plain | 95,9 | 96,2 | 95,6–96,8 | 0,250 |
| Lang | x4 | exact-draft | 97,9 | 97,6 | 95,6–97,7 | 0,325 |
| Lang | x4 | tensor-plain | 95,4 | 94,7 | 94,4–96,7 | 0,215 |
| Lang | x4 | tensor-draft | 97,9 | 97,4 | 96,1–98,7 | 0,306 |

Bij vier lange gesprekken scheelde de draft in de tensorstand bij
herhaling maar 2,7 tokens/s. Bij vier korte gesprekken was het verschil
47,1 tokens/s. Ook bij hergebruik van de invoer leest de engine tijdens
de generatie de sleutels en waarden uit de cache. Dat weegt vooral door
in de acht globale lagen. Onder de grens van 1.024 invoertokens gebruikt
ook de tensorstand het exacte pad voor de invoer.

### Hoe dicht komt decode bij de geraamde grens?

Voor deze vergelijking gebruiken we alleen de herhalingen **zonder
draft**. De [raming van het geheugenverkeer](../README.md#wat-de-hardware-toelaat)
veronderstelt dat de GPU de gedeelde gewichten maar één keer leest
voor de gesprekken in één stap. We rekenen met de gemiddelde lengte
van de invoer plus 256 tokens, halverwege het antwoord. Voor de tweede
raming gebruiken we de gemeten leessnelheid van 228,13 GB/s. De
percentages vergelijken de gemeten snelheid in de tensorstand met
die tweede raming.

| Tokens per gesprek | Aantal | Bij 273 GB/s | Bij 228,13 GB/s | Gemeten, tensor zonder draft | Aandeel |
|---:|---|---:|---:|---:|---:|
| 472 | x1 | 163,6 | 136,7 | 92,2 | 67 % |
| 472 | x4 | 325,0 | 271,6 | 197,0 | 73 % |
| 29.237 | x1 | 101,0 | 84,4 | 61,7 | 73 % |
| 29.237 | x4 | 145,7 | 121,8 | 94,7 | 78 % |

De snelheden staan in tokens/s. Dit is een schatting bij uniforme
expertkeuze. Ze meet geen werkelijk busverkeer. Bij x4 stijgt het
geraamde leesvolume voor de cache van 371 naar 4.503 MB per stap.
De draft kan verschillende tokens per verificatie opleveren en
heeft dus een andere grens.

```sh
for gbps in 273 228.13; do
    python3 -B tools/roofline.py "$HOME/.cache/neutrino-2/neutrino-2-mac.weights" \
        --lengths 472 29237 --gbps "$gbps"
done
```

De vier profielmetingen liepen op 26 december vanaf 21.17 uur.
De tellers van NVIDIA voor thermische vertraging door hardware of
software stegen tijdens geen van de vier proeven. De teller voor
vermogensbegrenzing steeg per profiel met 0,02 tot 1,41 seconden
in 413 tot 569 seconden meettijd.

## Wanneer kan iemand het antwoord lezen?

Met 512 tokens verscheen in de tensorstand met draft bij één van de
dertig nieuwe codevragen zichtbare tekst. Daarom herhaalden we die
dertig vragen met een limiet van **4.096 uitvoertokens**. Alle andere
instellingen bleven gelijk. Nu verscheen er tekst bij **26/30** vragen
(12/15 kort, 14/15 lang). Negen antwoorden bereikten de limiet. Vier
bleven leeg. De andere vijf bevatten al tekst.
Ook hier tellen we de herhalingen met de cache apart.

Bij één lange aanvraag duurde het **10,87 seconden tot het eerste
fragment** en **21,92 seconden tot de eerste leesbare tekst**. Dat zijn
de medianen van drie metingen. Het eerste zichtbare teken verscheen
na 21,76 tot 32,14 s.
Met dezelfde invoer in de cache daalde de mediaan tot 11,68 s. Het
hergebruik bespaart de invoertijd. Het model verwerkt daarna nog interne tokens.

| Invoer | Aantal | Cache | Alle (s) | Eerste tekst (s) | Laatste tekst (s) | Klaar (s) | Met tekst | Aan de limiet |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Kort | x1 | Nee | 0,30 | 6,84 | 6,84 | 20,61 | 3/3 | 0/3 |
| Kort | x1 | Ja | 0,10 | 6,58 | 6,58 | 19,96 | 3/3 | 0/3 |
| Kort | x4 | Nee | 0,75 | 12,89 | 36,17 | 61,60 | 9/12 | 3/12 |
| Kort | x4 | Ja | 0,18 | 12,19 | 35,69 | 60,99 | 9/12 | 3/12 |
| Lang | x1 | Nee | 10,87 | 21,92 | 21,92 | 52,39 | 3/3 | 0/3 |
| Lang | x1 | Ja | 0,14 | 11,68 | 11,68 | 41,97 | 3/3 | 0/3 |
| Lang | x4 | Nee | 45,25 | 85,64 | 190,26 | 200,43 | 11/12 | 6/12 |
| Lang | x4 | Ja | 0,30 | 40,84 | 144,68 | 155,41 | 11/12 | 6/12 |

Per groep nemen we de snelste en de traagste **start** van zichtbare
tekst. De tabel toont de mediaan van die tijden over drie groepen.
Voor gesprekken zonder tekst is er geen tijd tot het eerste zichtbare
teken. We tellen ze wel mee bij ‘Alle’, ‘Klaar’ en de aantallen.
‘Klaar’ is de tijd tot het laatste gesprek afliep.

De 30 nieuwe aanvragen leverden samen 108.851 uitvoertokens op.
Bij de herhaling met cache klopten de uitvoerlengte, het aantal zichtbare
antwoorden en het aantal afkappingen per groep met de eerste meting.
We vergeleken geen antwoordteksten. De drie proeven per instelling en
de herhaalde vraagvorm beperken de conclusies.

## De proeven herhalen

Voor de kwaliteitscontrole draaien twee lokale servers zonder draft.
Zet de exacte stand op poort 8893 en de tensorstand op 8894. Gebruik
voor beide `N2_BATCH=1`, `N2_TC_MIN=1024` en vier plaatsen.

```sh
python3 -B tools/check_context.py http://127.0.0.1:8893 http://127.0.0.1:8894 --reps 3
```

Stop die twee servers. Gebruik voor de volgende proef de gebouwde
container op een vrije Spark. Voer de opdrachten uit vanuit de
receptmap. [context_report.py](../tools/context_report.py) controleert
de vingerafdruk en tokenaantallen van iedere invoergroep, de meettijden,
de snelheden en de volledigheid van de reeks. De bestanden bevatten
geen modelantwoorden.

```sh
set -eu
d=$(mktemp -d)
export PARALLEL=4 CONTEXT=131072 PREFILL_CHUNK=4096
export ENABLE_THINKING=on REASONING_EFFORT=medium
export N2_BATCH=1 N2_WAIT_US=4500 N2_PACK_DRAFT=1 N2_TC_MIN=1024
export N2_GROUP=8 N2_MMA=32 DRAFT_MAX=7 DRAFT_CONF=30 PORT=8888
for profile in exact-draft tensor-none tensor-draft exact-none; do
    export N2_PREFILL="${profile%-*}" SPEC="${profile#*-}"
    trap 'docker compose stop neutrino' EXIT
    docker compose up -d --wait --no-build --pull never
    python3 -Bu tools/context.py --port 8888 --lines 4 948 \
        --width 1 4 --reps 3 --limit 512 --replay > "$d/context-$profile.jsonl"
    docker compose stop neutrino
    trap - EXIT
done
python3 -B tools/context_report.py "$d"/context-*.jsonl

export N2_PREFILL=tensor SPEC=draft
trap 'docker compose stop neutrino' EXIT
docker compose up -d --wait --no-build --pull never
python3 -Bu tools/context.py --port 8888 --lines 4 948 \
    --width 1 4 --reps 3 --limit 4096 --replay > "$d/visible-tensor-draft.jsonl"
docker compose stop neutrino
trap - EXIT
python3 -B tools/context_report.py --limit 4096 "$d/visible-tensor-draft.jsonl"
```
