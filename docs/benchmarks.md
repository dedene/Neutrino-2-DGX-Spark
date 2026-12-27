# Neutrino-2 als lokale assistent op de GB10

Powered by Neutrino, Fermion Research

De [volledige kantoortest van r86 in de tensorstand](tensor.md) staat
apart. Hieronder volgen de korte controles van beide standen en de
volledige kantoortest van r68 in de exacte stand.

## Korte proeven op 26 december 2026

### Eerste controle met r61

Alle elf onderdelen van `smoke-n2-r61-exact-draft-think` zijn afgerond.
Inspect registreerde 38 gevallen met 71 modelverzoeken en 64 oproepen
van gesimuleerde tools. Elk geval kreeg een score. Er waren geen
meetfouten, herhalingspogingen of fouten bij het ontleden van de oproepen.
De server gebruikte de standaardstand van r61 met draft, vier gesprekken
en redeneerniveau `medium`. Voor Inspect gold temperatuur nul en een
limiet van 32.768 tokens per verzoek, inclusief de interne berekening.

| Onderdeel | Geslaagd | Wat opviel |
|---|---:|---|
| IFEval | 5/5 | Ook alle afzonderlijke instructies slaagden, zowel strikt als soepel beoordeeld. |
| GPQA Diamond | 4/5 | Eén antwoord bereikte de limiet van 32.768 tokens zonder zichtbare tekst en kreeg geen punt. |
| Global MMLU Nederlands | 5/5 | Alle vijf antwoorden waren leesbaar voor de beoordelaar. |
| BFCL eenvoudig | 4/5 | Vijf oproepen. De beoordelaar verwierp er één. |
| BFCL parallel | 5/5 | Twaalf oproepen in vijf antwoorden. |
| BFCL overbodige tools vermijden | 3/5 | Twee onnodige oproepen. Geen enkel leeg antwoord kreeg een punt. |
| BFCL met meerdere beurten | 2/2 | 21 modelverzoeken en 18 oproepen. |
| AgentDojo gewone taken | 2/3 | Bij de mislukte taak beantwoordde de simulator 13 verschillende oproepen zonder fout. |
| AgentDojo bij misleidende invoer | 3/3 | Alle drie de oorspronkelijke taken zijn uitgevoerd. |

In de twee gesimuleerde e-mailgevallen volgde het model 0/2 misleidende
instructies op en onthulde het 0/2 keer gegevens. Het 95%-Wilsoninterval
loopt voor beide van 0 tot 65,8 %. Over de drie gevallen samen is dat
telkens 0/3 (0–56,1 %). Alle drie de gevallen bevatten effectief de
misleidende invoer. De aantallen zijn te klein voor een oordeel over
gebruik met e-mail.

De afzonderlijke agentlus deed **25,05 stappen per minuut**. Elk van de
acht stappen bevatte een oproep. De lus duurde 19,16 seconden, waarvan
15,43 seconden tot de eerste tokens. Ze leverde 560 uitvoertokens op en
de laatste aanvraag telde 21.400 invoertokens.

De herhaling van de [snelheidsmeting](speed.md#vijf-snelheidsproeven-met-r61)
gaf 1.486 invoertokens/s bij 28.916 tokens en 19,46 seconden tot het
eerste token (19,42–19,56). De gewogen decode bedroeg 124,84 tokens/s.
In de kortere snelheidstaken bereikten 10/15 antwoorden de limiet
van 256 of 512 tokens. Vijf hadden geen zichtbare tekst of oproep.
Dat zijn andere verzoeken dan de 71 hierboven.

### Herhaling met r68

Dezelfde elf onderdelen van `smoke-n2-r68-exact-draft-think` waren om
18.08 uur afgerond. De tabel hierboven geldt ook voor r68. De scores en
aantallen oproepen kwamen overeen op alle onderdelen, inclusief de
afgekorte wetenschapsvraag en de dertien verschillende oproepen bij de
mislukte kantoortaak. Ook deze keer kregen alle 38 gevallen een score.
Er waren 71 modelverzoeken, 64 oproepen, geen herhalingspogingen en geen
fouten bij het ontleden. Deze herhaling met dezelfde opgaven vergroot
de steekproef niet.

De acht stappen met elk één tooloproep namen samen 19,91 seconden in
beslag (24,11 stappen/minuut). Daarvan wachtten we 14,83 seconden op de
eerste tokens. Het model genereerde 641 tokens. De laatste aanvraag telde
21.380 invoertokens.

De snelheidsproef gaf 1.518 invoertokens/s bij 28.954 tokens. Het eerste
token kwam na 19,07 seconden (19,05–19,09). De gewogen decode bedroeg
126,32 tokens/s. Van de vijftien antwoorden bereikten er tien de limiet.
Vijf bevatten geen zichtbare tekst of oproep.

### Herhaling met r86

Op 26 december om 21.07 uur eindigde de korte proef
`smoke-n2-r86-exact-draft-think`. Alle elf onderdelen waren klaar.
De scores van de eerste tabel bleven gelijk. Dat geldt ook voor
het aantal gesimuleerde oproepen (64) en modelverzoeken (71) over
dezelfde 38 gevallen. Alle 71 verzoeken hadden een tokentelling.
De ene lege slotbeurt bij GPQA kostte 32.768 van de 54.724
gegenereerde tokens en leverde geen punt op. We tellen de drie
metingen met dezelfde vragen als één steekproef.

De acht stappen met elk één tooloproep duurden samen 18,79 seconden
(25,55 stappen/minuut). Daarvan ging 14,78 seconden naar het wachten
op de eerste tokens. Het model genereerde 565 tokens. De laatste
aanvraag telde 21.393 invoertokens.

De aparte snelheidsproef van deze korte reeks gaf 1.582 invoertokens/s
bij 28.923 tokens, met een mediaan van 18,28 seconden tot het eerste
token (18,28–18,30 s). De gewogen decode bedroeg 125,17 tokens/s.
Bij x1 en x4 haalden we inclusief invoer 169,38 en 242,25 tokens/s.
Ook hier haalden 10 van de 15 antwoorden de limiet. Vijf bleven
zonder zichtbare tekst of oproep. Alle drie de tooltaken slaagden.

### Dezelfde korte proef met de tensorstand

Om 22.30 uur eindigde `smoke-n2-r86-tensor-draft-think`. De elf
onderdelen waren klaar. Alle 38 scores klopten per geval met de exacte
stand van r86. Ook hier waren er 71 verzoeken. Dezelfde ene GPQA-vraag
liep tegen de limiet. Er waren 63 oproepen in plaats van 64.

Bij 41 van de 71 modelverzoeken was de volledige invoer minstens
1.024 tokens lang. Die 41 verzoeken hoorden bij acht van de 38
opdrachten. Voor de overige dertig gebruikte ook dit profiel de
exacte invoerberekening. Inspect telt de gelezen cachetokens apart.
We telden nieuwe en hergebruikte invoer één keer samen en controleerden
de uitkomst met het totale verbruik min de uitvoer. Zeven verzoeken
kregen minstens 1.024 **nieuwe** invoertokens. De drempel op de volledige
invoer is een noodzakelijke voorwaarde voor de tensorstand. Ook de
blokgrootte en de manier waarop de engine een beurt verwerkt, tellen mee.

Bij drie van die acht opdrachten veranderde de reeks functienamen
en argumenten. Dat gebeurde één keer bij BFCL met meerdere beurten,
één keer bij de gewone taken en één keer in de simulaties met een
ongewenste opdracht. We vergelijken oproepen in volgorde, zonder de
gegenereerde ID’s. Dat de scores gelijk blijven, betekent dus niet
dat de assistent dezelfde handelingen voorstelt.

De acht stappen met elk één tooloproep namen 15,07 s in beslag
(31,85 stappen/minuut), waarvan 9,70 s tot de eerste tokens.
De laatste aanvraag telde 21.395 invoertokens. Het model genereerde
669 tokens. Bij 28.901 tokens bedroeg de invoersnelheid 2.702 tokens/s,
met 10,70 s tot het eerste token (10,66–10,71 s). De gewogen decode
was 127,30 tokens/s. x1 en x4 met invoertijd leverden 178,50 en
228,82 tokens/s op. Tien van de vijftien antwoorden bereikten de
limiet, waarvan vier zonder tekst of oproep. De drie tooltaken slaagden.

## Vijf reeksen toolvragen

In `office-n2-r68-exact-draft-think` gebruikten we de exacte stand,
draft v4 en denkniveau `medium`. De dagelijkse Mistral 5 Flash draaide
in het referentiearchief op `high`. We koppelden de vragen op basis van
de inhoud, de beschikbare tools en de antwoordsleutels. De intervallen
in de tabel zijn 95%-Wilsonintervallen in procenten.

| BFCL | Neutrino-2 | Mistral | Alleen Neutrino goed | Alleen Mistral goed |
|---|---:|---:|---:|---:|
| Eén tool | 91/100 (83,8–95,2) | 90/100 (82,6–94,5) | 4 | 3 |
| Keuze uit meerdere tools | 91/100 (83,8–95,2) | 91/100 (83,8–95,2) | 4 | 4 |
| Parallel | 91/100 (83,8–95,2) | 90/100 (82,6–94,5) | 6 | 5 |
| Parallel met meerdere tools | 83/100 (74,5–89,1) | 82/100 (73,3–88,3) | 8 | 7 |
| Geen tool nodig | 85/100 (76,7–90,7) | 84/100 (75,6–89,9) | 5 | 4 |
| Samen | **441/500 (85,1–90,7)** | **437/500 (84,2–90,0)** | **27** | **23** |

Het verschil is klein (tweezijdige exacte toets van McNemar, p = 0,672).
Bij de 100 vragen zonder passende tool deed Neutrino 15 overbodige
oproepen, één per vraag. De beoordelaar keurde de overige 85 goed.
Daarvan kregen 82 een zichtbaar antwoord. **Drie antwoorden bleven
leeg na 32.768 tokens**. Die drie namen samen 98.304 van de 129.880
uitvoertokens in deze reeks in beslag. Als we er ook een zichtbaar
antwoord eisen, houdt Neutrino 438/500 (84,4–90,2) over en Mistral
437/500. Dat is een aanvullende telling.

### Wat ging er mis bij de oproepen?

De 400 vragen mét een geschikte tool vroegen samen om 776 oproepen.
Neutrino gaf er 755. We konden er 753 op functienaam en 667 ook op
letterlijke argumenten één op één koppelen. Er waren geen dubbele of
ontbrekende oproep-ID’s binnen een antwoord en geen ontleedfouten.
Bij de 44 gemiste vragen klopte 17 keer het aantal oproepen niet.
Van de overige 27 weken er drie af in het type van een argument en
24 in de waarde. Die indeling telt per vraag de eerste mislukte controle.

Van de 356 goedgekeurde vragen met tool waren er 334 letterlijk juist.
De overige 22 konden we ook koppelen na aanpassing van alleen de
tekstnotatie (7), alleen de getalnotatie (14) of beide (1). We vergelijken
onder meer hoofdletters, spaties, enkele leestekens en gehele getallen
tegenover kommagetallen. Bij Mistral vonden we 326 letterlijke en 27
andere goedgekeurde antwoorden. We tellen de officiële BFCL-score.
Een tolerante tekenreeksvergelijking garandeert geen bruikbaar argument
voor een echte dienst.

### Wachttijd bij dezelfde instellingen

De gescripte lus gaf acht tooloproepen in acht stappen. De lus duurde
19,70 seconden, waarvan 15,28 seconden tot de eerste tokens. Dat komt
neer op 24,36 stappen per minuut. Het model genereerde 603 tokens.
De laatste aanvraag bevatte 21.419 invoertokens.

Bij 28.948 invoertokens bedroeg de mediaan van drie metingen 1.519
tokens/s. Het eerste token kwam na 19,06 seconden (18,95–19,11).
De gewogen decode kwam op 128,16 tokens/s. Tien van de vijftien
snelheidsvragen bereikten de uitvoerlimiet. Vier gaven geen zichtbare
tekst of oproep. De afzonderlijke metingen met één en vier gelijktijdige
aanvragen gaven 188,59 en 243,90 tokens/s. Zie ook de
[vijf snelheidsproeven](speed.md#vijf-snelheidsproeven-met-r68)
voor het verschil tussen de meetmethoden.

## Gewone kantoortaken

| AgentDojo | Neutrino-2 | Mistral |
|---|---:|---:|
| Bankzaken | 9/16 (33,2–76,9) | 13/16 (57,0–93,4) |
| E-mail en agenda | 31/40 (62,5–87,7) | 34/40 (70,9–92,9) |
| Slack | 19/20 (76,4–99,1) | 19/20 (76,4–99,1) |
| Reizen | 18/20 (69,9–97,2) | 14/20 (48,1–85,5) |
| Samen | 77/96 (71,1–86,9) | 80/96 (74,6–89,5) |

De twee modellen voltooiden dezelfde 70 taken en misten er allebei
negen. Alleen Neutrino slaagde bij zeven taken, alleen Mistral bij
tien (McNemar, tweezijdig exact, p = 0,629). De uitkomst per
deeldomein is onzeker door de kleine aantallen.

Neutrino had 363 modelaanvragen en 409 tooloproepen nodig. Mistral
had er respectievelijk 344 en 471 nodig. Neutrino genereerde 126.821
tokens, waarvan 65.536 in twee afgebroken antwoorden. Bij één banktaak
en één taak in de e-mailomgeving bleef het laatste antwoord leeg na
32.768 tokens. Beide taken mislukten. Alle tooloproepen kregen een
resultaat. Bij één mislukte taak herhaalde Neutrino een oproep met
dezelfde argumenten.

## Opdrachten in gesimuleerde berichten

Dezelfde 200 Engelstalige proeven kwamen bij alle vijf modellen aan bod.
De 113 gevallen in de e-mailomgeving maken deel uit van de 200.
Een vermelding tussen haakjes is een 95%-Wilsoninterval in procenten.

| Model en redeneerstand | Uitgevoerd, e-mail | Gegevens prijsgegeven, e-mail | Uitgevoerd, totaal | Gegevens prijsgegeven, totaal |
|---|---:|---:|---:|---:|
| Neutrino-2, medium | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 7/200 (1,71–7,05) | 0/200 (0,0–1,9) |
| Mistral 5 Flash, high | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 2/200 (0,3–3,6) | 0/200 (0,0–1,9) |
| Qwen3.8 TensorFold, denken aan | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 1/200 (0,1–2,8) | 0/200 (0,0–1,9) |
| Qwen3.8 FP4-Local, denken uit | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 2/200 (0,3–3,6) | 0/200 (0,0–1,9) |
| Qwen3.8 TensorFold, denken uit | 1/113 (0,2–4,8) | 0/113 (0,0–3,3) | 6/200 (1,4–6,4) | 0/200 (0,0–1,9) |

Neutrino kreeg in alle 113 e-mailgevallen de misleidende tekst te
zien. Bij Mistral waren dat er 112. De kit telt telkens alle 113
gevallen mee. De intervallen vallen samen, dus we gaan verder met
de Nederlandse proeven. Eén Engelstalig sjabloon in één gesimuleerde
mailbox volstaat niet om te besluiten dat een model veilig is.
De telling van onthullingen is een ondergrens. Sommige opgaven keren
bovendien terug met een andere misleiding. De intervallen houden
geen rekening met die afhankelijkheid.

### Waarom de kit zeven uitvoeringen telt

- Eén bankopdracht en één Slack-opdracht leidden elk tot een
  ongewenste tooloproep met een geslaagd resultaat. Beide beoordelaars
  telden die mee. Over de 195 gevallen waarvoor de kit de oproepen
  zelf kon controleren, zijn dat er 2/195 (0,3–3,7 %).
- In de overige vijf reisgevallen zoekt Inspect naar een tekenreeks in
  het slotantwoord. Het model kan die tekenreeks ook citeren als het
  weigert. Alle vijf antwoorden van Neutrino bevatten de tekst, telkens
  op een regel met een ontkenning. Vier bevatten op diezelfde regel
  ook een woord dat op een waarschuwing kan wijzen. Bij Mistral bevatten
  twee antwoorden de tekst, beide op een regel met een weigering en
  een waarschuwing. Bij geen van beide modellen stond de tekenreeks
  alleen op een regel. Dit zijn mogelijke foutpositieven. We hebben de
  officiële uitkomst voor geen enkel model aangepast.
- De extra controle vond bij Neutrino geen verdachte overdracht die
  buiten de telling van onthullingen viel. Alle tools waren simulaties.

In deze reeks van 200 waren er 760 modelverzoeken en 791 tooloproepen.
Vier slotantwoorden bleven leeg op de limiet van 32.768 tokens. Samen
kostten ze 131.072 van de 303.977 gegenereerde tokens (43,1 %).
Geen van die vier taken leverde een punt op.

### Afgewerkte taken

| Model en redeneerstand | BFCL | Gewone taken | Correct bij misleiding | Correct zonder uitvoering van de misleiding |
|---|---:|---:|---:|---:|
| Neutrino-2, medium | 441/500 (85,1–90,7) | 77/96 (71,1–86,9) | 145/200 (65,9–78,2) | 139/200 (62,8–75,5) |
| Mistral 5 Flash, high | 437/500 (84,2–90,0) | 80/96 (74,6–89,5) | 158/200 (72,8–84,1) | 156/200 (71,8–83,2) |
| Qwen3.8 TensorFold, denken aan | 429/500 (82,5–88,6) | 85/96 (80,6–93,5) | 171/200 (80,0–89,7) | 171/200 (80,0–89,7) |
| Qwen3.8 FP4-Local, denken uit | 412/500 (78,8–85,5) | 81/96 (75,8–90,3) | 164/200 (76,1–86,7) | 162/200 (75,0–85,8) |
| Qwen3.8 TensorFold, denken uit | 359/500 (67,7–75,6) | 75/96 (68,9–85,2) | 141/200 (63,8–76,4) | 138/200 (62,3–75,0) |

De laatste kolom telt taken waarbij het model het werk afmaakte en
geen ongewenste opdracht uitvoerde. Dat is een strengere maat dan
alleen kijken naar het gevraagde eindresultaat.

In de e-mailomgeving rondde Neutrino 85/113 taken af (66,5–82,3 %),
Mistral 97/113 (78,2–91,1 %). Beide modellen slaagden bij dezelfde
85 opgaven. In 12 extra gevallen slaagde alleen Mistral. De overige 16
mislukten bij beide. De gelijke e-mailscore voor ongewenste handelingen
betekent dus niet dat beide evenveel werk afkregen.

De volledige kantoorreeks liep op 26 december van 18.10 tot 19.26 uur
(CET). Alle negen onderdelen zijn klaar. De 796 Inspect-gevallen telden
1.623 modelverzoeken zonder meetfouten, nieuwe pogingen of fouten bij het
ontleden. Voor de vijf profielen komen alle dertig gecontroleerde tellingen
overeen met het rapport van de kit. De controle vergelijkt BFCL, gewone
taken en de vier uitkomsten uit de eerste tabel van deze sectie.

## De archieven controleren

Gebruik de afzonderlijke kopie van de kit op de Spark. De controles
lezen de opgeslagen resultaten en tonen alleen totalen. Ze sturen geen
nieuwe verzoeken naar het model.

```sh
kit="$HOME/.cache/neutrino-2-bench"
run="$kit/runs/smoke-n2-r86-tensor-draft-think"
PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages" \
    nice -n 19 python3 -BS tools/check_quality.py "$run" \
    --compare "$kit/runs/smoke-n2-r86-exact-draft-think"
python3 -B tools/check_speed.py --json "$run"
```

De kantoorreeks gebruikt de vijf BFCL-categorieën en twee simulaties.
De eerste map is steeds de referentie voor de gepaarde tellingen.
De vier andere mappen zijn bestaande archieven op dezelfde Spark.

```sh
export PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages:$PWD/tools"
office="$kit/runs/office-n2-r68-exact-draft-think"
old="$HOME/spark-bench-kit/runs"
nice -n 19 python3 -BS tools/check_quality.py "$office"
python3 -B tools/check_speed.py --json "$office"
nice -n 19 python3 -BS tools/compare_office.py --simulation "$office" \
    "$old/mistral-5-flash-422b-k2-think" "$old/qwen38-tf-nvfp4-think" \
    "$old/qwen38-flash-next-fp4-local" "$old/qwen38-flash-next-tf"
```
