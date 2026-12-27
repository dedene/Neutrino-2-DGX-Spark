# Eerdere snelheidsmetingen van Neutrino-2 op één GB10

Powered by Neutrino, Fermion Research

De [huidige resultaten](../README.md#vijf-snelheidsproeven-met-r86)
gebruiken een recentere build. De metingen hieronder tonen de stappen
van de eerste draaiende server tot en met r68.

## Eerste meting op 26 december 2026

De geïsoleerde kopie van `spark-bench-kit` draaide `speed` in de modus
`medium` met drie varianten per taak, vier onafhankelijke CUDA-streams,
FP16 KV, blokken van 256 tokens en dezelfde revisie r2 voor beide metingen.
De draft mocht maximaal zeven tokens voorstellen met drempel 50 %.

| Maatstaf in tokens/s | Zonder draft | Met draft |
|---|---:|---:|
| Gewogen decode bij één gesprek | 80,4 | 94,6 |
| Code | 84,8 | 113,7 |
| Engels | 82,5 | 88,3 |
| Nederlands | 83,3 | 87,8 |
| Tooloproep | 84,3 | 153,1 |
| Lange context | 68,8 | 72,2 |
| Eén gesprek inclusief inlezen | 82,5 | 138,0 |
| Vier gesprekken samen inclusief inlezen | 132,9 | 180,4 |
| Prefill bij circa 960 tokens | 970 | 948 |
| Prefill bij circa 7.275 tokens | 747 | 746 |
| Prefill bij circa 28.900 tokens | 402 | 401 |

De gewogen decode combineert vijf soorten taken. De paralleltest gebruikt eigen
prompts en telt de inleestijd mee. De taken en antwoordlengtes verschillen,
waardoor die twee cijfers niet onderling uitwisselbaar zijn. Bij de langste
invoer duurde het 71,80 s zonder draft en 72,15 s met draft tot het eerste token.
De engine reserveerde respectievelijk 21.942 en 22.770 MiB, waarvan
4 × 4.259,7 MiB voor de KV-cache.

## Acht snelheidsproeven met r6

Dezelfde kit draaide op 26 december tussen 11.39 en 12.09 uur acht keer
`speed` op `medium`. De invoer varieerde van 951 tot 967, van 7.256 tot 7.280
en van 28.877 tot 28.942 tokens. De drie laatste kolommen geven de
invoersnelheid tot het eerste token. Alle snelheden staan in tokens/s.
De labels verwijzen naar `tune-n2-r6-<label>-think` op de Spark.

| Label | Blok | Gewogen decode | x1 incl. invoer | x4 samen incl. invoer | Prefill 1K | 7K | 29K |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 512 | 86,5 | 88,3 | 133,5 | 1.466 | 1.314 | 1.021 |
| plain-b4 | 512 | 86,0 | 89,0 | 194,8 | 1.417 | 1.316 | 1.015 |
| draft-b4 | 512 | 118,8 | 179,2 | 211,9 | 1.293 | 1.304 | 1.012 |
| draft | 512 | 117,7 | 167,1 | 190,8 | 1.397 | 1.302 | 1.010 |
| chunk1024 | 1.024 | 117,7 | 146,8 | 194,5 | 1.466 | 1.330 | 1.029 |
| conf75 | 1.024 | 110,8 | 135,2 | 182,0 | 1.431 | 1.325 | 1.029 |
| conf30 | 1.024 | 124,9 | 159,4 | 198,3 | 1.432 | 1.322 | 1.027 |
| max3 | 1.024 | 116,1 | 132,5 | 187,5 | 1.445 | 1.328 | 1.032 |

`plain` gebruikt alleen het hoofdmodel. Bij `b4` voegt de engine tot vier
gesprekken samen voor verificatie en wacht daar maximaal 4,5 ms op. Met
draft gelden standaard zeven voorstellen en een drempel van 50 %. De laatste
drie rijen wijzigen telkens één instelling naar 75 %, 30 % of drie voorstellen.
Overal draaien de expertkernels op MMA 32 met vier query’s per groep voor
attention. Elk gesprek kreeg een eigen cache van 131.072 tokens.

Bij circa 29.000 invoertokens duurde het 27,97 tot 28,65 seconden tot het
eerste token. De verschillen binnen die smalle marge volstaan niet om een
winnaar aan te wijzen. Voor vier gesprekken had het samenvoegen duidelijk
meer effect. Zonder draft steeg de totale snelheid met 46 %, met draft met
11 %. Elke paralleltest leverde precies 2.048 uitvoertokens op. De aparte
x1-test met 512 tokens is gevoelig voor de tekst die het model genereert en
hoe vaak de draft juist voorspelt.

`tools/check_speed.py` rekende de tijden, aantallen en gewogen snelheden
opnieuw uit. In elk van de acht proeven waren de drie gesimuleerde tooltaken
correct, inclusief alle acht oproepen met hun argumenten. Bij 10 of 11 van
de 15 getimede antwoorden bereikte het model de tokenlimiet. Vier of vijf
keer ontbraken zowel zichtbare tekst als een tooloproep. Interne tokens tellen
mee voor de snelheid. De kwaliteit vraagt daarom een aparte meting.

## Acht snelheidsproeven met r24

Op 26 december tussen 13.45 en 14.11 uur draaide `speed` opnieuw op
`medium`, met blokken van 4.096 tokens. De getallen zijn tokens/s. De
laatste kolom toont hoeveel tijd verliep tot het eerste token bij 28.913
tot 28.945 invoertokens. De labels horen bij `tune-n2-r24-<label>-think`.

| Label | Gewogen decode | x1 incl. invoer | x4 samen incl. invoer | Prefill 1K | 7K | 29K | Wachttijd 29K |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 88,1 | 90,7 | 194,8 | 1.527 | 1.689 | 1.358 | 21,28 s |
| exact-draft | 126,6 | 153,9 | 250,9 | 1.613 | 1.656 | 1.328 | 21,78 s |
| tensor-draft | 126,1 | 165,7 | 232,6 | 1.587 | 2.217 | 2.055 | 14,09 s |
| tensor-plain | 87,4 | 90,6 | 193,1 | 1.562 | 2.259 | 2.084 | 13,87 s |
| draft-solo | 125,0 | 141,1 | 210,7 | 1.552 | 1.656 | 1.336 | 21,65 s |
| draft-nopack | 127,8 | 155,2 | 206,5 | 1.541 | 1.644 | 1.334 | 21,69 s |
| draft-conf50 | 126,4 | 147,2 | 252,5 | 1.644 | 1.635 | 1.331 | 21,74 s |
| draft-wait750 | 125,3 | 158,5 | 238,6 | 1.534 | 1.647 | 1.335 | 21,66 s |

De eerste vier rijen vergelijken de twee rekenwijzen met en zonder draft.
`exact-draft` bundelt de stappen van beide modellen voor maximaal vier
gesprekken. De engine wacht daarvoor tot 4,5 ms. De draft stelt per ronde
tot zeven tokens voor met een drempel van 30 %. De vier overige rijen
wijzigen telkens één keuze tegenover `exact-draft`.

- `draft-solo` bundelt niets. `draft-nopack` bundelt enkel het hoofdmodel.
  Bij vier gesprekken lag de gezamenlijke snelheid in die proeven 16 en
  18 % lager dan met beide modellen gebundeld.
- `draft-conf50` verhoogt de drempel naar 50 %. De x4-snelheid scheelt
  minder dan 1 %, te weinig om de standaard te wijzigen.
- `draft-wait750` beperkt het wachten tot 0,75 ms. De vier gesprekken
  leverden samen 238,6 tokens/s op.

Alle acht proeven gebruikten dezelfde gewichten. De gewogen decode omvat
vijf soorten opdrachten met drie herhalingen. Voor x1 en x4 meet de kit
telkens één reeks met respectievelijk 512 en 2.048 uitvoertokens.
Voor prefill deelt de kit de mediaan van het aantal invoertokens door de
mediane tijd tot het eerste token van drie aanvragen per lengte.
De controle telde in elke proef 3/3
geslaagde tooltaken met 8/8 juiste oproepen. Bij 10 of 11 van 15 antwoorden
haalde het model de tokenlimiet. Vier of vijf keer ontbrak zichtbare uitvoer.

## Vijf snelheidsproeven met r55

Bij ongeveer 29.000 invoertokens met draft verscheen het eerste token in de
tensorstand na **11,93 seconden**. In de exacte stand duurde dat **19,56
seconden**. De [profielen van de kernels](prefill.md) verklaren de winst
tegenover r24 en vermelden ook de proeven die geen tijd bespaarden.

De kit gebruikte opnieuw drie herhalingen per invoerlengte, met telkens
andere tekst. De drie lange aanvragen in de tensorstand met draft duurden
11,91 tot 11,95 s tot het eerste token. In de exacte stand met draft was
dat 19,50 tot 19,69 s. Alle snelheden in de tabel zijn in tokens/s, x4 is het
totaal. De labels horen bij `tune-n2-r55-<label>-think`.

| Profiel | Invoer ~960 | ~7.300 | ~28.900 | Eerste token bij ~28.900 | Gewogen decode | x1 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 1.669 | 1.749 | 1.493 | 19,37 s | 87,3 | 91,4 | 197,0 |
| exact-draft | 1.598 | 1.728 | 1.478 | 19,56 s | 123,6 | 197,6 | 242,3 |
| tensor-plain | 1.689 | 2.557 | 2.445 | 11,83 s | 87,4 | 90,1 | 194,0 |
| tensor-draft | 1.759 | 2.533 | 2.424 | 11,93 s | 125,5 | 158,9 | 237,8 |
| draft-nopack | 1.541 | 1.710 | 1.468 | 19,70 s | 127,0 | 172,4 | 207,9 |

De korte invoer valt onder de grens van 1.024 tokens voor het tensorpad.
Verschillen in die kolom zeggen dus niets over de Tensor Cores. Bij lange
invoer bespaart de tensorstand met draft 39 % wachttijd tegenover de exacte
stand met draft. De draft zelf versnelt vooral de uitvoer. De x1-meting
hangt sterk af van hoeveel tokens het hoofdmodel per voorstel aanvaardt.

Alle vijf profielen haalden 3/3 tooltaken met 8/8 juiste oproepen. Bij
`draft-nopack` bereikten 11/15 antwoorden de limiet, bij de andere vier
profielen 10/15. Bij elk profiel bleven 5/15 antwoorden zonder zichtbare
tekst of tooloproep. Decode telt ook de tokens die het model aan redeneren
besteedt. Een hoge snelheid garandeert dus geen bruikbaar antwoord.

## Vijf snelheidsproeven met r61

Voor lange invoer geeft de experimentele tensorstand met draft de beste
combinatie van een korte wachttijd en snelle uitvoer. De standaardstand
blijft exact met draft. Bij 28.915 invoertokens verscheen het eerste token
na **19,44 s** (19,35–19,44). In de tensorstand met draft was dat **11,55 s**
(11,52–11,58) voor 28.896 tokens. Dat scheelt 7,89 s of 40,6 %.

| Profiel | Invoer ~960 | ~7.300 | ~28.900 | Eerste token bij ~28.900 | Gewogen decode | x1 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 1.611 | 1.753 | 1.493 | 19,35 s | 87,3 | 90,8 | 195,5 |
| exact-draft | 1.653 | 1.737 | 1.488 | 19,44 s | 127,2 | 164,6 | 231,1 |
| tensor-plain | 1.756 | 2.676 | 2.522 | 11,46 s | 87,2 | 90,8 | 181,2 |
| tensor-draft | 1.641 | 2.651 | 2.501 | 11,55 s | 128,0 | 141,5 | 235,9 |
| draft-nopack | 1.698 | 1.728 | 1.475 | 19,62 s | 124,4 | 172,3 | 209,8 |

De vijf profielen van 26 december gebruikten dezelfde instellingen als
r55, met labels `tune-n2-r61-<profiel>-think`. De kit neemt per invoerlengte
de mediaan van drie metingen. De snelheden staan in tokens/s. Gewogen
decode telt de uitvoer na het eerste token over de verschillende taken.
De afzonderlijke x1- en x4-proeven tellen de invoertijd mee voor 512 en
2.048 uitvoertokens. Bij x4 staat de som voor vier gesprekken. Onder de
grens van 1.024 invoertokens gebruiken beide standen dezelfde berekening.

De draft maakt vooral verschil bij decode. In de tensorstand leverde hij
47 % meer gewogen uitvoertokens per seconde op. Bij vier gesprekken in de
exacte stand haalde de engine 231,1 tokens/s met gedeelde draftberekeningen
en 209,8 met afzonderlijke berekeningen. De x1-snelheid schommelt met de
aanvaarding van voorstellen. De invoer verschilde ook tussen proeven.

Alle profielen haalden 3/3 gesimuleerde tooltaken met 8/8 juiste oproepen
en argumenten. In de standaardstand bereikten 11/15 antwoorden de limiet,
in de andere profielen 10/15. Respectievelijk 5, 4, 6, 5 en 4 van de 15
antwoorden in de tabel hadden geen zichtbare tekst of oproep. Het gaat om
korte budgetten van 256 tot 512 tokens, inclusief interne tokens.
De [gepaarde metingen en controles](prefill.md#van-r55-naar-r61)
scheiden de effecten van de nieuwe kernels en de gewijzigde precisie.

## Vijf snelheidsproeven met r68

Bij ongeveer 29.000 invoertokens verkort de tensorstand met draft de
wachttijd met **7,89 seconden** tegenover de standaardinstelling. Drie
metingen per profiel gaven 11,13 tot 11,19 s voor 28.939 tokens in de
tensorstand en 18,99 tot 19,09 s voor 28.912 tokens in de exacte stand.

| Profiel | Invoer ~960 | ~7.300 | ~28.900 | Eerste token bij ~28.900 | Gewogen decode | x1 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 1.799 | 1.750 | 1.519 | 19,05 s | 86,7 | 90,2 | 195,2 |
| **exact-draft** | 1.609 | 1.750 | 1.518 | 19,05 s | 124,5 | 150,9 | 229,8 |
| tensor-plain | 1.659 | 2.753 | 2.610 | 11,09 s | 87,3 | 90,4 | 193,9 |
| tensor-draft | 1.501 | 2.680 | 2.593 | 11,16 s | 125,1 | 169,7 | 237,0 |
| draft-nopack | 1.564 | 1.733 | 1.515 | 19,10 s | 123,3 | 183,4 | 214,4 |

De vijf proeven van 26 december 2026 staan in de aparte benchkit onder
`tune-n2-r68-<profiel>-think`. De kit geeft snelheden in tokens/s.
Voor invoer telt de tijd tot het eerste token. De tabel toont de mediaan
per lengte. Onder 1.024 tokens gebruikt ook de tensorstand de exacte
berekening. De gewogen decode telt de tokens na het eerste token van
vijftien antwoorden. De aparte proeven x1 en x4 tellen de invoertijd mee
voor respectievelijk 512 en 2.048 uitvoertokens. x4 is het totaal over
vier gesprekken. De invoer en het aandeel aanvaarde voorstellen variëren.
Eén losse x1-meting is daardoor geen goede reden om een profiel te kiezen.

De draft versnelt de gewogen decode met ongeveer 43 % in beide standen.
Bij vier gesprekken haalde de exacte stand 7,2 % meer tokens/s met
gebundelde draft dan met afzonderlijke voorstellen (`draft-nopack`).
De engine gebruikt telkens blokken van 4.096 invoertokens, `N2_GROUP=8`,
`N2_MMA=32`, vier plaatsen en `medium`. Met draft gelden zeven voorstellen
en een drempel van 30 %. De gewichten van het hoofdmodel blijven gelijk.

Elk profiel haalde alle drie de gesimuleerde tooltaken met acht juiste
oproepen en argumenten. In elk profiel bleven 5/15 antwoorden zonder
zichtbare tekst of oproep. Bij de korte budgetten van 256 tot 512 tokens
tellen de interne tokens mee. De twee tensorprofielen bereikten 11/15
keer de limiet, de andere drie 10/15 keer.

De [gepaarde kernelproeven](prefill.md#van-r61-naar-r68) vergelijken
telkens één wijziging met dezelfde invoer.
