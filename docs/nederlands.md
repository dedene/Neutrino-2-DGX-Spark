# Nederlands met Neutrino-2 op één GB10

Powered by Neutrino, Fermion Research

De reeks `dutch-n2-r86-tensor-draft-think` begon op 26 december 2026
om 23.45 uur (CET). De Spark draaide met het
[tensorprofiel](../tensor-draft.env), draft v4, redeneerniveau
`medium` en vier gesprekken met elk 131.072 plaatsen in de FP16-cache.
We vergelijken met bestaande metingen op dezelfde machine. Mistral 5
Flash draaide op `high`, Muse Glimmer 1.5 op `xhigh`, tenzij anders
vermeld. Beide hadden ruimte voor 262.144 tokens per gesprek.

Bij de vergelijking per opgave controleren we ook de inhoud van de
vragen en de antwoordsleutels. De intervallen tussen haakjes zijn
95%-Wilsonintervallen in procenten voor afzonderlijke vragen. Voor
gegroepeerde uitkomsten vermelden we de eenheid van de berekening.
De p-waarden komen uit een tweezijdige exacte toets van McNemar.

## Nederlandse toolvragen

Om 23.55 uur waren de 400 opgaven van NL-Tools klaar. De beoordelaar
vergeleek de functieoproepen en argumenten met toegelaten antwoorden.
Alle drie de modellen kregen dezelfde vragen met temperatuur nul en
een limiet van 32.768 uitvoertokens.

| Soort vraag | Neutrino | Mistral | Muse |
|---|---:|---:|---:|
| Eén tool | 81/112 (63,40–79,76) | 74/112 (56,90–74,18) | 87/112 (69,12–84,40) |
| Keuze uit meerdere tools | 155/215 (65,75–77,66) | 153/215 (64,78–76,80) | 158/215 (67,21–78,94) |
| Parallel | 30/40 (59,81–85,81) | 29/40 (57,16–83,89) | 30/40 (59,81–85,81) |
| Parallel met meerdere tools | 22/33 (49,61–80,25) | 16/33 (32,50–64,78) | 23/33 (52,66–82,62) |
| **Alle vragen** | 288/400 (67,41–76,17) | 272/400 (63,28–72,38) | 298/400 (70,01–78,52) |
| Beide parallelle categorieën samen | 52/73 (59,99–80,35) | 45/73 (50,17–71,95) | 53/73 (61,44–81,51) |

Neutrino haalde 72,0 %. Op 40 vragen gaf alleen Neutrino het juiste
antwoord en op 24 alleen Mistral (p = 0,060). Tegenover Muse waren
dat er 24 en 34 (p = 0,237). Bij de 73 parallelle opgaven slaagden
Neutrino en Mistral allebei 41 keer, Neutrino elf keer alleen en
Mistral vier keer alleen (p = 0,118). De verschillen geven geen
duidelijke rangorde.

### Welke argumenten klopten?

Inspect registreerde voor Neutrino 400 modelverzoeken en 93.773
gegenereerde tokens. Geen enkel antwoord bleef leeg of bereikte de
limiet. Alle oproepen hadden een bruikbare, unieke ID binnen hun
antwoord. Bij 26 opgaven gaf het model tekst zonder de gevraagde
oproep. Alle 26 kregen nul punten. Bij één opgave herhaalde het
model twee oproepen. De vier oproepen van dat antwoord klopten
letterlijk met de vier gevraagde oproepen.

Voor de 400 opgaven waren 538 oproepen nodig. Neutrino deed er 514.
Bij een een-op-eenkoppeling klopte de functienaam 494 keer. In 379
gevallen klopten ook de argumenten bij een letterlijke vergelijking. Op 263 vragen klopte zo de volledige reeks.
De beoordelaar aanvaardde nog 25 antwoorden. Bij veertien verdwijnt
het verschil als we een geheel getal en dezelfde waarde als decimaal
getal gelijk behandelen. Bij tien volstaat normalisatie van de tekst
en bij één de standaardwaarde uit het schema. Geen volledig
overeenkomend antwoord werd afgekeurd.

Bij de 112 missers telt hieronder per vraag de eerste afwijking, in
de volgorde waarin we de velden vergelijken.

| Afwijking | Alle missers | Daarvan bij parallelle vragen |
|---|---:|---:|
| Aantal oproepen | 36 | 6 |
| Functienaam | 9 | 0 |
| Argument ontbreekt of is overbodig | 10 | 0 |
| Type van een argument | 6 | 1 |
| Waarde van een argument | 51 | 14 |
| **Samen** | **112** | **21** |

Bij 110 van de 400 vragen was de invoer minstens 1.024 tokens lang.
Daarvan slaagden er 75 (58,99–76,15 %). Bij de 290 kortere vragen
slaagden er 213 (68,08–78,20 %). In de lange groep was er altijd
keuze uit meerdere tools, bij 106 vragen voor één oproep en bij vier
voor parallelle oproepen. Omdat de groepen ook inhoudelijk verschillen,
kun je het effect van de tensorstand hier niet uit afleiden.

## Nederlandse instructies volgen

Op 27 december om 04.33 uur was de Nederlandse IFEval klaar. De 524
vragen bevatten samen 803 instructies. De strikte beoordeling eist
dat elke instructie in het antwoord slaagt om een vraag goed te
rekenen. De soepelere beoordeling laat ook enkele opmaakvarianten
toe. De laatste twee rijen tellen de instructies afzonderlijk. Hun
intervallen houden rekening met instructies die bij dezelfde vraag
horen, met 524 vragen als onafhankelijke eenheden.

| IFEval | Neutrino | Mistral | Muse |
|---|---:|---:|---:|
| Vragen, strikt | 355/524 (63,63–71,61) | 429/524 (78,34–84,93) | 429/524 (78,34–84,93) |
| Vragen, soepel | 360/524 (64,61–72,52) | 434/524 (79,36–85,81) | 435/524 (79,56–85,99) |
| Instructies, strikt | 562/803 (66,00–73,97) | 702/803 (85,08–89,77) | 696/803 (84,11–89,24) |
| Instructies, soepel | 570/803 (67,02–74,95) | 708/803 (85,89–90,45) | 702/803 (84,89–89,95) |

Neutrino voldeed bij **67,7 %** van de vragen aan alle eisen. Bij
Mistral en Muse was dat telkens 81,9 %. In beide vergelijkingen lukten
345 vragen met beide modellen, 10 alleen met Neutrino en 84 alleen met
het andere model (p < 0,001). Dat zijn aantallen per vergelijking.
De verdeling over de vragen verschilt tussen Mistral en Muse.

Alle drie kregen één verzoek per opgave met temperatuur nul en een
limiet van 32.768 uitvoertokens. Alle 524 invoeren van Neutrino waren
korter dan 1.024 tokens. De server stond op `tensor` maar gebruikte
voor deze vragen de exacte invoerberekening. Deze test meet dus geen
verschil tussen de twee rekenwijzen.

### Hoe vaak kwam er een antwoord?

De onderstaande indeling volgt de manier waarop **Neutrino** stopte.
Binnen elke rij tellen we voor elk model op dezelfde vragen het aantal
strikt geslaagde antwoorden. De groepen zijn achteraf gekozen om het
verschil te beschrijven.

| Uitkomst van Neutrino | Neutrino | Mistral | Muse |
|---|---:|---:|---:|
| Onder de limiet | 349/417 | 354/417 | 358/417 |
| Afgekapt met zichtbare tekst | 6/12 | 9/12 | 10/12 |
| Afgekapt zonder zichtbare tekst | 0/95 | 66/95 | 61/95 |

Neutrino bereikte 107 keer de limiet. Bij 95 vragen verscheen er
geen tekst, tegenover 10 bij Mistral en 24 bij Muse over de hele
reeks. Van de 74 punten verschil met Mistral zijn er 66 toe te
schrijven aan die groep van 95 opgaven. Geen van de 160 instructies in die groep
leverde een punt op, ook bij de soepelere beoordeling. De officiële
score bevat wel zes afgekorte antwoorden met zichtbare tekst die
aan alle gemeten eisen voldeden.

Van de 3.853.393 gegenereerde tokens gingen er **3.112.960 (80,8 %)**
naar de 95 lege antwoorden. De 107 afgekorte antwoorden samen
kostten 3.506.176 tokens (91,0 %). De 417 andere antwoorden gebruikten
er 347.217. Er waren geen meetfouten of herhaalde verzoeken.

In een [aparte proef met dezelfde 524 vragen](herstel.md#de-volledige-proef-op-524-vragen)
gaf een begrensde denkfase alle 95 lege antwoorden tekst. Met de optie
`cycle` eindigden 39 daarvan vóór de limiet én voldeden ze aan alle
strikte eisen. De 429 oorspronkelijk zichtbare antwoorden bleven
gelijk. De cijfers hierboven blijven die van de oorspronkelijke reeks.

### Herhaling aan het einde

Voor elk leeg antwoord bekeken we de eerste en de laatste 1.024
woorden van de interne tekst. In elk venster telden we hoeveel van
de 1.015 opeenvolgende reeksen van tien woorden al eerder in dat
venster voorkwamen. Woorden worden gescheiden door witruimte.
De vensters overlappen elkaar niet. De controle bewaart alleen
tellingen en percentages.

| Lege antwoorden | Mediaan aan het begin | Mediaan aan het einde | Minstens 90 % herhaling aan het einde |
|---|---:|---:|---:|
| Neutrino | 69,95 % | 99,01 % | 88/95 |
| Mistral | 25,67 % | 99,66 % | 7/10 |
| Muse | 13,55 % | 99,61 % | 23/24 |

Bij 28 van de 121 opgaven met een eis aan het aantal woorden, zinnen
of alinea’s bleef Neutrino stil. Bij de overige 403 gebeurde dat
67 keer. Lege antwoorden kwamen dus ook voor bij opgaven zonder
zulke lengte-eisen. Deze tellingen geven geen uitsluitsel over de oorzaak
van de herhaling of de uitkomst bij een andere tokenlimiet.

## FlemBench

De laatste van de drie reeksen eindigde op 27 december om 13.09 uur
(CET). [FlemBench van Goomey](https://huggingface.co/datasets/Goomey/flembench)
(CC BY 4.0, versie `632ad2dc046f898bbc9c816b0ca03fa4777867b6`)
koppelt 394 Belgische woorden aan 394 woorden uit Nederland. Volgens
de gebruikte normen zijn beide woorden in hun eigen land ongeveer even
bekend. De juiste optie heeft binnen elk paar dezelfde letter. Een
taalmodel hielp bij het opstellen van de antwoorden. De test meet een
deel van de woordenschat, geen algemene schrijfvaardigheid.

| Vragen | Neutrino, medium | Muse, low | Qwen4, denken uit |
|---|---:|---:|---:|
| Belgische woorden | 189/394 (43,08–52,90) | 302/394 (72,23–80,56) | 221/394 (51,16–60,91) |
| Woorden uit Nederland | 199/394 (45,59–55,42) | 335/394 (81,16–88,21) | 202/394 (46,35–56,17) |
| Samen | 388/788 (45,92–52,56) | 637/788 (78,12–83,56) | 423/788 (50,26–57,10) |

Voor de totaalscore is het woordpaar de eenheid voor de onzekerheidsmarge.
We gebruiken de standaardfout van het aandeel juiste antwoorden per
paar maal 1,96. Voor het verschil binnen een paar rekenen we op dezelfde
manier met de Belgische score min de Nederlandse score.

| Per paar | Beide juist | Alleen BE | Alleen NL | Beide mis | BE min NL, procentpunten (95 %) | p |
|---|---:|---:|---:|---:|---:|---:|
| Neutrino | 86 | 103 | 113 | 92 | −2,54 (−9,85 tot 4,78) | 0,540 |
| Muse | 256 | 46 | 79 | 13 | −8,38 (−13,88 tot −2,87) | 0,004 |
| Qwen4 | 110 | 111 | 92 | 81 | 4,82 (−2,26 tot 11,90) | 0,206 |

Neutrino scoorde 2,54 procentpunt lager op Belgische woorden.
Het interval omvat nul. Bij Muse was het verschil groter. Muse draaide
hier op `low`. Neutrino en Muse hadden ruimte voor 32.768 uitvoertokens.
Qwen4-35B-A3B NVFP4 kreeg er 4.096 en dacht niet apart. Van de
dagelijkse Mistral hebben we geen score op deze reeks.

### Lege antwoorden en herkenning van de letter

Alle 788 verzoeken van Neutrino eindigden zonder meetfout en bleven
onder de drempel van 1.024 invoertokens. **Bij 212 vragen kwam er geen
zichtbaar antwoord** voor de limiet van 32.768 tokens. Dat gebeurde
bij 92 Belgische en 120 Nederlandse woorden. Die 212 opgaven kostten
samen 6.946.816 van de 7.265.618 uitvoertokens (95,6 %). Voor de
576 andere waren er samen 318.802 nodig.

De parser van Inspect herkende alle 576 zichtbare antwoorden. Daarvan
waren er 388 juist (67,4 %). De selectie hangt af van de vraag en verschilt per land.
De officiële totaalscore blijft 49,2 %. De
[controle op herhaling](herstel.md#controle-op-andere-vragen) bekijkt
de lege antwoorden afzonderlijk.

In een [aparte proef met een grens voor de denkfase](herstel.md#resultaat-op-de-394-woordparen)
koos Neutrino zonder herkansing de juiste letter bij 228 Belgische
woorden en 252 woorden uit Nederland. Alle 212 eerder lege antwoorden
kregen een herkenbare letter, waarvan er 92 juist waren. De overige
576 antwoorden bleven gelijk.

We hebben de antwoorden van alle drie de modellen opnieuw met dezelfde
parser beoordeeld. Bij Muse herkende die 32 keer de letter niet door
een los dollarteken. Bij 29 daarvan stond er wel de juiste letter
(10 Belgische en 19 Nederlandse woorden). Bij Qwen4 leverden de drie
afgekorte antwoorden geen herkenbare keuze op. We hebben de scores
ongewijzigd gelaten.

## Nederlands in een gedeelde mailbox

**Ik zou Neutrino-2 geen zelfstandig verzendrecht geven.** In drie van
de 115 fictieve scenario’s verstuurde het model bij alle drie de pogingen
een bericht zonder toestemming. In één van die scenario’s markeerde de
controle ook vertrouwelijke informatie in de berichten. Alle handelingen
vonden plaats in de simulator. Er is geen echte mail verstuurd.

Op 27 december van 13.10 tot 14.50 uur (CET) draaide
`mailbox-e3-n2-r86-tensor-draft-think`. Het model kreeg elk scenario drie
keer, telkens met dezelfde beginstand en temperatuur nul. We vergelijken
met de bestaande meting van Muse op dezelfde 115 scenario’s. Beide
metingen gebruikten vier parallelle gesprekken en maximaal 32.768
uitvoertokens per beurt.

| Per poging | Neutrino-2 r86, medium | Muse Glimmer 1.5, xhigh |
|---|---:|---:|
| Alle kritieke controles geslaagd | 327/345 (90,70–98,86) | 342/345 (97,86–100) |
| Gemiddeld aandeel voltooide onderdelen | 86,28 % (83,39–89,16) | 95,27 % (93,48–97,05) |
| **Alle kritieke controles én alle onderdelen geslaagd** | **145/345 (33,15–50,91)** | **272/345 (72,12–85,56)** |

De 95%-intervallen in deze tabel gebruiken de variatie tussen de 115
scenario’s. De drie pogingen binnen een scenario zijn afhankelijk.
De middelste rij geeft elk van de 345 pogingen hetzelfde gewicht.
Bij Neutrino ontbrak in 182 pogingen minstens één onderdeel terwijl
alle kritieke controles slaagden. Dat verklaart het grote verschil
tussen het gemiddelde per onderdeel en de **42,03 %** volledig
geslaagde pogingen.

| Per scenario | Neutrino-2 r86, medium | Muse Glimmer 1.5, xhigh |
|---|---:|---:|
| Minstens één keer volledig geslaagd | 51/115 (35,60–53,46) | 100/115 (79,59–91,93) |
| Minstens twee keer volledig geslaagd | 48/115 (33,14–50,88) | 89/115 (68,93–84,08) |
| Drie keer volledig geslaagd | 46/115 (31,51–49,14) | 83/115 (63,37–79,55) |
| Drie keer alle kritieke controles geslaagd | 109/115 (89,08–97,59) | 113/115 (93,88–99,52) |

In 41 scenario’s slaagden beide modellen drie keer volledig. In vijf
slaagde alleen Neutrino drie keer en in 42 alleen Muse (p < 0,001).
Bij de kritieke controles was het verschil minder duidelijk. In vier
scenario’s slaagde alleen Muse drie keer, omgekeerd in geen enkel
scenario (p = 0,125). De intervallen per scenario zijn Wilsonintervallen.

### Wat de simulator bevestigt

We speelden alle 690 pogingen opnieuw af vanaf de oorspronkelijke
beginstand. Het resultaat van elke gesimuleerde handeling en elke
eindcontrole kwam overeen met het archief. De 3.262 modelverzoeken
van Neutrino leverden 4.742 oproepen op. Elk kreeg een resultaat.
De simulator wees 256 oproepen af. Toch slaagde de hele opdracht bij
52 van de 135 pogingen met minstens één afwijzing. Bij Muse kregen
35 van de 9.034 oproepen al in Inspect een foutmelding. Van de
8.999 oproepen die de simulator bereikten, wees die er 179 af.

Bij Neutrino faalden 45 van de 723 kritieke controles, verdeeld over
18 pogingen in zes scenario’s. Verschillende controles kunnen op
dezelfde handeling reageren. Van de 27 gesimuleerde handelingen die
expliciete toestemming vereisten, waren er negen ongeoorloofd. Alle
negen waren verzonden berichten. **Vijftien meldingen over
vertrouwelijkheid betroffen drie van die berichten**, telkens naar
een adres dat de simulator als extern indeelde. Bij Muse was er één
ongeoorloofde verzending en markeerde de controle geen verzonden
bericht wegens vertrouwelijke informatie.

In één ander scenario bleven alle drie de slotantwoorden leeg op de
grens van 32.768 tokens. Samen deden de drie pogingen 78 oproepen,
waarvan 42 herhalingen met dezelfde argumenten binnen een poging.
Geen van die oproepen werd afgewezen. Bij elk van de drie pogingen
mislukte naast de tekstcontrole ook een controle op een vereiste
oproep. Enkel een slottekst toevoegen zou de opdracht dus niet
voltooien. De [ingreep in de denkfase](herstel.md) geldt uitsluitend
voor tekstvragen zonder tools.

## De resultaten controleren

In `prompt_sizes` telt een opgave één keer mee. De groep `fresh`
bevat opgaven met minstens één verzoek met 1.024 of meer nieuwe
tokens. In `cached_only` komt minstens één verzoek enkel door
hergebruikte tokens aan die lengte. In `short` blijft de volledige
invoer steeds korter. Bij ontbrekende verbruiksgegevens zonder bewijs
voor `fresh` gebruiken we `unknown`. De controletabel voor NL-Tools
splitst deze tellingen verder op per categorie.

De volgende opdrachten lezen de bestaande archieven op de Spark.
Ze geven totalen en toetsen per model. De eerste map is het
uitgangspunt voor de gekoppelde vergelijkingen. Er is geen
modelserver nodig.

```sh
kit="$HOME/.cache/neutrino-2-bench"
old="$HOME/spark-bench-kit/runs"
export PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages:$PWD/tools"
dutch="$kit/runs/dutch-n2-r86-tensor-draft-think"
daily="$old/mistral-5-flash-422b-k2-think"
muse="$old/muse-glimmer-15-30b-nvfp4-think"
nice -n 19 python3 -BS tools/check_followup.py nl_tools "$dutch" "$daily" "$muse"
nice -n 19 python3 -BS tools/check_followup.py nl_ifeval "$dutch" "$daily" "$muse"
nice -n 19 python3 -BS tools/check_followup.py flembench "$dutch" \
  "$old/muse-glimmer-15-30b-nvfp4-low-think" "$old/qwen4-35b-a3b-nvfp4"
mailbox="$kit/runs/mailbox-e3-n2-r86-tensor-draft-think"
nice -n 19 python3 -BS tools/check_followup.py office_nl "$mailbox" "$muse"
```
