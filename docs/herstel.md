# Wanneer het denken geen plaats laat voor een antwoord

Powered by Neutrino, Fermion Research

**Eerst waren 348 van de 524 antwoorden strikt juist en klaar vóór
de tokenlimiet. Met twee ingrepen waren dat er 409.** We begrensden
de denkfase. Daarna kreeg elke vraag met een lange,
exacte herhaling in het zichtbare antwoord één nieuwe poging. We
rekenden alle pogingen mee voor de kosten. Er bleven vier antwoorden
over die de limiet bereikten.

[De volledige proef](#de-volledige-proef-op-524-vragen) · [De tweede poging](#eén-nieuwe-poging-bij-een-alarm) · [Zelf testen zonder archief](herstel-testen.md)

In de [Nederlandse instructietest](nederlands.md#nederlandse-instructies-volgen)
kreeg de gebruiker bij 95 van de 524 vragen geen tekst te zien. Toch gebruikte
Neutrino-2 telkens alle 32.768 uitvoertokens. **Bij 90 van die 95 vragen
herhaalde het model exact hetzelfde patroon gedurende minstens 80 % van
de interne tekst.** Alleen die 95 lege antwoorden kostten 3.112.960 van
de 3.853.393 uitvoertokens.

## Welke vragen liepen vast?

We zochten in de laatste 4.096 bytes van de interne tekst naar de kortste
exacte periode van hoogstens 1.024 bytes. Daarna keken we hoe ver
het patroon terugging. Bij de 429 vragen met zichtbare tekst
vonden we nooit zo'n interne cyclus. De test op [herhaalde woordreeksen](nederlands.md#herhaling-aan-het-einde)
meet iets anders. Ook een korte gevarieerde passage kan een exacte cyclus
doorbreken.

| Eis | Vragen zonder zichtbare tekst | Daarvan met een exacte cyclus |
|---|---:|---:|
| Een letter een bepaald aantal keren gebruiken | 22/33 | 22/22 |
| Volledig in hoofdletters antwoorden | 14/25 | 14/14 |
| Minstens een van beide | 34/56 | 34/34 |
| Geen van beide | 61/468 | 56/61 |

Twee vragen stellen beide eisen. De eerste twee rijen overlappen dus.
We kozen deze indeling nadat we de resultaten bekeken hadden. Het verschil tussen
60,7 % en 13,0 % wijst op een verband met de taak. Het toont niet aan wat
de eerste herhaling veroorzaakt.

Ook bij de andere modellen vonden we dat patroon, zij het bij minder
vragen. Bij Mistral op `high` vonden we een exacte interne cyclus bij
9 van de 10 lege antwoorden, bij Muse op `xhigh` bij 23 van de 24.
Neutrino bleef bij respectievelijk 8 en 17 van die **lege** antwoorden
ook stil. Bij Mistral en Muse vonden we evenmin zo'n interne cyclus bij
vragen met zichtbare tekst.

**De zichtbare tekst kan zelf ook vastlopen.** Neutrino bereikte
12 keer de uitvoerlimiet nadat het al aan het antwoord begonnen was.
Tien van die antwoorden eindigden met een exacte cyclus van tekst.
Vier van de tien kregen toch een strikt punt. We vermelden daarom
afzonderlijk hoeveel antwoorden strikt slagen én eindigen voor de limiet.

## Wat de engine doet

Bij `medium` zet de [basisversie van de engine](https://github.com/jan-bures/neutrino2-pascal/tree/9b2de976480a5f4feae3499ff2af390f2bf6d5c9)
de waarde 0,45 in de instructie aan het model. In r86 was er geen
afzonderlijke grens voor het denken. Daardoor kon een lus alle ruimte
opgebruiken. Bij temperatuur nul kiest de decoder telkens het
waarschijnlijkste token. Op dat pad past hij de herhalingsstraf niet toe.
Om het effect van die straf te meten, moeten we de temperatuur dus eerst
apart veranderen.

[Fermion beschrijft in de modelkaart](https://huggingface.co/FermionResearch/Neutrino-2)
bij `medium` een denkgrens van 4.096 tokens en een controle op lussen.
De [modelkaart van Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini#7-bias-risks-and-limitations)
vermeldt herhaling als beperking van het basismodel. Onze proef onderzoekt
de eigen implementatie op de Spark. We hebben de methode van Collider
niet gereconstrueerd en we kunnen de oorzaak niet toeschrijven aan de
compressie, de laagherhaling of één specifieke kernel.

Alle invoeren waren korter dan de tensordrempel van 1.024 tokens.
Bij naar schatting 67 van de 90 interne cycli begon het terugkerende
patroon al voor positie 1.024, met de vraag meegeteld. Het lokale
aandachtsvenster hoefde dus niet vol te zijn om dat patroon te zien.

### Eerst de opgeslagen tekst opnieuw tellen

De volgende schatting gebruikt de lokale tokenizer op de opgeslagen tekst.
Dat levert niet noodzakelijk dezelfde tokenreeks op als tijdens de generatie.
Bij lange antwoorden met zichtbare tekst verschilde de totaaltelling tot
elf tokens, inclusief de tekens van het chatsjabloon.

| Regel toegepast op de interne tekst | Zou ingrijpen bij 95 lege antwoorden | Bij 429 zichtbare antwoorden | Daarvan strikt juist |
|---|---:|---:|---:|
| Grens van 2.048 denktokens | 95 | 8 | 6 |
| Grens van 4.096 denktokens | 95 | 0 | 0 |
| Exacte cyclus tot aan 4.096 denktokens | 89 | 0 | 0 |

De mediaan van het eerste alarm lag bij 1.664 denktokens. De langste
geschatte denkfase voor een zichtbaar antwoord telde 3.484 tokens.
Zeven strikt geslaagde antwoorden gebruikten in totaal minstens 4.096
tokens. Een limiet van 4.096 op **alle** uitvoer zou ook die antwoorden
kunnen inkorten.

## De twee opties vanaf r87

Met het [tensorprofiel](../tensor-draft.env) blijft herstel standaard uit.
Voeg aan een gewone chatvraag het veld `n2_recovery` toe om per verzoek
te kiezen. Gebruik daarbij `medium` en gewone tekst, zonder tools of
een opgelegd JSON-formaat. Bij onverenigbare opties antwoordt de server
met HTTP 400. Ook een uitdrukkelijke `null` is ongeldig. Laat het veld
weg of gebruik `off` om herstel uit te schakelen.

| Waarde | Gedrag |
|---|---|
| `off` of veld weglaten | De gewone decoder, inclusief het aparte interne uitvoerkanaal. |
| `budget` | Sluit het denken af na 4.096 intern gegenereerde inhoudstokens. |
| `cycle` | Dezelfde grens. Controleer daarnaast om de 128 denktokens of de laatste 1.024 token-ID's een exacte periode van hoogstens 256 hebben. |

De [controle](../engine/thinking_guard.h) telt per verzoek de keuzes van
het hoofdmodel. De schuivende controle begint bij elk nieuw denkblok
opnieuw. De grens van 4.096 geldt over de blokken heen. Zodra het zichtbare
antwoord begint, blijft dat antwoord ongemoeid.

Bij een ingreep kiest de [decoder](../patches/recovery.patch) drie tokens uit
het chatsjabloon. Die beëindigen de interne boodschap, beginnen de
modelboodschap en openen het tekstkanaal. Daarna schrijft het model zelf
het antwoord. De drie tokens tellen mee voor de totale limiet. Als er geen
ruimte meer is voor de volledige overgang en minstens één modelkeuze,
begint de decoder er niet aan.

De keuze valt voordat de decoder een voorstel van de draft aanvaardt.
Zo volgen het model, de KV-cache, de toestand van de convoluties en de
draft dezelfde tokenreeks. Ingrijpen bij het versturen van de tekst zou te
laat komen. De decoder kan dan al meerdere tokens aanvaard hebben.
Na een gedwongen overgang kan het model geen nieuw denkblok openen.

Bij `budget` en `cycle` houdt de server het interne kanaal achter, ook
bij streaming en ook als de grens niet bereikt wordt. Het veld
`usage.n2_recovery` geeft de aanleiding (`none`, `budget` of `cycle`),
het aantal getelde denktokens, het aantal opgelegde sjabloontokens en
de gevonden periode. Vraag bij streaming om `stream_options.include_usage`.
Een model kan in het tekstkanaal nog steeds een slechte uitleg schrijven,
zich herhalen of geen bruikbaar antwoord geven.

## Hoe de vergelijking werkt

De officiële scores van r86 blijven staan. We gebruiken dezelfde
524 vragen en 803 instructies in een aparte proef. We laten het archief en
alle kandidaten nog eens beoordelen met de geïnstalleerde controles van
NL-IFEval. We zetten de seed van de taaldetector op 0 en die van de
instructiecontrole per vraag en beoordelingswijze op 1234.

| Beoordeling van dezelfde antwoorden van r86 | Strikt per vraag | Soepel per vraag | Strikt per instructie | Soepel per instructie |
|---|---:|---:|---:|---:|
| Officieel | 355/524 | 360/524 | 562/803 | 570/803 |
| Opnieuw met vaste seeds | 354/524 | 359/524 | 561/803 | 568/803 |

Bij twee letteropgaven valt de opgegeven letter buiten a–z. De controle
kiest dan een willekeurige letter. Bij één ervan veranderde de strikte
score. Bij de 24 vragen die alleen hoofdletters of kleine letters eisen,
verwacht de controle ook Engels. Bij de herbeoordeling kwam de vorm bij
15 antwoorden overeen en kregen 14 daarvan toch geen punt. We passen de
score hiervoor niet aan.

We vergelijken opgaven per paar. We tellen winst en verlies apart,
net als leeg gebleven, afgekorte en voltooide antwoorden. De tijd tot
zichtbare tekst stopt bij de eerste tekst die meer bevat dan witruimte.
Lege antwoorden hebben geen tijd tot zichtbare tekst. Ze tellen wel mee
in de totale duur.

De kleine selectie telt zes stille gevallen met een cyclus, twee zonder
en acht geslaagde controles, waaronder de vier langste voltooide
treffers. De selectie is doelgericht. Voor de extra proef met zestien
nieuwe Nederlandse vragen controleren we alleen telbare eisen aan
letters, hoofdletters, woorden en getallen. Die proef meet geen stijl
of grammatica.

De [controles op de decoder](herstel-testen.md#wat-de-decoder-op-de-spark-koos)
gaven dezelfde 50.290 tokenkeuzes met en zonder draft. Ook met één of
vier gesprekken bleven de keuzes dezelfde. Dat gold op de zestien
geselecteerde vragen. De kleine proef vergelijkt ook een hogere
temperatuur en een herhalingsstraf.

## De volledige proef op 524 vragen

**Met `cycle` eindigden 387 van de 524 antwoorden vóór de limiet
én voldeden ze aan alle strikte eisen.** Bij de herbeoordeling van
r86 waren dat er 348. De winst kwam volledig van de 95 opgaven die
eerder geen zichtbare tekst opleverden. Alle 429 eerder zichtbare
antwoorden bleven bij beide ingrepen letterlijk gelijk.

We testten beide opties op 27 december 2026 op r89 met het tensorprofiel,
draft v4 en vier gesprekken tegelijk. De invoer was bij alle vragen
korter dan 1.024 tokens. De server gebruikte dus het exacte invoerpad.
De getallen tussen haakjes zijn 95%-Wilsonintervallen in procenten.

| Stand | Vragen strikt | Vragen soepel | Instructies strikt | Instructies soepel | Strikt én klaar |
|---|---:|---:|---:|---:|---:|
| r86, vaste seeds | 354/524 (63,43–71,43) | 359/524 | 561/803 | 568/803 | 348/524 (62,26–70,32) |
| `budget` | 398/524 (72,11–79,42) | 407/524 | 663/803 | 674/803 | 384/524 (69,33–76,89) |
| `cycle` | 403/524 (73,11–80,31) | 411/524 | 670/803 | 681/803 | 387/524 (69,93–77,43) |

Een strikt punt kan ook komen van een antwoord dat midden in een
herhaling de limiet van 32.768 tokens bereikt. Zo slaagden bij
`cycle` 16 afgekorte antwoorden, waaronder 12 met een exacte lus
op het einde. In de laatste kolom hierboven tellen ze niet mee.

| Stand | Geen tekst | Tekst afgekapt | Daarvan met een exacte lus | Afgekapt met strikt punt | Uitvoertokens |
|---|---:|---:|---:|---:|---:|
| r86, vaste seeds | 95 | 12 | 10 | 6 | 3.853.393 |
| `budget` | 0 | 40 | 37 | 14 | 1.946.254 |
| `cycle` | 0 | 41 | 37 | 16 | 1.833.380 |

### Wat gebeurde er met de 95 lege antwoorden?

| Uitkomst bij de 95 vragen | Alleen de grens | Vroeg alarm en grens |
|---|---:|---:|
| Tekst verschenen | 95/95 | 95/95 |
| Klaar vóór de limiet | 67/95 | 66/95 |
| Strikt punt | 44/95 | 49/95 |
| Strikt én klaar | 36/95 (28,79–47,94) | 39/95 (31,70–51,10) |
| Exacte lus in de zichtbare tekst | 27/95 | 27/95 |
| Strikte instructies | 102/160 | 109/160 |
| Mediaan tot eerste leesbare tekst | 50,58 s | 28,42 s |

Bij `cycle` kwam het vroege alarm 89 keer, na mediaan 1.664
denktokens. De herhaalde reeks was mediaan 23 tokens lang. Bij de
zes andere vragen greep de grens van 4.096 in. Geen van beide
ingrepen kostte een eerder voltooid strikt antwoord. In beide
standen eindigden 27 van de 95 nieuwe teksten zelf in een lus.
De tien zichtbare lussen uit de oorspronkelijke reeks bleven ook
bestaan. Een grens aan het denken verhelpt dat probleem dus maar
ten dele.

De vooraf gekozen regel wees `cycle` aan voor de woordproef. Bij vijf
vragen gaf alleen `cycle` een juist en voltooid antwoord, bij twee
alleen `budget`. Dat kleine verschil is onzeker (tweezijdige exacte
toets van McNemar, p = 0,453). Tegenover de herbeoordeelde antwoorden
van r86 won `cycle` 39 keer en verloor het geen enkele keer
(p < 0,001). Dit zijn dezelfde opgaven waarop we de grens kozen.

### Hoeveel tijd en tokens kostte het?

Over alle 524 vragen gebruikte `cycle` **52,4 % minder uitvoertokens**
dan r86, `budget` 49,5 % minder. Alleen al de 37 zichtbare lussen
kostten bij `cycle` 1.212.416 tokens, 66,1 % van de uitvoer. De
proef met de vaste grens duurde 2 u 14 min 12 s. Met vroege detectie
duurde ze 2 u 11 min 27 s. We testten eerst de vaste grens en
daarna de vroege detectie. De server meldde respectievelijk 16.120
en 16.244 hergebruikte invoertokens. De tijden komen uit één uitvoering per
stand. De oude benchmark gebruikte een andere client.

De mediaan tot de eerste leesbare tekst over alle vragen bedroeg
16,50 s met de vaste grens en 15,43 s met vroege detectie. Het
95e percentiel daalde van 68,26 naar 50,68 s. De oorspronkelijke
meting hield het tijdstip van de eerste zichtbare tekst niet bij.

## Controle op andere vragen

We legden de proefopzet vast terwijl de oorspronkelijke FlemBench-reeks
nog liep. De woordvragen van [FlemBench](https://huggingface.co/datasets/Goomey/flembench)
speelden geen rol bij de keuze van de grens, het venster of de periode.
Na afloop controleerden we de [394 woordparen](nederlands.md#flembench).
We tellen de treffers op Belgische woorden en op woorden uit Nederland
apart.

Eerst schatten we op de opgeslagen tekst hoe vaak de grens, het vroege
alarm of beide zouden ingrijpen bij een leeg, een zichtbaar of een
juist antwoord. Een alarm op positie 4.096 valt hier onder de vaste
grens. Deze schatting vraagt geen nieuwe uitvoer van het model.

| Woorden | Geen antwoord | Exacte periode op het einde | Vroeg alarm voor 4.096 | Denkgrens van 4.096 | Ingrepen bij zichtbare antwoorden |
|---|---:|---:|---:|---:|---:|
| België | 92/394 | 72/92 | 61/92 | 92/92 | 0/302 |
| Nederland | 120/394 | 108/120 | 94/120 | 120/120 | 0/274 |
| Samen | 212/788 | 180/212 | 155/212 | 212/212 | 0/576 |

De test op bytes aan het einde vond bij 180 van de 212 lege antwoorden
een intern patroon. De vroegere controle op token-ID's zou naar
schatting al bij 155 gevallen ingrijpen. De vaste grens zou alle 212
bereiken. De tellers overlappen. Bij geen van de 576 zichtbare
antwoorden zou een van de twee ingrepen afgaan.

Voor de nieuwe proef kozen we `cycle` op basis van de 524 instructievragen.
Die stand leverde de meeste strikte treffers vóór de tokenlimiet op.
We behielden de oorspronkelijke vraagtekst, de volgorde van de opties,
de parser en de juiste antwoordletter. We bewaarden de eerste meting
apart en gaven het model **één poging per woord**.

Het interval voor de verandering in het gezamenlijke percentage neemt
één woordpaar als eenheid. Per paar is de bijdrage het verschil in
aantal treffers gedeeld door twee. We gebruiken de standaardfout over
de 394 bijdragen met een factor 1,96.

### Resultaat op de 394 woordparen

Op 27 december van 22.14 tot 23.07 uur (CET) beantwoordde r89 met
het tensorprofiel en draft v4 alle 788 vragen. De parser herkende
elke keuze. Geen antwoord bereikte de limiet van 32.768 tokens of
eindigde in een exacte lus.

| Woorden | Oorspronkelijk, r86 | Met `cycle`, r89 | Juist bij eerder lege antwoorden |
|---|---:|---:|---:|
| België | 189/394 (43,08–52,90) | 228/394 (52,94–62,64) | 39/92 |
| Nederland | 199/394 (45,59–55,42) | 252/394 (59,10–68,54) | 53/120 |
| Samen | 388/788 (45,92–52,56) | **480/788 (57,54–64,28)** | **92/212** |

Tussen haakjes staan de 95%-intervallen in procenten. Per land
gebruiken we het Wilson-interval. De totaalscore steeg van 49,24 %
naar 60,91 %. Op basis van de 394 paren is dat **11,68 procentpunt
winst** (95%-interval van 9,41 tot 13,94). Bij 86 paren steeg het
aantal treffers, bij 308 bleef het gelijk. Geen enkel paar verloor
een treffer.

Bij 144 paren waren beide keuzes juist, bij 84 alleen de Belgische,
bij 108 alleen de Nederlandse en bij 58 geen van beide. Het verschil
tussen België en Nederland blijft onzeker (−6,09 procentpunt,
95%-interval van −12,97 tot 0,78, exacte toets van McNemar p = 0,097).

De ingreep kwam precies bij de 212 eerder lege antwoorden. Bij 155
ervan herkende de server vroeg een lus, na mediaan 2.048 denktokens.
De overige 57 bereikten de denkgrens van 4.096 tokens. Alle 576 eerder
zichtbare teksten bleven letterlijk gelijk. De winst kwam dus volledig
van de nieuwe antwoorden. Daarvan waren er nog 120 fout.

De [proef](herstel-testen.md) duurde 52 min 52 s en vergde 873.873
uitvoertokens, **88,0 % minder** dan de oorspronkelijke 7.265.618.
De eerste leesbare tekst verscheen na mediaan 11,61 s. Het 95e
percentiel was 40,59 s.

## Als de zichtbare tekst zich herhaalt

De ingreep in de decoder eindigt zodra de zichtbare tekst begint.
Daarom testten we op 27 december een tweede stap, los van de keuze
tussen `budget` en `cycle`. Bij die proef kijkt de client na elke
512 nieuwe bytes naar de laatste 4.096 bytes zichtbare UTF-8-tekst.
Als ze exact een patroon van hoogstens 1.024 bytes herhalen, gaat
het alarm af. De grens ligt in bytes omdat de client tekst ontvangt.
De engine zelf kan de token-ID’s controleren.

Bij het teruglezen van de oorspronkelijke 524 antwoorden van r86
ging het alarm af bij tien van de twaalf afgebroken zichtbare antwoorden.
De mediaan van het eerste alarm lag op 7.424 bytes. Bij geen van de
417 voltooide antwoorden ging het af. De overige 95 antwoorden waren
leeg. Met een venster van 8.192 bytes vonden we dezelfde tien gevallen,
pas na mediaan 11.776 bytes. Bewuste herhaling kan zo’n alarm ook
uitlokken. De test beoordeelt de betekenis van de tekst niet.

Na de volledige proef met beide denkgrenzen pasten we de eerder
vastgelegde selectieregel toe. Van de gekozen stand kreeg **elke**
vraag met een zichtbaar alarm precies één nieuwe poging, ook als het
eerste antwoord al een punt kreeg. De vraag, denkgrens en seed bleven
gelijk. De temperatuur ging van 0 naar 0,6 en de herhalingsfactor van
1 naar 1,05. Het tweede antwoord telde altijd, ook als het slechter was.
Voor de kosten tellen beide pogingen mee. De eerste poging lieten we
helemaal uitlopen om te meten of de tekst zich vanzelf herstelde.
Een tweede poging kan opnieuw tot 32.768 tokens kosten.

Dit is een verkennende proef. We kozen het venster nadat we de
oorspronkelijke antwoorden zagen en testen het op dezelfde vragen.
De temperatuur en de herhalingsfactor veranderen tegelijk. We kunnen
de uitkomst dus niet aan een van beide toeschrijven. We meten de
werkelijke kosten van twee volledige pogingen. Die tijden gelden alleen
als je de eerste poging laat uitlopen.

De [detector](../tools/visible_loop.py) werkt ook op losse stukken tekst.
Maak per antwoord een nieuw object en geef uitsluitend het zichtbare
tekstveld door. Het resultaat is de positie van het eerste alarm of
`None`. De detector herhaalt zelf geen verzoek. Pas dit enkel toe op
gewone tekst, nooit op een handeling of een tooloproep.

```python
# Run from the repository root.
import sys
sys.path.insert(0, "tools")
from visible_loop import VisibleLoop

detector = VisibleLoop()
for fragment in ["een korte zin", " gevolgd door", " nog een zin"]:
    if detector.feed(fragment) is not None:
        break
```

### Eén nieuwe poging bij een alarm

Bij 38 van de 524 antwoorden van `cycle` sloeg de detector aan,
na mediaan 4.864 bytes. Daar zaten alle 37 antwoorden bij die in
een exacte lus eindigden. **Eén alarm kwam bij een antwoord dat
vanzelf correct eindigde.** Bij elk van de 38 hebben we de tweede
poging laten tellen. Alle 38 tweede pogingen eindigden zonder nieuw
alarm en vóór de limiet. Daarvan waren er 23 strikt juist.

| Uitkomst | `cycle` | `cycle` en één nieuwe poging bij een alarm |
|---|---:|---:|
| Vragen strikt | 403/524 | 413/524 (75,11–82,10) |
| Vragen soepel | 411/524 | 421/524 |
| Instructies strikt | 670/803 | 684/803 |
| Instructies soepel | 681/803 | 695/803 |
| Strikt én klaar | 387/524 | **409/524 (74,31–81,39)** |
| Klaar vóór de limiet | 483/524 | 520/524 |
| Exacte zichtbare lus op het einde | 37/524 | 0/524 |
| Modelverzoeken | 524 | 562 |
| Uitvoertokens over alle pogingen | 1.833.380 | 1.911.276 |
| Totale duur | 2 u 11 min 27 s | 2 u 18 min 21 s |

Bij elf opgaven won de tweede poging een strikt punt, bij één
ging er een verloren. Van de antwoorden die al juist én voltooid
waren, ging geen enkel punt verloren. Er kwamen er 22 bij. De
vier afgekorte antwoorden kregen alle vier een strikt punt.
Bij ‘strikt én klaar’ tellen die vier niet mee. Van de 95 oorspronkelijk
lege antwoorden eindigden er nu 93 vóór de limiet. Daarvan waren er
54 strikt juist.

De laatste antwoorden samen telden 694.397 uitvoertokens. Dat getal
laat de eerste poging bij elk van de 38 alarmen weg. Voor de kosten tellen
we 1.833.380 tokens van de hele eerste reeks plus 77.896 tokens
van de herkansingen. Dat is **50,4 % minder** dan de 3.853.393
tokens van r86. De extra verzoeken kostten 6 min 54 s. In deze proef
lieten we elke eerste poging uitlopen. De volgende proef meet wat er
gebeurt als de client de verbinding bij het eerste alarm al sluit.

### De verbinding sluiten bij een zichtbare lus

De [voorbeeldclient](../tools/guarded_text.py) houdt een antwoord in het
geheugen tot het klaar is. Bij het eerste alarm sluit hij de verbinding.
Hij stelt de oorspronkelijke vraag één keer opnieuw met dezelfde
denkgrens, temperatuur 0,6 en herhalingsfactor 1,05. Bij een tweede
alarm geeft hij geen tekst terug. Dat geldt ook voor een leeg of
afgekapt antwoord. Een leesfout, een tooloproep of een onverwacht
intern kanaal breekt de proef af zonder nieuwe poging.

```python
import sys
sys.path.insert(0, "tools")
from guarded_text import ask

reply = ask("Hoeveel is 17 plus 25? Geef alleen het getal.", mode="cycle")
print(reply.text == "42", len(reply.alarms), round(reply.elapsed, 2))
```

Dit werkt alleen voor gewone tekst met de eigen server op de lokale
machine. De gebruiker wacht tot de controle van het hele antwoord klaar
is. Stroom je de tekst meteen door, dan kan iemand al een deel van het
eerste antwoord gelezen hebben. Een geannuleerd verzoek levert ook
geen volledige tokentelling op. Daarom meten we hier de totale tijd
met de eventuele tweede poging erbij.

Op r89 probeerden we dit met `cycle` op de tien vragen waarvan de
zichtbare tekst in de oorspronkelijke reeks in een lus belandde.
Bij alle tien sloot de client de verbinding na het alarm. Het alarm
kwam na mediaan 7.424 bytes. Bij alle tien eindigde de tweede poging
zonder nieuw alarm en voor de limiet. **Zeven van de tien antwoorden
waren ook strikt juist.** De eerste poging was telkens afgebroken.
Die tien tellen dus niet als tien gewonnen punten.

Met vier gelijktijdige vragen duurde de hele proef 3 min 54 s.
Per vraag duurden beide pogingen samen mediaan 82,3 seconden. Dit
is een gerichte test van het afbreken en opnieuw proberen op bekende
gevallen. De proef zegt niets over het aantal valse alarmen bij andere
vragen. Met het oorspronkelijke archief kun je ze als volgt herhalen.

```sh
kit="$HOME/.cache/neutrino-2-bench"
dutch="$kit/runs/dutch-n2-r86-tensor-draft-think"
PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages:$PWD/tools" \
  python3 -BS tools/guarded_text.py --port 8894 --archive "$dutch" --mode cycle
```

## Zelf testen

De [proef met zestien nieuwe Nederlandse vragen](herstel-testen.md)
werkt zonder benchmarkarchief. Je vindt er ook de controle van de
decoder, de mislukte proeven en de opdrachten voor de volledige reeksen.
