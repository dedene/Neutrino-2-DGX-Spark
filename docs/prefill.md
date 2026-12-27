# Wat de prefill van Neutrino-2 nog kost op de GB10

Powered by Neutrino, Fermion Research

## Van r24 naar r55 op 26 december 2026

Bij 28.920 tokens daalde de rekentijd van de exacte variant met **6,8 %** en
die van de experimentele tensorvariant met **14,3 %**. De grootste winst zit in
attention. Bij tensor kosten de experts intussen meer tijd dan attention.

De tabel toont één profiel per versie op de Spark. De invoer is telkens
dezelfde synthetische reeks, zonder draft. De engine verwerkt zeven blokken van 4.096
tokens en een rest van 248. We meten de tijd per invoertoken in µs. De laatste
kolom geeft de snelheid inclusief het meetwerk. Zie de
[API-metingen](../README.md) voor de wachttijd van een gebruiker.

| Berekening | Projecties | Attention | Experts | Overige tijd | Totaal | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| r24 exact | 188,69 | 303,43 | 135,66 | 91,45 | 719,23 | 1.390 |
| r50 exact | 188,14 | 265,38 | 125,99 | 91,25 | 670,76 | 1.491 |
| r55 exact | 190,30 | 263,81 | 120,91 | 95,61 | 670,63 | 1.491 |
| r24 tensor | 126,21 | 131,43 | 136,08 | 84,25 | 477,97 | 2.092 |
| r50 tensor | 107,44 | 89,36 | 126,54 | 85,66 | 409,00 | 2.445 |
| r55 tensor | 107,35 | 90,34 | 122,33 | 89,73 | 409,75 | 2.441 |

De projecties omvatten QKV, de bijbehorende poort en positie, de
uitvoerprojectie en de rotatie. De kolom voor experts omvat de twee
projecties, activatie, rotatie, som en korte convolutie. De overige tijd
omvat onder meer de menging van eerdere toestanden, de poorten tussen
herhaalde lagen, normalisatie, voorbereiding van de KV-cache en de tijd op
de CPU. CUDA-events meten de deelbewerkingen. De timer op de CPU meet
het geheel. Daardoor telt de kolom met overige tijd ook meetkosten mee.

De verschillen tussen r50 en r55 vallen in de spreiding van de totale
duur. Zonder de meetpunten per onderdeel daalde de tijd in een eerdere
gepaarde proef met de kleinere buffers van 406,59 en 407,47 naar 402,57
en 403,44 µs per token bij 28.920 tokens. Bij 8.192 tokens was dat van
375,75 en 373,72 naar 370,88 en 370,22 µs. De volgorde was A, B, B, A.
Een verschil van ongeveer 1 % is te klein om voor elke vraag te garanderen.

## De afstand tot het rekenplafond

Het aantal laagbezoeken is 48. De 12 middelste lagen komen elk drie keer
aan bod. We gebruiken de afzonderlijk gemeten pieken voor FP32, FP16 met
FP32-accumulatie en INT8 met INT32-accumulatie uit de
[hardwaremetingen](../README.md#hoeveel-rekenruimte-blijft-er-over).
Het gemengde pad gebruikt twee FP16-termen om de invoer te benaderen.
De projecties voor K en V blijven op FP32. We tellen beide termen mee.

| Raming in tokens/s op 28.920 tokens | Exact | Tensor |
|---|---:|---:|
| Enkel matrixwerk, elke stap op pieksnelheid | 5.556 | 9.098 |
| Idem, plus de gemeten overige tijd van r55 | 3.629 | 5.009 |
| Idem, met geheugenverkeer voor de experts en hergebruik in L2 | 3.217 | 4.257 |
| Idem, zonder dat hergebruik | 2.906 | 3.729 |
| Gemeten in de engine met meetpunten per onderdeel | 1.491 | 2.441 |

De eerste rij is opzettelijk optimistisch. Ze veronderstelt dat de GPU
achtereenvolgens op volle snelheid de drie soorten matrixwerk kan
uitvoeren. Uitpakken, softmax, onvolledige tegels, geheugenverkeer en
synchronisatie kosten daar nul tijd. Elke volgende raming houdt de overige
tijd uit de eerste tabel vast. De twee rijen met geheugenverkeer vervangen
alleen de rekentijd van de experts door het maximum van hun rekentijd en
de geraamde tijd voor hun gegevens. De rest van de projecties en attention
draait dan nog altijd op de theoretische piek.

**De twee geheugenscenario’s zijn geen betrouwbaarheidsinterval.** Ze
veronderstellen onafhankelijke, uniforme keuzes van acht uit 128 experts.
Voor een groep van *n* tokens is het geraamde aandeel gelezen experts
1 − (120/128)ⁿ. We rekenen met 213,91 GB/s voor de tussenbuffers en
228,13 GB/s voor het lezen van de gewichten. Er zijn geen tellers voor
werkelijk DRAM-verkeer in deze proef.

Bij de standaardinstellingen van r55 kosten de expertgewichten in dit
model 4,465 MB per token. In totaal gaat het over 8.563.540.992 bytes
per volledige set over de 48 passages, waarvan 2.886.147.072 bytes voor de
codes en schaalfactoren van de tweede projectie. Die projectie leest
haar gewichten voor elke groep van maximaal 1.024 tokens opnieuw. De
tussenbuffers vragen samen 8,90 MB per token als herhaalde lezingen uit
L2 komen en 16,02 MB als ze telkens naar DRAM moeten. Met de gewichten
erbij vergt dit 61,20 of 94,46 µs, tegenover 25,92 µs voor het zuivere
INT8-rekenwerk. De werkelijke expertfase duurde 120,91 of 122,33 µs.

Het eerste zinvolle tussendoel voor de tensorvariant is 400 µs per token,
oftewel 2.500 tokens/s. Dat vraagt bij r55 nog 9,75 µs winst op deze
inleestest. Als alleen de experts 20 % minder tijd vergen, geeft dat
2.595 tokens/s. Voor dezelfde tijdwinst in alleen de projecties is het
2.575 tokens/s, in alleen attention 2.553. De API voegt nog kosten toe.

## Wat werkte, wat viel af?

### Attention

- **r25–r29.** Een inproduct over twee, vier of acht lanes verdelen won
  hoogstens 2 % op lange invoer en verloor tijd op korte. Zestien uitgelijnde
  query’s samen verwerken en het volgende blok sleutels en waarden al tijdens
  de berekening inladen werkte beter. Bij positie 28.672 kostte één volledige
  laag 36,05 µs per token, tegenover 42,88 tot 44,35 µs. Bij positie nul
  steeg de tijd van 0,67 naar 1,35 µs. De exacte versie kiest deze kernel pas
  vanaf een blok dat op positie 2.048 of later begint, met meer dan 32 rijen
  en `N2_GROUP=8`. De volgorde van de 16 deelsommen blijft behouden.
- **r30–r36.** De experimentele versie deelt sleutels en waarden over drie
  koppen en 32 globale of 16 lokale query’s. Asynchrone kopieën en de nieuwe
  indeling van het gedeelde geheugen brachten de totale tijd voor attention
  van 131,74 naar 112,22 µs per token. De snelste variant gebruikte
  ook lokaal geheugen om het tekort aan registers op te vangen.
- **r32, r38 en r43.** Eén GPU-blok per token voegt de deelsommen samen en
  verwerkt ook de laatste Hadamardtransformatie. De tensorvariant bewaart
  alleen de twee delen die ze gebruikt. Bij 8.192 tokens daalde de tijd
  voor attention van 79,93 naar 75,98 µs en in de exacte variant van 169,07
  naar 167,61 µs. Acht andere lokale varianten waren trager.
- **r46, r48 en r53.** De relatieve posities één keer per blok klaarzetten
  in gedeeld geheugen bracht de tensorvariant van 109,92 en 113,87 naar
  89,41 en 92,37 µs op 28.920 tokens. In de exacte stand loonde dit enkel
  bij het lokale venster. Een andere manier om de sleutels met
  `ldmatrix.x2` in te lezen gaf in tien varianten geen duidelijke winst.

### Projecties en blokgrootte

- **r31, r34 en r40.** Bredere tegels voor de exacte projecties kostten
  202 tot 264 µs in plaats van 189 µs bij 2.048 tokens. Het herschikken van
  de bestaande NF4-codes bij het starten hielp de tensorvariant wel. Bij
  28.920 tokens daalde de tijd voor QKV van 91,36 naar 78,55 µs. De vier
  gesprekken delen de extra 265.420.800 bytes. De codes zelf blijven intact.
- **r35.** Ook K en V met gemengde precisie berekenen bracht de totale tijd
  op 4.096 tokens van 419,57 naar 413,93 µs. De gemiddelde KL-divergentie
  tegenover de exacte versie op de vaste reeks van 2.215 tokens steeg van
  0,000984 naar 0,001453. We behielden de FP32-berekening voor K en V.
- **r44.** Met blokken van 2.048, 4.096, 8.192 en 16.384 tokens kostte de
  gemengde berekening respectievelijk 447, 441, 436 en 432 µs per token bij
  een totale invoer van 16.384 tokens. In de exacte stand steeg de tijd van
  630 naar 643 µs tussen 4.096 en 16.384. Een groter blok vergde bovendien
  meer geheugen en is niet gevalideerd met de draft. We hielden 4.096 aan.
- **r47.** De laatste rotatie combineert de twee FP16-termen meteen in het
  formaat voor de uitvoerprojectie als het aantal tokens een veelvoud van
  acht is. De tijd voor dat onderdeel daalde bij 8.192 tokens van 33,24
  tot 33,61 µs naar 28,14 tot 28,35 µs.

### Experts

- **r26 en r28.** Voorberekende sleutels van 16 bit vroegen 12,23 GB
  extra geheugen voor ongeveer 1,5 % winst op 8.192 tokens. Deelsommen
  per 64 rijen samenbrengen in L2 verhoogde de tijd voor de projecties
  van 126 naar 156 of 162 µs bij 4.096 tokens.
- **r33, r39 en r41.** Andere werkverdelingen tussen warps, grotere groepen
  bij de eerste projectie en het delen van uitgepakte gewichten via
  `ldmatrix` hielpen niet. Een van de proeven met twee samenwerkende warps
  vroeg 163 tot 166 µs voor de projecties, tegenover 125 µs.
- **r42 en r49.** De som over de acht experts en de korte convolutie delen
  nu één kernel. De laatste drie rijen gaan door naar de volgende groep.
  De vaste indeling van 32 rijen per expert laat ook de laatste tegel
  dezelfde instructies uitvoeren. De engine schrijft alleen de geldige
  rijen terug. In de test op 16.384 tokens daalde de totale tijd van
  420,61 en 421,80 naar 414,27 en 414,28 µs.
- **r51 en r54.** De tweede projectie verwerkt vanaf 768 tokens met
  `N2_MMA=32` groepen van maximaal 1.024 tokens en telkens 256 van
  de 2.304 uitvoerkanalen. Daardoor krimpt het actieve deel van de buffer
  bij 4.096 tokens van 288 naar 8 MiB. Dit is de hoeveelheid die tegelijk
  wordt aangesproken. De server reserveert nog altijd de oorspronkelijke
  buffer voor de andere paden. We vergeleken tien manieren om het werk
  te verdelen en veertien indelingen voor de convolutie.
- **r52.** Een tijdproef die kunstmatig één gewicht hergebruikt, liet zien
  hoeveel tijd het uitpakken kost. De uitkomst daarvan is onbruikbaar voor
  inferentie. Alle tien varianten die de juiste codes over vier warps deelden,
  waren trager dan het bestaande pad. De beste kwam op ongeveer 72 µs
  tegenover 55 à 56 µs voor de eerste projectie, omgerekend van twee lagen
  naar 48 passages.

## Controles op r55

Bij alle 21 deelmetingen van de exacte attention kwamen de gecontroleerde
waarden overeen, ook bij niet-uitgelijnde posities en bij een lokale
ringbuffer die al verschillende keren was rondgegaan.
[check_logits.cpp](../tools/check_logits.cpp) controleert de volledige
uitvoerverdeling op de gemeten posities en gebruikt ook gedeeltelijke
acceptaties. De vier proeven leverden samen **317.692.104 identieke logits** op.

| Invoertokens | Blok | Groep | Posities | Gelijke logits | Gedeeltelijke acceptaties |
|---:|---:|---:|---:|---:|---:|
| 2.215 | 257 | 2 | 337 | 67.419.546 | 21 |
| 2.215 | 4.096 | 4 | 337 | 67.419.546 | 21 |
| 4.439 | 2.049 | 8 | 385 | 77.022.330 | 24 |
| 28.925 | 4.096 | 8 | 529 | 105.830.682 | 33 |

De draftcontrole telde 5.908.680 identieke logits bij 180 voorstellen.
Op de API kwamen de 18 vergelijkingsvragen en 20 aanvragen in vijf groepen
van vier overeen met de seriële r6-controle zonder draft. De laatste vier
aanvragen verwerkten 1.103 tot 8.367 invoertokens en deelden 59
verificatiestappen. De controle omvat ook vaste toevalsreeksen en kijkt
naar de zichtbare antwoorden, ontlede tooloproepen en tellingen.

**Tensor tegenover tensor.** Op 1.381, 4.439, 8.359 en 28.905 tokens
vergeleken we r55 met r24 op dezelfde invoer en 32 opgelegde vervolgtokens.
De blokken telden respectievelijk 257, 1.023, 4.096 en 4.096 tokens.
Op alle 2.068.032 laagbezoeken koos de router dezelfde acht experts
in dezelfde volgorde. Alle 26.407.656 vergeleken logits waren identiek.
Dit controleert of de aanpassingen het eerdere tensorpad behouden. Tussen
de exacte en de tensorvariant blijven [afrondingsverschillen](baseline.md#van-r7-tot-r24)
bestaan.

## Van r55 naar r61

De tensorvariant zit nu rond het eerste tussendoel van 400 µs per token.
Zonder meetpunten in de kernels duurde de prefill van dezelfde 28.920 tokens
**3,1 % minder lang**. De exacte variant vertoonde geen duidelijke tijdwinst.
Ze blijft de standaard omdat ze de rekenvolgorde van de referentie behoudt.

| Invoertokens | r55 A₁ | r61 B₁ | r61 B₂ | r55 A₂ | Verschil in gemiddelde tijd |
|---:|---:|---:|---:|---:|---:|
| 8.192 | 369,02 | 357,34 | 357,72 | 367,72 | −2,9 % |
| 28.920 | 401,15 | 390,47 | 389,28 | 403,97 | −3,1 % |

Alle tijden zijn in µs per invoertoken in de engine, zonder draft, met de
volgorde A, B, B, A. De twee langste proeven met r61 komen overeen met
2.561 en 2.569 tokens/s. De API verwerkt ook het verzoek en de tokenizer.

| Met meetpunten bij 28.920 tokens | Projecties | Attention | Experts | Overige tijd | Totaal | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| r61 exact | 195,31 | 264,61 | 122,72 | 91,87 | 674,51 | 1.483 |
| r61 tensor | 102,84 | 91,20 | 122,69 | 82,55 | 399,28 | 2.505 |

Bij dezelfde rekenpieken als hierboven en met de overige tijd van r61
verschuift de raming voor tensor naar 5.196 tokens/s. Rekenen we ook het
geheugenverkeer van de experts mee, dan geeft dat 4.391 met hergebruik in
L2 en 3.831 zonder. De overeenkomstige ramingen voor exact zijn 3.679,
3.256 en 2.938. Ook die scenario’s laten de overige matrixbewerkingen
nog op pieksnelheid draaien. Alleen de expertfase op r61 tensor kost al
122,69 µs. De eerste projectie en activatie nemen 57,55 µs in beslag,
de rotatie 9,78 en de tweede projectie met optelling 55,36.

### Vijf proeven

- **r56.** De berekening van de attention sink verwerkt vier tokens en vier
  koppen tegelijk. De volgorde van de optellingen blijft gelijk. De
  voorbereiding van de KV-cache daalde van 16,45–16,60 naar 12,85 µs per
  token. Drie en zes koppen gaven vergelijkbare totaaltijden.
- **r57.** We rollen de lus voor de NF4-tabel vier keer uit en behouden één
  tabel. Bij 8.192 tokens daalde de tijd van 370,03 en 370,12 naar 362,03 en
  365,17 µs. Vier tot 32 kopieën van de tabel gaven geen vaste extra winst.
- **r58.** Smallere blokken en meer tokens tegelijk hielpen de poorten
  tussen de lagen niet. De controle kostte 40,22–40,62 µs, de combinatie
  van 192 en 384 kolommen 45,42 µs. De traagste variant gebruikte 448 bytes
  stack per thread en kostte 77,69 µs. Die aanpassingen zijn verworpen.
- **r59.** Vier warps delen de EoRA-correctie voor een blok van 16 tokens en
  128 kolommen. De 32 bewerkingen met FP32 blijven in dezelfde volgorde.
  Normalisatie, begrenzing en positieschaal van de query gebeuren meteen.
  Bij 8.192 tokens daalde de tijd van 362,41 en 359,89 naar 359,92 en 357,75 µs.
  Onvolledige blokken gebruiken het vorige pad.
- **r60.** De conversie van de invoer in de normalisatie opnemen verschoof
  vooral tijd tussen kernels. De bereiken van de totale duur overlappen
  (363–367 en 362–366 µs). We hielden de afzonderlijke conversie.

### Controles op r61

Alle 21 deelproeven voor exacte attention slaagden. Bij 554, 2.049, 2.215
(twee blokgroottes), 4.439 en 28.925 invoertokens waren **414.120.060
logits** van de exacte variant identiek aan de controle. De proeven
omvatten blokken van 127 en 128 tokens, net aan weerszijden van de grens
voor de nieuwe kernel. Ook de 5.908.680 waarden bij 180 draftvoorstellen
kwamen overeen.

Op de API kwamen de 18 losse en 20 gelijktijdige vragen overeen met de
seriële r6-controle zonder draft. De laatste vier aanvragen telden 1.103
tot 8.367 invoertokens en deelden 47 verificatiestappen. Bij de vergelijking
van de tensorvarianten van r55 en r61 bleven op de vier invoerlengtes
hierboven alle 2.068.032 keuzes van acht experts inclusief hun volgorde
en alle 26.407.656 logits gelijk. Dit zegt niets over het verschil tussen
tensor en exact.

## Hoe vaak pakt de GPU dezelfde gewichten uit?

De router kiest acht experts per token. Voor r61 hebben we de keuzes
opgeslagen in een tijdelijk geheugenbestand en per laag geteld. De
eerste proef gebruikt willekeurige tokennummers met een vaste seed. De
tweede gebruikt de eerste 28.920 tokens van 1.100 gesimuleerde logregels
met een korte opdracht. We vergelijken in beide gevallen groepen van
4.096 tokens, met een laatste groep van 248. Het gaat om synthetische
invoer. Andere tekst kan de verdeling veranderen.

| Invoer, tensor | Actieve experts per groep van de eerste projectie | Tegels per actieve expert | Benutte rijen | Benutte rijen tweede projectie |
|---|---:|---:|---:|---:|
| Willekeurige tokens | 71,70 | 13,23 | 95,27 % | 86,25 % |
| Logregels | 78,92 | 12,04 | 95,13 % | 85,08 % |

Elke tegel verwerkt maximaal 32 rijen en pakt de gewichten voor die
rijen opnieuw uit. Voor de logregels tellen we 364.789 tegels in de eerste
projectie en 407.889 in de tweede. De tweede projectie splitst het werk
op in groepen van maximaal 1.024 tokens. Een grotere groep zou hier
43.100 tegels uitsparen, maar de tussenresultaten passen dan minder goed
in L2. De exacte stand geeft vergelijkbare aantallen (364.798 en 408.062).
De routerkeuzes zelf kunnen tussen beide standen verschillen.

De aanname van uniforme routing overschat hier het aantal actieve
experts. Als de GPU de gewichten één keer per actieve expert per groep uit
het werkgeheugen haalt, vergen de logregels in de tensorstand 0,941 MB
voor de eerste en 1,557 MB voor de tweede projectie per invoertoken.
Bij elke tegel opnieuw lezen komt dat op 11,636 en 6,572 MB. Dit zijn
tellingen op basis van de modelindex, geen gemeten DRAM-waarden.

In de eerste aanname kosten de lezingen samen 10,95 µs bij 228,13 GB/s.
Met dezelfde tussenbuffers en overige kosten als in de r61-raming komen
we op 4.564 tokens/s met hergebruik en 3.962 zonder hergebruik van de
tussenbuffers. Voor exact wordt dat 3.350 en 3.014. Deze scenario’s
combineren de keuzes op de logregels met de eerder gemeten vaste kosten.

### Waarom we de tijdelijke expertcache verwierpen

In proef r63 pakte een afzonderlijke kernel de codes één keer per expert
uit en schreef hij ze in de volgorde die de INT8-matrixinstructie leest.
Voor twee experts neemt de buffer 10,125 MiB in. We testten 26 combinaties
met 1, 2, 4 of 8 experts tegelijk, 32, 48 of 64 rijen per tegel en twee
sets gewichten (lagen 0 en 11). Beide gebruikten dezelfde invoer en
routering van de laatste passage over 4.096 willekeurige tokens. Alle
uitvoerwaarden van de eerste projectie en activatie waren bitgelijk aan
de controle.

De snelste nieuwe versie kostte **80,25 en 78,38 µs per token**,
tegenover 55,35–55,84 en 56,15–57,18 voor de rechtstreekse berekening.
De meting omvat het uitpakken en de extra kernelaanroepen, omgerekend
naar 48 passages. Ze omvat geen CPU-tijd voor het plannen van de groepen.
Zelfs onder die gunstige aanname is de buffer trager. We hielden de
rechtstreekse berekening en hebben de tweede projectie niet omgebouwd.

## Van r61 naar r68

We vergeleken elke wijziging met haar voorganger door tweemaal in
tegengestelde volgorde te meten (A, B, B, A). Elke meting start met
dezelfde synthetische invoer. De engine draait zonder draft, met blokken
van 4.096 tokens en zonder CUDA-events per onderdeel. De tabel geeft
microseconden per invoertoken. Vergelijk binnen elke rij, want ook de
controletijd varieert.

| Versies | Stand | Tokens | A | B | B | A | Tijdwinst |
|---|---|---:|---:|---:|---:|---:|---:|
| r61 en r65 | exact | 8.192 | 553,02 | 550,91 | 553,84 | 555,93 | 0,4 % |
| r61 en r65 | exact | 28.920 | 661,27 | 655,03 | 654,14 | 662,16 | 1,1 % |
| r61 en r65 | tensor | 8.192 | 354,58 | 351,55 | 349,42 | 355,32 | 1,3 % |
| r61 en r65 | tensor | 28.920 | 389,34 | 383,48 | 382,58 | 389,52 | 1,6 % |
| r65 en r68 | exact | 8.192 | 553,26 | 547,36 | 546,44 | 550,12 | 0,9 % |
| r65 en r68 | exact | 28.920 | 650,26 | 644,62 | 646,85 | 655,19 | 1,1 % |
| r65 en r68 | tensor | 8.192 | 348,30 | 341,14 | 341,02 | 351,12 | 2,5 % |
| r65 en r68 | tensor | 28.920 | 378,74 | 375,19 | 375,94 | 382,39 | 1,3 % |

**r65.** Bij lokale attention slaat de tensorvariant de controles op de
positie over als alle sleutels binnen het venster vallen. Globaal vult
de GPU het uiteinde van de tabel met relatieve posities bij het kopiëren
aan met nullen. De exacte variant bewaart zes paren scores per thread in
registers en vermijdt overbodige tabelopzoekingen voor oude sleutels. De
rekenvolgorde blijft behouden. Het verschil bij 8.192 tokens in de exacte
stand valt binnen de spreiding van de controle.

**r66.** Een breder blok voor de dichte projecties in de tensorstand
verwerkte 32 tokens met acht warps. De tussensommen gingen in gedeeld
geheugen. We controleerden zestien varianten en herhaalden de meting
voor de kansrijkste varianten op drie lagen. De voorgestelde opzet
kostte voor Q en O samen 60,03–60,82 µs per token tegenover 53,39–57,27
in de controle. De alternatieven gaven geen consistente winst. We
behielden zestien tokens en vier warps.

**r67 en r68.** Voor de experts verplaatsen we nu twee toestanden van
16 bit tegelijk binnen een groep van vier threads. Pas daarna zetten
we elke toestand om in vier gewichten van één byte. Dat halveert het
aantal uitwisselingen binnen de warp van vier naar twee. De berekening
gebruikt dezelfde opzoektabel en dezelfde gehele producten.

We testten achttien varianten en herhaalden de meting op lagen 0, 7,
11, 19 en 23. De mediaan per laag daalde voor de eerste expertprojectie
van 55,86–57,54 naar 52,24–54,47 µs per token. Dit is de tijd voor
die ene laag omgerekend naar 48 passages van 4.096 tokens. We gebruikten
voor elke laag dezelfde synthetische invoer en expertkeuzes. Bij alle varianten
kwamen de uitkomsten van die projectie exact overeen.

### Hoeveel rekenwerk gaat naar opvulling?

We tellen de matrixproducten voor de aandachtsscores (QK) en de gewogen
waarden (PV) in de 40 lokale en 8 globale passages. Een onvolledige tegel
kan ook voor afgeschermde posities producten uitvoeren. We rekenen met
dezelfde pieksnelheden als in de [README](../README.md), vanaf positie nul
met blokken van 4.096 en `N2_GROUP=8`. De tensorstand gebruikt twee termen
per product. De tijden hieronder zijn rekenvoorbeelden bij volle bezetting.

| Tokens | Stand | Alleen benodigde producten, µs/token | Met opvulling, µs/token | Extra werk | Logische KV-lezingen, MB/token |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8.192 | exact | 29,99 | 34,05 | 13,52 % | 73,86 |
| 8.192 | tensor | 14,82 | 15,37 | 3,72 % | 14,67 |
| 28.920 | exact | 65,70 | 70,45 | 7,22 % | 92,15 |
| 28.920 | tensor | 32,47 | 33,06 | 1,82 % | 25,79 |

Bij 28.920 tokens verklaart opvulling in de tensorstand in dit rekenmodel
slechts 0,59 µs per token. Hergebruik van KV en gelijktijdig laden en
rekenen verdienen dus meer aandacht dan het schrappen van die producten.
De laatste kolom telt ook herhaalde lezingen door verschillende warps.
Hoeveel daarvan het werkgeheugen bereikt, hangt af van de cache. De tabel
voorspelt geen gemeten tijdwinst en bevat geen softmax of synchronisatie.

### Controle van de uitvoer op r65 en r68

We herbouwden beide versies uit de vastgelegde broncode en de lokale
patch. Voor elke versie waren de instructies en constanten van de 202
GPU-functies in de meetversie identiek aan die in de nieuwe build.
De verschillen in het binaire bestand zaten in de debuginformatie.

- Alle 21 deelproeven voor exacte attention slaagden. Daarnaast vergeleken
  we 17 combinaties van startpositie en lengte voor zowel lokale als globale
  attention met de gemengde berekening van r61. Bij die 34 controles was
  er geen enkel verschil, ook niet vlak bij de grens van 131.072 tokens.
- De exacte stand gaf bij de zes controles hierboven per versie 414.120.060
  identieke logits. Ook de 5.908.680 waarden van de draft kwamen overeen.
- In de tensorstand vergeleken we de volgorde van de acht experts op
  2.068.032 posities en 26.407.656 logits per versie met r55 in dezelfde
  stand. Alle vergeleken waarden waren gelijk. De tensorstand blijft een
  benadering van de exacte berekening.
- De zichtbare tekst en de tooloproepen van r65 en r68 kwamen in alle
  18 afzonderlijke en 20 gelijktijdige vragen overeen met de seriële
  r6-controle. In de laatste groep van vier deelden de aanvragen 52 verificatiestappen
  op r65 en 46 op r68. Elke aanvraag telde 1.103 tot 8.367
  tokens.

## Waar r68 tijd verliest

Met 28.920 synthetische tokens in blokken van 4.096 maten we de
volgende tijden in µs per token. De meting omvat de CUDA-meetpunten
en loopt rechtstreeks in de engine zonder draft. De laatste groep telt
ook de tijd tussen de meetpunten mee.

| Stand | Projecties | Attention | Experts | Rest | Totaal | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| exact | 187,51 | 254,75 | 115,51 | 92,12 | 649,89 | 1.539 |
| tensor | 101,99 | 82,07 | 116,02 | 81,83 | 381,91 | 2.618 |

In de exacte stand neemt attention 39,2 % van de tijd in. Als dat deel
20 % minder tijd vergt en de rest gelijk blijft, komt de engine op 1.670
tokens/s. In de tensorstand kosten de experts het meest (30,4 %). Daar
zou dezelfde verkorting voor de experts 2.788 tokens/s opleveren. Voor
de dichte projecties zou het 2.766 zijn en voor attention 2.736. Dit
zijn afzonderlijke rekenvoorbeelden.

### Grenzen bij deze lengte

| Aannames voor 28.920 tokens, in tokens/s | Exact | Tensor |
|---|---:|---:|
| Alleen de drie soorten matrixproducten op hun gemeten rekenpiek | 5.556 | 9.098 |
| Dezelfde pieken plus de overige tijd van r68 | 3.675 | 5.215 |
| Ook verkeer voor de experts, uniforme keuzes, met hergebruik in L2 | 3.253 | 4.405 |
| Idem, zonder dat hergebruik | 2.936 | 3.842 |

In de laatste twee scenario’s vervangen we de rekentijd van de experts
door de grootste van hun rekentijd en de tijd voor hun geheugenverkeer.
De projecties en attention blijven op hun piek. De tijd om de codes te
ontleden, de softmax en de synchronisatie binnen die kernels ontbreekt.
Met de expertkeuzes uit de synthetische logregels van r61 zouden de
laatste twee rijen op 3.347 en 3.012 uitkomen voor exact, en op 4.579 en
3.974 voor tensor. Voor die laatste raming veronderstellen we dat de
routering gelijk bleef tussen r61 en r68. De [controle per passage](#controle-van-de-uitvoer-op-r65-en-r68)
gebruikte andere invoer dan deze logregels.

Deze scenario’s zijn geen voorspelling van de haalbare snelheid. Met
draft haalt de [volledige API](speed.md#vijf-snelheidsproeven-met-r68)
27,3 % van de eerste rij voor exact en 28,5 % voor tensor. Het
rekenplafond verandert met de invoerlengte, de precisie en de gekozen
rekenvolgorde. Fabriekscijfers voor FP4 zijn hier niet van toepassing.

We hebben die raming getoetst aan [twee metingen per kernel](kernels.md).
Als ook het werk buiten de vier groepen matrixproducten evenveel tijd
blijft kosten, komen we voor r68 op ongeveer **3.050 tokens/s** in de
exacte stand en **4.070 tokens/s** in de tensorstand. Die berekening
houdt rekening met de werkelijk gekozen experts en de opgevulde rijen.

### Sleutels en waarden uitpakken

In r69 deelden we de net ontlede gewichten van K en V tussen meerdere
tokens in hetzelfde GPU-blok. In r70 pakten we ze al vóór de meting uit
naar FP16 of FP32. We vergeleken 14 respectievelijk 26 varianten met de
eigenlijke r68-kernel. Op laag 0 en 11 met 257 tokens en op laag 0, 7 en
11 met 4.096 tokens kwamen per variant alle 26.218.496 FP32-waarden van
K en V bit voor bit overeen.

Onderstaande tijden bij 4.096 tokens zijn per laag omgerekend naar
48 passages, in µs per token. We maten telkens twaalf herhalingen met
dezelfde laag en controleerden de referentietijd vóór en na de reeks.
Dat bevoordeelt hergebruik in de cache.

| Laag | Codes | Controle r69 | r69, 128 × 64 | Controle r70 | r70, 64 × 64 in FP32 |
|---|---|---:|---:|---:|---:|
| 0 | NF4 | 28,74–28,99 | 27,93 | 28,64 | 31,75 |
| 7 | NF5 | 34,06–35,39 | 30,99 | 34,55–35,00 | 31,61 |
| 11 | NF5 | 35,44–36,30 | 30,27 | 34,34–35,56 | 32,50 |

Vooraf uitpakken vertraagde de laag met NF4, zelfs zonder de uitpaktijd.
Op de twee lagen met NF5 was rechtstreeks uitpakken met gedeelde
gewichten sneller. De extra buffer van r70 vervalt. De losse proeven
met r69 bepalen nog geen tijdwinst voor de hele engine.

## Zelf narekenen

Bouw de meetprogramma’s met de instructies in de [README](../README.md).
De onderstaande proef gebruikt de variabelen `bin` en `weights` uit die
instructies. Voer ze enkel uit op een vrije Spark. Gebruik voor oudere
profielen `--legacy-conv` bij r24 en `--no-strips` bij r50.

```sh
python3 -B tools/attention_budget.py "$weights" --lengths 8192 28920 --chunk 4096
export N2_MMA=32 N2_GROUP=8 N2_TC_MIN=1024
for mode in exact tensor; do
    N2_PREFILL="$mode" "$bin/measure_prefill" "$weights" 28920 4096 1 |
        python3 -B tools/prefill_budget.py "$weights" --mode "$mode" --memory
done
```

Met de volgende controle vergelijk je twee afzonderlijk gebouwde versies.
Gebruik voor `reference` de uitvoermap van een eerdere build met dezelfde
meetinterface en modelbestanden. Standaard test het programma de gemengde
berekening. Geef `--mode 0` mee voor de exacte stand. Het vergelijkt de
volgorde van de acht experts per token en passage, de laatste logits van
de invoer en die van 32 vaste vervolgtokens.

```sh
reference="$cache/probes-r61"
python3 -B tools/compare_prefill.py "$weights" "$reference" "$bin"
for mode in exact tensor; do
    for workload in random logs; do
        python3 -B tools/expert_usage.py "$weights" "$bin" \
            --mode "$mode" --workload "$workload"
    done
done
```

Voor de vergelijking van de tensorberekening met een eerdere build heb
je ook het bijbehorende GPU-bestand nodig. Een proef met een verschuivend
venster en een proef voor de volledige context gaan als volgt.

```sh
cubin=$(find "$reference" -name gb10.cubin -type f -print -quit)
test -s "$cubin" && "$bin/check_flash" 1017 1024 113 "$cubin"
test -s "$cubin" && "$bin/check_flash" 28671 0 257 "$cubin"
```

De programma’s gebruiken Linux met `memfd_create` en bouwen hun tijdelijke
meetprogramma met G++. Voor de logregels moet `tokenizer.json` naast
het gewichtenbestand staan. De server hoeft niet te draaien.

## Na r68

De [gepaarde proeven tot en met r85](gb10.md) vergelijken het delen
van gewichten en sleutels, bredere groepen per expert en een NF4-tabel
in registers. Gebruik `--legacy-window` bij `tools/attention_budget.py`
voor de lokale attention tot en met r68. Voor `tools/expert_usage.py`
kiest `--legacy-gu` de eerste expertprojectie met 32 toewijzingen
zoals in r68 en r82.
