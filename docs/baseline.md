# Eerste metingen met Neutrino-2 op de DGX Spark

Powered by Neutrino, Fermion Research

Dit overzicht volgt de ontwikkeling tot en met r24. Zie de
[latere metingen](prefill.md), de [resultaten van r86](gb10.md)
en de [huidige instellingen](../README.md#start-the-server) voor het vervolg.

## Tijd per onderdeel op r24

De volgende tabel komt uit [measure_prefill.cpp](../tools/measure_prefill.cpp)
op r24. Beide varianten lazen dezelfde 28.920 synthetische tokens in blokken
van 4.096, zonder draft. De waarden zijn microseconden per invoertoken.
CUDA-events meten de onderdelen. De laatste rij omvat ook de tijd op de host.

| Onderdeel | Exact | Tensor |
|---|---:|---:|
| Q, K, V, poort, positie en uitvoerprojectie | 188,69 | 126,21 |
| Attention met relatieve posities en samenvoegen van de delen | 303,43 | 131,43 |
| Experts met activatie en reductie | 135,66 | 136,08 |
| Overige GPU-tijd | 77,09 | 76,72 |
| Totaal GPU | 704,87 | 470,44 |
| Verstreken tijd | 719,23 | 477,97 |

Dat komt neer op **1.390 en 2.092 tokens/s** voor deze inleestest.
De API en de tokenizer zitten hier buiten. De grootste winst zit in attention.
Die vraagt ook bij de exacte variant veel meer dan alleen vermenigvuldigen.
De GPU moet de sleutels en waarden ophalen, de relatieve positie verrekenen,
de softmax bijhouden en de resultaten van zestien delen combineren.
Bij groepen van acht query’s telt het script voor die tussenresultaten
19,17 MB per token. Met zestien query’s en twee delen is dat 2,65 MB.
Dit zijn logische lees- en schrijfacties vóór hergebruik in de cache.
Ze laten zich niet rechtstreeks delen door de bandbreedte van het werkgeheugen.

[prefill_budget.py](../tools/prefill_budget.py) rekent de tijden per blok na.
Als de overige 91,45 en 84,25 µs gelijk blijven, daalt het rekenplafond naar
3.684 tokens/s voor de exacte variant en 5.150 voor de experimentele variant.
Ook die schatting veronderstelt dat de drie hoofdonderdelen alleen het nodige
rekenwerk doen en hun afzonderlijke pieksnelheid halen.

Het eerste doel op r24 was **2.500 tokens/s**, dus van 478 naar 400 µs
per token. Een tijdwinst van 20 % bij alleen de experts brengt ons op
2.219 tokens/s. Dezelfde ingreep bij alleen attention levert op papier
2.214 tokens/s op en bij alleen de projecties 2.209. Pas als alle drie
20 % minder tijd vergen, komen we rond 2.500. Die berekening houdt de
overige kosten constant en voorspelt geen gemeten resultaat.

## Metingen tijdens de ontwikkeling

- **r3, gedeelde sleutels en waarden.** Bij 1.202 synthetische invoertokens en
  blokken van 512 ging prefill van 1.077 naar 1.364 tokens/s. De tijd in de
  attention-kernels daalde van 0,32 naar 0,12 ms per token. Bij 8.319 tokens
  ging de totale inleestijd van 11,21 s (oude kernel, blokken van 256) naar
  7,00 s (nieuwe kernel, groepen van vier, blokken van 512). De laatste logits
  kwamen exact overeen en alle 32 volgende tokens waren gelijk. De controle
  slaagde ook voor blokken van 7, 31, 255 en 257 tokens bij 1.289 invoertokens.
- **r4, gezamenlijke verificatie.** Elk gesprek houdt zijn eigen KV-cache,
  korte convoluties, draftstatus en toevalsgenerator. De engine zet tijdelijke
  resultaten pas in de juiste cache nadat het hoofdmodel een voorstel aanvaardt.
  De 18 vergelijkingsvragen en 20 aanvragen in groepen van vier leverden met
  draft dezelfde antwoorden en tellingen op als op de GB10 zonder draft.
  Zonder draft klopten ook de 18 vergelijkingsvragen en 12 kortere aanvragen.
- **r5, verdeling van matrixwerk.** Een synthetische stap van 12 rijen kostte
  met r4 44,6 ms en met r5 25,4 ms. De gecombineerde tijd voor QKV en de
  uitvoerprojectie daalde van 28,6 naar ongeveer 7 ms. De controle vergelijkt
  de logits na dezelfde vaste invoer voor 12 verschillende aantallen rijen.
  De tijd van zo'n stap geeft geen snelheid per gesprek. Bij meer dan acht
  rijen berekent deze diagnose alleen de laatste uitvoerverdeling.
- **r6, Tensor Cores voor de experts.** De kernel vermenigvuldigt dezelfde
  gehele getallen als DP4A en telt ze op in 32 bits. Bij 1.591 synthetische
  invoertokens en vier query’s per groep leverde dat de volgende snelheden op.
  Alle negen combinaties gaven exact dezelfde laatste logits en dezelfde 24
  vervolgtokens als het referentiepad met blokken van 256 en zonder groepering.

| Tokens per blok | DP4A in tokens/s | MMA 16 in tokens/s | MMA 32 in tokens/s |
|---:|---:|---:|---:|
| 256 | 1.293 | 1.375 | 1.443 |
| 512 | 1.327 | 1.426 | 1.512 |
| 1.024 | 1.359 | 1.458 | 1.574 |

De r6-container met draft en gezamenlijke verificatie gebruikte 24.482 MiB.
Het model vond de gevraagde code terug na 7.201 tokens in 5,4 s en na
28.060 tokens in 26,7 s. De 18 afzonderlijke en 20 gelijktijdige aanvragen
gaven dezelfde zichtbare antwoorden, tooloproepen en tellingen als bij de
referentie op de Spark. De laatste vier aanvragen verschilden in lengte
van 1.103 tot 8.367 tokens en doorliepen samen 55 gezamenlijke stappen.

### Van r7 tot r24

- **r7–r11.** Kleinere tegels voor de dichte projecties en gezamenlijke
  draftstappen maken de rekeneenheden beter bruikbaar. Acht opeenvolgende
  query’s delen de KV-gegevens. Bij lokale attention verwerken we 64 rijen
  tegelijk. De eerste versie overschreef een deel van de relatieve posities
  vóór de volgende rijen die lazen. Een vergelijking van alle logits toonde
  de afwijking op positie 381. De buffers blijven nu gescheiden.
- **r12–r13.** Dubbele buffers voor asynchrone kopieën maakten de projecties
  trager. De combinatie van de twee expertprojecties en de activatie in één
  kernel bracht het expertwerk bij grote blokken van 149,82 naar 140,01 µs
  per token. Groepen van 48, 64 of 72 rijen hielpen niet.
- **r14–r17.** De optionele variant verwerkt de invoer in twee FP16-termen.
  De tweede bevat het afrondingsverschil vermenigvuldigd met 2.048. De kernel
  telt beide producten in FP32 op en past daarna de schaalfactor van de
  gewichtsgroep toe. De schaal blijft dus buiten de FP16-tabel. Los daarvan
  verwerkten we meerdere rijen tegelijk voor de router, de correctiematrices
  en de poorten tussen lagen. Ook de exacte variant gebruikt die verbeteringen.
- **r18–r20.** De codeboeken vooraf uitpakken naar FP16 vroeg 1,06 GB extra
  en maakte de projecties trager. Dat pad verviel. Voor de optionele attention
  deelden we de sleutels en waarden over zestien query’s en drie koppen.
  De vier CPU-threads voor embeddings en blokken van 4.096 zijn in beide
  varianten bruikbaar. Bij meerdere omlopen van de ringbuffer schrijft alleen
  de nieuwste rij van elke positie naar de cache. Dat geldt ook voor de draft.
- **r21–r24.** Eén omzetting per invoerrij volstaat voor alle betrokken
  projecties. Een expliciete synchronisatie maakt de opzoektabel zichtbaar
  voor alle warps. De exacte attention houdt de softmax en de som over de
  waarden in dezelfde warp. Vooraf uitpakken van de experts naar INT8 vroeg
  24,46 GB extra en hielp evenmin. De uiteindelijke versie leest de opgeslagen
  codes rechtstreeks.

Op 8.359 invoertokens kwamen alle 86.625.114 vergeleken logits van de exacte
variant bit voor bit overeen met de referentie op de Spark, ook na 27
gedeeltelijke acceptaties. Voor de gezamenlijke draft klopten alle 5.908.680
logits van 180 voorstellen. De controles omvatten wisselende deelnemers,
verschillende stopcriteria en een gesprek over de grens van 8.192 tokens.

De optionele variant verandert de rekenvolgorde. Op een vaste invoer van
2.215 tokens met 32 opgelegde vervolgtokens veranderde op 11.249 van de
106.320 laagbezoeken de verzameling van acht gekozen experts. Het meest
waarschijnlijke token bleef 33 van de 33 keer gelijk. Als controle veranderden
we alleen de optelvolgorde van de FP32-projecties. Dan veranderde de groep
experts 10.605 keer en bleef het eerste token 32 van de 33 keer gelijk.
De gemiddelde KL-divergentie was respectievelijk 0,000984 en 0,001504.
Deze proef meet gevoeligheid voor afronding. Ze zegt op zichzelf weinig
over de kwaliteit van een volledig antwoord.

Bij 28.925 invoertokens en blokken van 4.096 telden we in de exacte variant
105.830.682 gelijke logits op 529 posities, met 33 gedeeltelijke acceptaties.
Bij 2.215 tokens in blokken van 257 klopten alle 67.419.546 logits.
Ook bij langere invoer is de optionele variant meetbaar anders.

| Invoertokens | Laagbezoeken met andere acht experts | Andere keuzes binnen die groepen | Gemiddelde KL | Zelfde eerste keuze op vaste voortzetting |
|---:|---:|---:|---:|---:|
| 8.225 | 35.420/394.800 | 35.984/3.158.400 | 0,000641 | 33/33 |
| 28.905 | 112.453/1.387.440 | 114.090/11.099.520 | 0,000313 | 33/33 |

Bij deze precisiecontrole behandelen we dezelfde acht experts in een andere
volgorde als dezelfde groep. De KL-divergentie over de volledige
uitvoerverdeling is het gemiddelde over de 33 posities. Het controlespoor
met identieke FP32-instellingen gaf in beide gevallen nul afwijkingen.

### Kwaliteit op gepaarde lange invoer

Met twee lokale servers, elk met vier slots, `SPEC=none`, `N2_BATCH=0`,
`PREFILL_CHUNK=4096` en respectievelijk `N2_PREFILL=exact` en
`N2_PREFILL=tensor` (`N2_TC_MIN=1024`):

```sh
python3 -B tools/check_context.py http://127.0.0.1:8893 http://127.0.0.1:8894 --reps 3
```

Dezelfde 36 opdrachten gingen naar beide servers. De invoer varieerde van
1.321 tot 1.455, van 8.040 tot 8.175 en van 28.340 tot 28.475 tokens.
Bij elke lengte plaatsten we de gegevens vooraan, in het midden en achteraan.
Beide varianten scoorden 12/12 per lengte. Dat is 9/9 voor een nummer
terugvinden, 9/9 voor twee aantallen optellen, 9/9 voor de juiste agendaoproep
met de exacte argumenten en 9/9 voor de datum geven zonder een afspraak
te maken. Geen antwoord was leeg of afgekapt bij 2.048 uitvoertokens.
Dit zijn eenvoudige, synthetische taken bij temperatuur nul en denkniveau
`medium`. We voerden geen oproep uit. Deze steekproef bewijst geen
gelijkwaardigheid op vrij schrijfwerk, andere talen of meerstapstaken.

Bij een afzonderlijke proef lieten we ook korte vragen het experimentele
pad gebruiken (`N2_TC_MIN=0`, geen draft). Op 7 van de 12 gewone vragen
bleef de tekst exact gelijk. De vier rekenantwoorden en de twee fictieve
agendaoproepen bleven correct. De eenvoudige tekstcontrole miste één
antwoord. De volledige JSON-controle liet zien dat beide antwoorden twaalf
opeenvolgende machten van twee bevatten, de ene reeks vanaf 1 en de andere
vanaf 2. Het verschil was dus geen rekenfout.

De herbouwde r24-container in de standaardstand met draft gaf op alle
18 losse en 20 gelijktijdige aanvragen dezelfde zichtbare antwoorden,
ontlede oproepen en tellingen als de seriële r6-controle zonder draft.
De laatste vier aanvragen telden 1.103 tot 8.367 invoertokens en maakten
53 gezamenlijke stappen. Dit is een controle van de isolatie tussen
gesprekken. Ze vergelijkt geen verborgen tekst.

Bij de controle van de alternatieve instellingen bleek dat groepen van twee
en vier query’s de gewijzigde volgorde van de GPU-blokken en de beginrij van
een deelblok nog niet gebruikten. De standaardgroep van acht deed dat wel.
Na de correctie klopten bij alle drie de groepsgroottes zowel de afzonderlijke
attention-resultaten als de geteste logits. De build verifieert bovendien dat
alle zestien NF4-waarden exact als FP16 weer te geven zijn.
