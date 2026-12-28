# Zelf testen hoe Neutrino-2 met lussen omgaat

Powered by Neutrino, Fermion Research

De eerste proef werkt met de meegeleverde Nederlandse vragen op
een vrije Spark. Voor de controles op eerder vastgelopen antwoorden
heb je ook de oorspronkelijke archieven nodig. Die bevatten modeluitvoer
en horen niet bij dit recept. De [resultaten van de volledige
reeksen](herstel.md#de-volledige-proef-op-524-vragen) vermelden de
scores, de afgekorte antwoorden en de kosten van een tweede poging.

## Zelf testen zonder archief

De zestien nieuwe vragen staan in [recovery_cases.py](../tools/recovery_cases.py).
Ze staan los van de zestien opgaven die we uit NL-IFEval selecteerden.
Gebruik Python 3.10 of hoger en start eerst de
[lokale server met het tensorprofiel](../README.md#start-the-server). Op een
vrije server met de standaardpoort volstaat de volgende opdracht.

```sh
python3 -BS tools/recovery_trials.py --set new --modes server budget cycle --port 8888
```

Het script gebruikt hiervoor alleen de standaardbibliotheek. Het stuurt
per stand dezelfde zestien opdrachten naar de lokale server. Eerst meet
het de server met zijn eigen instellingen. Bij `server` ontbreekt het
veld `n2_recovery`. Vanaf r87 komt dat overeen met `off`. Zo kunnen we
dezelfde vragen ook aan een andere Neutrino-server stellen, met diens
eigen grenzen voor het denken. In de JSON-regel per stand geeft
`total.passed_finished` aan hoeveel antwoorden de vormcontrole halen
én voor de limiet eindigen. De noemer blijft zestien, ook bij lege
antwoorden. Kijk ook naar `total.empty`, `total.limited` en `total.tokens`.
`comparisons.server.finished` vergelijkt de voltooide treffers per vraag
met de eerste stand. Dit is een kleine controle van het gedrag, geen
vervanging voor NL-IFEval.

### Wat de zestien nieuwe vragen op r89 opleverden

Bij deze proef op 27 december ging het om nieuwe getallen, letters,
hoofdletters en aantallen woorden. De selectie bevat vier vragen per
groep. We stellen dezelfde vragen in elke stand en meten de duur van
de hele reeks met maximaal vier gelijktijdige verzoeken.

| Instelling | Tekst klaar | Vorm juist en klaar | Uitvoertokens | Totale duur |
|---|---:|---:|---:|---:|
| Server zonder ingreep | 13/16 | 12/16 | 101.289 | 410,84 s |
| Grens van 4.096 | 16/16 | 13/16 | 15.320 | 42,74 s |
| Vroeg alarm en grens | 16/16 | 13/16 | 8.028 | 26,56 s |

Twee lettervragen en één woordvraag bleven eerst leeg. Samen kostten
ze 98.304 uitvoertokens. Beide ingrepen veranderden alleen die drie
antwoorden. Bij de vroege controle kwam het alarm na mediaan 1.536
denktokens. De vaste grens won één punt op de woordvraag, de vroege
controle één op een lettervraag. Bij beide bleven de twaalf eerdere
treffers behouden. De [proef met de server van Fermion](fermion.md)
gebruikt de stand `server` met de eigen instellingen van die server.

Een [voorbeeld met één rekenvraag](quickstart.md#test-recovery-on-plain-text)
toont hoe je de denkgrens via de API inschakelt en de aanleiding afleest.

## Wat de decoder op de Spark koos

Op 27 december vergeleken we op de zestien geselecteerde vragen de
token-ID’s vóór omzetting naar tekst. Per antwoord volgden we maximaal
4.160 keuzes. De acht eerder vastgelopen vragen bereikten alle acht
de grens van 4.096 denktokens. Bij de acht controles greep de decoder
nergens in.

| Vergelijking op r87, tensorprofiel | Vergeleken posities | Vragen zonder verschil |
|---|---:|---:|
| Zonder draft, één gesprek tegenover vier tegelijk | 50.290 | 16/16 |
| Met draft v4, één gesprek tegenover vier tegelijk | 50.290 | 16/16 |
| Vier gesprekken, zonder en met draft v4 | 50.290 | 16/16 |
| Tot de ingreep, één gesprek zonder draft, met en zonder grens | 49.794 | 16/16 |
| Tot de ingreep, vier gesprekken met draft, met en zonder grens | 49.794 | 16/16 |
| Met grens, één gesprek zonder draft tegenover vier met draft | 50.280 | 16/16 |

De eerste drie rijen gebruiken de gewone decoder. De laatste rij volgt
ook de eerste tokens na de overgang. De engine verwerkte 16.636 groepen
aanvragen samen zonder draft en 7.077 met draft. Bij elke aanvraag
kwamen de opgeslagen tokenreeks en de positie van de cache overeen met
de gegenereerde reeks tot het voorlaatste token. Op deze selectie is er
geen aanwijzing dat de draft of gelijktijdige verwerking de lus veroorzaakt.
Bij andere vragen kan het model nog altijd andere tokens kiezen.

## Zestien geselecteerde vragen op r88

De server draaide op 27 december van 15.56 tot 16.45 uur (CET) met
het tensorprofiel en draft v4. We vroegen maximaal vier antwoorden
tegelijk. Zonder ingreep kwamen alle zestien zichtbare uitkomsten
overeen met het archief, ook de acht lege. De laatste twee rijen
gebruiken willekeurige trekking met een vaste seed en zonder denkgrens.

| Instelling | Strikt | Strikt én klaar | Eerder stil, nu strikt én klaar | Eerder goed gebleven | Leeg | Zichtbaar maar afgekapt | Uitvoertokens | Totale duur |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geen ingreep | 8/16 | 8/16 | 0/8 | 8/8 | 8 | 0 | 279.228 | 21 min 05 s |
| Grens van 4.096 | 14/16 | 12/16 | 4/8 | 8/8 | 0 | 3 | 136.518 | 9 min 30 s |
| Vroeg alarm en grens | 15/16 | 13/16 | 5/8 | 8/8 | 0 | 3 | 126.106 | 9 min 05 s |
| Temperatuur 0,6 | 13/16 | 13/16 | 6/8 | 7/8 | 1 | 0 | 58.911 | 4 min 34 s |
| Ook herhalingsfactor 1,05 | 13/16 | 13/16 | 6/8 | 7/8 | 1 | 0 | 55.557 | 4 min 48 s |

Met `cycle` sloeg het vroege alarm zes keer aan, na mediaan 1.792
denktokens. Bij de twee overige stille vragen greep de vaste grens in.
Bij beide denkgrenzen bleven drie antwoorden in de zichtbare tekst
hangen. Twee daarvan kregen toch een strikt punt. De tijd tot de
eerste leesbare tekst bedroeg mediaan 43,5 seconden met alleen de
grens en 25,6 seconden met het vroege alarm erbij. Alle zestien vragen
tellen in beide medianen mee.

Een hogere temperatuur gaf één voltooide treffer meer bij de eerder
stille vragen, maar kostte ook één van de acht eerdere treffers.
De herhalingsfactor veranderde welke tekst het model schreef. Dezelfde
dertien vragen slaagden. Op deze kleine selectie kon geen van de vijf
instellingen alle vragen correct afronden.

### Wisselen tussen gewone vragen, herstel en tools

Bij [de API-controle](../tools/check_recovery.py) op r89 weigerde de
server de tien ongeldige combinaties met HTTP 400. Een verzoek met
te weinig ruimte voor de volledige overgang stopte op de limiet zonder
een deel van de overgang in te voegen. De vier gemengde aanvragen gaven
achtereenvolgens en gelijktijdig dezelfde uitkomst. Dat gold ook voor
vier aparte vragen met temperatuur 0,6, herhalingsfactor 1,05, een
vaste seed en herstel. Bij die vier was geen ingreep nodig. Die proef
controleert dus niet hoe de sampler na een gedwongen overgang werkt.

## Zelf controleren met de oorspronkelijke archieven

De controles gaan uit van de vaste versies van de [engine en gewichten](../README.md)
en de al voltooide archieven van NL-IFEval. De volgende opdrachten lezen
alleen bestanden en tonen uitsluitend totalen. Voor de drie archieven
zijn de bestaande kit, de Python-omgeving daarvan, de tokenizer en de
lokale NLTK-gegevens nodig.

```sh
kit="$HOME/.cache/neutrino-2-bench"
dutch="$kit/runs/dutch-n2-r86-tensor-draft-think"
export PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages:$PWD/tools"
python3 -B tools/check_cycles.py --self-test
python3 -BS tools/check_cycles.py
python3 -BS tools/recovery_cases.py "$dutch"
python3 -BS tools/recovery_choices.py "$dutch"
```

De volgende proeven vereisen een vrije Spark. Voer ze afzonderlijk uit.
Bouw de native controle op de Spark met de lokale Git-kopie van de
vastgelegde upstreamrevisie en de gewichten in de modelcache.

```sh
cache="$HOME/.cache/neutrino-2"
rev=9b2de976480a5f4feae3499ff2af390f2bf6d5c9
out=$(mktemp -d "$cache/recovery.XXXXXX")
N2_PROBES=1 bash tools/build.sh "$cache/pascal-$rev" "$out"
(
  set -a
  . ./tensor-draft.env
  set +a
  python3 -BS tools/recovery_cases.py "$dutch" --probe "$out/check_reasoning"
)
```

De native controle vergelijkt in het werkgeheugen maximaal 4.160
token-ID’s per aanvraag. Ze controleert de eerste 4.096 apart, of
het hele antwoord als het model eerder stopt. Bij elke proef controleert
ze de positie en de tokens die de engine bij de cache bijhoudt.
Het script eist dat alle zes vergelijkingen slagen op de zestien
vragen. Bij de drie proeven met de grens moet de decoder telkens acht
keer ingrijpen. Zowel met als zonder draft moet de engine minstens
één keer aanvragen samen verwerkt hebben.

Start pas daarna de lokale server op een vrije poort. De gewichten
moeten al gedownload en gecontroleerd zijn. De twee proeven op de
volledige reeks kosten samen meerdere uren.

```sh
export PORT=8894
docker compose --env-file tensor-draft.env build neutrino
docker compose --env-file tensor-draft.env up -d --wait --no-deps neutrino
python3 -BS tools/check_recovery.py "$dutch"
python3 -BS tools/recovery_trials.py "$dutch" --set panel --modes off budget cycle sample penalty
python3 -BS tools/recovery_trials.py "$dutch" --set full --modes budget cycle --retry-visible
python3 -BS tools/recovery_trials.py --set new --modes server budget cycle
# Voor de woordproef kozen we cycle op basis van de eerste reeks, vóór de herkansingen.
python3 -BS tools/recovery_choices.py "$dutch" --mode cycle
docker compose --env-file tensor-draft.env stop neutrino
unset PORT
```

Alle proeven gebruiken het tensorprofiel. De HTTP-proeven gebruiken
draft v4, maximaal vier gelijktijdige vragen, 32.768 uitvoertokens,
seed 1234, top-p 0,95 en top-k 64. Bij `off`, `budget` en `cycle` is de
temperatuur nul en de herhalingsfactor 1. Dat geldt ook voor `server`.
Bij `sample` verandert alleen
de temperatuur naar 0,6. Bij `penalty` verandert vervolgens alleen de
herhalingsfactor naar 1,05. Bij beide laatste proeven staat herstel uit.

De uitvoer bevat geen vragen, antwoorden of individuele tokenreeksen.
In `comparisons` verwijst `first_only` naar een verloren treffer en
`other_only` naar een gewonnen treffer tegenover de genoemde
referentie. `vs_official` vergelijkt met de opgeslagen beoordelingen.
De groepen overlappen en de tijd tot zichtbare tekst is alleen beschikbaar
voor de nieuwe streamingproeven.

Met `--retry-visible` verschijnt na de twee resultaten een afzonderlijke
regel `retry_visible`. De oorspronkelijke regels blijven ongewijzigd.
`tokens_spent` telt de volledige eerste reeks van de gekozen stand én de
extra aanvragen. `total` beoordeelt alleen de laatste poging per vraag.
De gemeten tijden van die laatste pogingen omvatten de eerste poging
bij een herhaling dus niet. De woordproef gebruikt alleen de gekozen
denkgrens, zonder tweede poging.
