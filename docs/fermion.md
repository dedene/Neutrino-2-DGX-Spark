# Onze CUDA-build en de server van Fermion op dezelfde Spark

Powered by Neutrino, Fermion Research

**Fermion stuurde het eerste fragment eerder. Met ons recept kon je
eerder beginnen te lezen.** Die volgorde gold voor elk van de drie
lange codevragen. Beide servers begonnen met een interne denkfase.

Geef je het model maar 512 uitvoertokens per vraag, dan biedt de
[server van Fermion](https://www.fermionresearch.com/docs/serve/)
hier een praktisch voordeel. Hij liet binnen die limiet bij elke
codevraag al tekst zien. Wil je de kernels aanpassen of vaak dezelfde
lange invoer in vier gesprekken hergebruiken, dan is ons recept het
proberen waard. De uitkomst hangt af van de taak en de uitvoerlimiet.

## Eén gesprek met ongeveer 29.000 invoertokens

We vroegen het model op 27 december 2026 om in Python per proces het
aantal en het aandeel mislukte aanvragen te berekenen. Beide servers
kregen op dezelfde DGX Spark drie verschillende reeksen van 948
fictieve logregels.
De hashes van de verzoeken en de aantallen invoertokens kwamen
per paar overeen. De limiet bedroeg 4.096 uitvoertokens. Tijden en
snelheden zijn medianen, met het minimum en maximum tussen haakjes.

| Meting | Eigen build r89 | Fermion 0.3.42 |
|---|---:|---:|
| Invoertokens per vraag | 28.957–28.987 | 28.957–28.987 |
| Eerste fragment, ook als het intern blijft | 10,77 s (10,72–10,84) | 9,79 s (9,77–10,03) |
| Eerste leesbare tekst | 21,92 s (21,66–31,96) | 33,80 s (33,10–46,47) |
| Generatiesnelheid vanaf het eerste fragment | 86,1 tokens/s (86,0–87,3) | 58,9 tokens/s (58,4–59,4) |
| Totale duur per vraag | 52,17 s (47,07–54,92) | 74,08 s (68,25–80,11) |
| Totale uitvoertokens op de drie vragen | 10.534 | 11.351 |
| Antwoord met tekst, klaar vóór de limiet | 3/3 | 2/3 |

Het verschil tussen de medianen voor de eerste leesbare tekst
bedroeg **11,88 seconden**. Na het eerste fragment genereerde onze
build in deze proef 46 % meer tokens per seconde. Dat omvat ook
interne tokens. De modellen kozen verschillende antwoorden en hadden
verschillende regels voor het einde van de denkfase. Eén antwoord bij
Fermion bereikte de limiet. We hebben de programma’s niet uitgevoerd
of beoordeeld op juistheid.

### Waarom we geen winnaar voor koude prefill aanwijzen

Op r89 rapporteerde de server bij elk verzoek nul hergebruikte tokens.
De mediaan bedroeg 2.689 invoertokens/s. Fermion rapporteerde telkens
8.192 hergebruikte tokens. Die teller komt van
`usage.prompt_tokens_details.cached_tokens`. Na een aparte herstart
meldde `/health` nul opgeslagen tokens, nul conversatiecaches en geen
actieve prefixcache op schijf. Toch telde de server bij de allereerste
vraag van 28.986 tokens opnieuw 8.192 tokens als hergebruikt. Een
letterlijke herhaling telde hij als 28.986 hergebruikte tokens. Bij
nieuwe vragen van 7.024 en 11.067 tokens rapporteerde hij nul en
bij 18.373 en 29.005 tokens telkens 8.192.

De teller alleen kan hier geen hergebruik uit een vorig gesprek
aantonen. De tijd tot het eerste fragment meet de client onafhankelijk
van die teller. Die tijd kunnen we wel vergelijken. Het officiële
argument `--kv fp16` resulteerde volgens `/health` in `BF16 (GPU)`.
Beide servers draaiden met vier slots en de draft ingeschakeld.

## Eén of vier gesprekken, met en zonder herhaling

We hebben beide servers opnieuw gestart. We gaven ze telkens een
nieuwe reeks logregels en herhaalden de aanvraag onmiddellijk. Bij
vier gesprekken begon de client gelijktijdig aan vier verschillende
vragen. Het model moest programma’s in Python, TypeScript, Rust en Go
schrijven. Elk gesprek kreeg 512 uitvoertokens. We herhaalden de
proef drie keer met andere logregels.

‘Start’ is de wachttijd tot elk gesprek een eerste fragment kreeg.
‘Totaal’ loopt tot het einde van het laatste antwoord. Beide kolommen
tonen de mediaan in seconden vanaf het versturen van de eerste vraag.
De korte vragen telden 213 tot 219 invoertokens, de lange
28.957 tot 29.006. Bij vier gesprekken geldt dat per gesprek.

| Gesprekken | Invoer | Start r89 | Start Fermion | Totaal r89 | Totaal Fermion |
|---|---|---:|---:|---:|---:|
| 1 | Kort, nieuw | 0,29 | 0,26 | 4,11 | 6,38 |
| 1 | Kort, herhaald | 0,08 | 0,11 | 3,91 | 6,00 |
| 4 | Kort, nieuw | 0,76 | 0,76 | 9,03 | 18,92 |
| 4 | Kort, herhaald | 0,16 | 0,14 | 8,45 | 17,86 |
| 1 | Lang, nieuw | 10,76 | 9,76 | 17,34 | 19,90 |
| 1 | Lang, herhaald | 0,11 | 0,22 | 6,82 | 10,32 |
| 4 | Lang, nieuw | 45,56 | 39,80 | 66,40 | 68,67 |
| 4 | Lang, herhaald | 0,29 | 56,71 | 21,26 | 74,53 |

**Bij vier nieuwe lange vragen gaf Fermion al bij 12/12 aanvragen
leesbare tekst, ons recept bij 0/12.** Dat gold ook bij herhaling.
Over alle lengtes samen gaf Fermion bij 30 van de 30 nieuwe vragen al
tekst, r89 bij één van de dertig. Alle antwoorden op beide servers
bereikten de limiet. Bij de vier lange gesprekken op r89 ging
het hele budget op aan denken. De kortere totaaltijd op r89 geeft hier
dus aan hoe lang het duurt om een vast aantal tokens te produceren.
Ze vertelt je niet wanneer je vier bruikbare programma’s krijgt.
Bij een uitvoerlimiet van 512 tokens komt ook onze optionele
denkgrens van 4.096 te laat. De eerste controle op herhalingen
gebeurt pas na 1.024 denktokens.

Bij vier nieuwe lange vragen haalden we inclusief invoertijd
30,8 uitvoertokens/s en Fermion 29,8. Bij vier herhaalde lange vragen
was het 96,3 en 27,5. We delen de 2.048 uitvoertokens door de totale
tijd. Tussen het eerste fragment van het snelste en het traagste
gesprek zat bij herhaling op r89 mediaan 0,12 s en bij Fermion
46,21 s. Het eerste gesprek kan dus al tekst genereren terwijl de
server nog invoer van andere gesprekken verwerkt. Daardoor kun je
de tijd vanaf het allereerste fragment niet zonder meer als
generatietijd voor vier gesprekken beschouwen.

### Hoeveel van de invoer bleef bruikbaar?

Bij de twaalf herhaalde lange vragen met vier gesprekken tegelijk
meldde r89 **347.790 van 347.802 tokens** als hergebruikt. Onze engine
verwerkt het laatste invoertoken per gesprek opnieuw. Fermion meldde
181.477 van 347.802. Per groep van vier bedroeg de totale tijd bij
Fermion 65,17, 77,80 en 74,53 seconden. Bij r89 was dat 21,55, 21,05
en 21,26 seconden. Beide servers kregen dezelfde verzoeken, zonder
een vast slotnummer per gesprek.

Bij de drie lange herhalingen met slechts één gesprek rapporteerde
Fermion 86.918 van 86.918 tokens als hergebruikt en r89 86.915.
Bij één gesprek alleen zouden we dat verschil in hergebruik gemist
hebben. We kennen de reden voor de cachekeuzes van Fermion niet.
Ook hier geldt de kanttekening bij de 8.192 tokens
die Fermion al bij een eerste lange vraag meetelde.

Bij de eerste uitvoering stopte onze meetclient na de eerste korte
herhaling. Fermion rapporteerde 216 van 216 tokens als hergebruikt.
De controle verwachtte minstens één nieuw token, zoals bij onze engine.
We hebben [de controle](../tools/context.py) aangepast, de server
herstart en de hele reeks opnieuw gemeten. De onvolledige reeks telt
nergens mee. De aparte controle voor nul cachetreffers bleef behouden.

## Hoe vaak klopte het antwoord?

Beide servers slaagden voor **36/36 controles** met fictieve logregels.
Het ging telkens om negen vragen waarbij het model een getal moest
opzoeken, negen optellingen, negen gesimuleerde agendaoproepen en negen
vragen waarbij het model de agenda ongemoeid moest laten. Per categorie
testten we drie posities in de tekst bij drie lengtes. De invoer telde
1.321 tot 28.475 tokens. De client controleerde ook de argumenten en
de stopreden. Hij voerde geen enkele oproep uit.

Bij [zestien korte Nederlandse vragen](herstel-testen.md#zelf-testen-zonder-archief)
controleerden we aantallen letters en woorden, hoofdletters en de
uitkomst van vier sommen. Beide servers kregen dezelfde opdrachten
met maximaal vier gesprekken tegelijk en een limiet van 32.768
uitvoertokens per vraag.

| Server en denkgrens | Tekst vóór de limiet | Vorm juist en klaar | Uitvoertokens | Totale tijd |
|---|---:|---:|---:|---:|
| Fermion 0.3.42 met eigen regels | 16/16 | 13/16 | 4.519 | 46,31 s |
| r89 zonder ingreep | 13/16 | 12/16 | 101.289 | 410,84 s |
| r89 met `budget` | 16/16 | 13/16 | 15.320 | 42,74 s |
| r89 met `cycle` | 16/16 | 13/16 | 8.028 | 26,56 s |

Fermion genereerde het kleinste aantal tokens. Met `cycle` was onze
server het snelst klaar. De servers meldden ook een verschillend
gebruik van de invoercache. Bij Fermion was dat nul tokens en bij
onze drie standen respectievelijk 372, 568 en 532. De tijden omvatten
de hele reeks, met inbegrip van de drie keer dat r89 zonder ingreep
geen zichtbare tekst gaf. Elke stand is één keer getest. De gelijke
totaalscore van 13/16 zegt niets over schrijfstijl of grammatica.

## Wat verschilt er?

De [modelkaart](https://huggingface.co/FermionResearch/Neutrino-2) noemt
Linux ARM64 en DGX Spark. Je kunt op deze machine dus ook de
[server van Fermion](https://www.fermionresearch.com/docs/serve/) gebruiken.
Wij bouwen de [CUDA-engine van Jan Bures](https://github.com/jan-bures/neutrino2-pascal/tree/9b2de976480a5f4feae3499ff2af390f2bf6d5c9)
voor de GB10. In dit recept kun je de kernels bekijken, aanpassen,
afzonderlijk meten en opnieuw compileren.

| Instelling | Dit recept, r89 | Fermion 0.3.42 |
|---|---|---|
| Invoer | `tensor` vanaf 1.024 tokens, daaronder `exact` | NVIDIA-engine van Fermion |
| Modelbestand | FV51MAC1, 4.841.920.896 bytes | Serverbestand, 4.795.427.584 bytes |
| Draft | v4, 137.539.456 bytes | Serverversie, 136.455.910 bytes |
| Draft bij vier gesprekken | Tot zeven voorstellen per gesprek, gebundeld | [Past zich aan de gemeten snelheid aan](https://www.fermionresearch.com/changelog/) |
| Geheugen voor sleutels en waarden | FP16 | `--kv fp16`, volgens [Fermion](https://pypi.org/project/fermion-research/0.3.42/) BF16 op NVIDIA |
| Denkfase bij de snelheidsproef | `medium`, eigen herstel uit | `medium`, beleid van Fermion |

De vier gesprekken delen de modelgewichten. Bij elk gesprek vragen we
ruimte voor 131.072 tokens. Bij de codeproef gebruikt de client dezelfde vraag,
temperatuur nul en dezelfde seed. De servers kunnen de tekst anders
verpakken en andere tokens kiezen. Zelfs het aantal uitvoertokens kan
verschillen. Deze vergelijking meet wat je als gebruiker van beide
servers merkt. Ze kan geen afzonderlijke kernel als oorzaak aanwijzen.

### Wat we zelf veranderden

- In 40 van de 48 passages kijkt attention naar een venster van 1.024 tokens.
  Opeenvolgende tokens gebruiken daar grotendeels dezelfde
  sleutels en waarden. De [kernels voor GB10](gb10.md) delen de leesoperaties.
- Bij lange invoer rekenen de Tensor Cores aan attention en een deel van
  de projecties. K en V blijven op FP32. We [maten de tijd per onderdeel](../README.md#what-does-the-full-engine-reach)
  en controleerden ook welke experts de engine koos. De andere afronding
  kan het antwoord veranderen.
- Het hoofdmodel controleert de voorstellen van de draft. Tijdens die
  controle mogen vier gesprekken samen door dezelfde gewichten lopen.
  Elk gesprek bewaart zijn eigen toestand. De [prefixcache](../engine/prefix_plan.h)
  houdt sinds r88 ook rekening met de rekenwijze van de invoer. In r89
  kijkt de server al bij het kiezen van een vrij slot hoeveel tokens hij
  werkelijk kan hergebruiken.
- Bij gewone tekst kun je de [denkfase begrenzen](herstel.md) en per
  aanvraag aflezen of de vaste grens of een exacte herhaling ingreep.
  Deze optie stond uit bij de snelheidsvergelijking. Ook
  [Fermion begrenst de denkfase](https://huggingface.co/FermionResearch/Neutrino-2)
  en controleert op herhalingen. De regels kunnen verschillen.

## De vergelijking herhalen

Gebruik één vrije Spark. Laat telkens één server draaien. Wacht bij
iedere start tot `/health` de modelnaam `neutrino-2` teruggeeft.
Alle invoer is fictief. De agendaoproepen worden uitsluitend beoordeeld.

Voor ons recept gebruik je het [tensorprofiel](../tensor-draft.env)
en `PORT=8894`. Voor de andere server gebruik je het
[ARM64-pakket van Fermion 0.3.42](https://pypi.org/project/fermion-research/0.3.42/)
in een afzonderlijke omgeving met Python 3.12. Lees voor je de gewichten
ophaalt de [licentie van het model](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md).

```sh
fermion serve neutrino-2 --port 8894 --host 127.0.0.1 --ctx 131k \
  --kv fp16 --parallel 4 --effort medium
```

| Bestand voor de officiële server | SHA-256 |
|---|---|
| `fermion_research-0.3.42-cp312-cp312-manylinux_2_28_aarch64.whl` | `f4b61d6c32f5b5fc20ac7f335ab4797665bcaca458c844d1721585c7480ec82e` |
| `neutrino-2-server.weights` | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` |
| `neutrino-2-draft-server.weights` | `944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718` |

De controlesommen voor het recept staan in [download.sh](../tools/download.sh).
Voer de volgende opdrachten uit vanuit de receptmap. Maak één keer een
tijdelijke map aan. Behoud die map voor beide servers.

```sh
results=$(mktemp -d)
```

Kies eerst `name=r89` en later `name=fermion`. Start de server telkens
opnieuw. De drie vragen beginnen met verschillende systeemteksten.

```sh
name=r89
python3 -BS tools/context.py --port 8894 --lines 948 --width 1 --reps 3 \
  --limit 4096 > "$results/$name-fresh.jsonl"
```

Herstart dezelfde server om de cache opnieuw te legen. De volgende
proef verstuurt elke groep twee keer. Eerst met nieuwe invoer, daarna
met exact dezelfde invoer. Controleer hoeveel tokens de server werkelijk
heeft hergebruikt. Voer de kwaliteitscontroles apart uit.

```sh
python3 -BS tools/context.py --port 8894 --lines 4 948 --width 1 4 --reps 3 \
  --limit 512 --replay > "$results/$name-pairs.jsonl"
python3 -BS tools/check_context.py http://127.0.0.1:8894
python3 -BS tools/recovery_trials.py --port 8894 --set new --modes server
```

[context_report.py](../tools/context_report.py) controleert hashes van de
verzoeken, lengtes, aantallen, tijden en ontbrekende of dubbele groepen.
Bij `--fresh-only` moet de server nul hergebruikte tokens melden. Deze
controle slaagde voor r89 en weigerde de drie regels van Fermion.
Met `--one-pass` vergelijken we dezelfde verzoeken met behoud van de
cachetellingen van beide servers. Gebruik in die vergelijking de
gemeten tijden. De berekening van `input_per_s` trekt de gemelde
cachetreffers af. De scripts schrijven geen modelantwoorden weg.

```sh
python3 -BS tools/context_report.py --lines 948 --width 1 --reps 3 \
  --limit 4096 --fresh-only "$results/r89-fresh.jsonl"
python3 -BS tools/context_report.py --lines 948 --width 1 --reps 3 \
  --limit 4096 --one-pass "$results/r89-fresh.jsonl" "$results/fermion-fresh.jsonl"
python3 -BS tools/context_report.py "$results/r89-pairs.jsonl" "$results/fermion-pairs.jsonl"
```

### De cacheteller van Fermion apart controleren

Herstart de officiële server vóór deze korte proef. Ze gebruikt dezelfde
soort opdrachten, hier met een limiet van zestien uitvoertokens. We
vragen de aantallen rechtstreeks op, zonder streaming.

```sh
python3 -BS - <<'PY'
import json, sys, urllib.request as http
sys.path.insert(0, "tools")
from context import workload

base = "http://127.0.0.1:8894"
with http.urlopen(base + "/health", timeout=10) as response:
    health = json.load(response)
print({k: health[k] for k in ("cached_tokens", "conversation_caches", "prefix_cache_active")})
for n, i in [(948, 8), (948, 8), (228, 9), (360, 9), (600, 9), (948, 9)]:
    body = workload(n, 1, 0, i, 16)
    body.pop("stream_options")
    body["stream"] = False
    request = http.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
    with http.urlopen(request, timeout=300) as response:
        usage = json.load(response)["usage"]
    print(usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"])
PY
```
