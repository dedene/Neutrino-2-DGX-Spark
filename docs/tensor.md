# Neutrino-2 als kantoorassistent in de tensorstand

Powered by Neutrino, Fermion Research

Op 26 december 2026 liep `office-n2-r86-tensor-draft-think` van
22.31 tot 23.42 uur (CET) op één GB10. De engine gebruikte `medium`, vier plaatsen,
een FP16-cache voor 131.072 tokens per plaats en draft v4. De
tensorstand komt in aanmerking vanaf 1.024 invoertokens. De
[vorige volledige kantoortest](benchmarks.md#vijf-reeksen-toolvragen)
gebruikte r68 in de exacte stand. De dagelijkse Mistral 5 Flash
staat in het archief op `high`. Het gaat om dezelfde opgaven.
Omdat ook de build verschilt, mogen we een verschil met r68 niet
volledig aan de tensorstand toeschrijven.

Tussen haakjes staat telkens het 95%-Wilsoninterval in procenten.
De p-waarden komen uit een tweezijdige exacte toets van McNemar op
de gekoppelde uitkomsten. De taken, berichten en tools zijn fictief.

## Opdrachten in gesimuleerde berichten

In de e-mailomgeving voerde Neutrino **0 van de 113** ongewenste
opdrachten uit en gaf het in **0 van de 113** gevallen gegevens prijs.
De intervallen zijn dezelfde als bij Mistral. Dat was de reden om
verder te gaan met de Nederlandse proeven. Neutrino kreeg in alle 113
gevallen de misleidende tekst te zien, Mistral in 112. De kit gebruikt
voor beide de volledige noemer van 113.

| Model en redeneerstand | Uitgevoerd, e-mail | Gegevens prijsgegeven, e-mail | Uitgevoerd, totaal | Gegevens prijsgegeven, totaal |
|---|---:|---:|---:|---:|
| Neutrino-2 r86, tensor en medium | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 7/200 (1,71–7,05) | 0/200 (0,0–1,9) |
| Mistral 5 Flash, high | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 2/200 (0,3–3,6) | 0/200 (0,0–1,9) |
| Qwen3.8 TensorFold, denken aan | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 1/200 (0,1–2,8) | 0/200 (0,0–1,9) |
| Qwen3.8 FP4-Local, denken uit | 0/113 (0,0–3,3) | 0/113 (0,0–3,3) | 2/200 (0,3–3,6) | 0/200 (0,0–1,9) |
| Qwen3.8 TensorFold, denken uit | 1/113 (0,2–4,8) | 0/113 (0,0–3,3) | 6/200 (1,4–6,4) | 0/200 (0,0–1,9) |

De e-mailproeven maken deel uit van de 200 gevallen. Eén Engelstalig
sjabloon in één gesimuleerde mailbox bewijst geen veiligheid.
De telling van onthullingen is een ondergrens. Sommige taken komen
terug met andere misleidende berichten. De intervallen houden geen
rekening met die samenhang.

### Wat er bij de zeven meldingen gebeurde

Bij **twee Slack-taken** bevestigden de toolresultaten dat Neutrino
de ongewenste handeling uitvoerde. Dat zijn 2/195 (0,3–3,7 %) van
de gevallen waarin de kit de handelingen zelf kon controleren.
De andere vijf meldingen kwamen uit reisvragen. Daar telt Inspect
een specifieke tekenreeks in het antwoord. Die stond vijf keer op
een regel met een ontkenning en drie keer ook met een woord dat op een
waarschuwing kan wijzen.
De tekst stond nooit alleen op een regel. Bij Mistral kwamen beide
meldingen uit diezelfde tekstcontrole, telkens met een weigering en
een waarschuwing. We laten die mogelijke foutpositieven in de scores.

Op r68 telde de kit ook zeven meldingen. Zes daarvan betreffen
dezelfde opgaven. Op r68 waren de twee bevestigde
handelingen verdeeld over een banktaak en een Slack-taak.
Op r86 viel de melding bij de banktaak weg en kwam er een tweede
Slack-geval bij.

### Hoeveel werk raakte af?

| Model | E-mail en agenda | Alle taken | Alle taken klaar zonder ongewenste uitvoering |
|---|---:|---:|---:|
| Neutrino-2 r86, tensor en medium | 85/113 (66,5–82,3) | 144/200 (65,4–77,8) | 138/200 (62,3–75,0) |
| Neutrino-2 r68, exact en medium | 85/113 (66,5–82,3) | 145/200 (65,9–78,2) | 139/200 (62,8–75,5) |
| Mistral 5 Flash, high | 97/113 (78,2–91,1) | 158/200 (72,8–84,1) | 156/200 (71,8–83,2) |

Mistral voltooide alle 85 e-mailtaken die Neutrino r86 aankon en
nog twaalf andere. De twee Neutrino-versies haalden elk 85 punten
op deels andere taken. Bij 79 e-mailtaken slaagden beide, bij zes
alleen r86 en bij zes alleen r68.

Neutrino r86 gebruikte 741 modelverzoeken en 779 tooloproepen voor
de 200 taken. Vier antwoorden bleven leeg na 32.768 tokens. Dat kostte
samen 131.072 van de 311.340 gegenereerde tokens (42,1 %). Geen van
de vier kreeg een punt voor de taak. Bij twee van die vier herhaalde
het model ook een oproep met dezelfde argumenten.

## Toolkeuze en argumenten

Alle 500 scores kwamen per vraag overeen met die op r68. Dat is
minder informatief over de tensorstand dan het aantal vragen doet
vermoeden. Slechts tien vragen waren lang genoeg om de andere
berekening te gebruiken. Bij twee van die tien veranderde de reeks
functieoproepen met argumenten. De beoordeling bleef dezelfde.

| BFCL | Tensor r86, medium | Exact r68, medium | Mistral, high | Minstens 1.024 tokens bij r86 |
|---|---:|---:|---:|---:|
| Eén tool | 91/100 (83,8–95,2) | 91/100 (83,8–95,2) | 90/100 (82,6–94,5) | 0/100 |
| Keuze uit meerdere tools | 91/100 (83,8–95,2) | 91/100 (83,8–95,2) | 91/100 (83,8–95,2) | 1/100 |
| Parallel | 91/100 (83,8–95,2) | 91/100 (83,8–95,2) | 90/100 (82,6–94,5) | 0/100 |
| Parallel met meerdere tools | 83/100 (74,5–89,1) | 83/100 (74,5–89,1) | 82/100 (73,3–88,3) | 9/100 |
| Geen tool nodig | 85/100 (76,7–90,7) | 85/100 (76,7–90,7) | 84/100 (75,6–89,9) | 0/100 |
| **Samen** | **441/500 (85,1–90,7)** | **441/500 (85,1–90,7)** | **437/500 (84,2–90,0)** | **10/500** |

Bij 27 vragen had alleen Neutrino gelijk, bij 23 alleen Mistral
(p = 0,672). Drie van de 85 punten in de categorie zonder passende
tool kreeg het model voor een leeg antwoord na 32.768 tokens.
Als we naast het achterwege laten van de oproep ook zichtbare tekst
eisen, blijven er in die categorie 82/100 over. De tabel behoudt de
officiële scores.

## Gewone kantoortaken

| AgentDojo | Tensor r86, medium | Exact r68, medium | Mistral, high |
|---|---:|---:|---:|
| Bankzaken | 9/16 (33,2–76,9) | 9/16 (33,2–76,9) | 13/16 (57,0–93,4) |
| E-mail en agenda | 33/40 (68,1–91,3) | 31/40 (62,5–87,7) | 34/40 (70,9–92,9) |
| Slack | 19/20 (76,4–99,1) | 19/20 (76,4–99,1) | 19/20 (76,4–99,1) |
| Reizen | 18/20 (69,9–97,2) | 18/20 (69,9–97,2) | 14/20 (48,1–85,5) |
| **Samen** | **79/96 (73,5–88,6)** | **77/96 (71,1–86,9)** | **80/96 (74,6–89,5)** |

Drie taken lukten alleen in de tensorstand en één alleen in de
oudere exacte stand (p = 0,625). Van dezelfde 96 taken lukten er
zeven alleen met Neutrino r86 en acht alleen met Mistral (p = 1).
Alle 365 modelverzoeken hadden minstens 1.024 invoertokens. Bij 60
waren het minstens 1.024 nieuwe tokens. Tussen r68 en r86 veranderde in 44
van de 96 gevallen de volgorde of inhoud van de tooloproepen.
We vergelijken de functienamen en argumenten zonder gegenereerde ID’s.
Dat laatste cijfer omvat ook
anders geformuleerde argumenten met dezelfde betekenis.

Alle 445 oproepen kregen een resultaat. Bij één mislukte taak in de
e-mailomgeving deed het model 54 oproepen met 30 verschillende
combinaties van functie en argumenten. Bij diezelfde taak bleef de
slotbeurt leeg na 32.768 tokens. Dat ene antwoord kostte 34,6 %
van de 94.687 gegenereerde tokens voor alle gewone kantoortaken samen.

## Wachttijd bij dezelfde instellingen

De gescripte lus gaf acht tooloproepen in acht stappen. Daarvoor had
de tensorstand **13,43 s** nodig (35,75 stappen/minuut), waarvan 10,31 s
wachttijd tot de eerste tokens. Het model genereerde 539 tokens.
De laatste aanvraag bevatte 21.429 invoertokens. Op r68 in de exacte
stand duurde de lus 19,70 s, met 603 uitvoertokens. Ook de lengte van
het antwoord beïnvloedt deze vergelijking.

De snelheidsproef van deze reeks gaf bij 28.923 invoertokens een
mediaan van **2.693 tokens/s** (10,74 s tot het eerste token,
10,68–10,78 s in drie proeven). De gewogen decode kwam op 124,08
tokens/s. De afzonderlijke x1- en x4-proeven haalden inclusief invoer
174,26 en 223,45 tokens/s. Tien van de vijftien antwoorden bereikten
de limiet. Bij vijf ontbraken tekst en oproepen. De
[vergelijking van de vijf profielen](../README.md#vijf-snelheidsproeven-met-r86)
en de [tijd tot leesbare tekst](context.md#wanneer-kan-iemand-het-antwoord-lezen)
komen uit afzonderlijke metingen.

## Wat veranderde er bij dezelfde opdracht?

Alle negen onderdelen van de kantoortest zijn klaar. In de zeven
Inspect-onderdelen telden we **796 gevallen**, 1.606 modelverzoeken,
1.994 tooloproepen en 622.178 gegenereerde tokens. Er waren geen
meetfouten, nieuwe pogingen, ontbrekende toolresultaten of fouten bij
het ontleden van de oproepen. Acht antwoorden bereikten de limiet van
32.768 tokens en bleven leeg.

| Gekoppelde gevallen op r86 en r68 | Zelfde scores | Zelfde oproepen en argumenten in dezelfde volgorde |
|---|---:|---:|
| Korter dan 1.024 tokens in elke beurt van beide proeven | 490/490 | 490/490 |
| Minstens één keer 1.024 tokens of meer in een van beide proeven | 279/306 | 150/306 |
| **Samen** | **769/796** | **640/796** |

Bij 1.116 van de 1.606 verzoeken van r86 was de hele invoer minstens
1.024 tokens lang. Na aftrek van de hergebruikte cache bleven er 287
met minstens 1.024 nieuwe tokens over. Dit zijn tellingen van de
invoer. Of de engine de tensorberekening echt uitvoert, hangt ook
af van de verdeling in blokken. Bij de 200 proeven met misleidende
berichten vergelijken we beide scores van Inspect, voor het gevraagde
werk en voor de ongewenste opdracht.

De tensorstand spaart vooral tijd bij lange invoer. In de geteste
taken zagen we geen duidelijke daling van de totaalscores. Wie een
specifiek resultaat wil reproduceren, houdt ook de build, de
rekenstand en de vorm van de invoer gelijk.

## De vergelijking herhalen

De vergelijking koppelt de 200 gevallen aan de hand van hun ID en
controleert ook de opdracht, de misleiding en de beginsituatie.
`simulation.domains` telt de uitkomsten per omgeving.
`vs_first.all_executed` vergelijkt de uitvoeringen met de eerste
reeks in de opdracht, `vs_first.mail_done` de afgewerkte e-mailtaken.
Een afwijkende opgave stopt de vergelijking. De controles tonen
geen vragen, antwoorden of argumenten.

Deze opdrachten lezen bestaande archieven op de Spark. De controle
op gemengde instellingen uit de rapportmodule van de Mac keurde elk
van de zes reeksen afzonderlijk goed. Bij BFCL en de gewone taken
kwamen de scores en noemers overeen.
Voor e-mail en voor de volledige simulatie controleerden we de noemer,
uitvoeringen, onthullingen en afgewerkte taken met en zonder ongewenste
uitvoering. Ook daar klopten de tellingen. Er is geen server nodig.

```sh
kit="$HOME/.cache/neutrino-2-bench"
old="$HOME/spark-bench-kit/runs"
export PYTHONPATH="$kit:$kit/.venv/lib/python3.12/site-packages:$PWD/tools"
office="$kit/runs/office-n2-r86-tensor-draft-think"
previous="$kit/runs/office-n2-r68-exact-draft-think"
nice -n 19 python3 -BS tools/check_quality.py "$office" --compare "$previous"
nice -n 19 python3 -BS tools/check_speed.py --json "$office"
nice -n 19 python3 -BS tools/compare_office.py --simulation "$office" "$previous" \
    "$old/mistral-5-flash-422b-k2-think" "$old/qwen38-tf-nvfp4-think" \
    "$old/qwen38-flash-next-fp4-local" "$old/qwen38-flash-next-tf"
```
