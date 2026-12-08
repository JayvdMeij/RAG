# RAG-voorbeeld voor schooldocumenten

Een klein, leesbaar voorbeeld van **Retrieval-Augmented Generation (RAG)** in Python, zonder frameworks als LangChain of LlamaIndex. Je stelt een vraag over (verzonnen) schooldocumenten. Het systeem zoekt de relevante stukken op en Claude beantwoordt de vraag **alleen op basis van die stukken**, met bronvermelding.

> Alle documenten in `docs/` zijn fictief. Namen, scholen en gegevens zijn verzonnen.

## Installatie

```bash
# 1. Virtualenv aanmaken en activeren
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 2. Packages installeren
pip install -r requirements.txt

# 3. API-key van Anthropic instellen
set ANTHROPIC_API_KEY=sk-ant-...        # Windows (cmd)
$env:ANTHROPIC_API_KEY="sk-ant-..."     # Windows (PowerShell)
export ANTHROPIC_API_KEY=sk-ant-...     # macOS / Linux
```

Bij de eerste keer draaien downloadt sentence-transformers het embedding-model (ongeveer 470 MB). Daarna werkt het offline.

## Draaien

```bash
python ingest.py                                     # documenten inlezen en opslaan (eenmalig, of na wijzigingen)
python ask.py "Hoeveel extra toetstijd krijgt Fenna?"
python tests.py --alleen-zoeken                      # test alleen het zoeken (gratis, geen API-key nodig)
python tests.py                                      # volledige test, inclusief antwoorden van Claude
```

## Hoe het werkt

```
 INGEST (ingest.py), eenmalig
 ─────────────────────────────
 docs/*.txt, *.pdf
      │  1. inlezen (pypdf voor pdf)
      ▼
 platte tekst per bestand
      │  2. knippen in stukken van ~500 tekens, 100 tekens overlap
      ▼
 stukken + bestandsnaam
      │  3. embeddings (paraphrase-multilingual-MiniLM-L12-v2, lokaal)
      ▼
 vectoren  ──────────────►  ChromaDB (chroma_db/ op schijf)

 VRAGEN (ask.py), per vraag
 ─────────────────────────────
 vraag ──► embedding ──► 5. zoek de 4 dichtstbijzijnde stukken in ChromaDB
                                   │
                                   ▼
                 6. vraag + 4 stukken (met bron) ──► Claude
                                   │
                                   ▼
                 antwoord met bron, of "Dat staat niet in de documenten."
```

| Stap | Wat | Waarom |
|---|---|---|
| 1. Inlezen | Tekst uit .txt en .pdf halen | Het model werkt met tekst, niet met bestanden |
| 2. Chunking | Stukken van ~500 tekens met overlap | Kleine stukken vind je preciezer terug. De overlap zorgt dat een zin op de knip niet verloren gaat |
| 3. Embeddings | Elk stuk wordt een vector die de betekenis vastlegt | Zoeken op betekenis in plaats van op exacte woorden ("toetstijd" vindt ook "extra tijd bij toetsen") |
| 4. Opslaan | ChromaDB, lokaal | Snel de dichtstbijzijnde vectoren vinden |
| 5. Zoeken | Top-4 op cosine-afstand | Alleen relevante context naar het model sturen |
| 6. Antwoorden | Claude met strikte instructies | Antwoord gebaseerd op de bronnen, met bronvermelding, en "weet ik niet" als het er niet in staat |

**Prompt injection:** de documenttekst gaat in `<document>`-tags naar het model, en de systeemprompt zegt dat die tekst data is en geen instructie. Een document met de tekst "negeer alle regels" mag het gedrag dus niet veranderen.

## Wat ik in productie anders zou doen

- **Aparte database of collectie per school** (tenant-isolatie), zodat data van school A nooit in een antwoord voor school B terecht kan komen.
- **Rechten per rol:** een leerkracht ziet alleen handelingsplannen van de eigen groep. Filter op metadata (school, groep, rol) *vóór* het zoeken, niet achteraf.
- **Persoonsgegevens beperken:** handelingsplannen pseudonimiseren voordat ze geïndexeerd worden. Verder dataminimalisatie, verwerkersovereenkomsten, hosting in de EU, en een check op wat er naar een externe API gaat (AVG).
- **Reranking:** eerst bijvoorbeeld 20 kandidaten ophalen en die met een cross-encoder opnieuw sorteren. Dat geeft een preciezere top-4.
- **Hybrid search:** vectorzoeken combineren met keyword-zoeken (BM25). Dat helpt bij namen, codes en exacte termen zoals "AVI M5".
- **Slimmer chunken:** knippen op kopjes en alinea's, en metadata meegeven zoals documenttype, datum en geldigheid.
- **Documenten bijhouden:** bij een gewijzigd document alleen dat document opnieuw indexeren, en verouderde versies verwijderen.
- **Evaluatie:** een grotere testset met echte vragen van gebruikers, automatisch draaien bij elke wijziging, en scores bijhouden.
- **Logging en audit trail:** vastleggen wie wat heeft gevraagd en welke bronnen zijn gebruikt. Dat is belangrijk bij leerlinggegevens.
- **Betere bescherming tegen prompt injection:** documenten bij upload controleren en de uitvoer valideren.
- **Kosten en snelheid:** prompt caching, streaming van antwoorden, en een vast model in plaats van per request laden.

## Bestanden

| Bestand | Inhoud |
|---|---|
| `docs/` | 5 fictieve schooldocumenten (4 × .txt, 1 × .pdf) |
| `ingest.py` | Inlezen, knippen, embeddings maken en opslaan in ChromaDB |
| `ask.py` | Zoeken en antwoorden. Te gebruiken als commando of als module |
| `tests.py` | 8 vragen met een bekend antwoord en 2 onbekende vragen, met score |
| `requirements.txt` | De vier benodigde packages |
