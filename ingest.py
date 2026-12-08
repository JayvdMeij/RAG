"""
ingest.py - stap 1 t/m 4 van de RAG-pijplijn.

Leest de documenten in docs/, knipt ze in stukken, maakt embeddings
en slaat alles op in een lokale ChromaDB-database (map chroma_db/).

Gebruik:  python ingest.py
"""

from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Instellingen op één plek, zodat ask.py en tests.py dezelfde waarden gebruiken.
DOCS_MAP = Path(__file__).parent / "docs"
DB_MAP = Path(__file__).parent / "chroma_db"
COLLECTIE_NAAM = "schooldocs"
# Meertalig model dat lokaal draait: Nederlands wordt goed begrepen
# en er gaat geen schooldata naar een externe embedding-API.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

STUK_GROOTTE = 500  # tekens per stuk
OVERLAP = 100       # tekens die twee opeenvolgende stukken delen


def lees_documenten(map_pad: Path) -> list[tuple[str, str]]:
    """Stap 1: haal de platte tekst uit elk .txt- en .pdf-bestand."""
    documenten = []
    for pad in sorted(map_pad.iterdir()):
        if pad.suffix == ".txt":
            tekst = pad.read_text(encoding="utf-8")
        elif pad.suffix == ".pdf":
            # pypdf haalt de tekst per pagina op; we plakken de pagina's aan elkaar.
            lezer = PdfReader(pad)
            tekst = "\n".join(pagina.extract_text() or "" for pagina in lezer.pages)
        else:
            continue  # andere bestandstypes slaan we over
        documenten.append((pad.name, tekst))
    return documenten


def knip_in_stukken(tekst: str, grootte: int = STUK_GROOTTE, overlap: int = OVERLAP) -> list[str]:
    """Stap 2: knip de tekst in stukken van ~500 tekens met overlap.

    Waarom knippen? Een embedding van een heel document is te 'vaag'; kleine
    stukken kun je preciezer terugvinden én je stuurt minder tekst naar het model.
    Waarom overlap? Zodat een zin die precies op een knip valt, in elk geval
    in één van de twee stukken helemaal staat.
    """
    tekst = " ".join(tekst.split())  # witruimte en enters gelijktrekken
    stukken = []
    start = 0
    while start < len(tekst):
        einde = min(start + grootte, len(tekst))
        # Niet midden in een woord knippen: schuif terug naar de laatste spatie.
        if einde < len(tekst):
            spatie = tekst.rfind(" ", start, einde)
            if spatie > start:
                einde = spatie
        stukken.append(tekst[start:einde].strip())
        if einde >= len(tekst):
            break
        # Het volgende stuk begint 'overlap' tekens vóór het einde van dit stuk.
        start = max(einde - overlap, start + 1)
    return stukken


def main() -> None:
    documenten = lees_documenten(DOCS_MAP)

    # Alle stukken verzamelen, met bij elk stuk de bron (bestandsnaam).
    teksten, metadata, ids = [], [], []
    for bestandsnaam, tekst in documenten:
        stukken = knip_in_stukken(tekst)
        print(f"{bestandsnaam}: {len(stukken)} stukken")
        for i, stuk in enumerate(stukken):
            teksten.append(stuk)
            metadata.append({"bron": bestandsnaam, "stuk": i})
            ids.append(f"{bestandsnaam}-{i}")

    # Stap 3: embeddings maken. Een embedding is een lijst getallen die de
    # betekenis van de tekst vastlegt; teksten met een vergelijkbare betekenis
    # liggen dicht bij elkaar, ook als ze andere woorden gebruiken.
    print(f"\nEmbeddings maken met {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(teksten, show_progress_bar=True).tolist()

    # Stap 4: opslaan in ChromaDB, een vectordatabase die lokaal op schijf staat.
    client = chromadb.PersistentClient(path=str(DB_MAP))
    # Opnieuw beginnen, zodat twee keer draaien geen dubbele stukken oplevert.
    try:
        client.delete_collection(COLLECTIE_NAAM)
    except Exception:
        pass  # bestond nog niet, eerste keer draaien
    # 'cosine' = we vergelijken de richting van de vectoren (betekenis),
    # de standaardmaat voor tekst-embeddings.
    collectie = client.create_collection(COLLECTIE_NAAM, metadata={"hnsw:space": "cosine"})
    collectie.add(ids=ids, documents=teksten, embeddings=embeddings, metadatas=metadata)

    print(f"\nKlaar: {len(teksten)} stukken uit {len(documenten)} documenten opgeslagen in {DB_MAP.name}/")


if __name__ == "__main__":
    main()
