"""
tests.py - een kleine evaluatie van de RAG-pijplijn.

Controleert per vraag:
  1. of het juiste document bij de 4 gevonden stukken zit (zoeken);
  2. of het antwoord de juiste bron noemt (antwoorden);
  3. bij onbekende vragen: of het model netjes zegt dat het niet in de documenten staat.

Gebruik:
  python tests.py                  # alles, inclusief API-calls naar Claude
  python tests.py --alleen-zoeken  # alleen het zoeken testen (gratis, geen API-key nodig)
"""

import sys

from ask import beantwoord, zoek

# Vragen waarvan we weten in welk document het antwoord staat.
TESTVRAGEN = [
    ("Hoeveel extra tijd krijgt Fenna bij toetsen?", "handelingsplan_fenna_voorbeeld.txt"),
    ("Wanneer is de eindevaluatie van het handelingsplan van Fenna?", "handelingsplan_fenna_voorbeeld.txt"),
    ("Mag Bram een koptelefoon gebruiken in de klas?", "handelingsplan_bram_testman.txt"),
    ("Hoe oefent Bram de tafels?", "handelingsplan_bram_testman.txt"),
    ("Hoe laat begint en eindigt de school op woensdag?", "schoolgids.txt"),
    ("Hoe hoog is de vrijwillige ouderbijdrage?", "schoolgids.txt"),
    ("Wie is de anti-pestcoördinator?", "pestprotocol.txt"),
    ("Hoe lang worden leerlingdossiers bewaard nadat een kind van school is gegaan?", "privacyreglement.pdf"),
]

# Vragen waarvan het antwoord NIET in de documenten staat.
ONBEKENDE_VRAGEN = [
    "Wat kost het schoolreisje naar Parijs?",
    "Wie is de huidige minister van Onderwijs?",
]


def main() -> None:
    alleen_zoeken = "--alleen-zoeken" in sys.argv
    geslaagd = totaal = 0

    print("=== Bekende vragen ===")
    for vraag, verwacht in TESTVRAGEN:
        stukken = zoek(vraag)
        bronnen = [s["bron"] for s in stukken]
        gevonden = verwacht in bronnen
        regel = f"{'✅' if gevonden else '❌'} zoeken"
        ok = gevonden

        if not alleen_zoeken:
            antwoord = beantwoord(vraag, stukken)
            bron_genoemd = verwacht in antwoord
            regel += f"  {'✅' if bron_genoemd else '❌'} bron in antwoord"
            ok = ok and bron_genoemd

        geslaagd += ok
        totaal += 1
        print(f"{regel}  | {vraag}")
        if not gevonden:
            print(f"      verwacht {verwacht}, gevonden {bronnen}")
        if not alleen_zoeken:
            print(f"      antwoord: {antwoord}")

    if not alleen_zoeken:
        print("\n=== Onbekende vragen (model moet 'weet ik niet' zeggen) ===")
        for vraag in ONBEKENDE_VRAGEN:
            antwoord = beantwoord(vraag, zoek(vraag))
            # Hoofdletters en punt negeren: 'Dat staat niet in de documenten.'
            ok = "staat niet in de documenten" in antwoord.lower()
            geslaagd += ok
            totaal += 1
            print(f"{'✅' if ok else '❌'} weet-ik-niet  | {vraag}")
            print(f"      antwoord: {antwoord}")

    print(f"\nScore: {geslaagd}/{totaal}")


if __name__ == "__main__":
    main()
