import json
import re
from bs4 import BeautifulSoup

def parse_fedlex_html(html_path, gesetz_name, artikel_bereich, kategorie):
    """
    Liest eine Fedlex-HTML-Datei ein und erstellt 1 Chunk pro Gesetzesartikel.
    
    :param html_path: Pfad zur heruntergeladenen HTML-Datei von fedlex.admin.ch
    :param gesetz_name: z.B. "OR" oder "SchKG"
    :param artikel_bereich: Tuple mit (Start_Nummer, End_Nummer), z.B. (253, 274)
    :param kategorie: z.B. "mietrecht", "konsumentenschutz" oder "betreibung"
    """
    with open(html_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    chunks = []
    start_nr, end_nr = artikel_bereich

    # Fedlex nutzt für jeden Artikel ein <article>-Tag mit einer eindeutigen ID (z.B. id="art_259_a")
    for article in soup.find_all("article"):
        art_id = article.get("id", "")
        
        # Prüfen, ob es ein Artikel ist und die Haupt-Artikelnummer extrahieren
        match = re.match(r"art_(\d+)", art_id)
        if not match:
            continue
            
        art_num = int(match.group(1))
        
        # Nur Artikel aus dem gewünschten Themenbereich behalten
        if start_nr <= art_num <= end_nr:
            # Überschrift / Artikelnummer (z.B. "Art. 259a") auslesen
            heading = article.find(["h6", "h5", "h4"])
            art_titel = heading.get_text(" ", strip=True) if heading else art_id
            
            # Gesamten Artikeltext sauber extrahieren (ohne doppelte Leerzeichen)
            full_text = article.get_text(" ", strip=True)
            full_text = re.sub(r"\s+", " ", full_text)

            # Sauberen Chunk für die Vektordatenbank bauen
            chunk = {
                "text": f"{art_titel} {gesetz_name}: {full_text}",
                "metadata": {
                    "gesetz": gesetz_name,
                    "artikel": art_titel,
                    "kategorie": kategorie
                }
            }
            chunks.append(chunk)

    return chunks

# --- BEISPIEL-ANWENDUNG ---
if __name__ == "__main__":
    # 1. Mietrecht aus dem OR (Art. 253 bis 274) extrahieren
    # (Vorher auf fedlex.admin.ch -> SR 220 -> als HTML speichern unter "or.html")
    mietrecht_chunks = parse_fedlex_html(
        html_path="or.html", 
        gesetz_name="OR", 
        artikel_bereich=(253, 274), 
        kategorie="mietrecht"
    )
    
    # Als JSON speichern (kann direkt in ChromaDB / LangChain / LlamaIndex geladen werden)
    with open("mietrecht_chunks.json", "w", encoding="utf-8") as out:
        json.dump(mietrecht_chunks, out, ensure_ascii=False, indent=2)
        
    print(f"Erfolgreich {len(mietrecht_chunks)} Artikel-Chunks erstellt!")
    if mietrecht_chunks:
        print("\nBeispiel-Chunk:\n", json.dumps(mietrecht_chunks[0], ensure_ascii=False, indent=2))
