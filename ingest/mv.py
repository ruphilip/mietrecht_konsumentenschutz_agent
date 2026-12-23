import os
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# Start-URL und Filter für relevante Unterseiten
start_url = "https://mieterverband.ch/mietrecht/"
url_filter = "https://mieterverband.ch/mietrecht/"
output_dir = "data/mv_unterlagen"

os.makedirs(output_dir, exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

zu_besuchen = [start_url]
besuchte_seiten = set()
gefundene_dateien = set()

dateiendungen = (".pdf", ".doc", ".docx", ".xls", ".xlsx")

def download_mv_documents():
    print("Starte Suche auf allen Unterseiten (dies kann ca. 1–2 Minuten dauern)...")

    while zu_besuchen:
        aktuelle_url = zu_besuchen.pop(0)
        # Anker (#...) und Query-Parameter (?...) entfernen
        aktuelle_url = aktuelle_url.split("#")[0].split("?")[0]

        if aktuelle_url in besuchte_seiten:
            continue

        besuchte_seiten.add(aktuelle_url)
        print(f"Durchsuche: {aktuelle_url}")

        try:
            resp = requests.get(aktuelle_url, headers=headers, timeout=10)
            if "text/html" not in resp.headers.get("Content-Type", ""):
                continue
            resp.raise_for_status()
        except Exception as e:
            print(f"  -> Übersprungen wegen Fehler: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")

        for link in soup.find_all("a", href=True):
            href = link["href"]
            volle_url = urljoin(aktuelle_url, href).split("#")[0].split("?")[0]

            # Pfad bereinigen (Schrägstrich am Ende entfernen für die Prüfung)
            pfad_sauber = urlparse(volle_url).path.rstrip("/").lower()

            # 1. Prüfen, ob es ein Dokument ist (oder im Medien-Ordner liegt)
            if pfad_sauber.endswith(dateiendungen) or "/upd_fm_media/" in pfad_sauber:
                gefundene_dateien.add(volle_url)

            # 2. Prüfen, ob es eine neue Unterseite im Bereich /mietrecht/ ist
            elif (
                volle_url.startswith(url_filter)
                and volle_url not in besuchte_seiten
            ):
                if volle_url not in zu_besuchen:
                    zu_besuchen.append(volle_url)

        time.sleep(0.5)

    print(
        f"\nFertig durchsucht! {len(besuchte_seiten)} Seiten gescannt und"
        f" {len(gefundene_dateien)} Dokumente gefunden."
    )
    print("Starte Downloads...\n")

    # Alle gefundenen Dateien herunterladen
    for file_url in sorted(gefundene_dateien):
        # Schrägstrich am Ende entfernen, damit os.path.basename den Dateinamen greift
        sauberer_pfad = urlparse(file_url).path.rstrip("/")
        dateiname = os.path.basename(sauberer_pfad)

        if not dateiname:
            continue

        zielpfad = os.path.join(output_dir, dateiname)

        # Namenskonflikte vermeiden
        basis, endung = os.path.splitext(dateiname)
        zaehler = 1
        while os.path.exists(zielpfad):
            zielpfad = os.path.join(output_dir, f"{basis}_{zaehler}{endung}")
            zaehler += 1

        try:
            file_resp = requests.get(file_url, headers=headers, timeout=15)
            file_resp.raise_for_status()

            with open(zielpfad, "wb") as f:
                f.write(file_resp.content)
            print(f"Gespeichert: {os.path.basename(zielpfad)}")
        except Exception as e:
            print(f"Fehler beim Download von {file_url}: {e}")

    print("\nAlle Downloads abgeschlossen!")

