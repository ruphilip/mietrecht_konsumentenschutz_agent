import random
import re
import shutil
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import urllib3

from config import (
    EXPECTED,
    FAIL,
    FEDLEX_ENDPOINT,
    G_ENDPOINT,
    HTML_DATA_DIR,
    L_ENDPOINT,
    OK,
    WARN,
)

# ----------------------------------------------------------------------------
# Suppress the InsecureRequestWarning
#---------------------------------------------------------------------------
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

#---------------------------------------------------------------------------
# Delete folder function
#---------------------------------------------------------------------------

def delete_folder(path_str: str):
    """Deletes the folder 'data/fedlex_html' if it exists."""
    ordner = Path(path_str)

    if ordner.exists() and ordner.is_dir():
        shutil.rmtree(ordner)


# ----------------------------------------------------------------------------
# Query string to fetch the latest versions of specific Swiss laws from Fedlex
#---------------------------------------------------------------------------

HEUTE = date.today().isoformat()

QUERY_STRING = f"""
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX jolux: <http://data.legilux.public.lu/resource/ontology/jolux#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>

SELECT DISTINCT ?SR_Nummer ?Titel ?Abkuerzung ?SR_URI ?consolidation ?dateApplicability
                ?consoManif ?fileUrl WHERE {{

    ?SR_URI rdf:type jolux:ConsolidationAbstract ;
            jolux:classifiedByTaxonomyEntry ?TaxonomyEntry ;
            jolux:isRealizedBy ?ExprAbstract .
    ?TaxonomyEntry skos:notation ?SR_Nummer .

    FILTER(STR(?SR_Nummer) IN (
        "220", "221.213.11",
        "221.214.1", "944.0", "944.3", "942.211", "221.112.944", "241",
        "281.1", "822.11", "210"
    ))

    ?ExprAbstract jolux:language <http://publications.europa.eu/resource/authority/language/DEU> ;
                  jolux:title ?Titel .
    OPTIONAL {{ ?ExprAbstract jolux:titleShort ?Abkuerzung }}

    # Neueste Version mit deutscher HTML-Datei
    ?consolidation jolux:isMemberOf ?SR_URI ;
                   jolux:dateApplicability ?dateApplicability ;
                   jolux:isRealizedBy ?ExprCons .
    ?ExprCons jolux:language <http://publications.europa.eu/resource/authority/language/DEU> ;
              jolux:isEmbodiedBy ?consoManif .
    ?consoManif jolux:userFormat <https://fedlex.data.admin.ch/vocabulary/user-format/html> ;
                jolux:isExemplifiedBy ?fileUrl .

    FILTER(?dateApplicability <= "{HEUTE}"^^xsd:date)

    # (a) keine neuere Version desselben Eintrags
    FILTER NOT EXISTS {{
        ?newer jolux:isMemberOf ?SR_URI ;
               jolux:dateApplicability ?d2 ;
               jolux:isRealizedBy/jolux:isEmbodiedBy ?m2 .
        ?m2 jolux:userFormat <https://fedlex.data.admin.ch/vocabulary/user-format/html> .
        FILTER(?d2 <= "{HEUTE}"^^xsd:date &&
               (?d2 > ?dateApplicability ||
                (?d2 = ?dateApplicability && STR(?newer) > STR(?consolidation))))
    }}

    # (b) kein anderer Eintrag derselben SR-Nummer mit neuerer Version
    #     (filtert alte/abgelöste Einträge wie VMWG 1972, KKG 1994, UWG 1945 weg)
    FILTER NOT EXISTS {{
        ?other jolux:classifiedByTaxonomyEntry ?TaxonomyEntry .
        FILTER(?other != ?SR_URI)
        ?c3 jolux:isMemberOf ?other ;
            jolux:dateApplicability ?d3 .
        FILTER(?d3 <= "{HEUTE}"^^xsd:date && ?d3 > ?dateApplicability)
    }}
}}
ORDER BY ?SR_Nummer
"""


def queryT(query_string, store="F", numeric=False):
    """
    Sends a SPARQL query to a SPARQL endpoint and returns the results as a pandas DataFrame.
    
    Parameters:
    - query_string: The SPARQL query string.
    - store: The URL of the SPARQL endpoint (triple store) or some predefined abbrevations.
    - numeric: If True, attempts to convert columns to numeric types where possible.
    
    Returns:
    - A pandas DataFrame containing the query results.
    """
    headers = {
        'Accept': 'application/sparql-results+json',
        'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
    }

    if store == "F":
        address = FEDLEX_ENDPOINT
    elif store == "G":
        address = G_ENDPOINT
    elif store == "L":
        address = L_ENDPOINT
    else:
        address = store

    payload = {'query': query_string}

    # --- Status-Anzeige starten ---
    stop_event = threading.Event()

    def status_anzeige():
        start = time.time()
        while not stop_event.is_set():
            sekunden = int(time.time() - start)
            print(f"\rSPARQL-Abfrage läuft noch... ({sekunden}s)", end="", flush=True)
            stop_event.wait(1.0)  # aktualisiert jede Sekunde

    thread = threading.Thread(target=status_anzeige, daemon=True)
    thread.start()

    try:
        response = requests.post(address, data=payload, headers=headers)
    finally:
        # Stoppt die Anzeige sicher – auch falls ein Fehler auftritt
        stop_event.set()
        thread.join()
        print("\rSPARQL-Abfrage abgeschlossen.        ")
    # --- Status-Anzeige Ende ---

    response.encoding = 'utf-8'
    response.raise_for_status()

    results = response.json()
    columns = results['head']['vars']
    data = [
        {var: binding.get(var, {}).get('value') for var in columns}
        for binding in results['results']['bindings']
    ]

    df = pd.DataFrame(data, columns=columns)

    if numeric:
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except ValueError:
                pass

    return df


#---------------------------------------------------------------------------
# SPARQL-Abfrage an einen Triple-Store senden und Ergebnis als DataFrame zurückgeben
#---------------------------------------------------------------------------
def query(query_string, store="F", numeric=False):
    """
    Sends a SPARQL query to a SPARQL endpoint and returns the results as a pandas DataFrame.
    
    Parameters:
    - query_string: The SPARQL query string.
    - store: The URL of the SPARQL endpoint (triple store) or some predefined abbrevations.
    - numeric: If True, attempts to convert columns to numeric types where possible.
    
    Returns:
    - A pandas DataFrame containing the query results.
    """
    # Define the headers for the request
    headers = {
        'Accept': 'application/sparql-results+json',
        'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8'
    }

    # three Swiss triplestores
    if store == "F":
        address = FEDLEX_ENDPOINT
    elif store == "G":
        address = G_ENDPOINT
    elif store == "L":
        address = L_ENDPOINT
    else:
        address = store

    # URL-encode the query parameters
    payload = {'query': query_string}
    
    # Send the request to the SPARQL endpoint
    response = requests.post(address, data=payload, headers=headers)

    # Ensure the response uses UTF-8 encoding
    response.encoding = 'utf-8'
    
    # Raise an exception if the request was not successful
    response.raise_for_status()
    
    # Parse the JSON response
    results = response.json()
    
    # Extract the variable names and the data
    columns = results['head']['vars']
    data = [
        {var: binding.get(var, {}).get('value') for var in columns}
        for binding in results['results']['bindings']
    ]
    
    # Create a pandas DataFrame from the data
    df = pd.DataFrame(data, columns=columns)

    # Convert columns to numeric datatype if possible
    if numeric:
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except ValueError:
                pass
    
    return df



#---------------------------------------------------------------------------
# Logging function to keep track of results
#---------------------------------------------------------------------------
_results = []
def _log(level, msg):
    _results.append(level)
    print(f"[{level.strip():4}] {msg}")


# --------------------------------------------------------------------------
# Läuft die API?
# --------------------------------------------------------------------------
def check_api_alive(endpoint=FEDLEX_ENDPOINT, timeout=20):
    try:
        r = requests.post(
            endpoint,
            data={"query": "ASK { ?s ?p ?o }"},
            headers={"Accept": "application/sparql-results+json"},
            timeout=timeout,
        )
        r.raise_for_status()
        ok = r.json().get("boolean") is True
    except Exception as e:  # noqa: BLE001
        _log(FAIL, f"Endpoint nicht erreichbar: {e}")
        return False
    _log(OK if ok else FAIL, f"Endpoint antwortet ({r.elapsed.total_seconds():.1f}s)")
    return ok


# --------------------------------------------------------------------------
# String representation of SR-Nummer to avoid numeric conversion issues
# --------------------------------------------------------------------------
def _sr_str(x):
    """SR-Nummer als String. Wichtig: pd.to_numeric in query() macht aus
    "944.0" -> 944.0 und aus "221.110" -> 221.11 (Informationsverlust!)."""
    return str(x).strip()

#---------------------------------------------------------------------------
# Abfrageergebnis prüfen: Vollständigkeit, Duplikate, Stichprobe
#---------------------------------------------------------------------------
def check_query_result(df, expected=EXPECTED, sample_size=5):
    if df is None or df.empty:
        _log(FAIL, "Abfrage liefert 0 Zeilen")
        return

    _log(OK, f"{len(df)} Zeilen, {df['SR_Nummer'].nunique()} verschiedene SR-Nummern")

    # a) Spalten vorhanden
    needed = {"SR_Nummer", "Titel", "Abkuerzung", "SR_URI", "fileUrl"}
    missing_cols = needed - set(df.columns)
    if missing_cols:
        _log(FAIL, f"Spalten fehlen: {sorted(missing_cols)}")
        return

    df = df.copy()
    df["SR_Nummer"] = df["SR_Nummer"].map(_sr_str)

    # b) Vollständigkeit: sind alle erwarteten Gesetze da?
    found = set(df["SR_Nummer"])
    missing = sorted(set(expected) - found)
    extra = sorted(found - set(expected))
    if missing:
        _log(FAIL, f"Erwartete SR-Nummern fehlen: {missing} "
                   f"(Tipp: numerische Umwandlung in query()? Nummer existiert nicht?)")
    else:
        _log(OK, "Alle erwarteten SR-Nummern vorhanden")
    if extra:
        _log(WARN, f"Unerwartete SR-Nummern im Ergebnis: {extra}")

    # b2) Mehrere SR-Einträge (URIs) mit derselben SR-Nummer?
    uris = df.groupby("SR_Nummer")["SR_URI"].nunique()
    dup = uris[uris > 1]
    if len(dup):
        for sr in dup.index:
            _log(FAIL, f"SR {sr}: {dup[sr]} verschiedene SR-Einträge (URIs): "
                       f"{sorted(df.loc[df['SR_Nummer'] == sr, 'SR_URI'].unique())}")
    else:
        _log(OK, "Pro SR-Nummer genau ein SR-Eintrag")

    # c) Genau eine (aktuelle) Version pro Gesetz?
    if "consolidation" in df.columns:
        per_sr = df.groupby("SR_Nummer")["consolidation"].nunique()
        multi = per_sr[per_sr > 1]
        if len(multi):
            _log(FAIL, f"Mehrere Versionen pro Gesetz (Versionsfilter greift nicht): "
                       f"{multi.to_dict()}")
        else:
            _log(OK, "Pro Gesetz genau eine Version")
        has_cons = df.groupby("SR_Nummer")["consolidation"].apply(lambda s: s.notna().any())
        n = has_cons[~has_cons].index.tolist()
        if n:
            _log(FAIL, f"Gar keine Consolidation gefunden für: {n}")

    # d) Datum der Version nicht in der Zukunft
    if "dateApplicability" in df.columns:
        d = pd.to_datetime(df["dateApplicability"], errors="coerce")
        if (d.dt.date > date.today()).any():
            _log(FAIL, "dateApplicability liegt in der Zukunft")
        else:
            _log(OK, "dateApplicability <= heute")

    # e) fileUrl vorhanden
    no_url = df.loc[df["fileUrl"].isna(), "SR_Nummer"].tolist()
    if no_url:
        _log(WARN, f"Keine HTML-fileUrl für: {no_url}")
    else:
        _log(OK, "Alle Zeilen haben eine fileUrl")

    # f) Kürzel gegen Erwartung
    for sr, abk_exp in expected.items():
        rows = df[df["SR_Nummer"] == sr]
        if rows.empty:
            continue
        abks = rows["Abkuerzung"].dropna().astype(str).str.strip().unique().tolist()
        if not abks:
            _log(WARN, f"SR {sr}: kein Kürzel in Fedlex hinterlegt (erwartet '{abk_exp}')")
        elif abk_exp not in abks:
            _log(WARN, f"SR {sr}: Kürzel {abks} statt erwartet '{abk_exp}'")
    _log(OK, "Kürzel-Abgleich abgeschlossen")

    # g) Stichprobe: Datei wirklich abrufbar und passt zum Gesetz?
    with_url = df.dropna(subset=["fileUrl"])
    sample = with_url.sample(min(sample_size, len(with_url)), random_state=random.randint(0, 9999))
    for _, row in sample.iterrows():
        url = row["fileUrl"]
        try:
            r = requests.get(url, timeout=30)
            status = r.status_code
            body = r.text if status == 200 else ""
        except Exception as e:  # noqa: BLE001
            _log(WARN, f"SR {row['SR_Nummer']}: Abruf fehlgeschlagen ({e})")
            continue
        if status != 200:
            _log(FAIL, f"SR {row['SR_Nummer']}: HTTP {status} für {url}")
            continue
        # Passt der Inhalt? Titel oder Kürzel sollte im HTML vorkommen.
        title_hit = str(row["Titel"])[:40].lower() in body.lower()
        abk = row["Abkuerzung"]
        abk_hit = pd.notna(abk) and str(abk).strip() != "" and str(abk).lower() in body.lower()
        if title_hit or abk_hit:
            _log(OK, f"Stichprobe SR {row['SR_Nummer']} ({abk if pd.notna(abk) else '-'}): "
                     f"Datei abrufbar und passt zum Gesetz")
        else:
            _log(FAIL, f"Stichprobe SR {row['SR_Nummer']}: Datei abrufbar, aber Titel/Kürzel "
                       f"nicht im Inhalt -> fileUrl gehört evtl. zu anderem Gesetz: {url}")


#--------------------------------------------------------------------------
# Lasse alle Checks laufen: API, Abfrage, Stichprobe
# -------------------------------------------------------------------------
def run_checks(query_string, query_fn, store="F", sample_size=5):
    """
    Prüft, ob der Fedlex-SPARQL-Endpoint läuft und ob die Abfrage plausible,
    korrekte Ergebnisse liefert (Vollständigkeit, Duplikate, Stichproben).

    Verwendung:
        from check_fedlex import run_checks
        run_checks(query_string, query_fn=query)      # query = deine Funktion
    """
    print(f"=== Fedlex-Check {date.today()} ===")
    if not check_api_alive():
        print("\nAbbruch: API nicht erreichbar.")
        return False

    try:
        # numeric=False, falls deine Funktion den Parameter hat (siehe Hinweis)
        try:
            df = query_fn(query_string, store=store, numeric=False)
        except TypeError:
            df = query_fn(query_string, store=store)
            _log(WARN, "query() wandelt Spalten in Zahlen um: SR-Nummern wie '944.0' "
                       "können verfälscht werden (siehe Hinweis).")
    except Exception as e:  # noqa: BLE001
        _log(FAIL, f"Abfrage warf Fehler: {e}")
        return False

    check_query_result(df, sample_size=sample_size)

    n_fail = _results.count(FAIL)
    n_warn = _results.count(WARN)
    print(f"\nErgebnis: {n_fail} FAIL, {n_warn} WARN")
    return n_fail == 0


#---------------------------------------------------------------------------
# Safe filename function to make names suitable for files (no spaces/special chars)
#---------------------------------------------------------------------------
def _safe(name: str) -> str:
    """Dateinamen-tauglich machen (keine Leerzeichen/Sonderzeichen)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")

#---------------------------------------------------------------------------
# Download HTML files from Fedlex Filestore based on DataFrame with fileUrl
#---------------------------------------------------------------------------
def download_html(df, out_dir=HTML_DATA_DIR, retries=3, pause=0.5, overwrite=False):
    """
    Lädt für jede Zeile mit fileUrl die HTML-Datei und speichert sie als
    <SR-Nummer>_<Kürzel>.html. Gibt einen DataFrame mit dem Status pro Datei
    zurück und schreibt ihn zusätzlich als _download_log.csv in den Zielordner.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"Accept": "text/html,application/xhtml+xml"})

    log = []
    rows = df.dropna(subset=["fileUrl"]).drop_duplicates(subset=["SR_Nummer", "fileUrl"])

    for _, row in rows.iterrows():
        sr = str(row["SR_Nummer"])
        abk = row.get("Abkuerzung")
        abk = "" if pd.isna(abk) else str(abk)
        path = out / f"{_safe(sr)}{'_' + _safe(abk) if abk else ''}.html"
        url = row["fileUrl"]

        if path.exists() and not overwrite:
            log.append({"SR_Nummer": sr, "url": url, "file": str(path),
                        "status": "skipped (exists)", "bytes": path.stat().st_size})
            continue

        status, size = "error", 0
        for attempt in range(1, retries + 1):
            try:
                r = session.get(url, timeout=60)
                if r.status_code == 200 and r.content:
                    path.write_bytes(r.content)  # Bytes speichern, Encoding bleibt unverändert
                    status, size = "ok", len(r.content)
                    break
                status = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                status = f"error: {e}"
            time.sleep(2 * attempt)

        log.append({"SR_Nummer": sr, "url": url, "file": str(path) if status == "ok" else None,
                    "status": status, "bytes": size})
        time.sleep(pause)  # Server schonen

    log_df = pd.DataFrame(log)
    log_df.to_csv(out / "_download_log.csv", index=False)
    n_ok = log_df["status"].isin(["ok", "skipped (exists)"]).sum()
    print(f"{n_ok}/{len(log_df)} Dateien vorhanden in {out.resolve()}")
    failed = log_df[~log_df["status"].isin(["ok", "skipped (exists)"])]
    if len(failed):
        print("Fehlgeschlagen:\n", failed[["SR_Nummer", "status", "url"]].to_string(index=False))
    return log_df

