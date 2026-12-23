import subprocess
import sys
import time
import urllib.error
import urllib.request

API_HOST = "127.0.0.1"
API_PORT = 8000
HEALTH_URL = f"http://{API_HOST}:{API_PORT}/docs"  # Alternativ z. B. "/health", falls vorhanden
STREAMLIT_APP = "frontend/app.py"  # <-- Pfad zu deiner Streamlit-Datei anpassen!
MAX_WAIT_SECONDS = 30

def wait_for_api(url: str, process: subprocess.Popen, timeout: int) -> bool:
    """Wartet, bis die API unter `url` erreichbar ist oder der Prozess abstürzt."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        # Prüfen, ob Uvicorn unerwartet abgestürzt ist
        if process.poll() is not None:
            print("\n❌ Fehler: Der API-Server wurde unerwartet beendet.")
            return False

        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status < 500:
                    return True
        except (urllib.error.URLError, ConnectionResetError):
            elapsed = int(time.time() - start_time)
            print(f"\r⏳ Warte auf API-Server... ({elapsed}s / {timeout}s)", end="", flush=True)
            time.sleep(0.5)

    print(f"\n❌ Timeout: API-Server antwortete nicht innerhalb von {timeout} Sekunden.")
    return False


def main():
    print("🚀 [1/4] Starte Uvicorn API-Server im Hintergrund...")
    backend = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "backend.api_server:app",
            "--host", API_HOST,
            "--port", str(API_PORT),
        ]
    )

    try:
        print(f"🔍 [2/4] Prüfe Erreichbarkeit unter {HEALTH_URL} ...")
        if not wait_for_api(HEALTH_URL, backend, MAX_WAIT_SECONDS):
            return

        print(f"\n✅ [3/4] API-Server ist bereit! Starte jetzt Streamlit ({STREAMLIT_APP})...\n")
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", STREAMLIT_APP]
        )

    except KeyboardInterrupt:
        print("\n🛑 Abbruch durch Benutzer (Ctrl+C) erkannt.")

    finally:
        print("🧹 [4/4] Beende API-Server und räume Prozesse auf...")
        if backend.poll() is None:
            backend.terminate()
            try:
                backend.wait(timeout=5)
            except subprocess.TimeoutExpired:
                backend.kill()
        print("👋 Alle Dienste wurden sauber beendet.")


if __name__ == "__main__":
    main()
