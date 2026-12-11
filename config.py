
from pathlib import Path

# --------------------------------------------------------------------- #
# Konfigurationsdatei für das Projekt "Mietrecht Konsumentenschutz Agent"
# --------------------------------------------------------------------- #

# Pfad zu den HTML-Dateien, die von Fedlex heruntergeladen wurden
HTML_DATA_DIR = Path("data/fedlex_html")

# Qdrant-Konfiguration
QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"

# Embedding-Modell für die Vektorisierung
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"  # 1024 Dimensionen, stark für Deutsch
LOCAL_FASTEMBED_CACHE_DIR = "./meine_fastembed_modelle"

# Ollama-Konfiguration für LLM-Modelle
OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b-mlx"
GENERATOR_MODEL = "qwen3.5:9b-mlx"
EVALUATOR_MODEL = "qwen3.5:9b-mlx"  # Abgleich gegen Goldstandard (ground_truth) + Quellen
JUDGE_MODEL = "qwen3.5:9b-mlx" # Vieleicht ein anderes Modell um Bias zu vermeiden, z.B. ein kleineres Modell, das nicht auf juristischen Texten trainiert wurde.


# Auswahl der Betriebsmodi für den Agenten
MODE_STRICT = "Strikte Rechtsauskunft (nur Quellen)"
MODE_DRAFTING = "Brief / Checkliste / Schreiben (praxisnah mit Gesetzesbezug)"

# Evaluations- und Testdatensätze
DATASET_PATH_GOLD = Path("eval_gold.json")
RESULTS_PATH_GOLD = Path("eval_results_gold.json")
DATASET_PATH = Path("eval_dataset.json")
RESULTS_PATH = Path("eval_results.json")
NUM_ARTICLES = 10


# Volltextsuche (FTS) Konfiguration
FTS_DB_PATH = Path("data/fedlex_fts/fedlex_fts.sqlite")

# MCP-Konfiguration

