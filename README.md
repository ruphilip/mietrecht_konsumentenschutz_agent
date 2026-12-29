# Tenancy & Consumer Protection Agent (Mietrecht & Konsumentenschutz Agent)

A **100% local RAG (Retrieval-Augmented Generation) system** for Swiss federal laws in the areas of tenancy law and consumer protection. This project was developed as part of the **CAS ADML 26.3** (CAS in LLM) and enables privacy-friendly, source-grounded legal information as well as the drafting of practical sample letters directly on your local machine.

---

## 🎯 Project Goal

Swiss legal texts are often difficult for laypeople to find and interpret. At the same time, standard LLMs tend to hallucinate article numbers, and sensitive legal questions should not be sent to the cloud for data privacy reasons.

This project addresses these challenges through:
* **Source Grounding (Groundedness):** Answers are based exclusively on the retrieved legal articles, including exact SR and article citations.
* **100% Locality:** Embeddings, the vector database, and the language model all run locally—no data is ever sent to external cloud APIs.
* **Two Operating Modes:**
  1. **Strict Legal Information (`Strikte Rechtsauskunft`):** Answers questions strictly based on the retrieved sources and clearly declines if no sufficient legal basis is found.
  2. **Letter / Checklist / Draft (`Brief / Checkliste / Schreiben`):** Creates practical sample letters and checklists backed by direct legal references.

---

## 📚 Data Basis & Sources

The legal texts are fetched automatically via the official **Fedlex SPARQL Endpoint** (`https://fedlex.data.admin.ch/sparqlendpoint`), downloaded as HTML, parsed, and ingested into a local vector database (**Qdrant**) as well as an optional full-text search index (**SQLite FTS**).

Currently, the following **11 Swiss federal laws** are integrated:

| SR Number | Abbreviation | Description (Area) |
| :--- | :--- | :--- |
| `210` | **ZGB** | Swiss Civil Code |
| `220` | **OR** | Code of Obligations (incl. Tenancy Law) |
| `221.112.944` | **PrHG** | Product Liability Act |
| `221.213.11` | **VMWG** | Ordinance on the Rental and Lease of Residential and Commercial Premises |
| `221.214.1` | **KKG** | Consumer Credit Act |
| `241` | **UWG** | Federal Act against Unfair Competition |
| `281.1` | **SchKG** | Federal Act on Debt Enforcement and Bankruptcy |
| `822.11` | **ArG** | Labour Act |
| `942.211` | **PBV** | Price Indication Ordinance |
| `944.0` | **KIG** | Consumer Information Act |
| `944.3` | **PRG** | Package Travel Act |

### Evaluation Datasets
* **Synthetic Dataset:** Automatically generated factual questions, everyday scenarios (without explicitly mentioning article numbers in the prompt), and negative tests (out-of-scope questions).
* **Gold Standard Dataset:** Based on curated legal exam questions from the [LEXam Benchmark](https://huggingface.co/datasets/LEXam-Benchmark/LEXam).

---

## 🛠️ Tech Stack & Architecture

* **Vector Database:** [Qdrant](https://qdrant.tech/) (local mode under `data/qdrant_local`)
* **Embeddings:** `intfloat/multilingual-e5-large` (1024 dimensions, via `fastembed`)
* **Local LLM:** `qwen3.5:9b-mlx` via [Ollama](https://ollama.com/)
* **Backend:** FastAPI (`uvicorn`)
* **Frontend:** Streamlit (`frontend/app.py`)
* **Full-Text Search (optional):** SQLite FTS (`data/fedlex_fts/fedlex_fts.sqlite`)

---

## ⚙️ Prerequisites & Installation

### 1. System Requirements
* **Python 3.10+**
* **[Ollama](https://ollama.com/)** must be installed and running locally at `http://localhost:11434`.

Pull the configured model via Ollama:
```bash
ollama pull qwen3.5:9b-mlx
```
*(Note: If you use a different model or are not running on Apple Silicon hardware for MLX, you can change the model name in `config.py`.)*

### 2. Clone the Repository
```bash
git clone <your-repo-url>
cd <your-project-folder>
```

### 3. Install Dependencies (`uv` or `pip`)

#### Option A: With `uv` (recommended)
If `uv` is installed:
```bash
uv venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate   # Windows

uv pip install -r requirements.txt
```
*(Alternatively, if a `pyproject.toml` is present: `uv sync`)*

#### Option B: With `pip`
```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate   # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Fetch Fedlex Data & Build the Vector Database
Run the ingestion pipeline to download the latest HTML versions of the 11 federal laws from Fedlex via SPARQL and index them in Qdrant:
```bash
python run_ingest.py
```

### 2. Start the Application (Backend + Frontend)
Running `main.py` starts both the **FastAPI server** (`http://127.0.0.1:8000`) and the **Streamlit web app** together, and cleanly shuts down both services on exit (`Ctrl+C`):
```bash
python main.py
```
The API documentation (Swagger UI) is available at `http://127.0.0.1:8000/docs`.

---

## 📊 RAG System Evaluation

Retrieval and generation quality can be evaluated in two stages using `run_eval.py`:

```bash
# 1. Generate synthetic test dataset (e.g., 10 articles, 2 questions each)
python run_eval.py --gen-dataset -ma 10 -qpa 2 -se 42

# 2. Run evaluation on the synthetic dataset
python run_eval.py --eval-synthetic

# 3. Run evaluation against the Gold Standard (LEXam)
python run_eval.py --eval-gold
```

### Measured Metrics
* **Retrieval:** Exact/Base Article Hit Rate, Context Recall, MRR (Mean Reciprocal Rank), MAP@k (Mean Average Precision)
* **Generation (LLM-as-a-Judge with Pydantic Schema):**
  * `groundedness_score` (0.0 – 1.0): Proportion of statements fully supported by the retrieved sources.
  * `answer_relevance_score` (0.0 – 1.0): How completely and accurately the question is answered compared to the reference answer.
  * `unsupported_claims`: Explicit list of unsupported statements or incorrect citations.

Evaluation results are saved as JSON files under `eval/result_data/`.

---

## 📁 Project Structure

```text
.
├── config.py                     # Central configuration (paths, SR numbers, models, modes)
├── main.py                       # Starts FastAPI backend & Streamlit frontend
├── run_ingest.py                 # Downloads Fedlex HTMLs via SPARQL & populates Qdrant
├── run_eval.py                   # CLI for dataset generation & RAG evaluation
├── ingest/
│   ├── fedlex.py                 # SPARQL queries, validation checks & HTML downloader
│   └── parse.py                  # HTML parsing & ingestion into Qdrant
├── eval/
│   ├── generate_eval_dataset.py  # Generates synthetic eval dataset + negative tests
│   ├── eval_rag_v2.py            # Evaluation on synthetic dataset
│   ├── eval_gold_v2.py           # Evaluation against Gold Standard (LEXam)
│   ├── eval_data/                # Test datasets (JSON)
│   └── result_data/              # Evaluation results (JSON)
├── backend/
│   └── api_server.py             # FastAPI server
└── frontend/
    └── app.py                    # Streamlit user interface
```

---

## ⚠️ Disclaimer
This system is a technical prototype developed as part of a continuing education project (**CAS ADML 26.3**) and does **not** constitute binding legal advice.