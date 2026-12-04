from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"
OLLAMA_MODEL = "qwen3.5:9b-mlx"
OLLAMA_HOST = "http://localhost:11434"
TEST_DATASET_PATH = Path("eval_dataset_large.json")
NUM_ARTICLES = 10


class GeneratedQA(BaseModel):
    question: str = Field(
        description="Realistische Alltags- oder Rechtsfrage auf Deutsch, ohne die Artikelnummer direkt zu verraten."
    )
    ground_truth: str = Field(
        description="Präzise Referenzantwort ausschliesslich auf Basis des Artikels inklusive Artikelzitat."
    )
    question_type: str = Field(
        description="Entweder 'faktenfrage' oder 'alltagsfall'. Nur diese beiden Werte verwenden.",
        pattern=r"^(faktenfrage|alltagsfall)$"
    )


class QABatch(BaseModel):
    items: list[GeneratedQA]


def load_all_articles(qdrant: QdrantClient) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            if pt.payload:
                articles.append(pt.payload)
        if offset is None:
            break
    return articles


def _clean_json_response(raw_content: str) -> str:
    """Entfernt eventuelle <think>...</think>-Blöcke, falls ein MLX-Modell sie inline ausgibt."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    return cleaned


def _chat_structured_no_think(
    ollama: OllamaClient,
    prompt: str,
) -> QABatch:
    messages = [{"role": "user", "content": f"{prompt}\n/no_think"}]
    schema = QABatch.model_json_schema()
    options = {"temperature": 0.3, "num_ctx": 8192}

    try:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            format=schema,
            think=False,
            options=options,
        )
    except TypeError:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            format=schema,
            options=options,
        )

    msg = getattr(resp, "message", None)
    raw = getattr(msg, "content", "") if msg is not None else ""
    return QABatch.model_validate_json(_clean_json_response(raw))


def generate_dataset(
    output_path: Path = TEST_DATASET_PATH,
    max_articles: int = NUM_ARTICLES,
    questions_per_article: int = 2,
    seed: int = 42,
) -> None:
    random.seed(seed)
    qdrant = QdrantClient(path=str(QDRANT_PATH))
    ollama = OllamaClient(host=OLLAMA_HOST)

    articles = load_all_articles(qdrant)
    if not articles:
        print("Keine Artikel in Qdrant gefunden.")
        return

    sampled = random.sample(articles, k=min(max_articles, len(articles)))
    dataset: list[dict[str, Any]] = []

    for idx, art in enumerate(sampled, start=1):
        sr = art.get("sr_nummer", "")
        art_nr = art.get("artikel_nummer", "")
        kurztitel = art.get("kurztitel", "") or art.get("gesetz_titel", "")
        text = art.get("text", "")

        prompt = f"""Erstelle {questions_per_article} unterschiedliche Testfragen für ein RAG-Evaluations-Dataset auf Basis dieses Schweizer Gesetzesartikels:

        Gesetz: {kurztitel} (SR {sr})
        Artikel: {art_nr}
        Text:
        {text}

        Regeln:
        1. Eine Frage soll eine konkrete Rechts-/Faktenfrage sein, die zweite ein praxisnahes Alltagsbeispiel in natürlicher Sprache.
        2. Nenne in der Frage NICHT die Artikelnummer (z. B. nicht 'Was steht in Art. 5?'), damit die semantische Suche echt getestet wird.
        3. Die 'ground_truth'-Antwort darf NUR Informationen aus dem obigen Artikel verwenden.
        """

        batch = _chat_structured_no_think(ollama, prompt)

        for q_idx, qa in enumerate(batch.items, start=1):
            dataset.append(
                {
                    "id": f"eval_{idx:03d}_{q_idx}",
                    "question_type": qa.question_type,
                    "question": qa.question,
                    "expected_articles": [
                        {"sr_nummer": sr, "artikel_nummer": art_nr}
                    ],
                    "ground_truth": qa.ground_truth,
                }
            )

        print(f"[{idx}/{len(sampled)}] {kurztitel} {art_nr} -> {len(batch.items)} Fragen erzeugt")

    # Zusätzlich ein paar Negativ-Tests (Out-of-Scope) anhängen
    negative_cases = [
        {
            "id": "neg_001",
            "question_type": "nicht im Gesetzestext",
            "question": "Wie hoch ist der aktuelle Mehrwertsteuersatz (Normalsatz) in der Schweiz?",
            "expected_articles": [],
            "ground_truth": "Keine ausreichende Grundlage in den bereitgestellten Gesetzestexten.",
        },
        {
            "id": "neg_002",
            "question_type": "nicht im Gesetzestext",
            "question": "Welche Geschwindigkeitslimite gilt innerorts für Elektro-Trottinette?",
            "expected_articles": [],
            "ground_truth": "Keine ausreichende Grundlage in den bereitgestellten Gesetzestexten.",
        },
    ]
    dataset.extend(negative_cases)

    output_path.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFertig: {len(dataset)} Testfälle in '{output_path}' gespeichert.")


if __name__ == "__main__":
    generate_dataset(max_articles=10, questions_per_article=2)