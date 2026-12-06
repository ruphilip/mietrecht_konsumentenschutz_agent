from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from tqdm import tqdm

QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"  # 1024 Dimensionen, stark für Deutsch
GENERATOR_MODEL = "qwen3.5:9b-mlx"
EVALUATOR_MODEL = "qwen3.5:9b-mlx"  # Abgleich gegen Goldstandard (ground_truth) + Quellen
OLLAMA_HOST = "http://localhost:11434"
FASTEMBED_CACHE_DIR = "./meine_fastembed_modelle"

DATASET_PATH = Path("eval_gold.json")
RESULTS_PATH = Path("eval_results_gold.json")


class GoldComparisonVerdict(BaseModel):
    groundedness_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Anteil der Aussagen in der Modellantwort, der durch die Quellen gedeckt ist "
            "und nicht im Widerspruch zum Goldstandard (ground_truth) steht (0.0 bis 1.0)."
        ),
    )
    answer_relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Wie gut und vollständig die Modellantwort die Frage im Vergleich zum "
            "Goldstandard (ground_truth) beantwortet (0.0 bis 1.0)."
        ),
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description=(
            "Konkrete Aussagen in der Antwort, die nicht durch die Quellen belegt sind "
            "oder vom Goldstandard (ground_truth) abweichen."
        ),
    )
    reasoning: str = Field(
        description="Kurze, präzise Begründung auf Deutsch im Abgleich mit ground_truth und Quellen."
    )


def _article_key(item: dict[str, Any]) -> tuple[str, str]:
    sr = str(item.get("sr_nummer", "")).strip()
    art = " ".join(str(item.get("artikel_nummer", "")).strip().lower().split())
    return (sr, art)


def _dedupe_preserve_order(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _ollama_chat_no_think(
    ollama: OllamaClient,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None = None,
    temperature: float = 0.0,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "options": {"temperature": temperature, "num_ctx": 8192},
    }
    if schema is not None:
        kwargs["format"] = schema

    try:
        resp = ollama.chat(**kwargs, think=False)
    except TypeError:
        resp = ollama.chat(**kwargs)

    msg = getattr(resp, "message", None)
    raw = getattr(msg, "content", "") if msg is not None else ""
    return _strip_think_tags(raw)


def retrieve(
    qdrant: QdrantClient,
    embedder: TextEmbedding,
    question: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    prefix = "query: " if "e5" in EMBEDDING_MODEL.lower() else ""
    q_vec = next(iter(embedder.embed([f"{prefix}{question}"]))).tolist()
    res = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k)
    return [pt.payload or {} for pt in res.points]


def compute_average_precision(
    retrieved_unique_pairs: list[tuple[str, str]],
    expected_set: set[tuple[str, str]],
) -> float:
    """Berechnet Average Precision (AP@k) für eine einzelne Query."""
    if not expected_set:
        return 1.0 if not retrieved_unique_pairs else 0.0

    hits = 0
    precision_sum = 0.0

    for rank, pair in enumerate(retrieved_unique_pairs, start=1):
        if pair in expected_set:
            hits += 1
            precision_at_k = hits / rank
            precision_sum += precision_at_k

    return precision_sum / len(expected_set)


def compute_retrieval_metrics(
    retrieved: list[dict[str, Any]],
    expected: list[dict[str, str]],
) -> dict[str, float]:
    expected_set = {_article_key(e) for e in expected if _article_key(e)[1]}
    retrieved_pairs = _dedupe_preserve_order([_article_key(r) for r in retrieved])

    if not expected_set:
        return {"recall": 1.0, "mrr": 1.0, "map": 1.0}

    hits = sum(1 for pair in expected_set if pair in retrieved_pairs)
    recall = hits / len(expected_set)

    mrr = 0.0
    for rank, pair in enumerate(retrieved_pairs, start=1):
        if pair in expected_set:
            mrr = 1.0 / rank
            break

    ap = compute_average_precision(retrieved_pairs, expected_set)

    return {
        "recall": round(recall, 4),
        "mrr": round(mrr, 4),
        "map": round(ap, 4),
    }


def generate_answer(ollama: OllamaClient, question: str, contexts: list[dict[str, Any]]) -> str:
    context_text = "\n\n---\n\n".join(
        f"[{c.get('kurztitel')} SR {c.get('sr_nummer')} {c.get('artikel_nummer')}]\n{c.get('text', '')}"
        for c in contexts
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Beantworte Fragen ausschliesslich anhand der bereitgestellten Quellen. "
                "Zitiere Artikel und SR-Nummer. Wenn die Quellen keine ausreichende Antwort liefern, "
                "sage das klar. Erfinde nichts hinzu."
            ),
        },
        {
            "role": "user",
            "content": f"Quellen:\n{context_text}\n\nFrage: {question}\n/no_think",
        },
    ]
    return _ollama_chat_no_think(
        ollama=ollama,
        model=GENERATOR_MODEL,
        messages=messages,
        temperature=0.0,
    )


def evaluate_against_gold(
    ollama: OllamaClient,
    question: str,
    contexts: list[dict[str, Any]],
    answer: str,
    ground_truth: str,
    expected_articles: list[dict[str, str]],
) -> GoldComparisonVerdict:
    context_text = "\n\n---\n\n".join(
        f"[SR {c.get('sr_nummer', '')} {c.get('artikel_nummer', '')}]\n{c.get('text', '')}"
        for c in contexts
    )
    expected_refs_str = ", ".join(
        f"SR {e.get('sr_nummer', '')} {e.get('artikel_nummer', '')}".strip()
        for e in expected_articles
    ) or "Keine"

    prompt = f"""Vergleiche die Modellantwort direkt mit dem Goldstandard (ground_truth) und den abgerufenen Quellen.
Der Goldstandard (ground_truth) ist die verbindliche Soll-Antwort.

Regeln:
1. Prüfe, ob die Modellantwort inhaltlich und rechtlich mit dem Goldstandard (ground_truth) übereinstimmt und durch die Quellen belegt ist.
2. Jede Abweichung vom Goldstandard oder unbelegte Behauptung gehört in 'unsupported_claims' und senkt 'groundedness_score'.
3. 'answer_relevance_score' misst, wie vollständig und treffend die Modellantwort die Frage im Sinne des Goldstandards beantwortet (1.0 = deckt die Kernaussagen des Goldstandards vollständig ab).
4. Wenn der Goldstandard festhält, dass keine ausreichende Grundlage vorliegt, und die Modellantwort dies ebenfalls korrekt feststellt, sind beide Scores 1.0.

Frage:
{question}

Erwartete Artikel (Gold):
{expected_refs_str}

Goldstandard (ground_truth):
{ground_truth}

Abgerufener Kontext:
{context_text}

Modellantwort:
{answer}
/no_think"""

    raw = _ollama_chat_no_think(
        ollama=ollama,
        model=EVALUATOR_MODEL,
        messages=[{"role": "user", "content": prompt}],
        schema=GoldComparisonVerdict.model_json_schema(),
        temperature=0.0,
    )
    return GoldComparisonVerdict.model_validate_json(raw)


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = RESULTS_PATH,
    top_k: int = 5,
) -> None:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    qdrant = QdrantClient(path=str(QDRANT_PATH))
    embedder = TextEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_dir=FASTEMBED_CACHE_DIR,
        local_files_only=True,
    )
    ollama = OllamaClient(host=OLLAMA_HOST)

    results: list[dict[str, Any]] = []
    total = len(dataset)

    for idx, item in tqdm(enumerate(dataset, start=1), total=total, desc="Evaluating"):
        q_type = item.get("question_type", "unknown")
        expected = item.get("expected_articles", [])

        contexts = retrieve(qdrant, embedder, item["question"], top_k=top_k)
        ret_metrics = compute_retrieval_metrics(contexts, expected)
        answer = generate_answer(ollama, item["question"], contexts)
        verdict = evaluate_against_gold(
            ollama=ollama,
            question=item["question"],
            contexts=contexts,
            answer=answer,
            ground_truth=item.get("ground_truth", ""),
            expected_articles=expected,
        )

        row = {
            "id": item["id"],
            "question_type": q_type,
            "has_expected_articles": bool(expected),
            "recall": ret_metrics["recall"],
            "mrr": ret_metrics["mrr"],
            "map": ret_metrics["map"],
            "groundedness": verdict.groundedness_score,
            "relevance": verdict.answer_relevance_score,
            "unsupported_claims": verdict.unsupported_claims,
            "reasoning": verdict.reasoning,
            "answer": answer,
        }
        results.append(row)
        print(
            f"[{idx}/{total} | {row['id']} ({q_type})] "
            f"Recall={row['recall']:.3f} | MRR={row['mrr']:.3f} | MAP={row['map']:.3f} | "
            f"Groundedness={row['groundedness']:.3f} | Relevance={row['relevance']:.3f}"
        )
        if row["unsupported_claims"]:
            print(f"   -> Abweichungen / Nicht belegt: {row['unsupported_claims']}")

    n = len(results)
    if n:
        in_scope = [r for r in results if r["has_expected_articles"]]
        n_in = len(in_scope)

        print("\n=== Gesamtdurchschnitt ===")
        if n_in:
            print(f"In-Scope Context Recall ({n_in}) : {sum(r['recall'] for r in in_scope) / n_in:.3f}")
            print(f"In-Scope MRR            ({n_in}) : {sum(r['mrr'] for r in in_scope) / n_in:.3f}")
            print(f"In-Scope MAP            ({n_in}) : {sum(r['map'] for r in in_scope) / n_in:.3f}")
        print(f"Avg Groundedness        ({n})    : {sum(r['groundedness'] for r in results) / n:.3f}")
        print(f"Avg Relevance           ({n})    : {sum(r['relevance'] for r in results) / n:.3f}")

        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            by_type[r["question_type"]].append(r)

        print("\n=== Nach Fragetyp ===")
        for q_type, group in by_type.items():
            m = len(group)
            print(
                f"- {q_type} ({m}): "
                f"Recall={sum(r['recall'] for r in group) / m:.3f} | "
                f"MRR={sum(r['mrr'] for r in group) / m:.3f} | "
                f"MAP={sum(r['map'] for r in group) / m:.3f} | "
                f"Groundedness={sum(r['groundedness'] for r in group) / m:.3f} | "
                f"Relevance={sum(r['relevance'] for r in group) / m:.3f}"
            )

    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nErgebnisse gespeichert unter '{output_path}'.")


if __name__ == "__main__":
    run_evaluation()