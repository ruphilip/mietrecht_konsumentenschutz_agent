from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
GENERATOR_MODEL = "qwen3.8:27b-mlx"
JUDGE_MODEL = "qwen3.8:27b-mlx"  # Alternativ ein anderes Modell für weniger Self-Bias
OLLAMA_HOST = "http://localhost:11434"


class JudgeVerdict(BaseModel):
    groundedness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Anteil der Aussagen in der Antwort, die direkt durch die Quellen belegt sind (0.0 bis 1.0).",
    )
    answer_relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Wie gut und vollständig die Antwort die gestellte Frage beantwortet (0.0 bis 1.0).",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Liste konkreter Behauptungen in der Antwort, die NICHT in den Quellen stehen.",
    )
    reasoning: str = Field(description="Kurze Begründung auf Deutsch.")


class ClaimFaithfulness(BaseModel):
    claim: str = Field(description="Einzelne atomare Tatsachenbehauptung oder Rechtsangabe aus der Antwort.")
    faithful: bool = Field(
        description="True, wenn die Aussage direkt und ohne Spekulation aus dem Kontext belegt ist; sonst False."
    )
    reason: str = Field(description="Kurze Begründung auf Deutsch.")


class FaithfulnessVerdict(BaseModel):
    claims: list[ClaimFaithfulness] = Field(
        default_factory=list,
        description="Alle atomaren Behauptungen aus der Antwort und deren Prüfung gegen den Kontext.",
    )
    summary: str = Field(description="Kurze Zusammenfassung zur Faithfulness auf Deutsch.")

    @property
    def score(self) -> float:
        if not self.claims:
            return 1.0
        faithful_count = sum(1 for c in self.claims if c.faithful)
        return round(faithful_count / len(self.claims), 4)

    @property
    def unfaithful_claims(self) -> list[str]:
        return [c.claim for c in self.claims if not c.faithful]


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


def _format_contexts_with_meta(contexts: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(
        f"[{c.get('kurztitel')} SR {c.get('sr_nummer')} {c.get('artikel_nummer')}]\n{c.get('text', '')}"
        for c in contexts
    )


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
    expected_set = {_article_key(e) for e in expected}
    retrieved_pairs = _dedupe_preserve_order([_article_key(r) for r in retrieved])

    if not expected_set:
        no_hits = 1.0 if not retrieved_pairs else 0.0
        return {"recall": no_hits, "mrr": no_hits, "map": no_hits}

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
    context_text = _format_contexts_with_meta(contexts)
    messages = [
        {
            "role": "system",
            "content": (
                "Beantworte Fragen ausschliesslich anhand der bereitgestellten Quellen. "
                "Zitiere Artikel und SR-Nummer. Erfinde nichts hinzu."
            ),
        },
        {
            "role": "user",
            "content": f"Quellen:\n{context_text}\n\nFrage: {question}",
        },
    ]
    resp = ollama.chat(model=GENERATOR_MODEL, messages=messages)
    msg = getattr(resp, "message", None)
    return getattr(msg, "content", "") if msg is not None else ""


def judge_groundedness(
    ollama: OllamaClient,
    question: str,
    contexts: list[dict[str, Any]],
    answer: str,
    ground_truth: str,
) -> JudgeVerdict:
    context_text = "\n\n---\n\n".join(c.get("text", "") for c in contexts)
    prompt = f"""Bewerte die folgende RAG-Antwort streng nach Groundedness (Faktentreue) und Relevanz.

Regeln für Groundedness:
- Prüfe JEDE einzelne Tatsachenbehauptung und Gesetzesangabe in der Antwort.
- Wenn eine Aussage nicht explizit aus dem Kontext folgt, trage sie unter 'unsupported_claims' ein und senke den Score.
- Ein Score von 1.0 bedeutet: 100 % der Aussagen sind durch den Kontext gedeckt.

Frage:
{question}

Referenzantwort (zur Orientierung):
{ground_truth}

Abgerufener Kontext:
{context_text}

Zu bewertende Modellantwort:
{answer}
"""
    resp = ollama.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=JudgeVerdict.model_json_schema(),
        options={"temperature": 0.0},
    )
    msg = getattr(resp, "message", None)
    raw_content = getattr(msg, "content", "") if msg is not None else ""
    return JudgeVerdict.model_validate_json(raw_content)


def judge_faithfulness(
    ollama: OllamaClient,
    contexts: list[dict[str, Any]],
    answer: str,
) -> FaithfulnessVerdict:
    """Zerlegt die Antwort in einzelne Claims und prüft jeden Claim strikt gegen den Kontext."""
    context_text = _format_contexts_with_meta(contexts)
    prompt = f"""Prüfe die Faithfulness (strikte Quellentreue) der Modellantwort ausschliesslich anhand des bereitgestellten Kontexts.

Vorgehen:
1. Zerlege die Modellantwort in einzelne, überprüfbare Aussagen ('claims'), inklusive genannter SR-Nummern, Artikelnummern, Fristen, Ausnahmen und Rechtsfolgen.
2. Setze 'faithful = true' NUR, wenn die Aussage direkt durch den Kontext belegt ist (oder eine unmittelbare, logisch zwingende Folgerung daraus darstellt).
3. Setze 'faithful = false', wenn die Aussage im Kontext nicht erwähnt wird, widersprüchlich ist, Vorwissen der Welt verwendet oder eine nicht belegte SR-/Artikelnummer nennt.
4. Nutze KEIN eigenes Rechts- oder Weltwissen ausserhalb des Kontexts.

Kontext:
{context_text}

Modellantwort:
{answer}
"""
    resp = ollama.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=FaithfulnessVerdict.model_json_schema(),
        options={"temperature": 0.0},
    )
    msg = getattr(resp, "message", None)
    raw_content = getattr(msg, "content", "") if msg is not None else ""
    return FaithfulnessVerdict.model_validate_json(raw_content)


def run_evaluation(
    dataset_path: Path = Path("eval_dataset.json"),
    output_path: Path = Path("eval_results.json"),
    top_k: int = 5,
) -> None:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    qdrant = QdrantClient(path=str(QDRANT_PATH))
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    ollama = OllamaClient(host=OLLAMA_HOST)

    results: list[dict[str, Any]] = []
    for item in dataset:
        contexts = retrieve(qdrant, embedder, item["question"], top_k=top_k)
        ret_metrics = compute_retrieval_metrics(contexts, item.get("expected_articles", []))
        answer = generate_answer(ollama, item["question"], contexts)
        verdict = judge_groundedness(
            ollama=ollama,
            question=item["question"],
            contexts=contexts,
            answer=answer,
            ground_truth=item.get("ground_truth", ""),
        )
        faith_verdict = judge_faithfulness(
            ollama=ollama,
            contexts=contexts,
            answer=answer,
        )

        row = {
            "id": item["id"],
            "recall": ret_metrics["recall"],
            "mrr": ret_metrics["mrr"],
            "map": ret_metrics["map"],
            "groundedness": verdict.groundedness_score,
            "faithfulness": faith_verdict.score,
            "relevance": verdict.answer_relevance_score,
            "unsupported_claims": verdict.unsupported_claims,
            "unfaithful_claims": faith_verdict.unfaithful_claims,
            "claims_detail": [c.model_dump() for c in faith_verdict.claims],
            "reasoning": verdict.reasoning,
            "faithfulness_summary": faith_verdict.summary,
        }
        results.append(row)
        print(
            f"[{row['id']}] Recall={row['recall']:.3f} | MRR={row['mrr']:.3f} | "
            f"MAP={row['map']:.3f} | Groundedness={row['groundedness']:.3f} | "
            f"Faithfulness={row['faithfulness']:.3f} | Relevance={row['relevance']:.3f}"
        )
        if row["unfaithful_claims"]:
            print(f"   -> Nicht quellengetreu (Faithfulness): {row['unfaithful_claims']}")

    n = len(results)
    if n:
        print("\n=== Gesamtdurchschnitt ===")
        print(f"Avg Context Recall : {sum(r['recall'] for r in results) / n:.3f}")
        print(f"Avg MRR            : {sum(r['mrr'] for r in results) / n:.3f}")
        print(f"Avg MAP            : {sum(r['map'] for r in results) / n:.3f}")
        print(f"Avg Groundedness   : {sum(r['groundedness'] for r in results) / n:.3f}")
        print(f"Avg Faithfulness   : {sum(r['faithfulness'] for r in results) / n:.3f}")
        print(f"Avg Relevance      : {sum(r['relevance'] for r in results) / n:.3f}")

    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    run_evaluation()