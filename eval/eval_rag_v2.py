from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from tqdm import tqdm

from config import (
    COLLECTION_NAME,
    DATASET_PATH,
    EMBEDDING_MODEL,
    GENERATOR_MODEL,
    JUDGE_MODEL,
    OLLAMA_HOST,
    QDRANT_PATH,
    RESULTS_PATH,
)

JUDGE_SCHEMA: dict[str, Any] = {}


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


JUDGE_SCHEMA = JudgeVerdict.model_json_schema()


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


def _format_contexts(contexts: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(
        f"[{c.get('kurztitel')} SR {c.get('sr_nummer')} {c.get('artikel_nummer')}]\n{c.get('text', '')}"
        for c in contexts
    )


def _estimate_num_ctx(text: str, min_ctx: int = 4096, max_ctx: int = 8192) -> int:
    estimated = int(len(text) / 3.5) + 1536
    if estimated <= min_ctx:
        return min_ctx
    return min(max_ctx, ((estimated + 1023) // 1024) * 1024)


def _ollama_chat_no_think(
    ollama: OllamaClient,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None = None,
    temperature: float = 0.0,
    num_ctx: int = 4096,
    keep_alive: str = "30m",
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "keep_alive": keep_alive,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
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


def embed_questions_batch(embedder: TextEmbedding, questions: list[str]) -> list[list[float]]:
    if not questions:
        return []
    prefix = "query: " if "e5" in EMBEDDING_MODEL.lower() else ""
    prefixed = [f"{prefix}{q}" for q in questions]
    return [vec.tolist() for vec in embedder.embed(prefixed)]


def retrieve_with_vector(
    qdrant: QdrantClient,
    query_vector: list[float],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    res = qdrant.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=top_k)
    return [pt.payload or {} for pt in res.points]


def retrieve(
    qdrant: QdrantClient,
    embedder: TextEmbedding,
    question: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    q_vec = embed_questions_batch(embedder, [question])[0]
    return retrieve_with_vector(qdrant, q_vec, top_k=top_k)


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
        return {"recall": 1.0, "mrr": 1.0, "map": 1.0}

    retrieved_set = set(retrieved_pairs)
    hits = sum(1 for pair in expected_set if pair in retrieved_set)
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


def generate_answer(
    ollama: OllamaClient,
    question: str,
    contexts: list[dict[str, Any]],
    context_text: str | None = None,
) -> str:
    formatted_context = context_text if context_text is not None else _format_contexts(contexts)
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
            "content": f"Quellen:\n{formatted_context}\n\nFrage: {question}\n/no_think",
        },
    ]
    num_ctx = _estimate_num_ctx(formatted_context + question)
    return _ollama_chat_no_think(
        ollama=ollama,
        model=GENERATOR_MODEL,
        messages=messages,
        temperature=0.0,
        num_ctx=num_ctx,
    )


def judge_groundedness(
    ollama: OllamaClient,
    question: str,
    contexts: list[dict[str, Any]],
    answer: str,
    ground_truth: str,
    context_text: str | None = None,
) -> JudgeVerdict:
    formatted_context = context_text if context_text is not None else _format_contexts(contexts)
    prompt = f"""Bewerte die folgende RAG-Antwort streng nach Groundedness (Faktentreue) und Relevanz.

Regeln für Groundedness:
- Prüfe JEDE einzelne Tatsachenbehauptung, Gesetzesangabe sowie SR- und Artikelzitation in der Antwort.
- Wenn die Modellantwort korrekt feststellt, dass die Quellen keine ausreichende Grundlage liefern (und die Referenzantwort das ebenfalls sagt), ist Groundedness = 1.0 und Relevanz = 1.0.
- Wenn eine Aussage oder Zitation nicht explizit aus dem Kontext folgt, trage sie unter 'unsupported_claims' ein und senke den Score.
- Ein Score von 1.0 bedeutet: 100 % der Aussagen sind durch den Kontext gedeckt.

Frage:
{question}

Referenzantwort (zur Orientierung):
{ground_truth}

Abgerufener Kontext:
{formatted_context}

Zu bewertende Modellantwort:
{answer}
/no_think"""

    num_ctx = _estimate_num_ctx(prompt)
    raw = _ollama_chat_no_think(
        ollama=ollama,
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        schema=JUDGE_SCHEMA,
        temperature=0.0,
        num_ctx=num_ctx,
    )
    return JudgeVerdict.model_validate_json(raw)


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = RESULTS_PATH,
    top_k: int = 5,
    max_workers: int = 1,
) -> None:
    t0 = time.perf_counter()
    print(f"[INIT] Lade Dataset aus '{dataset_path}'...", flush=True)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    total = len(dataset)
    print(f"[INIT] {total} Einträge geladen.", flush=True)

    print(f"[INIT] Öffne Qdrant ({QDRANT_PATH})...", flush=True)
    qdrant = QdrantClient(path=str(QDRANT_PATH))

    print(f"[INIT] Lade FastEmbed-Modell ({EMBEDDING_MODEL})...", flush=True)
    t_emb = time.perf_counter()
    embedder = TextEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_dir="./meine_fastembed_modelle",
        local_files_only=True,
    )
    print(f"[INIT] FastEmbed bereit ({time.perf_counter() - t_emb:.1f}s).", flush=True)

    print(f"[INIT] Verbinde zu Ollama ({OLLAMA_HOST})...", flush=True)
    ollama = OllamaClient(host=OLLAMA_HOST)

    # 1. Batch-Embeddings + Retrieval
    print(f"\n[STEP 1/3] Berechne Embeddings im Batch für {total} Fragen...", flush=True)
    t_step = time.perf_counter()
    questions = [item["question"] for item in dataset]
    vectors = embed_questions_batch(embedder, questions)
    print(f"[STEP 1/3] Embeddings fertig ({time.perf_counter() - t_step:.1f}s). Starte Retrieval...", flush=True)

    prepared: list[dict[str, Any]] = []
    for item, q_vec in tqdm(
        zip(dataset, vectors),
        total=total,
        desc="Retrieval",
        unit="item",
    ):
        expected = item.get("expected_articles", [])
        contexts = retrieve_with_vector(qdrant, q_vec, top_k=top_k)
        ret_metrics = compute_retrieval_metrics(contexts, expected)
        context_text = _format_contexts(contexts)
        prepared.append(
            {
                "item": item,
                "expected": expected,
                "contexts": contexts,
                "context_text": context_text,
                "ret_metrics": ret_metrics,
            }
        )

    # 2. Generation-Phase
    print(f"\n[STEP 2/3] Generiere Antworten mit '{GENERATOR_MODEL}' (workers={max_workers})...", flush=True)
    t_gen = time.perf_counter()

    def _gen_job(entry: dict[str, Any]) -> str:
        item = entry["item"]
        return generate_answer(
            ollama=ollama,
            question=item["question"],
            contexts=entry["contexts"],
            context_text=entry["context_text"],
        )

    if max_workers > 1 and total > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_gen_job, entry) for entry in prepared]
            answers: list[str] = []
            with tqdm(total=total, desc="Generate", unit="item") as bar:
                for idx, (entry, fut) in enumerate(zip(prepared, futures), start=1):
                    item_id = entry["item"].get("id", f"#{idx}")
                    bar.set_postfix_str(f"id={item_id}")
                    t_item = time.perf_counter()
                    ans = fut.result()
                    answers.append(ans)
                    bar.update(1)
                    tqdm.write(f"  [GEN {idx}/{total} | {item_id}] fertig in {time.perf_counter() - t_item:.1f}s")
    else:
        answers = []
        with tqdm(total=total, desc="Generate", unit="item") as bar:
            for idx, entry in enumerate(prepared, start=1):
                item_id = entry["item"].get("id", f"#{idx}")
                bar.set_postfix_str(f"id={item_id}")
                t_item = time.perf_counter()
                ans = _gen_job(entry)
                answers.append(ans)
                bar.update(1)
                tqdm.write(f"  [GEN {idx}/{total} | {item_id}] fertig in {time.perf_counter() - t_item:.1f}s")

    for entry, answer in zip(prepared, answers):
        entry["answer"] = answer
    print(f"[STEP 2/3] Generation abgeschlossen ({time.perf_counter() - t_gen:.1f}s).", flush=True)

    # 3. Judging-Phase
    print(f"\n[STEP 3/3] Bewerte Antworten mit '{JUDGE_MODEL}' (workers={max_workers})...", flush=True)
    t_judge = time.perf_counter()

    def _judge_job(entry: dict[str, Any]) -> JudgeVerdict:
        item = entry["item"]
        return judge_groundedness(
            ollama=ollama,
            question=item["question"],
            contexts=entry["contexts"],
            answer=entry["answer"],
            ground_truth=item.get("ground_truth", ""),
            context_text=entry["context_text"],
        )

    if max_workers > 1 and total > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_judge_job, entry) for entry in prepared]
            verdicts: list[JudgeVerdict] = []
            with tqdm(total=total, desc="Judge", unit="item") as bar:
                for idx, (entry, fut) in enumerate(zip(prepared, futures), start=1):
                    item_id = entry["item"].get("id", f"#{idx}")
                    bar.set_postfix_str(f"id={item_id}")
                    t_item = time.perf_counter()
                    verd = fut.result()
                    verdicts.append(verd)
                    bar.update(1)
                    tqdm.write(f"  [JUDGE {idx}/{total} | {item_id}] fertig in {time.perf_counter() - t_item:.1f}s")
    else:
        verdicts = []
        with tqdm(total=total, desc="Judge", unit="item") as bar:
            for idx, entry in enumerate(prepared, start=1):
                item_id = entry["item"].get("id", f"#{idx}")
                bar.set_postfix_str(f"id={item_id}")
                t_item = time.perf_counter()
                verd = _judge_job(entry)
                verdicts.append(verd)
                bar.update(1)
                tqdm.write(f"  [JUDGE {idx}/{total} | {item_id}] fertig in {time.perf_counter() - t_item:.1f}s")

    results: list[dict[str, Any]] = []
    for idx, (entry, verdict) in enumerate(zip(prepared, verdicts), start=1):
        item = entry["item"]
        ret_metrics = entry["ret_metrics"]
        answer = entry["answer"]
        q_type = item.get("question_type", "unknown")

        row = {
            "id": item["id"],
            "question_type": q_type,
            "has_expected_articles": bool(entry["expected"]),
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
        tqdm.write(
            f"[{idx}/{total} | {row['id']} ({q_type})] "
            f"Recall={row['recall']:.3f} | MRR={row['mrr']:.3f} | MAP={row['map']:.3f} | "
            f"Groundedness={row['groundedness']:.3f} | Relevance={row['relevance']:.3f}"
        )
        if row["unsupported_claims"]:
            tqdm.write(f"   -> Nicht belegt: {row['unsupported_claims']}")

    n = len(results)
    if n:
        in_scope = [r for r in results if r["has_expected_articles"]]
        n_in = len(in_scope)

        print("\n=== Gesamtdurchschnitt ===", flush=True)
        if n_in:
            print(f"In-Scope Context Recall ({n_in}) : {_avg(in_scope, 'recall'):.3f}", flush=True)
            print(f"In-Scope MRR            ({n_in}) : {_avg(in_scope, 'mrr'):.3f}", flush=True)
            print(f"In-Scope MAP            ({n_in}) : {_avg(in_scope, 'map'):.3f}", flush=True)
        print(f"Avg Groundedness        ({n})    : {_avg(results, 'groundedness'):.3f}", flush=True)
        print(f"Avg Relevance           ({n})    : {_avg(results, 'relevance'):.3f}", flush=True)

        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            by_type[r["question_type"]].append(r)

        print("\n=== Nach Fragetyp ===", flush=True)
        for q_type, group in by_type.items():
            m = len(group)
            print(
                f"- {q_type} ({m}): "
                f"Recall={_avg(group, 'recall'):.3f} | "
                f"MRR={_avg(group, 'mrr'):.3f} | "
                f"MAP={_avg(group, 'map'):.3f} | "
                f"Groundedness={_avg(group, 'groundedness'):.3f} | "
                f"Relevance={_avg(group, 'relevance'):.3f}",
                flush=True,
            )

    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    elapsed = time.perf_counter() - t0
    print(f"\nErgebnisse gespeichert unter '{output_path}' (Laufzeit: {elapsed:.1f}s).", flush=True)


if __name__ == "__main__":
    run_evaluation()
