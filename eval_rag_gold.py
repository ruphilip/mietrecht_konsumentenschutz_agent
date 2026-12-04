from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"
DEFAULT_DATASET_PATH = Path("eval_gold.json")
DEFAULT_OUTPUT_PATH = Path("eval_results_gold.json")
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b-mlx"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


# ---------------------------------------------------------------------------
# Embedding & Retrieval (analog zu deiner App)
# ---------------------------------------------------------------------------

def format_query_for_embedding(question: str, embedding_model: str) -> str:
    if "e5" in embedding_model.lower():
        return f"query: {question}"
    return question


def retrieve_chunks(
    qdrant: QdrantClient,
    embedder: TextEmbedding,
    question: str,
    embedding_model: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    sr_nummer: str = "",
    sprache: str = "",
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    formatted_query = format_query_for_embedding(question, embedding_model)
    query_vec = next(iter(embedder.embed([formatted_query]))).tolist()

    must_conditions = []
    if sr_nummer.strip():
        must_conditions.append(
            FieldCondition(key="sr_nummer", match=MatchValue(value=sr_nummer.strip()))
        )
    if sprache.strip() and sprache != "alle":
        must_conditions.append(
            FieldCondition(key="sprache", match=MatchValue(value=sprache.strip()))
        )

    query_filter = Filter(must=must_conditions) if must_conditions else None

    response = qdrant.query_points(
        collection_name=collection_name,
        query=query_vec,
        query_filter=query_filter,
        limit=top_k,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    hits: list[dict[str, Any]] = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        hits.append(
            {
                "rank": rank,
                "id": str(point.id),
                "score": float(point.score) if point.score is not None else 0.0,
                "text": payload.get("text", ""),
                "sr_nummer": str(payload.get("sr_nummer", "")),
                "kurztitel": payload.get("kurztitel", "") or payload.get("gesetz_titel", ""),
                "artikel_nummer": str(payload.get("artikel_nummer", "")),
                "artikel_titel": str(payload.get("artikel_titel", "")),
                "chunk_id": str(payload.get("chunk_id", "") or payload.get("id", "")),
                "source_file": str(payload.get("source_file", "")),
                "payload": payload,
            }
        )
    return hits, elapsed_ms


# ---------------------------------------------------------------------------
# Gold-Referenz-Matching (robuster Abgleich gegen Qdrant-Payloads)
# ---------------------------------------------------------------------------

_ART_PATTERN = re.compile(r"\bArt\.?\s*(\d+[a-zA-Z]*)", re.IGNORECASE)
_ABS_PATTERN = re.compile(r"\bAbs\.?\s*(\d+)", re.IGNORECASE)


def _normalize_article_token(raw_art: str) -> str:
    """z. B. 'Art. 321c' oder '321c' -> '321c' (kleingeschrieben)."""
    cleaned = re.sub(r"^(?:art\.?\s*)", "", raw_art.strip(), flags=re.IGNORECASE)
    return cleaned.lower()


def extract_gold_targets(item: dict[str, Any]) -> dict[str, Any]:
    """Extrahiert erwartete Chunk-IDs, Artikelnummern und Absätze aus Gold-Item."""
    gold_chunk_ids = {c.strip() for c in item.get("gold_chunk_ids", []) if str(c).strip()}
    gold_refs_str = str(item.get("gold_refs", ""))

    expected_articles: set[str] = set()
    for cid in gold_chunk_ids:
        parts = cid.split("-")
        if len(parts) >= 2:
            expected_articles.add(parts[1].lower())

    for match in _ART_PATTERN.finditer(gold_refs_str):
        expected_articles.add(match.group(1).lower())

    expected_abs = {m.group(1) for m in _ABS_PATTERN.finditer(gold_refs_str)}
    for cid in gold_chunk_ids:
        parts = cid.split("-")
        if len(parts) >= 3 and parts[2].isdigit():
            expected_abs.add(parts[2])

    return {
        "chunk_ids": gold_chunk_ids,
        "articles": expected_articles,
        "absaetze": expected_abs,
    }


def is_hit_relevant(hit: dict[str, Any], targets: dict[str, Any]) -> tuple[bool, str]:
    """Prüft, ob ein retrieved Chunk zum Gold-Standard passt, und gibt den Match-Grund zurück."""
    payload = hit.get("payload") or {}

    candidate_ids = {
        str(hit.get("chunk_id", "")).strip(),
        str(payload.get("chunk_id", "")).strip(),
        str(payload.get("id", "")).strip(),
    } - {""}
    if targets["chunk_ids"] and (candidate_ids & targets["chunk_ids"]):
        return True, "chunk_id"

    art_raw = str(hit.get("artikel_nummer", "") or payload.get("artikel_nummer", "")).strip()
    art_norm = _normalize_article_token(art_raw)
    if not art_norm and art_raw:
        m = _ART_PATTERN.search(art_raw)
        if m:
            art_norm = m.group(1).lower()

    if art_norm and art_norm in targets["articles"]:
        abs_val = str(payload.get("absatz", "") or payload.get("abs_nummer", "")).strip()
        if abs_val and targets["absaetze"]:
            if abs_val in targets["absaetze"]:
                return True, "article+absatz"
            return False, "wrong_absatz"
        return True, "article"

    text_lower = str(hit.get("text", "")).lower()
    for art in targets["articles"]:
        if re.search(rf"\bart\.?\s*{re.escape(art)}\b", text_lower):
            return True, "text_art_fallback"

    return False, "no_match"


# ---------------------------------------------------------------------------
# Retrieval-KPIs pro Frage & aggregiert
# ---------------------------------------------------------------------------

def compute_question_retrieval_metrics(
    hits: list[dict[str, Any]],
    targets: dict[str, Any],
    k_values: list[int],
) -> dict[str, Any]:
    rel_flags: list[bool] = []
    matched_articles: set[str] = set()

    for h in hits:
        is_rel, reason = is_hit_relevant(h, targets)
        rel_flags.append(is_rel)
        h["is_relevant"] = is_rel
        h["match_reason"] = reason
        if is_rel:
            art_norm = _normalize_article_token(str(h.get("artikel_nummer", "")))
            if art_norm:
                matched_articles.add(art_norm)

    total_gold_articles = max(1, len(targets["articles"]))
    first_rel_rank = next((idx + 1 for idx, r in enumerate(rel_flags) if r), None)

    metrics: dict[str, Any] = {
        "first_relevant_rank": first_rel_rank,
        "any_relevant_in_top_k": any(rel_flags),
        "relevant_hits_count": sum(rel_flags),
        "gold_articles_expected": sorted(targets["articles"]),
        "gold_articles_found": sorted(matched_articles),
        "top1_score": hits[0]["score"] if hits else None,
        "top1_relevant": rel_flags[0] if rel_flags else False,
    }

    for k in k_values:
        sub_flags = rel_flags[:k]
        sub_hits = hits[:k]

        hit_at_k = 1.0 if any(sub_flags) else 0.0
        precision_at_k = (sum(sub_flags) / k) if k > 0 else 0.0

        found_arts_k: set[str] = set()
        for h in sub_hits:
            if h.get("is_relevant"):
                norm = _normalize_article_token(str(h.get("artikel_nummer", "")))
                if norm:
                    found_arts_k.add(norm)

        if not found_arts_k and any(sub_flags):
            recall_at_k = 1.0
        else:
            recall_at_k = min(1.0, len(found_arts_k) / total_gold_articles)

        first_in_k = next((i + 1 for i, r in enumerate(sub_flags) if r), None)
        mrr_at_k = (1.0 / first_in_k) if first_in_k is not None else 0.0

        dcg = sum((1.0 / math.log2(i + 2)) for i, r in enumerate(sub_flags) if r)
        ideal_rels = min(k, len(targets["articles"]) if targets["articles"] else 1)
        idcg = sum((1.0 / math.log2(i + 2)) for i in range(ideal_rels))
        ndcg_at_k = (dcg / idcg) if idcg > 0 else 0.0

        metrics[f"hit@{k}"] = hit_at_k
        metrics[f"precision@{k}"] = precision_at_k
        metrics[f"recall@{k}"] = recall_at_k
        metrics[f"mrr@{k}"] = mrr_at_k
        metrics[f"ndcg@{k}"] = ndcg_at_k

    return metrics


# ---------------------------------------------------------------------------
# Optionale Generation & LLM-as-a-Judge KPIs (Ollama)
# ---------------------------------------------------------------------------

def generate_answer_with_ollama(
    ollama_client: OllamaClient,
    model_name: str,
    question: str,
    hits: list[dict[str, Any]],
) -> tuple[str, float]:
    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        header = (
            f"[Quelle {idx}] {hit['kurztitel']} (SR {hit['sr_nummer']}) – "
            f"{hit['artikel_nummer']} {hit['artikel_titel']} (Score: {hit['score']:.3f})"
        )
        context_blocks.append(f"{header}\n{hit['text']}")
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "Keine Quellen gefunden."

    messages = [
        {
            "role": "system",
            "content": (
                "Du bist ein präziser Assistent für Schweizer Gesetzestexte (Fedlex). "
                "Beantworte Fragen ausschliesslich auf Basis der bereitgestellten Quellen. "
                "Zitiere jeweils den Kurztitel/SR-Nummer und den Artikel. "
                "Wenn die Quellen keine ausreichende Antwort liefern, sage das klar."
            ),
        },
        {
            "role": "user",
            "content": f"Kontext:\n{context_text}\n\nFrage:\n{question}\n/no_think",
        },
    ]

    t0 = time.perf_counter()
    resp = ollama_client.chat(model=model_name, messages=messages, stream=False)
    elapsed_s = time.perf_counter() - t0
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    content = (msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")) or ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content, elapsed_s


def judge_answer_with_ollama(
    ollama_client: OllamaClient,
    model_name: str,
    question: str,
    reference_answer: str,
    generated_answer: str,
    hits: list[dict[str, Any]],
) -> dict[str, Any]:
    sources_preview = "\n\n".join(
        f"[{i}] {h['artikel_nummer']} {h['artikel_titel']}: {h['text'][:800]}"
        for i, h in enumerate(hits[:5], start=1)
    )
    judge_prompt = (
        "Bewerte die folgende RAG-Antwort auf einer Skala von 0.0 bis 1.0 (in 0.25-Schritten).\n"
        "1. correctness: Stimmt die Antwort inhaltlich mit der Musterantwort überein?\n"
        "2. groundedness: Stützt sich die Antwort ausschliesslich auf die abgerufenen Quellen ohne Erfindungen?\n"
        "Antworte AUSSCHLIESSLICH als gültiges JSON-Objekt mit den Keys "
        '{"correctness": 0.0, "groundedness": 0.0, "reason": "..."}.\n\n'
        f"Frage: {question}\n"
        f"Musterantwort: {reference_answer}\n"
        f"Modell-Antwort: {generated_answer}\n"
        f"Quellen:\n{sources_preview}\n/no_think"
    )
    try:
        resp = ollama_client.chat(
            model=model_name,
            messages=[{"role": "user", "content": judge_prompt}],
            stream=False,
        )
        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        raw = (msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")) or ""
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        json_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            return {
                "correctness": float(parsed.get("correctness", 0.0)),
                "groundedness": float(parsed.get("groundedness", 0.0)),
                "reason": str(parsed.get("reason", "")),
            }
    except Exception as exc:
        return {"correctness": None, "groundedness": None, "reason": f"Judge-Fehler: {exc}"}

    return {"correctness": None, "groundedness": None, "reason": "Kein gültiges JSON vom Judge"}


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize_results(results: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        out: dict[str, Any] = {"count": len(subset)}
        for k in k_values:
            out[f"hit@{k}"] = _mean([r["retrieval"][f"hit@{k}"] for r in subset])
            out[f"recall@{k}"] = _mean([r["retrieval"][f"recall@{k}"] for r in subset])
            out[f"precision@{k}"] = _mean([r["retrieval"][f"precision@{k}"] for r in subset])
            out[f"mrr@{k}"] = _mean([r["retrieval"][f"mrr@{k}"] for r in subset])
            out[f"ndcg@{k}"] = _mean([r["retrieval"][f"ndcg@{k}"] for r in subset])

        ret_lat = [r["retrieval_ms"] for r in subset if r.get("retrieval_ms") is not None]
        out["retrieval_latency_ms_mean"] = round(statistics.mean(ret_lat), 2) if ret_lat else None
        out["retrieval_latency_ms_p50"] = round(statistics.median(ret_lat), 2) if ret_lat else None

        hit_scores = [
            r["retrieval"]["top1_score"]
            for r in subset
            if r["retrieval"].get("top1_relevant") and r["retrieval"].get("top1_score") is not None
        ]
        miss_scores = [
            r["retrieval"]["top1_score"]
            for r in subset
            if (not r["retrieval"].get("top1_relevant")) and r["retrieval"].get("top1_score") is not None
        ]
        out["top1_score_when_relevant_mean"] = round(statistics.mean(hit_scores), 4) if hit_scores else None
        out["top1_score_when_not_relevant_mean"] = round(statistics.mean(miss_scores), 4) if miss_scores else None

        gen_lat = [r["generation_s"] for r in subset if r.get("generation_s") is not None]
        if gen_lat:
            out["generation_latency_s_mean"] = round(statistics.mean(gen_lat), 2)

        corr = [
            r["judge"]["correctness"]
            for r in subset
            if r.get("judge") and r["judge"].get("correctness") is not None
        ]
        ground = [
            r["judge"]["groundedness"]
            for r in subset
            if r.get("judge") and r["judge"].get("groundedness") is not None
        ]
        if corr:
            out["judge_correctness_mean"] = round(sum(corr) / len(corr), 4)
        if ground:
            out["judge_groundedness_mean"] = round(sum(ground) / len(ground), 4)

        return out

    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_topic[r.get("topic") or "Unbekannt"].append(r)

    return {
        "overall": _agg(results),
        "by_topic": {topic: _agg(items) for topic, items in sorted(by_topic.items())},
    }


def print_report(summary: dict[str, Any], results: list[dict[str, Any]], k_values: list[int]) -> None:
    overall = summary["overall"]
    print("\n" + "=" * 72)
    print(f"RAG EVALUATION REPORT (Fragen gesamt: {overall['count']})")
    print("=" * 72)

    print("\n--- RETRIEVAL KPIs (OVERALL) ---")
    for k in k_values:
        print(
            f"Top-{k:<2} | Hit@{k}: {overall[f'hit@{k}']:.3f} | "
            f"Recall@{k}: {overall[f'recall@{k}']:.3f} | "
            f"MRR@{k}: {overall[f'mrr@{k}']:.3f} | "
            f"NDCG@{k}: {overall[f'ndcg@{k}']:.3f} | "
            f"Prec@{k}: {overall[f'precision@{k}']:.3f}"
        )

    print(
        f"\nRetrieval-Latenz: Ø {overall['retrieval_latency_ms_mean']} ms "
        f"(Median {overall['retrieval_latency_ms_p50']} ms)"
    )
    print(
        f"Top-1 Score: Ø {overall['top1_score_when_relevant_mean']} (bei Treffer) vs. "
        f"Ø {overall['top1_score_when_not_relevant_mean']} (bei Fehltreffer)"
    )

    if "judge_correctness_mean" in overall or "judge_groundedness_mean" in overall:
        print(
            f"LLM-Judge: Correctness Ø {overall.get('judge_correctness_mean')} | "
            f"Groundedness Ø {overall.get('judge_groundedness_mean')} | "
            f"Gen-Zeit Ø {overall.get('generation_latency_s_mean')} s"
        )

    print("\n--- RETRIEVAL KPIs PRO TOPIC ---")
    primary_k = max(k_values)
    for topic, stats in summary["by_topic"].items():
        print(
            f"• {topic:<20} (n={stats['count']:<2}) -> "
            f"Hit@{primary_k}: {stats[f'hit@{primary_k}']:.3f} | "
            f"Recall@{primary_k}: {stats[f'recall@{primary_k}']:.3f} | "
            f"MRR@{primary_k}: {stats[f'mrr@{primary_k}']:.3f}"
        )

    misses = [r for r in results if not r["retrieval"]["any_relevant_in_top_k"]]
    print(f"\n--- RETRIEVAL MISSES IN TOP-{primary_k} ({len(misses)}/{len(results)}) ---")
    for m in misses:
        exp_arts = ", ".join(m["retrieval"]["gold_articles_expected"]) or "-"
        found_arts = [f"{h['artikel_nummer']} ({h['score']:.3f})" for h in m["hits"][:3]]
        print(
            f"  [{m['id']}] Erwartet: {exp_arts} | Top-3 gefunden: {', '.join(found_arts) or 'keine'}\n"
            f"      Frage: {m['question']}"
        )
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluiert eval_gold.json gegen Qdrant + Ollama.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Pfad zu eval_gold.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Ausgabe-JSON (eval_results.json)")
    parser.add_argument("--top-k", type=int, default=5, help="Maximales K für Retrieval")
    parser.add_argument("--k-list", type=str, default="1,3,5", help="Kommagetrennte K-Werte für Metriken")
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--ollama-model", type=str, default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", type=str, default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--qdrant-path", type=Path, default=QDRANT_PATH)
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME)
    parser.add_argument("--sr-nummer", type=str, default="")
    parser.add_argument("--sprache", type=str, default="")
    parser.add_argument(
        "--question-field",
        type=str,
        default="question",
        choices=["question", "question_original"],
        help="Welches Fragenfeld aus eval_gold.json evaluiert werden soll",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Nur Retrieval testen (schnell, kein Ollama nötig)",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Antwort generieren, aber LLM-as-a-Judge überspringen",
    )
    args = parser.parse_args()

    k_values = sorted({int(x.strip()) for x in args.k_list.split(",") if x.strip()})
    max_k = max(args.top_k, max(k_values))

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not isinstance(dataset, list):
        raise ValueError(f"{args.dataset} muss eine JSON-Liste von Objekten enthalten.")

    print(f"Lade Embedder ({args.embedding_model}) und Qdrant ({args.qdrant_path})...")
    embedder = TextEmbedding(model_name=args.embedding_model)
    qdrant = QdrantClient(path=str(args.qdrant_path))

    ollama_client: OllamaClient | None = None
    if not args.skip_generation:
        ollama_client = OllamaClient(host=args.ollama_host)

    detailed_results: list[dict[str, Any]] = []

    for item in dataset:
        q_text = str(item.get(args.question_field) or item.get("question") or "").strip()
        targets = extract_gold_targets(item)

        hits, ret_ms = retrieve_chunks(
            qdrant=qdrant,
            embedder=embedder,
            question=q_text,
            embedding_model=args.embedding_model,
            collection_name=args.collection,
            top_k=max_k,
            sr_nummer=args.sr_nummer,
            sprache=args.sprache,
        )

        ret_metrics = compute_question_retrieval_metrics(hits, targets, k_values)

        answer_text: str | None = None
        gen_s: float | None = None
        judge_res: dict[str, Any] | None = None

        if not args.skip_generation and ollama_client is not None:
            answer_text, gen_s = generate_answer_with_ollama(
                ollama_client=ollama_client,
                model_name=args.ollama_model,
                question=q_text,
                hits=hits[: args.top_k],
            )
            if not args.skip_judge:
                judge_res = judge_answer_with_ollama(
                    ollama_client=ollama_client,
                    model_name=args.ollama_model,
                    question=q_text,
                    reference_answer=str(item.get("reference_answer", "")),
                    generated_answer=answer_text,
                    hits=hits[: args.top_k],
                )

        compact_hits = [{k: v for k, v in h.items() if k != "payload"} for h in hits]

        detailed_results.append(
            {
                "id": item.get("id"),
                "topic": item.get("topic"),
                "question": q_text,
                "gold_refs": item.get("gold_refs"),
                "gold_chunk_ids": item.get("gold_chunk_ids"),
                "reference_answer": item.get("reference_answer"),
                "retrieval_ms": round(ret_ms, 2),
                "retrieval": ret_metrics,
                "hits": compact_hits,
                "generated_answer": answer_text,
                "generation_s": round(gen_s, 2) if gen_s is not None else None,
                "judge": judge_res,
            }
        )

    summary = summarize_results(detailed_results, k_values)
    print_report(summary, detailed_results, k_values)

    output_payload = {
        "config": {
            "dataset": str(args.dataset),
            "collection": args.collection,
            "embedding_model": args.embedding_model,
            "ollama_model": None if args.skip_generation else args.ollama_model,
            "top_k": args.top_k,
            "k_values": k_values,
            "question_field": args.question_field,
        },
        "summary": summary,
        "results": detailed_results,
    }
    args.output.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Ergebnisse gespeichert unter: {args.output}")


if __name__ == "__main__":
    main()