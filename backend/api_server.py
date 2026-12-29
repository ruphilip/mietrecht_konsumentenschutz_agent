from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from starlette.concurrency import iterate_in_threadpool

from backend.check_ollama_and_models import check_ollama_and_models
from config import (
    COLLECTION_NAME,
    DEFAULT_OLLAMA_MODEL,
    EMBEDDING_MODEL,
    LOCAL_FASTEMBED_CACHE_DIR,
    MODE_DRAFTING,
    MODE_STRICT,
    OLLAMA_HOST,
    QDRANT_PATH,
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatStreamRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    response_mode: str = Field(default=MODE_STRICT)
    ollama_model: str = Field(default=DEFAULT_OLLAMA_MODEL)
    embedding_model: str = Field(default=EMBEDDING_MODEL)
    enable_thinking: bool = Field(default=False)
    top_k: int = Field(default=10, ge=1, le=20)
    sr_nummer: str = Field(default="")
    sprache: str = Field(default="alle")


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(
        model_name=model_name,
        cache_dir=LOCAL_FASTEMBED_CACHE_DIR,
        local_files_only=True,
    )


@lru_cache(maxsize=1)
def get_qdrant_client(path: str) -> QdrantClient:
    return QdrantClient(path=path)


@lru_cache(maxsize=2)
def get_ollama_client(host: str) -> OllamaClient:
    return OllamaClient(host=host)


def format_query_for_embedding(question: str, embedding_model: str) -> str:
    if "e5" in embedding_model.lower():
        return f"query: {question}"
    return question


def build_search_query(
    question: str,
    chat_history: list[dict[str, str]],
    max_prev_user_turns: int = 2,
) -> str:
    """Reichert kurze Folgefragen für das Qdrant-Retrieval mit den letzten Nutzerfragen an."""
    prev_user_msgs = [
        m["content"].strip()
        for m in chat_history
        if m.get("role") == "user" and m.get("content", "").strip()
    ]
    recent = prev_user_msgs[-max_prev_user_turns:]
    if not recent:
        return question
    return "\n".join([*recent, question])


def retrieve_chunks(
    question: str,
    embedding_model: str,
    top_k: int = 5,
    sr_nummer: str = "",
    sprache: str = "",
) -> list[dict[str, Any]]:
    embedder = get_embedder(embedding_model)
    qdrant = get_qdrant_client(str(QDRANT_PATH))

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
        collection_name=COLLECTION_NAME,
        query=query_vec,
        query_filter=query_filter,
        limit=top_k,
    )

    hits: list[dict[str, Any]] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            {
                "score": float(point.score or 0.0),
                "text": payload.get("text", ""),
                "sr_nummer": payload.get("sr_nummer", ""),
                "kurztitel": payload.get("kurztitel", "") or payload.get("gesetz_titel", ""),
                "artikel_nummer": payload.get("artikel_nummer", ""),
                "artikel_titel": payload.get("artikel_titel", ""),
                "artikel_id": payload.get("artikel_id", ""),
                "source_file": payload.get("source_file", ""),
            }
        )
    return hits


def build_prompt(
    question: str,
    hits: list[dict[str, Any]],
    enable_thinking: bool,
    response_mode: str,
    chat_history: list[dict[str, str]] | None = None,
    max_history_messages: int = 6,
) -> list[dict[str, str]]:
    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        header = (
            f"[Quelle {idx}] {hit['kurztitel']} (SR {hit['sr_nummer']}) – "
            f"{hit['artikel_nummer']} {hit['artikel_titel']} (Score: {hit['score']:.3f})"
        )
        context_blocks.append(f"{header}\n{hit['text']}")

    context_text = (
        "\n\n---\n\n".join(context_blocks)
        if context_blocks
        else "Keine passenden Artikel gefunden."
    )

    if response_mode == MODE_DRAFTING:
        system_prompt = (
            "Du bist ein praxisorientierter Schweizer Rechts-Assistent für Alltagsschreiben, "
            "Checklisten und formelle Briefe (z. B. Mängelrügen, Fristsetzungen, Forderungsschreiben). "
            "Regeln:\n"
            "1. Du darfst Aufbau, höflich-bestimmte juristische Formulierungen, Briefkopf-Platzhalter "
            "(z. B. [Ort, Datum], [Absender], [Empfänger], [Frist]) und strukturierte Checklisten frei gestalten.\n"
            "2. Stütze die rechtlichen Aussagen, Ansprüche und Begründungen konsequent auf die bereitgestellten "
            "Gesetzesquellen und zitiere jeweils Kurztitel/SR-Nummer und Artikel (z. B. Art. 1 PrHG).\n"
            "3. Erfinde keine nicht existierenden Gesetzesartikel. Falls für einen Teilaspekt kein passender "
            "Artikel in den Quellen vorliegt, formuliere diesen Punkt praxisnah ohne falsches Gesetzeszitat "
            "und ergänze am Schluss einen kurzen Hinweis, welche Punkte noch individuell geprüft werden sollten."
        )
    else:
        system_prompt = (
            "Du bist ein präziser Assistent für Schweizer Gesetzestexte (Fedlex). "
            "Beantworte Fragen ausschliesslich auf Basis der bereitgestellten Quellen und des bisherigen Gesprächsverlaufs. "
            "Zitiere jeweils den Kurztitel/SR-Nummer und den Artikel. "
            "Wenn die Quellen keine ausreichende Antwort liefern, sage das klar."
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if chat_history:
        for msg in chat_history[-max_history_messages:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    suffix = "" if enable_thinking else "\n/no_think"
    user_prompt = (
        f"Aktuell abgerufener Kontext aus den Gesetzen:\n{context_text}\n\n"
        f"Aktuelle Anfrage:\n{question}{suffix}"
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _extract_chunk_parts(chunk: object) -> tuple[str, str]:
    """Liest (thinking_delta, content_delta) aus dict- oder Objekt-Chunks."""
    if isinstance(chunk, dict):
        msg = chunk.get("message") or {}
        if isinstance(msg, dict):
            return msg.get("thinking", "") or "", msg.get("content", "") or ""
        return getattr(msg, "thinking", "") or "", getattr(msg, "content", "") or ""

    msg = getattr(chunk, "message", None)
    if msg is None:
        return "", ""
    return getattr(msg, "thinking", "") or "", getattr(msg, "content", "") or ""


def stream_ollama_events(
    ollama_model: str,
    messages: list[dict[str, str]],
    enable_thinking: bool,
) -> Iterator[tuple[str, str]]:
    """Liefert ('thinking', text) oder ('content', text) Tokens."""
    client = get_ollama_client(OLLAMA_HOST)
    try:
        stream = client.chat(
            model=ollama_model,
            messages=messages,
            stream=True,
            think=enable_thinking,
            options={"num_ctx": 8192},
        )
    except TypeError:
        stream = client.chat(
            model=ollama_model,
            messages=messages,
            stream=True,
            options={"num_ctx": 8192},
        )

    in_inline_think = False
    for chunk in stream:
        thinking_delta, content_delta = _extract_chunk_parts(chunk)

        if thinking_delta:
            yield ("thinking", thinking_delta)

        if content_delta:
            if "<think>" in content_delta:
                in_inline_think = True
                content_delta = content_delta.replace("<think>", "")
            if "</think>" in content_delta:
                before, after = content_delta.split("</think>", 1)
                if before:
                    yield ("thinking", before)
                in_inline_think = False
                if after:
                    yield ("content", after)
                continue

            if in_inline_think:
                yield ("thinking", content_delta)
            else:
                yield ("content", content_delta)


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _run_rag_stream_sync(req: ChatStreamRequest) -> Iterator[str]:
    try:
        yield _ndjson_line(
            {"type": "status", "message": "🔍 Suche passende Artikel in den indexierten Gesetzen..."}
        )

        history_dicts = [m.model_dump() for m in req.chat_history]
        search_query = build_search_query(req.question, history_dicts)

        hits = retrieve_chunks(
            question=search_query,
            embedding_model=req.embedding_model,
            top_k=req.top_k,
            sr_nummer=req.sr_nummer,
            sprache=req.sprache,
        )
        yield _ndjson_line({"type": "sources", "hits": hits})

        messages = build_prompt(
            question=req.question,
            hits=hits,
            enable_thinking=req.enable_thinking,
            response_mode=req.response_mode,
            chat_history=history_dicts,
        )
        yield _ndjson_line(
            {
                "type": "status",
                "message": f"⏳ {len(hits)} Treffer gefunden – warte auf {req.ollama_model}...",
            }
        )

        for kind, token in stream_ollama_events(
            ollama_model=req.ollama_model,
            messages=messages,
            enable_thinking=req.enable_thinking,
        ):
            yield _ndjson_line({"type": kind, "delta": token})

        yield _ndjson_line({"type": "done"})

    except Exception as exc:
        yield _ndjson_line({"type": "error", "message": f"Fehler bei Suche oder Ollama: {exc}"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Clients vorwärmen, damit der erste Request nicht blockiert
    get_qdrant_client(str(QDRANT_PATH))
    get_ollama_client(OLLAMA_HOST)
    try:
        get_embedder(EMBEDDING_MODEL)
    except Exception:
        pass
    yield


app = FastAPI(title="Schweizer Rechts-Assistent API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    status = check_ollama_and_models(host=OLLAMA_HOST)
    return {
        "api": "ok",
        "ollama_running": status.is_running,
        "ollama_error": status.error,
        "available_models": status.available_candidates,
        "default_model": DEFAULT_OLLAMA_MODEL,
        "default_embedding_model": EMBEDDING_MODEL,
    }


@app.post("/api/chat/stream")
async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        async for line in iterate_in_threadpool(_run_rag_stream_sync(req)):
            yield line

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("api_server:app", host=host, port=port, reload=False)
