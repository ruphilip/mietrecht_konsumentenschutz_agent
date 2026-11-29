from __future__ import annotations

from pathlib import Path
from typing import Iterator

import streamlit as st
from fastembed import TextEmbedding
from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from check_ollama_and_models import check_ollama_and_models

QDRANT_PATH = Path("data/qdrant_local")
COLLECTION_NAME = "fedlex_gesetze"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"  # 1024 Dimensionen, stark für Deutsch
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b-mlx"
OLLAMA_HOST = "http://localhost:11434"

MODE_STRICT = "Strikte Rechtsauskunft (nur Quellen)"
MODE_DRAFTING = "Brief / Checkliste / Schreiben (praxisnah mit Gesetzesbezug)"


@st.cache_resource
def get_embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name=model_name)


@st.cache_resource
def get_qdrant_client(path: str) -> QdrantClient:
    return QdrantClient(path=path)


@st.cache_resource
def get_ollama_client(host: str) -> OllamaClient:
    return OllamaClient(host=host)


def format_query_for_embedding(question: str, embedding_model: str) -> str:
    if "e5" in embedding_model.lower():
        return f"query: {question}"
    return question


def build_search_query(
    question: str,
    chat_history: list[dict],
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
) -> list[dict]:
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

    hits: list[dict] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            {
                "score": point.score,
                "text": payload.get("text", ""),
                "sr_nummer": payload.get("sr_nummer", ""),
                "kurztitel": payload.get("kurztitel", "") or payload.get("gesetz_titel", ""),
                "artikel_nummer": payload.get("artikel_nummer", ""),
                "artikel_titel": payload.get("artikel_titel", ""),
                "source_file": payload.get("source_file", ""),
            }
        )
    return hits


def build_prompt(
    question: str,
    hits: list[dict],
    enable_thinking: bool,
    response_mode: str,
    chat_history: list[dict] | None = None,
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
            "Zitiere jeweils den Kurztitel/SR-Nummer und den Artikel (z. B. PrHG, Art. 1). "
            "Wenn die Quellen keine ausreichende Antwort liefern, sage das klar."
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if chat_history:
        for msg in chat_history[-max_history_messages:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    # Zusätzlicher Soft-Switch für Qwen3/3.5-Templates, falls MLX-Build think=False ignoriert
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
        # Fallback für ältere ollama-Python-Client-Versionen ohne 'think'-Argument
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
            # Falls ein MLX-Modell <think>...</think> direkt in content schreibt:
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


def render_sources(hits: list[dict]) -> None:
    if not hits:
        return
    with st.expander("Verwendete Quellen"):
        for src in hits:
            st.markdown(
                f"**{src['kurztitel']}** (SR {src['sr_nummer']}) – "
                f"**{src['artikel_nummer']} {src['artikel_titel']}** "
                f"(`{src['score']:.3f}`)"
            )
            st.caption(src["text"])


def _render_finished_thinking(container: st.delta_generator.DeltaGenerator, text: str) -> None:
    with container.container():
        with st.expander("🧠 Denkprozess abgeschlossen", expanded=False):
            st.markdown(text or "Kein Thinking-Output vom Modell gesendet.")


def main() -> None:
    st.set_page_config(page_title="Schweizer Rechts-Assistent", layout="wide")
    st.title("Schweizer Rechts-Assistent für den Alltag (Mietrecht & Konsumentenschutz)")

    with st.sidebar:
        st.header("Antwort-Modus")
        response_mode = st.radio(
            "Stil & Strenge",
            options=[MODE_STRICT, MODE_DRAFTING],
            index=0,
        )

        st.divider()
        st.header("Einstellungen")
        status = check_ollama_and_models(host=OLLAMA_HOST)
        if not status.is_running:
            st.error(f"Ollama nicht erreichbar ({OLLAMA_HOST}): {status.error}")
            ollama_model = st.text_input("Ollama Modell", value=DEFAULT_OLLAMA_MODEL)
        elif status.available_candidates:
            default_idx = 0
            if DEFAULT_OLLAMA_MODEL in status.available_candidates:
                default_idx = status.available_candidates.index(DEFAULT_OLLAMA_MODEL)
            ollama_model = st.selectbox(
                "Ollama Modell (verfügbar)",
                options=status.available_candidates,
                index=default_idx,
            )
        else:
            st.warning("Keines der empfohlenen Modelle ist lokal installiert.")
            ollama_model = st.text_input("Ollama Modell", value=DEFAULT_OLLAMA_MODEL)

        enable_thinking = st.toggle(
            "Thinking aktivieren (langsamer, zeigt Denkprozess)",
            value=False,
        )
        embedding_model = st.text_input("FastEmbed Modell", value=EMBEDDING_MODEL)
        top_k = st.slider("Anzahl Treffer (top_k)", min_value=1, max_value=12, value=5)
        sr_filter = st.text_input("Filter SR-Nummer (optional)", placeholder="z. B. 221.112.944")
        lang_filter = st.selectbox(
            "Sprache",
            options=["alle", "de", "fr", "it", "en", "rm"],
            index=0,
        )

        if st.button("Chat leeren"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("thinking"):
                with st.expander("Denkprozess anzeigen", expanded=False):
                    st.markdown(msg["thinking"])
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    prompt = st.chat_input("Stelle eine Frage oder wünsche einen Brief / eine Checkliste...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        thinking_container = st.empty()
        thinking_box = None
        if enable_thinking:
            with thinking_container.container():
                with st.expander("🧠 Denkprozess läuft...", expanded=True):
                    thinking_box = st.empty()

        status_box = st.empty()
        status_box.info("🔍 Suche passende Artikel in den indexierten Gesetzen...")

        try:
            history_before_current = st.session_state.messages[:-1]
            search_query = build_search_query(prompt, history_before_current)

            hits = retrieve_chunks(
                question=search_query,
                embedding_model=embedding_model,
                top_k=top_k,
                sr_nummer=sr_filter,
                sprache=lang_filter,
            )
            messages = build_prompt(
                prompt,
                hits,
                enable_thinking=enable_thinking,
                response_mode=response_mode,
                chat_history=history_before_current,
            )
            status_box.info(
                f"⏳ {len(hits)} Treffer gefunden – warte auf `{ollama_model}`..."
            )

            collected_thinking: list[str] = []
            collected_content: list[str] = []
            thinking_finished = False

            for kind, token in stream_ollama_events(
                ollama_model=ollama_model,
                messages=messages,
                enable_thinking=enable_thinking,
            ):
                if kind == "thinking":
                    collected_thinking.append(token)
                    if thinking_box is not None:
                        thinking_box.markdown("".join(collected_thinking) + " ▌")
                else:
                    if enable_thinking and not thinking_finished:
                        thinking_finished = True
                        _render_finished_thinking(
                            thinking_container,
                            "".join(collected_thinking).strip(),
                        )
                        thinking_box = None

                    collected_content.append(token)
                    status_box.markdown("".join(collected_content) + " ▌")

            thinking_text = "".join(collected_thinking).strip()
            answer_text = "".join(collected_content).strip()

            if enable_thinking and not thinking_finished:
                _render_finished_thinking(thinking_container, thinking_text)

            if answer_text:
                status_box.markdown(answer_text)
            else:
                status_box.warning("Modell hat keine Textantwort zurückgegeben.")
                return

        except Exception as exc:
            status_box.error(f"Fehler bei Suche oder Ollama: {exc}")
            return

        render_sources(hits)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "thinking": thinking_text,
            "sources": hits,
        }
    )


if __name__ == "__main__":
    main()