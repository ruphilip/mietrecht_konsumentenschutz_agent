from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

from config import (
    DEFAULT_OLLAMA_MODEL,
    EMBEDDING_MODEL,
    MODE_DRAFTING,
    MODE_STRICT,
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health(base_url: str) -> dict[str, Any]:
    with httpx.Client(timeout=5.0) as client:
        resp = client.get(f"{base_url}/health")
        resp.raise_for_status()
        return resp.json()


def render_sources(hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    with st.expander("Verwendete Quellen"):
        for src in hits:
            st.markdown(
                f"**{src.get('kurztitel', '')}** (SR {src.get('sr_nummer', '')}) – "
                f"**{src.get('artikel_nummer', '')} {src.get('artikel_titel', '')}** "
                f"(`{float(src.get('score', 0.0)):.3f}`)"
                f" – [Quelle]({str(src.get('source_file', ''))+'#' + str(src.get('artikel_id', ''))})"
            )
            st.caption(src.get("text", ""))


def _render_finished_thinking(container: Any, text: str) -> None:
    with container.container():
        with st.expander("🧠 Denkprozess abgeschlossen", expanded=False):
            st.markdown(text or "Kein Thinking-Output vom Modell gesendet.")


def stream_from_api(base_url: str, payload: dict[str, Any]):
    """Liefert geparste JSON-Events aus dem NDJSON-Stream des FastAPI-Backends."""
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=10.0)) as client:
        with client.stream("POST", f"{base_url}/api/chat/stream", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                yield json.loads(line)


def main() -> None:
    st.set_page_config(page_title="Schweizer Rechts-Assistent", layout="wide")
    st.title("Schweizer Rechts-Assistent für den Alltag")

    with st.sidebar:
        st.header("Antwort-Modus")
        response_mode = st.radio(
            "Stil & Strenge",
            options=[MODE_STRICT, MODE_DRAFTING],
            index=0,
        )

        st.divider()
        st.header("Einstellungen")

        try:
            health = fetch_health(API_BASE_URL)
            api_reachable = True
        except Exception as exc:
            health = {}
            api_reachable = False
            st.error(f"FastAPI nicht erreichbar ({API_BASE_URL}): {exc}")

        available_models: list[str] = health.get("available_models") or []
        default_model: str = health.get("default_model") or DEFAULT_OLLAMA_MODEL
        default_embed: str = health.get("default_embedding_model") or EMBEDDING_MODEL

        if api_reachable and not health.get("ollama_running", False):
            st.error(f"Ollama nicht erreichbar: {health.get('ollama_error', 'Unbekannter Fehler')}")
            ollama_model = st.text_input("Ollama Modell", value=default_model)
        elif available_models:
            default_idx = 0
            if default_model in available_models:
                default_idx = available_models.index(default_model)
            ollama_model = st.selectbox(
                "Ollama Modell (verfügbar)",
                options=available_models,
                index=default_idx,
            )
        else:
            if api_reachable:
                st.warning("Keines der empfohlenen Modelle ist lokal installiert.")
            ollama_model = st.text_input("Ollama Modell", value=default_model)

        enable_thinking = st.toggle(
            "Thinking aktivieren (langsamer, zeigt Denkprozess)",
            value=False,
        )
        embedding_model = st.text_input("FastEmbed Modell", value=default_embed)
        top_k = st.slider("Anzahl Treffer (top_k)", min_value=1, max_value=12, value=10)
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
        status_box.info("🔍 Verbinde mit API und starte Suche...")

        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]

        payload = {
            "question": prompt,
            "chat_history": history_payload,
            "response_mode": response_mode,
            "ollama_model": ollama_model,
            "embedding_model": embedding_model,
            "enable_thinking": enable_thinking,
            "top_k": top_k,
            "sr_nummer": sr_filter,
            "sprache": lang_filter,
        }

        collected_thinking: list[str] = []
        collected_content: list[str] = []
        hits: list[dict[str, Any]] = []
        thinking_finished = False

        try:
            for event in stream_from_api(API_BASE_URL, payload):
                ev_type = event.get("type")

                if ev_type == "status":
                    if not collected_content:
                        status_box.info(event.get("message", ""))

                elif ev_type == "sources":
                    hits = event.get("hits") or []

                elif ev_type == "thinking":
                    delta = event.get("delta", "")
                    if delta:
                        collected_thinking.append(delta)
                        if enable_thinking and thinking_box is not None:
                            thinking_box.markdown("".join(collected_thinking) + " ▌")

                elif ev_type == "content":
                    delta = event.get("delta", "")
                    if enable_thinking and not thinking_finished:
                        thinking_finished = True
                        _render_finished_thinking(
                            thinking_container,
                            "".join(collected_thinking).strip(),
                        )
                        thinking_box = None

                    if delta:
                        collected_content.append(delta)
                        status_box.markdown("".join(collected_content) + " ▌")

                elif ev_type == "error":
                    status_box.error(event.get("message", "Unbekannter API-Fehler"))
                    return

                elif ev_type == "done":
                    break

        except Exception as exc:
            status_box.error(f"Fehler beim Streamen von der API: {exc}")
            return

        thinking_text = "".join(collected_thinking).strip()
        answer_text = "".join(collected_content).strip()

        if enable_thinking and not thinking_finished:
            _render_finished_thinking(thinking_container, thinking_text)

        if answer_text:
            status_box.markdown(answer_text)
        else:
            status_box.warning("Modell hat keine Textantwort zurückgegeben.")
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
