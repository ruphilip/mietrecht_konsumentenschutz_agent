from __future__ import annotations

from dataclasses import dataclass

from ollama import Client as OllamaClient

DEFAULT_OLLAMA_HOST = "http://localhost:11434"

# Sinnvolle Kandidatenliste für Schweizer Rechts-RAG, Deutsch & Tool-Calling
CANDIDATE_MODELS: list[str] = [
    "qwen3.8:27b-mlx",
    "qwen3.5:9b-mlx",
    "qwen3.5:9b",
    "qwen3.5:4b",
    "qwen3:8b",
    "gemma4:12b-mlx",
    "gemma4:12b",
    "gemma4:e4b",
    "llama3.1:8b",
]


@dataclass
class OllamaStatus:
    is_running: bool
    host: str
    installed_models: list[str]
    available_candidates: list[str]
    missing_candidates: list[str]
    error: str | None = None


def _extract_model_names(list_response: object) -> list[str]:
    """Extrahiert Modellnamen robust aus Dict- oder Pydantic-Antworten von client.list()."""
    if isinstance(list_response, dict):
        raw_models = list_response.get("models") or []
    else:
        raw_models = getattr(list_response, "models", None) or []

    names: list[str] = []
    for item in raw_models:
        if isinstance(item, dict):
            name = item.get("model") or item.get("name") or ""
        else:
            name = getattr(item, "model", None) or getattr(item, "name", None) or ""
        if name:
            names.append(str(name).strip())
    return names


def _normalize_tag(name: str) -> str:
    """Normalisiert Namen für Vergleiche (entfernt ':latest' und kleinschreibt)."""
    n = name.strip().lower()
    if n.endswith(":latest"):
        n = n[: -len(":latest")]
    return n


def check_ollama_and_models(
    candidate_models: list[str] | None = None,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = 3.0,
) -> OllamaStatus:
    """Prüft, ob Ollama läuft und welche Kandidatenmodelle lokal verfügbar sind."""
    candidates = candidate_models if candidate_models is not None else CANDIDATE_MODELS
    client = OllamaClient(host=host, timeout=timeout)

    try:
        resp = client.list()
        installed = _extract_model_names(resp)
        installed_norm = {_normalize_tag(m): m for m in installed}

        available: list[str] = []
        missing: list[str] = []

        for cand in candidates:
            cand_norm = _normalize_tag(cand)
            if cand_norm in installed_norm:
                # Originalnamen aus Ollama übernehmen (z. B. inkl. Tag)
                matched = installed_norm[cand_norm]
                if matched not in available:
                    available.append(matched)
            else:
                missing.append(cand)

        return OllamaStatus(
            is_running=True,
            host=host,
            installed_models=installed,
            available_candidates=available,
            missing_candidates=missing,
            error=None,
        )

    except Exception as exc:
        return OllamaStatus(
            is_running=False,
            host=host,
            installed_models=[],
            available_candidates=[],
            missing_candidates=list(candidates),
            error=str(exc),
        )