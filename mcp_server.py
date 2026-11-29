from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

QDRANT_PATH = Path("data/qdrant_local")
FTS_DB_PATH = Path("data/fedlex_fts/fedlex_fts.sqlite")
COLLECTION_NAME = "fedlex_gesetze"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

mcp = FastMCP("Fedlex Rechts-Tools")


@lru_cache(maxsize=1)
def _get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_qdrant() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_PATH))


def _get_fts_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(FTS_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _format_query(query: str) -> str:
    if "e5" in EMBEDDING_MODEL.lower():
        return f"query: {query}"
    return query


def _to_safe_fts_query(raw_query: str) -> str:
    """Wandelt normale Suchbegriffe in einen robusten FTS5-Ausdruck um, falls Operatoren/Satzzeichen stören."""
    tokens = re.findall(r"\w+", raw_query, flags=re.UNICODE)
    if not tokens:
        return ""
    return " AND ".join(f'"{tok}"' for tok in tokens)


def _run_fts_select(
    conn: sqlite3.Connection,
    fts_expr: str,
    limit: int,
    sr_nummer: str | None = None,
    sprache: str | None = "de",
) -> list[sqlite3.Row]:
    sql = """
        SELECT
            a.sr_nummer,
            a.gesetz_titel,
            a.kurztitel,
            a.erlass_und_stand,
            a.sprache,
            a.artikel_id,
            a.artikel_nummer,
            a.artikel_titel,
            a.body_text,
            a.fussnoten_json,
            a.source_file,
            snippet(articles_fts, 5, '[', ']', ' … ', 28) AS ausschnitt,
            bm25(articles_fts, 2.0, 2.0, 3.0, 4.0, 4.0, 1.0, 0.5) AS bm25_score
        FROM articles_fts
        JOIN articles a ON a.id = articles_fts.rowid
        WHERE articles_fts MATCH ?
    """
    params: list[Any] = [fts_expr]

    if sr_nummer and sr_nummer.strip():
        sql += " AND a.sr_nummer = ?"
        params.append(sr_nummer.strip())

    if sprache and sprache.strip() and sprache.strip().lower() != "alle":
        sql += " AND a.sprache = ?"
        params.append(sprache.strip().lower())

    sql += " ORDER BY bm25_score ASC LIMIT ?"
    params.append(max(1, min(limit, 20)))

    return conn.execute(sql, params).fetchall()


@mcp.tool()
def search_gesetze(
    query: str,
    top_k: int = 5,
    sr_nummer: str | None = None,
    sprache: str | None = "de",
) -> list[dict[str, Any]]:
    """Durchsucht die indexierten Schweizer Gesetze (Fedlex) semantisch (Qdrant + FastEmbed) nach passenden Artikeln."""
    embedder = _get_embedder()
    qdrant = _get_qdrant()

    if not qdrant.collection_exists(COLLECTION_NAME):
        return []

    query_vec = next(iter(embedder.embed([_format_query(query)]))).tolist()

    must_conditions = []
    if sr_nummer and sr_nummer.strip():
        must_conditions.append(
            FieldCondition(key="sr_nummer", match=MatchValue(value=sr_nummer.strip()))
        )
    if sprache and sprache.strip() and sprache.strip().lower() != "alle":
        must_conditions.append(
            FieldCondition(key="sprache", match=MatchValue(value=sprache.strip().lower()))
        )

    query_filter = Filter(must=must_conditions) if must_conditions else None

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        query_filter=query_filter,
        limit=max(1, min(top_k, 20)),
    )

    results: list[dict[str, Any]] = []
    for point in response.points:
        p = point.payload or {}
        results.append(
            {
                "source": "qdrant_vector",
                "score": round(float(point.score), 4),
                "sr_nummer": p.get("sr_nummer", ""),
                "kurztitel": p.get("kurztitel", "") or p.get("gesetz_titel", ""),
                "artikel_nummer": p.get("artikel_nummer", ""),
                "artikel_titel": p.get("artikel_titel", ""),
                "sprache": p.get("sprache", ""),
                "text": p.get("text", ""),
                "fussnoten": p.get("fussnoten", []),
            }
        )
    return results


@mcp.tool()
def search_gesetze_fts(
    query: str,
    top_k: int = 5,
    sr_nummer: str | None = None,
    sprache: str | None = "de",
) -> list[dict[str, Any]]:
    """Volltextsuche (SQLite FTS5) in den Fedlex-Artikeln für exakte Begriffe, Nummern, Abkürzungen oder FTS5-Operatoren (AND, OR, NOT, "Phrase")."""
    if not FTS_DB_PATH.exists():
        return []

    conn = _get_fts_conn()
    try:
        try:
            rows = _run_fts_select(conn, query, limit=top_k, sr_nummer=sr_nummer, sprache=sprache)
        except sqlite3.OperationalError:
            fallback_expr = _to_safe_fts_query(query)
            if not fallback_expr:
                return []
            rows = _run_fts_select(
                conn, fallback_expr, limit=top_k, sr_nummer=sr_nummer, sprache=sprache
            )

        results: list[dict[str, Any]] = []
        for row in rows:
            try:
                fussnoten = json.loads(row["fussnoten_json"] or "[]")
            except json.JSONDecodeError:
                fussnoten = []

            titel = row["kurztitel"] or row["gesetz_titel"]
            art_nr = row["artikel_nummer"]
            art_titel = row["artikel_titel"]
            header = f"{titel} | SR {row['sr_nummer']} | {art_nr} {art_titel}".strip()
            full_text = f"{header}\n{row['body_text']}"

            results.append(
                {
                    "source": "sqlite_fts5",
                    "bm25_score": round(float(row["bm25_score"]), 4),
                    "sr_nummer": row["sr_nummer"],
                    "kurztitel": titel,
                    "artikel_nummer": art_nr,
                    "artikel_titel": art_titel,
                    "sprache": row["sprache"],
                    "ausschnitt": row["ausschnitt"],
                    "text": full_text,
                    "fussnoten": fussnoten,
                }
            )
        return results
    finally:
        conn.close()


@mcp.tool()
def get_artikel_fts(
    sr_nummer: str,
    artikel_nummer: str,
    sprache: str | None = "de",
) -> list[dict[str, Any]]:
    """Ruft gezielt einen Artikel nach SR-Nummer und Artikelnummer aus der SQLite-Datenbank ab."""
    if not FTS_DB_PATH.exists():
        return []

    norm_art = artikel_nummer.strip()
    if not norm_art.lower().startswith("art."):
        norm_art = f"Art. {norm_art}"

    conn = _get_fts_conn()
    try:
        sql = """
            SELECT
                sr_nummer,
                gesetz_titel,
                kurztitel,
                erlass_und_stand,
                sprache,
                artikel_nummer,
                artikel_titel,
                body_text,
                fussnoten_json
            FROM articles
            WHERE sr_nummer = ? AND LOWER(artikel_nummer) = LOWER(?)
        """
        params: list[Any] = [sr_nummer.strip(), norm_art]

        if sprache and sprache.strip() and sprache.strip().lower() != "alle":
            sql += " AND sprache = ?"
            params.append(sprache.strip().lower())

        rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                fussnoten = json.loads(row["fussnoten_json"] or "[]")
            except json.JSONDecodeError:
                fussnoten = []
            titel = row["kurztitel"] or row["gesetz_titel"]
            out.append(
                {
                    "source": "sqlite_fts5",
                    "sr_nummer": row["sr_nummer"],
                    "kurztitel": titel,
                    "artikel_nummer": row["artikel_nummer"],
                    "artikel_titel": row["artikel_titel"],
                    "sprache": row["sprache"],
                    "text": f"{titel} | SR {row['sr_nummer']} | {row['artikel_nummer']} {row['artikel_titel']}\n{row['body_text']}",
                    "fussnoten": fussnoten,
                }
            )
        return out
    finally:
        conn.close()


@mcp.tool()
def list_gesetze() -> list[dict[str, Any]]:
    """Listet alle aktuell in Qdrant indexierten Gesetze mit SR-Nummer, Titel und Artikelanzahl auf."""
    qdrant = _get_qdrant()
    if not qdrant.collection_exists(COLLECTION_NAME):
        return []

    summary: dict[tuple[str, str], dict[str, Any]] = {}
    next_offset = None

    while True:
        points, next_offset = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            limit=250,
            offset=next_offset,
            with_payload=["sr_nummer", "kurztitel", "gesetz_titel", "sprache"],
            with_vectors=False,
        )
        for pt in points:
            p = pt.payload or {}
            sr = p.get("sr_nummer", "")
            lang = p.get("sprache", "")
            key = (sr, lang)
            if key not in summary:
                summary[key] = {
                    "sr_nummer": sr,
                    "kurztitel": p.get("kurztitel", "") or p.get("gesetz_titel", ""),
                    "sprache": lang,
                    "anzahl_chunks": 0,
                }
            summary[key]["anzahl_chunks"] += 1

        if next_offset is None:
            break

    return sorted(summary.values(), key=lambda x: (x["sr_nummer"], x["sprache"]))


if __name__ == "__main__":
    mcp.run(transport="stdio")