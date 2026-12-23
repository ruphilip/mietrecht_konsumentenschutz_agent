from __future__ import annotations

import re
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Tag
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

from config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EXPECTED,
    HTML_DATA_DIR,
    QDRANT_PATH,
)

# Load the download log CSV once at the module level
df_download_log = pd.read_csv("data/fedlex_html/_download_log.csv", dtype={"SR_Nummer": str})


@dataclass
class LawChunk:
    point_id: str
    text: str
    sr_nummer: str
    gesetz_titel: str
    kurztitel: str
    erlass_und_stand: str
    sprache: str
    artikel_id: str
    artikel_nummer: str
    artikel_titel: str
    source_file: str
    fussnoten: list[str]


def _clean_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _detect_language(soup: BeautifulSoup, file_path: Path) -> str:
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        t = title_tag.string.strip().lower()
        for lang in ("de", "fr", "it", "en", "rm"):
            if t.endswith(f"-{lang}") or t == lang:
                return lang
    parts = [p.lower() for p in file_path.parts]
    for lang in ("de", "fr", "it", "en", "rm"):
        if lang in parts:
            return lang
    return "unknown"


def _extract_preface_metadata(soup: BeautifulSoup) -> dict[str, str]:
    preface = soup.select_one("#lawcontent #preface") or soup.select_one("#preface")
    sr_nummer = ""
    gesetz_titel = ""
    kurztitel = ""
    erlass_und_stand = ""

    if preface:
        sr_el = preface.select_one("p.srnummer")
        if sr_el:
            sr_nummer = _clean_ws(sr_el.get_text(" ", strip=True))

        h1_el = preface.select_one("h1.erlasstitel")
        if h1_el:
            for br in h1_el.find_all("br"):
                br.replace_with(" ")
            gesetz_titel = _clean_ws(h1_el.get_text(" ", strip=True))

        h2_el = preface.select_one("h2.erlasskurztitel")
        if h2_el:
            kurztitel = _clean_ws(h2_el.get_text(" ", strip=True))

        datum_el = preface.select_one("p.erlassdatum")
        if datum_el:
            erlass_und_stand = _clean_ws(datum_el.get_text(" ", strip=True))

    return {
        "sr_nummer": sr_nummer,
        "gesetz_titel": gesetz_titel,
        "kurztitel": kurztitel,
        "erlass_und_stand": erlass_und_stand,
    }


def _parse_article_heading(article: Tag) -> tuple[str, str]:
    heading_el = article.select_one("h6.heading, h5.heading, h4.heading")
    if not heading_el:
        return article.get("id", ""), ""

    raw = _clean_ws(heading_el.get_text(" ", strip=True))
    match = re.match(r"^(Art\.\s*\d+[a-zbis]*)\s*(.*)$", raw, flags=re.IGNORECASE)
    if match:
        return _clean_ws(match.group(1)), _clean_ws(match.group(2))
    return raw, ""


def _extract_article_body_and_footnotes(article: Tag) -> tuple[str, list[str]]:
    footnotes: list[str] = []
    for fn_p in article.select(".footnotes p"):
        fn_text = _clean_ws(fn_p.get_text(" ", strip=True))
        if fn_text:
            footnotes.append(fn_text)

    body_container = article.select_one(".collapseable") or article
    lines: list[str] = []

    for child in body_container.children:
        if not isinstance(child, Tag):
            continue
        if "footnotes" in child.get("class", []):
            continue

        if child.name == "p" and "absatz" in child.get("class", []):
            p_copy = BeautifulSoup(str(child), "lxml")
            for sup in p_copy.find_all("sup"):
                sup.decompose()
            line = _clean_ws(p_copy.get_text(" ", strip=True))
            if line:
                lines.append(line)

        elif child.name == "dl":
            for dt in child.find_all("dt", recursive=False):
                dd = dt.find_next_sibling("dd")
                dt_txt = _clean_ws(dt.get_text(" ", strip=True))
                dd_txt = _clean_ws(dd.get_text(" ", strip=True)) if dd else ""
                if dt_txt or dd_txt:
                    lines.append(f"  {dt_txt} {dd_txt}".strip())

    return "\n".join(lines), footnotes


def parse_html_file(file_path: Path, base_dir: Path = HTML_DATA_DIR) -> list[LawChunk]:
    html_content = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html_content, "lxml")

    preface_meta = _extract_preface_metadata(soup)
    sprache = _detect_language(soup, file_path)
    rel_path = str(file_path.relative_to(base_dir))

    chunks: list[LawChunk] = []
    for article in soup.select("main#maintext article, article[id^='art_']"):
        art_id = article.get("id", "")
        art_nr, art_titel = _parse_article_heading(article)
        body_text, footnotes = _extract_article_body_and_footnotes(article)
        if not body_text:
            continue

        context_prefix = " | ".join(
            part
            for part in [
                preface_meta["kurztitel"] or preface_meta["gesetz_titel"],
                f"SR {preface_meta['sr_nummer']}" if preface_meta["sr_nummer"] else "",
                f"{art_nr} {art_titel}".strip(),
            ]
            if part
        )
        full_text = f"{context_prefix}\n{body_text}" if context_prefix else body_text

        uid_seed = f"{rel_path}:{art_id}:{art_nr}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, uid_seed))

        chunks.append(
            LawChunk(
                point_id=point_id,
                text=full_text,
                sr_nummer=preface_meta["sr_nummer"],
                gesetz_titel=preface_meta["gesetz_titel"],
                kurztitel=EXPECTED.get(preface_meta["sr_nummer"]),#preface_meta["kurztitel"],
                erlass_und_stand=preface_meta["erlass_und_stand"],
                sprache=sprache,
                artikel_id=art_id,
                artikel_nummer=art_nr,
                artikel_titel=art_titel,
                source_file=df_download_log[df_download_log["SR_Nummer"] == preface_meta["sr_nummer"]].url.values[0],
                fussnoten=footnotes,
            )
        )

    return chunks


def batched(items: list[LawChunk], batch_size: int = 64) -> Iterable[list[LawChunk]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ingest_directory(
    data_dir: Path = HTML_DATA_DIR,
    qdrant_path: Path = QDRANT_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
) -> None:
    qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_path))
    embedder = TextEmbedding(model_name=model_name, cache_dir="./meine_fastembed_modelle", local_files_only=True)

    # Dimension dynamisch aus dem geladenen Modell bestimmen
    sample_vec = next(iter(embedder.embed(["test"])))
    ensure_collection(client, collection_name, vector_size=len(sample_vec))

    html_files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".html", ".htm"}
    )

    all_chunks: list[LawChunk] = []
    for file_path in html_files:
        all_chunks.extend(parse_html_file(file_path, data_dir))

    for chunk_batch in tqdm(batched(all_chunks, batch_size=64), total=len(all_chunks)//64 + 1, desc="Ingesting chunks"):
        # E5-Modelle profitieren beim Indexieren von "passage: "
        passages = [f"passage: {c.text}" for c in chunk_batch]
        vectors = [vec.tolist() for vec in embedder.embed(passages)]

        points = [
            PointStruct(
                id=chunk.point_id,
                vector=vec,
                payload=asdict(chunk),
            )
            for chunk, vec in zip(chunk_batch, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points)

    print(f"Fertig: {len(html_files)} Dateien -> {len(all_chunks)} Chunks in '{qdrant_path}'.")


if __name__ == "__main__":
    ingest_directory()