from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Tag

DATA_DIR = Path("data/fedlex_html")
DB_PATH = Path("data/fedlex_fts/fedlex_fts.sqlite")


@dataclass
class ArticleRecord:
    sr_nummer: str
    gesetz_titel: str
    kurztitel: str
    erlass_und_stand: str
    sprache: str
    artikel_id: str
    artikel_nummer: str
    artikel_titel: str
    body_text: str
    fussnoten_text: str
    fussnoten_json: str
    source_file: str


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


def parse_html_file(file_path: Path, base_dir: Path = DATA_DIR) -> list[ArticleRecord]:
    html_content = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html_content, "lxml")

    preface = _extract_preface_metadata(soup)
    sprache = _detect_language(soup, file_path)
    rel_path = str(file_path.relative_to(base_dir))

    records: list[ArticleRecord] = []
    for article in soup.select("main#maintext article, article[id^='art_']"):
        art_id = article.get("id", "")
        art_nr, art_titel = _parse_article_heading(article)
        body_text, footnotes = _extract_article_body_and_footnotes(article)
        if not body_text:
            continue

        records.append(
            ArticleRecord(
                sr_nummer=preface["sr_nummer"],
                gesetz_titel=preface["gesetz_titel"],
                kurztitel=preface["kurztitel"],
                erlass_und_stand=preface["erlass_und_stand"],
                sprache=sprache,
                artikel_id=art_id,
                artikel_nummer=art_nr,
                artikel_titel=art_titel,
                body_text=body_text,
                fussnoten_text="\n".join(footnotes),
                fussnoten_json=json.dumps(footnotes, ensure_ascii=False),
                source_file=rel_path,
            )
        )

    return records


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sr_nummer TEXT NOT NULL DEFAULT '',
            gesetz_titel TEXT NOT NULL DEFAULT '',
            kurztitel TEXT NOT NULL DEFAULT '',
            erlass_und_stand TEXT NOT NULL DEFAULT '',
            sprache TEXT NOT NULL DEFAULT '',
            artikel_id TEXT NOT NULL DEFAULT '',
            artikel_nummer TEXT NOT NULL DEFAULT '',
            artikel_titel TEXT NOT NULL DEFAULT '',
            body_text TEXT NOT NULL DEFAULT '',
            fussnoten_text TEXT NOT NULL DEFAULT '',
            fussnoten_json TEXT NOT NULL DEFAULT '[]',
            source_file TEXT NOT NULL DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_articles_sr_lang
            ON articles (sr_nummer, sprache);

        CREATE INDEX IF NOT EXISTS idx_articles_source_file
            ON articles (source_file);

        -- FTS5 Volltext-Tabelle (External Content verknüpft mit 'articles')
        CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
            sr_nummer,
            gesetz_titel,
            kurztitel,
            artikel_nummer,
            artikel_titel,
            body_text,
            fussnoten_text,
            sprache UNINDEXED,
            source_file UNINDEXED,
            content='articles',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );

        -- Trigger halten FTS5 synchron mit 'articles'
        CREATE TRIGGER IF NOT EXISTS articles_ai AFTER INSERT ON articles BEGIN
            INSERT INTO articles_fts (
                rowid, sr_nummer, gesetz_titel, kurztitel,
                artikel_nummer, artikel_titel, body_text, fussnoten_text,
                sprache, source_file
            ) VALUES (
                new.id, new.sr_nummer, new.gesetz_titel, new.kurztitel,
                new.artikel_nummer, new.artikel_titel, new.body_text, new.fussnoten_text,
                new.sprache, new.source_file
            );
        END;

        CREATE TRIGGER IF NOT EXISTS articles_ad AFTER DELETE ON articles BEGIN
            INSERT INTO articles_fts (
                articles_fts, rowid, sr_nummer, gesetz_titel, kurztitel,
                artikel_nummer, artikel_titel, body_text, fussnoten_text,
                sprache, source_file
            ) VALUES (
                'delete', old.id, old.sr_nummer, old.gesetz_titel, old.kurztitel,
                old.artikel_nummer, old.artikel_titel, old.body_text, old.fussnoten_text,
                old.sprache, old.source_file
            );
        END;

        CREATE TRIGGER IF NOT EXISTS articles_au AFTER UPDATE ON articles BEGIN
            INSERT INTO articles_fts (
                articles_fts, rowid, sr_nummer, gesetz_titel, kurztitel,
                artikel_nummer, artikel_titel, body_text, fussnoten_text,
                sprache, source_file
            ) VALUES (
                'delete', old.id, old.sr_nummer, old.gesetz_titel, old.kurztitel,
                old.artikel_nummer, old.artikel_titel, old.body_text, old.fussnoten_text,
                old.sprache, old.source_file
            );
            INSERT INTO articles_fts (
                rowid, sr_nummer, gesetz_titel, kurztitel,
                artikel_nummer, artikel_titel, body_text, fussnoten_text,
                sprache, source_file
            ) VALUES (
                new.id, new.sr_nummer, new.gesetz_titel, new.kurztitel,
                new.artikel_nummer, new.artikel_titel, new.body_text, new.fussnoten_text,
                new.sprache, new.source_file
            );
        END;
        """
    )
    conn.commit()


def build_fts_database(
    data_dir: Path = DATA_DIR,
    db_path: Path = DB_PATH,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    html_files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".html", ".htm"}
    )

    conn = sqlite3.connect(str(db_path))
    try:
        init_db(conn)
        total_articles = 0

        for file_path in html_files:
            rel_path = str(file_path.relative_to(data_dir))
            records = parse_html_file(file_path, data_dir)

            with conn:
                conn.execute("DELETE FROM articles WHERE source_file = ?", (rel_path,))
                conn.executemany(
                    """
                    INSERT INTO articles (
                        sr_nummer, gesetz_titel, kurztitel, erlass_und_stand,
                        sprache, artikel_id, artikel_nummer, artikel_titel,
                        body_text, fussnoten_text, fussnoten_json, source_file
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            r.sr_nummer,
                            r.gesetz_titel,
                            r.kurztitel,
                            r.erlass_und_stand,
                            r.sprache,
                            r.artikel_id,
                            r.artikel_nummer,
                            r.artikel_titel,
                            r.body_text,
                            r.fussnoten_text,
                            r.fussnoten_json,
                            r.source_file,
                        )
                        for r in records
                    ],
                )
            total_articles += len(records)

        conn.execute("INSERT INTO articles_fts(articles_fts) VALUES('optimize')")
        conn.commit()
        print(
            f"Fertig: {len(html_files)} HTML-Dateien -> {total_articles} Artikel in '{db_path}'."
        )
    finally:
        conn.close()


if __name__ == "__main__":
    build_fts_database()