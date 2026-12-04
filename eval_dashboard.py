from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


def _discover_result_files() -> list[Path]:
    files = sorted(Path(".").glob("eval_results*.json"))
    return [f for f in files if f.is_file()]


def _load_records(raw_bytes: bytes | None, file_path: Path | None) -> list[dict[str, Any]]:
    if raw_bytes is not None:
        data = json.loads(raw_bytes.decode("utf-8"))
    elif file_path is not None and file_path.exists():
        data = json.loads(file_path.read_text(encoding="utf-8"))
    else:
        return []

    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return [r for r in data["results"] if isinstance(r, dict)]
    return []


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_str_list(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _normalize_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for r in records:
        unsupported = _to_str_list(r.get("unsupported_claims"))
        unfaithful = _to_str_list(r.get("unfaithful_claims"))

        claims_detail_raw = r.get("claims_detail")
        claims_detail: list[dict[str, Any]] = []
        if isinstance(claims_detail_raw, list):
            for c in claims_detail_raw:
                if isinstance(c, dict):
                    claims_detail.append(
                        {
                            "claim": str(c.get("claim", "")),
                            "faithful": bool(c.get("faithful", False)),
                            "reason": str(c.get("reason", "")),
                        }
                    )

        if not unfaithful and claims_detail:
            unfaithful = [c["claim"] for c in claims_detail if not c["faithful"] and c["claim"]]

        rec_id = str(r.get("id", ""))
        inferred_type = str(r.get("question_type") or r.get("topic") or "").strip()
        if not inferred_type:
            if rec_id.startswith("lab_"):
                inferred_type = "Arbeitsrecht"
            elif rec_id.startswith("ren_"):
                inferred_type = "Mietrecht"
            elif rec_id.startswith("con_"):
                inferred_type = "Konsumentenschutz"
            else:
                inferred_type = "allgemein"

        groundedness = _to_float(r.get("groundedness"), 0.0)
        faithfulness = _to_float(
            r.get("faithfulness") if r.get("faithfulness") is not None else groundedness,
            0.0,
        )
        relevance = _to_float(r.get("relevance"), 0.0)

        rows.append(
            {
                "id": rec_id,
                "question_type": inferred_type,
                "has_expected_articles": bool(r.get("has_expected_articles", True)),
                "recall": _to_float(r.get("recall"), 0.0),
                "mrr": _to_float(r.get("mrr"), 0.0),
                "map": _to_float(r.get("map", r.get("mrr")), 0.0),
                "groundedness": groundedness,
                "faithfulness": faithfulness,
                "relevance": relevance,
                "unsupported_claims": unsupported,
                "unsupported_count": len(unsupported),
                "unfaithful_claims": unfaithful,
                "unfaithful_count": len(unfaithful),
                "claims_detail": claims_detail,
                "claims_total": len(claims_detail),
                "reasoning": str(r.get("reasoning", "")),
                "faithfulness_summary": str(r.get("faithfulness_summary", "")),
                "answer": str(r.get("answer") or r.get("generated_answer") or ""),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="RAG Eval Dashboard", layout="wide")
    st.title("RAG Evaluation – Retrieval, Groundedness & Faithfulness")

    discovered = _discover_result_files()

    with st.sidebar:
        st.header("Datenquelle")
        selected_file: Path | None = None
        if discovered:
            options = [str(p) for p in discovered]
            default_idx = len(options) - 1
            chosen = st.selectbox("Vorhandene Eval-Datei", options=options, index=default_idx)
            selected_file = Path(chosen)
        else:
            st.info("Keine `eval_results*.json` im aktuellen Ordner gefunden.")

        uploaded = st.file_uploader("Oder JSON-Datei hochladen", type=["json"])

        st.divider()
        st.header("Filter")
        only_in_scope = st.checkbox("Nur Fälle mit erwarteten Artikeln (In-Scope)", value=False)
        only_unsupported = st.checkbox("Nur Fälle mit `unsupported_claims`", value=False)
        only_unfaithful = st.checkbox("Nur Fälle mit `unfaithful_claims`", value=False)
        max_groundedness = st.slider(
            "Max. Groundedness-Score",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
        )
        max_faithfulness = st.slider(
            "Max. Faithfulness-Score",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
        )

    raw_bytes = uploaded.getvalue() if uploaded is not None else None
    records = _load_records(raw_bytes=raw_bytes, file_path=selected_file)
    df = _normalize_df(records)

    if df.empty:
        st.warning(
            "Keine Evaluationsdaten geladen. Starte zuerst dein Evaluationsskript oder lade eine JSON-Datei hoch."
        )
        return

    all_types = sorted(df["question_type"].unique().tolist())
    selected_types = st.multiselect("Gruppen / Typen filtern", options=all_types, default=all_types)

    filtered = df[df["question_type"].isin(selected_types)].copy()
    if only_in_scope:
        filtered = filtered[filtered["has_expected_articles"]]
    if only_unsupported:
        filtered = filtered[filtered["unsupported_count"] > 0]
    if only_unfaithful:
        filtered = filtered[filtered["unfaithful_count"] > 0]
    filtered = filtered[
        (filtered["groundedness"] <= max_groundedness)
        & (filtered["faithfulness"] <= max_faithfulness)
    ]

    if filtered.empty:
        st.info("Keine Einträge passen zu den aktuellen Filterkriterien.")
        return

    # KPI-Zeile
    in_scope_df = filtered[filtered["has_expected_articles"]]
    ret_source = in_scope_df if not in_scope_df.empty else filtered

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Testfälle", len(filtered))
    c2.metric("Avg Recall", f"{ret_source['recall'].mean():.3f}")
    c3.metric("Avg MRR", f"{ret_source['mrr'].mean():.3f}")
    c4.metric("Avg MAP", f"{ret_source['map'].mean():.3f}")
    c5.metric("Avg Groundedness", f"{filtered['groundedness'].mean():.3f}")
    c6.metric("Avg Faithfulness", f"{filtered['faithfulness'].mean():.3f}")
    c7.metric("Avg Relevance", f"{filtered['relevance'].mean():.3f}")

    st.divider()

    # Zusammenfassung nach Gruppe
    col_chart, col_table = st.columns([1.2, 1.0])

    metric_cols = ["recall", "mrr", "map", "groundedness", "faithfulness", "relevance"]
    grouped = filtered.groupby("question_type", as_index=True)[metric_cols].mean().round(3)

    with col_chart:
        st.subheader("Durchschnittswerte nach Gruppe")
        st.bar_chart(grouped)

    with col_table:
        st.subheader("Kennzahlen-Tabelle nach Gruppe")
        counts = filtered.groupby("question_type")["id"].count().rename("anzahl")
        unfaith_sums = (
            filtered.groupby("question_type")["unfaithful_count"].sum().rename("unfaithful_claims")
        )
        summary_tbl = pd.concat([counts, unfaith_sums, grouped], axis=1)
        st.dataframe(summary_tbl, use_container_width=True)

    st.divider()

    # Einzelne Testfälle
    st.subheader("Einzelne Testfälle")
    display_cols = [
        "id",
        "question_type",
        "recall",
        "mrr",
        "map",
        "groundedness",
        "faithfulness",
        "relevance",
        "unsupported_count",
        "unfaithful_count",
        "faithfulness_summary",
        "reasoning",
    ]
    st.dataframe(
        filtered[display_cols].sort_values(by=["faithfulness", "groundedness", "map", "id"]),
        use_container_width=True,
        hide_index=True,
    )

    # Detail-Inspektion
    st.subheader("Detail-Inspektion")
    chosen_id = st.selectbox("Testfall auswählen", options=filtered["id"].tolist())
    row = filtered[filtered["id"] == chosen_id].iloc[0]

    m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
    m_col1.metric("Recall", f"{row['recall']:.3f}")
    m_col2.metric("MRR", f"{row['mrr']:.3f}")
    m_col3.metric("MAP", f"{row['map']:.3f}")
    m_col4.metric("Groundedness", f"{row['groundedness']:.3f}")
    m_col5.metric("Faithfulness", f"{row['faithfulness']:.3f}")
    m_col6.metric("Relevance", f"{row['relevance']:.3f}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Faithfulness-Zusammenfassung (`faithfulness_summary`):**")
        st.write(row["faithfulness_summary"] or "—")
    with c_right:
        st.markdown("**Groundedness-Begründung (`reasoning`):**")
        st.write(row["reasoning"] or "—")

    u_left, u_right = st.columns(2)
    with u_left:
        st.markdown("**Nicht quellengetreue Claims (`unfaithful_claims`):**")
        if row["unfaithful_claims"]:
            for claim in row["unfaithful_claims"]:
                st.error(claim)
        else:
            st.success("Alle Claims quellengetreu (`unfaithful_claims` leer).")

    with u_right:
        st.markdown("**Nicht belegte Aussagen (`unsupported_claims`):**")
        if row["unsupported_claims"]:
            for claim in row["unsupported_claims"]:
                st.warning(claim)
        else:
            st.success("Keine `unsupported_claims` gemeldet.")

    if row["claims_detail"]:
        st.markdown("**Claim-für-Claim-Prüfung (`claims_detail`):**")
        claims_df = pd.DataFrame(row["claims_detail"])
        st.dataframe(claims_df, use_container_width=True, hide_index=True)

    if row["answer"]:
        with st.expander("Generierte Antwort anzeigen", expanded=False):
            st.markdown(row["answer"])


if __name__ == "__main__":
    main()