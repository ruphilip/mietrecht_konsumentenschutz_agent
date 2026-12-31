from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ingest.fedlex import _safe, _sr_str, check_query_result, download_html


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("221.213.11", "221.213.11"),
        ("OR / ZGB", "OR_ZGB"),
        ("  test  ", "test"),
        ("SR: 220 (OR)", "SR_220_OR"),
    ],
)
def test_safe_filename(raw, expected):
    assert _safe(raw) == expected


def test_sr_str():
    assert _sr_str(" 944.0 ") == "944.0"
    assert _sr_str(220) == "220"


def test_check_query_result_valid_subset(sample_fedlex_df, monkeypatch, capsys):
    # Mock requests.get für die Stichprobe
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "<html><body>Schweizerisches Zivilgesetzbuch OR ZGB</body></html>"
    monkeypatch.setattr("ingest.fedlex.requests.get", lambda *args, **kwargs: mock_resp)

    subset_expected = {"220": "OR", "210": "ZGB"}
    check_query_result(sample_fedlex_df, expected=subset_expected, sample_size=2)

    out = capsys.readouterr().out
    assert "Alle erwarteten SR-Nummern vorhanden" in out
    assert "Pro SR-Nummer genau ein SR-Eintrag" in out
    assert "Pro Gesetz genau eine Version" in out


def test_check_query_result_empty(capsys):
    check_query_result(pd.DataFrame(), expected={"220": "OR"})
    out = capsys.readouterr().out
    assert "Abfrage liefert 0 Zeilen" in out


def test_download_html_creates_files(tmp_path: Path, sample_fedlex_df, monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"<html><body>Gesetzestext</body></html>"

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    monkeypatch.setattr("ingest.fedlex.requests.Session", lambda: mock_session)
    monkeypatch.setattr("ingest.fedlex.time.sleep", lambda *_: None)

    log_df = download_html(sample_fedlex_df, out_dir=tmp_path, overwrite=True)

    assert len(log_df) == 2
    assert (log_df["status"] == "ok").all()
    assert (tmp_path / "220_OR.html").exists()
    assert (tmp_path / "210_ZGB.html").exists()
    assert (tmp_path / "_download_log.csv").exists()
