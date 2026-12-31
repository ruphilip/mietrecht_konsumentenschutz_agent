from unittest.mock import MagicMock

from main import wait_for_api


def test_wait_for_api_success(monkeypatch):
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp

    monkeypatch.setattr("main.urllib.request.urlopen", lambda url, timeout=1: mock_resp)
    assert wait_for_api("http://127.0.0.1:8000/docs", mock_proc, timeout=2) is True


def test_wait_for_api_process_crashed():
    mock_proc = MagicMock()
    mock_proc.poll.return_value = 1  # Prozess beendet

    assert wait_for_api("http://127.0.0.1:8000/docs", mock_proc, timeout=2) is False
