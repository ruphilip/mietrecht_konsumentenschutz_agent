import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from eval.generate_eval_dataset import (
    GeneratedQA,
    QABatch,
    _clean_json_response,
    generate_dataset,
)


def test_clean_json_response():
    raw = '<think>Plane JSON...</think>{"items": []}'
    assert _clean_json_response(raw) == '{"items": []}'


def test_generated_qa_validation_ok():
    qa = GeneratedQA(
        question="Was gilt bei Zahlungsrückstand?",
        ground_truth="Gemäss Art. 257d OR kann der Vermieter...",
        question_type="faktenfrage",
    )
    assert qa.question_type == "faktenfrage"


def test_generated_qa_validation_invalid_type():
    with pytest.raises(ValidationError):
        GeneratedQA(
            question="Ungültiger Typ?",
            ground_truth="Test",
            question_type="sonstiges",
        )


def test_generate_dataset_mocked(tmp_path: Path, monkeypatch):
    fake_articles = [
        {
            "sr_nummer": "220",
            "artikel_nummer": "Art. 257d",
            "kurztitel": "OR",
            "text": "Zahlungsrückstand des Mieters...",
        }
    ]
    monkeypatch.setattr(
        "eval.generate_eval_dataset.load_all_articles", lambda qdrant: fake_articles
    )
    monkeypatch.setattr("eval.generate_eval_dataset.QdrantClient", lambda path: MagicMock())

    fake_batch = QABatch(
        items=[
            GeneratedQA(
                question="Wann darf der Vermieter wegen Zahlungsrückstand kündigen?",
                ground_truth="Nach schriftlicher Fristansetzung gemäss Art. 257d OR.",
                question_type="faktenfrage",
            ),
            GeneratedQA(
                question="Mein Mieter hat die Miete nicht bezahlt, was nun?",
                ground_truth="Frist setzen gemäss Art. 257d OR.",
                question_type="alltagsfall",
            ),
        ]
    )
    fake_resp = SimpleNamespace(
        message=SimpleNamespace(content=fake_batch.model_dump_json())
    )
    mock_ollama = MagicMock()
    mock_ollama.chat.return_value = fake_resp
    monkeypatch.setattr(
        "eval.generate_eval_dataset.OllamaClient", lambda host: mock_ollama
    )

    out_file = tmp_path / "eval_dataset.json"
    generate_dataset(output_path=out_file, max_articles=1, questions_per_article=2, seed=42)

    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    # 2 generierte + 2 Negativ-Tests
    assert len(data) == 4
    assert data[0]["expected_articles"] == [{"sr_nummer": "220", "artikel_nummer": "Art. 257d"}]
    assert data[-1]["question_type"] == "nicht im Gesetzestext"
