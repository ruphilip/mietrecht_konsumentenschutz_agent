import pytest

from eval.eval_gold_v2 import (
    _article_base_key,
    _article_key,
    _dedupe_preserve_order,
    _estimate_num_ctx,
    _format_contexts,
    _normalize_article,
    _normalize_sr,
    _strip_think_tags,
    compute_average_precision,
    compute_retrieval_metrics,
)


def test_normalize_sr():
    assert _normalize_sr(" 221. 213.11 ") == "221.213.11"
    assert _normalize_sr(None) == ""
    assert _normalize_sr(220) == "220"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Art. 257d", "257d"),
        ("Artikel 12 Abs. 2", "12 abs. 2"),
        ("art.  5", "5"),
        ("", ""),
    ],
)
def test_normalize_article(raw, expected):
    assert _normalize_article(raw) == expected


@pytest.mark.parametrize(
    "item, expected",
    [
        ({"sr_nummer": "220 ", "artikel_nummer": "Art. 257d"}, ("220", "257d")),
        (
            {"sr_nummer": "221.213.11", "artikel_nummer": "Artikel 12 Abs. 2"},
            ("221.213.11", "12 abs. 2"),
        ),
    ],
)
def test_article_key(item, expected):
    assert _article_key(item) == expected


@pytest.mark.parametrize(
    "pair, expected",
    [
        (("220", "257d abs. 1"), ("220", "257d")),
        (("220", "257d lit. a"), ("220", "257d")),
        (("210", "1 absatz 2"), ("210", "1")),
        (("210", "1"), ("210", "1")),
    ],
)
def test_article_base_key(pair, expected):
    assert _article_base_key(pair) == expected


def test_dedupe_preserve_order():
    pairs = [("220", "257d"), ("210", "1"), ("220", "257d"), ("220", "259a")]
    assert _dedupe_preserve_order(pairs) == [("220", "257d"), ("210", "1"), ("220", "259a")]


def test_strip_think_tags():
    raw = "<think>Interne Überlegung...</think>\nDie Antwort ist Art. 257d OR."
    assert _strip_think_tags(raw) == "Die Antwort ist Art. 257d OR."


def test_strip_think_tags_no_tags():
    raw = "Direkte Antwort ohne Think-Block."
    assert _strip_think_tags(raw) == raw


def test_format_contexts_with_and_without_kurztitel(sample_retrieved_docs):
    with_title = _format_contexts(sample_retrieved_docs[:1], include_kurztitel=True)
    without_title = _format_contexts(sample_retrieved_docs[:1], include_kurztitel=False)

    assert "[OR SR 220 Art. 257d]" in with_title
    assert "[SR 220 Art. 257d]" in without_title
    assert "OR SR 220" not in without_title


def test_estimate_num_ctx_bounds():
    assert _estimate_num_ctx("kurzer text", min_ctx=4096, max_ctx=8192) == 4096
    assert _estimate_num_ctx("a" * 50000, min_ctx=4096, max_ctx=8192) == 8192


def test_compute_average_precision_standard():
    # Treffer auf Rang 1 und Rang 3 -> AP = (1/1 + 2/3) / 2 = 5/6
    retrieved = [("220", "257a"), ("220", "999"), ("220", "257d")]
    expected = {("220", "257a"), ("220", "257d")}
    assert compute_average_precision(retrieved, expected) == pytest.approx(5 / 6)


def test_compute_average_precision_empty_expected():
    assert compute_average_precision([], set()) == 1.0
    assert compute_average_precision([("220", "1")], set()) == 0.0


def test_compute_retrieval_metrics_exact_hit(sample_retrieved_docs):
    expected = [{"sr_nummer": "220", "artikel_nummer": "Art. 257d"}]
    metrics = compute_retrieval_metrics(sample_retrieved_docs, expected)

    assert metrics["exact_article_hit"] is True
    assert metrics["base_article_hit"] is True
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["map"] == 1.0
    assert metrics["missing_articles"] == []


def test_compute_retrieval_metrics_base_hit_only():
    retrieved = [
        {"sr_nummer": "220", "artikel_nummer": "Art. 257d Abs. 1"},
        {"sr_nummer": "210", "artikel_nummer": "Art. 1"},
    ]
    expected = [{"sr_nummer": "220", "artikel_nummer": "Art. 257d"}]

    metrics = compute_retrieval_metrics(retrieved, expected)
    assert metrics["exact_article_hit"] is False
    assert metrics["base_article_hit"] is True
    assert metrics["recall"] == 0.0
    assert metrics["mrr"] == 0.0
