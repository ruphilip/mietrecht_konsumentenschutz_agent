import pytest
import pandas as pd


@pytest.fixture
def sample_retrieved_docs():
    return [
        {
            "kurztitel": "OR",
            "sr_nummer": "220",
            "artikel_nummer": "Art. 257d",
            "text": "Ist der Mieter nach der Übernahme der Sache mit der Zahlung fälliger Mietzinse im Rückstand...",
        },
        {
            "kurztitel": "VMWG",
            "sr_nummer": "221.213.11",
            "artikel_nummer": "Art. 12 Abs. 1",
            "text": "Als Erhöhung des Mietzinses gilt...",
        },
        {
            "kurztitel": "ZGB",
            "sr_nummer": "210",
            "artikel_nummer": "Art. 1",
            "text": "Das Gesetz findet auf alle Rechtsfragen Anwendung...",
        },
    ]


@pytest.fixture
def sample_fedlex_df():
    return pd.DataFrame(
        [
            {
                "SR_Nummer": "220",
                "Titel": "Bundesgesetz betreffend die Ergänzung des Schweizerischen Zivilgesetzbuches",
                "Abkuerzung": "OR",
                "SR_URI": "https://fedlex.data.admin.ch/eli/cc/27/317_321_377",
                "consolidation": "https://fedlex.data.admin.ch/eli/cc/27/317_321_377/20260101",
                "dateApplicability": "2026-01-01",
                "fileUrl": "https://fedlex.data.admin.ch/filestore/or.html",
            },
            {
                "SR_Nummer": "210",
                "Titel": "Schweizerisches Zivilgesetzbuch",
                "Abkuerzung": "ZGB",
                "SR_URI": "https://fedlex.data.admin.ch/eli/cc/24/233_245_233",
                "consolidation": "https://fedlex.data.admin.ch/eli/cc/24/233_245_233/20260101",
                "dateApplicability": "2026-01-01",
                "fileUrl": "https://fedlex.data.admin.ch/filestore/zgb.html",
            },
        ]
    )
