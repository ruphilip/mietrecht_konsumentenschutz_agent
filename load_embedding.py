from fastembed import TextEmbedding


def load_embedding_model():
    """Lädt das Embedding-Modell für die semantische Suche."""
    TextEmbedding(
        model_name="intfloat/multilingual-e5-large",
        cache_dir="./meine_fastembed_modelle",
    )
