from oblivion.semantic_memory import SemanticIndex
from oblivion.storage import ConversationStore


class FakeEmbedder:
    def embed(self, texts):
        vectors = {
            "My girlfriend is Cassandra and we share a call and response.": [1.0, 0.0, 0.0],
            "The application uses a local graphics card for inference.": [0.0, 1.0, 0.0],
            "Represent this sentence for searching relevant passages: Who is my partner?": [0.9, 0.1, 0.0],
            "Represent this sentence for searching relevant passages: How does local GPU inference work?": [0.0, 0.9, 0.1],
            "Initialize semantic memory retrieval.": [0.0, 0.0, 1.0],
        }
        for text in texts:
            yield vectors[text]


def test_semantic_index_retrieves_related_concepts_and_persists(tmp_path):
    store = ConversationStore(tmp_path / "semantic.sqlite3")
    relationship = store.create_conversation("Personal context")
    hardware = store.create_conversation("Local inference")
    store.add_message(
        relationship, "user",
        "My girlfriend is Cassandra and we share a call and response."
    )
    store.add_message(
        hardware, "user",
        "The application uses a local graphics card for inference."
    )

    index = SemanticIndex(store.path, embedder=FakeEmbedder())
    index.index_missing_batch()
    results = index.search("Who is my partner?", minimum_similarity=0.3)

    assert results[0]["conversation_id"] == relationship
    assert "Cassandra" in results[0]["content"]

    reopened = SemanticIndex(store.path, embedder=FakeEmbedder())
    reopened.warm_up()
    assert reopened.search("How does local GPU inference work?")[0]["conversation_id"] == hardware


def test_semantic_index_warmup_initializes_embedder(tmp_path):
    store = ConversationStore(tmp_path / "warmup.sqlite3")
    index = SemanticIndex(store.path, embedder=FakeEmbedder())

    index.warm_up()

    assert index._embedder is not None


def test_semantic_index_excludes_current_conversation(tmp_path):
    store = ConversationStore(tmp_path / "exclude.sqlite3")
    conversation_id = store.create_conversation("Current")
    store.add_message(
        conversation_id, "user",
        "My girlfriend is Cassandra and we share a call and response."
    )
    index = SemanticIndex(store.path, embedder=FakeEmbedder())
    assert index.search(
        "Who is my partner?", exclude_conversation_id=conversation_id
    ) == []


def test_semantic_index_updates_incrementally_and_cascades_deletes(tmp_path):
    store = ConversationStore(tmp_path / "incremental.sqlite3")
    conversation_id = store.create_conversation("History")
    store.add_message(
        conversation_id, "user",
        "My girlfriend is Cassandra and we share a call and response."
    )
    index = SemanticIndex(store.path, embedder=FakeEmbedder())
    index.index_missing_batch()
    assert index.search("Who is my partner?")

    store.add_message(
        conversation_id, "user",
        "The application uses a local graphics card for inference."
    )
    index.index_missing_batch()
    assert len(index.search("How does local GPU inference work?")) == 1

    store.delete_conversation(conversation_id)
    assert index.search("Who is my partner?") == []



def test_empty_history_does_not_load_embedding_model(tmp_path):
    class UnavailableEmbedder:
        def embed(self, texts):
            raise AssertionError("Embedding should not run without prior messages.")

    store = ConversationStore(tmp_path / "empty.sqlite3")
    current_id = store.create_conversation("Only conversation")
    store.add_message(current_id, "user", "First message in this database.")
    index = SemanticIndex(store.path, embedder=UnavailableEmbedder())

    assert index.search(
        "Anything relevant?", exclude_conversation_id=current_id
    ) == []
