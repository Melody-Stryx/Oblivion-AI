from oblivion.memory import ConversationMemory
from oblivion.storage import ConversationStore


def test_retrieves_relevant_messages_from_other_conversations(tmp_path):
    store = ConversationStore(tmp_path / "memory.sqlite3")
    old_id = store.create_conversation("Project planning")
    current_id = store.create_conversation("Current chat")
    store.add_message(old_id, "user", "We decided to use SQLite for persistent memory.")
    store.add_message(old_id, "assistant", "SQLite can store searchable conversation history.")
    store.add_message(current_id, "user", "What did we decide?")

    memory = ConversationMemory(store, enable_semantic=False)
    context = memory.context_for("What did we decide about SQLite memory?", current_id)

    assert "Project planning" in context
    assert "SQLite" in context
    assert "historical records" in context
    assert "Current chat" not in context


def test_no_memory_for_unrelated_or_too_short_query(tmp_path):
    store = ConversationStore(tmp_path / "memory.sqlite3")
    old_id = store.create_conversation("Old topic")
    store.add_message(old_id, "user", "We discussed astronomy and distant galaxies.")

    memory = ConversationMemory(store, enable_semantic=False)
    assert memory.context_for("hi there") == ""
    assert memory.context_for("quantum gardening") == ""


def test_full_text_search_ranks_exact_topic_and_tracks_renames(tmp_path):
    store = ConversationStore(tmp_path / "ranked.sqlite3")
    vague_id = store.create_conversation("General notes")
    exact_id = store.create_conversation("SQLite memory architecture")
    store.add_message(vague_id, "user", "We discussed a few unrelated application details.")
    store.add_message(
        exact_id, "user",
        "SQLite full-text search ranks relevant memory excerpts using BM25."
    )
    store.rename_conversation(exact_id, "Persistent memory design")

    results = store.search_messages("SQLite full-text memory retrieval", limit=5)
    assert results
    assert results[0]["conversation_id"] == exact_id
    assert results[0]["title"] == "Persistent memory design"


def test_search_index_is_backfilled_for_existing_history(tmp_path):
    path = tmp_path / "existing.sqlite3"
    store = ConversationStore(path)
    old_id = store.create_conversation("Older conversation")
    store.add_message(old_id, "user", "We discussed local inference and model selection.")

    # Reopening exercises the idempotent index setup and existing-row backfill.
    reopened = ConversationStore(path)
    results = reopened.search_messages("local inference model")
    assert len(results) == 1
    assert results[0]["conversation_id"] == old_id


def test_deleted_conversation_disappears_from_memory_search(tmp_path):
    store = ConversationStore(tmp_path / "delete.sqlite3")
    old_id = store.create_conversation("Temporary notes")
    store.add_message(old_id, "user", "Remember the unique word hippocampus.")
    assert store.search_messages("hippocampus")

    store.delete_conversation(old_id)
    assert store.search_messages("hippocampus") == []



def test_semantic_failure_falls_back_to_lexical_and_disables_retry(tmp_path):
    from oblivion.semantic_memory import SemanticIndex

    class UnavailableEmbedder:
        def embed(self, texts):
            raise RuntimeError("Embedding model unavailable.")

    store = ConversationStore(tmp_path / "fallback.sqlite3")
    old_id = store.create_conversation("Local inference")
    current_id = store.create_conversation("Current")
    message_id = store.add_message(old_id, "user", "We selected local inference for privacy.")

    semantic = SemanticIndex(store.path, embedder=UnavailableEmbedder())
    from oblivion.semantic_memory import MODEL_NAME
    with semantic._connect() as db:
        db.execute(
            "INSERT INTO memory_embeddings(message_id,model,vector) VALUES(?,?,?)",
            (message_id, MODEL_NAME, semantic._pack([1.0, 0.0])),
        )
    memory = ConversationMemory(store, semantic_index=semantic)
    context = memory.context_for("What did we choose for local inference?", current_id)

    assert "Local inference" in context
    assert memory.last_retrieval_mode == "lexical"
    assert memory.semantic is None
