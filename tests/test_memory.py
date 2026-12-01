from oblivion.memory import ConversationMemory
from oblivion.storage import ConversationStore


def test_retrieves_relevant_messages_from_other_conversations(tmp_path):
    store = ConversationStore(tmp_path / "memory.sqlite3")
    old_id = store.create_conversation("Project planning")
    current_id = store.create_conversation("Current chat")
    store.add_message(old_id, "user", "We decided to use SQLite for persistent memory.")
    store.add_message(old_id, "assistant", "SQLite can store searchable conversation history.")
    store.add_message(current_id, "user", "What did we decide?")

    memory = ConversationMemory(store)
    context = memory.context_for("What did we decide about SQLite memory?", current_id)

    assert "Project planning" in context
    assert "SQLite" in context
    assert "historical records" in context
    assert "Current chat" not in context


def test_no_memory_for_unrelated_or_too_short_query(tmp_path):
    store = ConversationStore(tmp_path / "memory.sqlite3")
    old_id = store.create_conversation("Old topic")
    store.add_message(old_id, "user", "We discussed astronomy and distant galaxies.")

    memory = ConversationMemory(store)
    assert memory.context_for("hi there") == ""
    assert memory.context_for("quantum gardening") == ""
