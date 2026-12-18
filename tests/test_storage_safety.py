import pytest

from oblivion.storage import ConversationStore


def test_message_role_is_validated(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    chat_id = store.create_conversation()
    with pytest.raises(ValueError):
        store.add_message(chat_id, "tool", "arbitrary")
