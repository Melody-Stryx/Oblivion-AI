import json

from oblivion.config import Settings
from oblivion.storage import ConversationStore


def test_settings_round_trip_and_bounds(tmp_path):
    path = tmp_path / "settings.json"
    settings = Settings(model_path="model.gguf", fallback_model_path="fallback.gguf", mmproj_path="mmproj.gguf", context_size=8192, max_tokens=500, show_thinking=True)
    settings.save(path)
    loaded = Settings.load(path)
    assert loaded.model_path == "model.gguf"
    assert loaded.fallback_model_path == "fallback.gguf"
    assert loaded.mmproj_path == "mmproj.gguf"
    assert loaded.context_size == 8192
    assert loaded.max_tokens == 500
    assert loaded.show_thinking is True
    path.write_text(json.dumps({"context_size": 999999, "threads": -10}), encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.context_size == 32768
    assert loaded.threads == 1
    assert loaded.show_thinking is False
    # Legacy thinking_enabled key (deliberation toggle, removed) is
    # ignored gracefully: Oblivion always thinks, visibility only.
    path.write_text(
        json.dumps({"thinking_enabled": False, "show_thinking": True}),
        encoding="utf-8",
    )
    loaded = Settings.load(path)
    assert loaded.show_thinking is True
    assert not hasattr(loaded, "thinking_enabled")
    loaded.save(path)
    assert "thinking_enabled" not in json.loads(path.read_text(encoding="utf-8"))


def test_disabled_mods_round_trip_and_normalise(tmp_path):
    path = tmp_path / "settings.json"
    settings = Settings(disabled_mods=[r"src\oblivion\app.py", "mods/../escape.py", "src/oblivion/app.py"])
    settings.save(path)
    loaded = Settings.load(path)
    assert loaded.disabled_mods == ["src/oblivion/app.py"]

    path.write_text(json.dumps({"disabled_mods": "not-a-list"}), encoding="utf-8")
    assert Settings.load(path).disabled_mods == []


def test_conversation_persistence_and_order(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    store.add_message(conversation_id, "user", "Hello")
    store.add_message(conversation_id, "assistant", "Hi")
    messages = store.messages(conversation_id)
    assert [(message["role"], message["content"]) for message in messages] == [
        ("user", "Hello"),
        ("assistant", "Hi"),
    ]
    assert all(message["created_at"] for message in messages)
    assert store.list_conversations()[0][0] == conversation_id



def test_streamed_assistant_fragments_are_persisted_immediately(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    message_id = store.add_message(conversation_id, "assistant", "")

    store.append_message_content(message_id, "This is unfinished")
    first = store.message_by_id(message_id)
    assert first["content"] == "This is unfinished"

    store.append_message_content(message_id, " because generation stopped.")
    final = store.message_by_id(message_id)
    assert final["content"] == "This is unfinished because generation stopped."
    assert store.messages(conversation_id)[0]["content"] == final["content"]



def test_empty_stream_placeholder_is_removed(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    message_id = store.add_message(conversation_id, "assistant", "")

    store.delete_empty_message(message_id)

    assert store.messages(conversation_id) == []



def test_qt_markdown_renders_bold_italic_and_escaped_asterisks():
    from PySide6.QtGui import QTextDocument

    document = QTextDocument()
    document.setMarkdown("**bold** and *italic* and ***both*** and **\\*literal stars\\***")

    assert document.toPlainText() == "bold and italic and both and *literal stars*"

    fragments = []
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid():
                fragments.append((fragment.text(), fragment.charFormat()))
            iterator += 1
        block = block.next()

    def format_for(text):
        return next(fmt for value, fmt in fragments if text in value)

    assert format_for("bold").fontWeight() >= 700
    assert format_for("italic").fontItalic()
    assert format_for("both").fontWeight() >= 700
    assert format_for("both").fontItalic()


def test_message_attachments_are_persisted_and_retrievable(tmp_path):
    source = tmp_path / "diagram.png"
    source.write_bytes(b"image-bytes")
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    message_id = store.add_message(conversation_id, "user", "What is this?")

    saved = store.save_message_attachments(message_id, [str(source)])

    assert len(saved) == 1
    stored_path = __import__("pathlib").Path(saved[0]["path"])
    assert stored_path.is_file()
    assert stored_path.read_bytes() == b"image-bytes"
    assert saved[0]["filename"] == "diagram.png"
    assert store.attachments_for_message(message_id) == saved


def test_deleting_conversation_removes_persisted_image_files(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"photo")
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    message_id = store.add_message(conversation_id, "user", "Look")
    saved = store.save_message_attachments(message_id, [str(source)])
    stored_path = __import__("pathlib").Path(saved[0]["path"])
    assert stored_path.exists()

    store.delete_conversation(conversation_id)

    assert not stored_path.exists()
    assert store.attachments_for_message(message_id) == []


def test_editing_user_message_truncates_later_turns_and_returns_deleted_attachments(tmp_path):
    source = tmp_path / "later.png"
    source.write_bytes(b"later-image")
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation()
    first = store.add_message(conversation_id, "user", "Original question")
    store.add_message(conversation_id, "assistant", "Original answer")
    later_user = store.add_message(conversation_id, "user", "Later question")
    saved = store.save_message_attachments(later_user, [str(source)])
    later_path = __import__("pathlib").Path(saved[0]["path"])
    store.add_message(conversation_id, "assistant", "Later answer")

    removed = store.edit_user_message_and_truncate(first, "Revised question")

    assert removed == [str(later_path)]
    assert store.messages(conversation_id) == [
        {"role": "user", "content": "Revised question", "created_at": store.message_by_id(first)["created_at"]}
    ]
    assert store.attachments_for_message(later_user) == []
