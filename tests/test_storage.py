import tempfile
import unittest
from pathlib import Path

from oblivion.storage import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.temp.name) / "db.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_messages_restore_and_summaries_are_newest_first(self):
        first = self.store.create_conversation("First")
        self.store.add_message(first, "user", "Hello")
        second = self.store.create_conversation("Second")
        self.store.add_message(second, "user", "Purple")
        self.store.add_message(second, "assistant", "Noted")

        self.assertEqual(
            [item["content"] for item in self.store.messages(second)],
            ["Purple", "Noted"],
        )
        summaries = self.store.list_conversation_summaries()
        self.assertEqual(summaries[0]["conversation_id"], second)
        self.assertEqual(summaries[0]["message_count"], 2)
        self.assertEqual(summaries[1]["conversation_id"], first)
        self.assertEqual(summaries[1]["message_count"], 1)


if __name__ == "__main__":
    unittest.main()
