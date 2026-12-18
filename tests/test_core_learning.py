import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from oblivion.core import OblivionCore
from oblivion.learning import MemoryLearner
from oblivion.storage import ConversationStore


class CoreLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "db.sqlite3"
        self.store = ConversationStore(self.db_path)
        self.core = OblivionCore(self.db_path)
        self.conversation_id = self.store.create_conversation("Audit")

    def tearDown(self):
        self.temp.cleanup()

    def remember(self, content, evidence, conversation=None, message_id=1):
        return self.core.remember(
            category="preference",
            content=content,
            evidence=evidence,
            evidence_type="explicit",
            confidence=0.95,
            source_conversation_id=conversation or self.conversation_id,
            source_message_id=message_id,
            source_created_at="2026-12-18T00:00:00+00:00",
        )

    def test_core_rejects_credential_but_allows_topic(self):
        self.assertIsNone(self.remember(
            "Password is hunter2", "My password is hunter2"
        ))
        self.assertIsNotNone(self.remember(
            "Uses a password manager", "I use a password manager", message_id=2
        ))
        contents = [item["content"] for item in self.core.active_memories()]
        self.assertNotIn("Password is hunter2", contents)
        self.assertIn("Uses a password manager", contents)

    def test_paraphrase_reinforces_instead_of_duplicating(self):
        first = self.remember(
            "Favourite colour is purple", "My favourite colour is purple"
        )
        second = self.remember(
            "The user's favorite color is purple",
            "Purple is my favorite color",
            conversation="another-conversation",
            message_id=2,
        )
        self.assertEqual(first, second)
        memories = self.core.active_memories()
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["occurrence_count"], 2)
        self.assertEqual(memories[0]["conversation_count"], 2)

    def test_negation_and_number_guards_prevent_bad_merges(self):
        self.remember("Likes tea in the morning", "I like tea in the morning")
        self.remember(
            "Does not like tea in the morning",
            "I do not like tea in the morning",
            message_id=2,
        )
        self.remember("Has 2 cats", "I have 2 cats", message_id=3)
        self.remember("Has 3 cats", "I have 3 cats", message_id=4)
        self.assertEqual(len(self.core.active_memories(limit=20)), 4)

    def test_startup_purge_redacts_derived_records_not_history(self):
        user_id = self.store.add_message(
            self.conversation_id, "user", "My password is hunter2"
        )
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                """
                INSERT INTO core_memories(
                    id,category,content,evidence,evidence_type,confidence,
                    source_conversation_id,source_message_id,source_created_at,
                    status,created_at,updated_at
                ) VALUES('bad','fact','Password is hunter2','My password is hunter2',
                         'explicit',0.99,?,?,?,'active',?,?)
                """,
                (
                    self.conversation_id, user_id,
                    "2026-12-18T00:00:00+00:00",
                    "2026-12-18T00:00:00+00:00",
                    "2026-12-18T00:00:00+00:00",
                ),
            )
            db.execute(
                "INSERT INTO core_experiences(id,kind,summary,details,created_at) "
                "VALUES('exp','memory','Password is hunter2','Evidence: hunter2',?)",
                ("2026-12-18T00:00:00+00:00",),
            )
            db.execute(
                "INSERT INTO core_reflections(id,outcome,lesson,feedback_quote,"
                "conversation_id,user_message_id,assistant_message_id,confidence,created_at) "
                "VALUES('ref','confirmed','Password is hunter2','password is hunter2',?,?,?,0.9,?)",
                (
                    self.conversation_id, user_id, user_id + 100,
                    "2026-12-18T00:00:00+00:00",
                ),
            )
            db.execute(
                "INSERT INTO core_forgotten_memories(memory_id,snapshot_json,forgotten_at) "
                "VALUES('bad',?,?)",
                (
                    json.dumps({"content": "Password is hunter2"}),
                    "2026-12-18T00:00:00+00:00",
                ),
            )

        reopened = OblivionCore(self.db_path)
        self.assertEqual(reopened.active_memories(), [])
        self.assertNotIn("hunter2", json.dumps(reopened.recent_experiences()))
        self.assertNotIn("hunter2", json.dumps(reopened.recent_reflections()))
        self.assertNotIn("hunter2", json.dumps(reopened.forgotten_memories()))
        # Conversation history is the user's own record and is not deleted.
        self.assertIn("hunter2", self.store.messages(self.conversation_id)[0]["content"])

    def test_learning_rejects_sensitive_and_non_durable_extractions(self):
        user_text = (
            "My favourite colour is purple. My password is hunter2. "
            "Hypothetically, I like tea. What is my favourite colour?"
        )
        user_id = self.store.add_message(self.conversation_id, "user", user_text)

        class FakeModel:
            def complete(self, messages, **kwargs):
                return json.dumps({"memories": [
                    {
                        "source_message_id": user_id,
                        "category": "preference",
                        "content": "Favourite colour is purple",
                        "evidence": "My favourite colour is purple",
                        "evidence_type": "explicit",
                        "confidence": 0.95,
                    },
                    {
                        "source_message_id": user_id,
                        "category": "fact",
                        "content": "Password is hunter2",
                        "evidence": "My password is hunter2",
                        "evidence_type": "explicit",
                        "confidence": 0.99,
                    },
                    {
                        "source_message_id": user_id,
                        "category": "preference",
                        "content": "Likes tea",
                        "evidence": "Hypothetically, I like tea",
                        "evidence_type": "explicit",
                        "confidence": 0.95,
                    },
                    {
                        "source_message_id": user_id,
                        "category": "preference",
                        "content": "What is my favourite colour?",
                        "evidence": "What is my favourite colour?",
                        "evidence_type": "explicit",
                        "confidence": 0.95,
                    },
                ]})

        learned = MemoryLearner().learn_from_message(
            model=FakeModel(),
            core=self.core,
            store=self.store,
            conversation_id=self.conversation_id,
            message_id=user_id,
            user_text=user_text,
        )
        self.assertEqual(learned, 1)
        contents = [item["content"] for item in self.core.active_memories()]
        self.assertEqual(contents, ["Favourite colour is purple"])
        self.assertNotIn("hunter2", json.dumps(self.core.recent_experiences()))


if __name__ == "__main__":
    unittest.main()
