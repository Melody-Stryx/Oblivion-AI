import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from oblivion.memory import EncryptedMemory
from oblivion.companion import ChatConfig, Companion


class EncryptedMemoryTests(unittest.TestCase):
    def make_memory(self, folder):
        store = {}
        patches = [
            patch("oblivion.memory.keyring.get_password", side_effect=lambda service, name: store.get((service, name))),
            patch("oblivion.memory.keyring.set_password", side_effect=lambda service, name, value: store.__setitem__((service, name), value)),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return EncryptedMemory(Path(folder) / "memory.sqlite3")

    def test_database_uses_wal_and_waits_for_concurrent_writers(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            with memory._connection() as db:
                journal = db.execute("PRAGMA journal_mode").fetchone()[0]
                busy_timeout = db.execute("PRAGMA busy_timeout").fetchone()[0]
                synchronous = db.execute("PRAGMA synchronous").fetchone()[0]
            self.assertEqual(journal.casefold(), "wal")
            self.assertEqual(busy_timeout, 15000)
            self.assertEqual(synchronous, 1)

    def test_round_trip_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_turn("user", "Hello")
            memory.remember_turn("assistant", "Hello there.")
            self.assertEqual(memory.recent_turns(), [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hello there."},
            ])

    def test_rejects_invalid_role(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            with self.assertRaises(ValueError):
                memory.remember_turn("system", "not allowed")

    def test_database_does_not_contain_plaintext(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_turn("user", "this should be encrypted")
            with memory._connection() as db:
                blob = db.execute("SELECT encrypted_content FROM conversation").fetchone()[0]
            self.assertNotIn(b"this should be encrypted", blob)

    def test_experiences_and_knowledge_are_encrypted_and_retrievable(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_experience("screen", "A visible application window")
            memory.remember_knowledge("fact", "The project uses embedded llama.cpp.", 0.9, "conversation")
            self.assertEqual(memory.recent_experiences()[0]["content"], "A visible application window")
            self.assertEqual(memory.learned_knowledge()[0]["content"], "The project uses embedded llama.cpp.")
            with memory._connection() as db:
                experience_blob = db.execute("SELECT encrypted_content FROM experience").fetchone()[0]
                knowledge_blob = db.execute("SELECT encrypted_content FROM knowledge").fetchone()[0]
            self.assertNotIn(b"visible application", experience_blob)
            self.assertNotIn(b"embedded llama.cpp", knowledge_blob)

    def test_knowledge_is_deduplicated_and_freshness_is_tracked(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_knowledge("fact", "The project uses embedded llama.cpp.", 0.7, "screen")
            memory.remember_knowledge("fact", "  THE PROJECT uses embedded llama.cpp.  ", 0.95, "correction")
            items = memory.learned_knowledge()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["confidence"], 0.95)
            self.assertEqual(items[0]["source"], "correction")
            self.assertTrue(items[0]["updated_at"])

    def test_secure_settings_encrypt_and_delete_voice_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.set_secure_setting("speaker_profile", '{"embedding":[0.1,0.2]}')
            self.assertEqual(memory.get_secure_setting("speaker_profile"), '{"embedding":[0.1,0.2]}')
            with memory._connection() as db:
                encrypted = db.execute(
                    "SELECT encrypted_value FROM secure_settings WHERE key='speaker_profile'"
                ).fetchone()[0]
            self.assertNotIn(b'"embedding"', encrypted)
            self.assertTrue(memory.delete_secure_setting("speaker_profile"))
            self.assertIsNone(memory.get_secure_setting("speaker_profile"))

    def test_memory_editor_operations_update_and_delete_knowledge_and_beliefs(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_knowledge("fact", "Old content", 0.7, "test")
            item = memory.learned_knowledge()[0]
            self.assertTrue(memory.update_knowledge(item["id"], "Edited content", confidence=0.95))
            self.assertEqual(memory.learned_knowledge()[0]["content"], "Edited content")
            self.assertTrue(memory.delete_knowledge(item["id"]))
            self.assertEqual(memory.learned_knowledge(), [])

            memory.remember_belief("game", "weapon", "damage", "100", 0.8,
                                   "Test evidence", "test", "observed")
            self.assertTrue(memory.delete_belief("game", "weapon", "damage"))
            self.assertEqual(memory.learned_beliefs(), [])

    def test_structured_beliefs_are_encrypted_revisable_and_retrievable(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_belief("game", "weapon", "damage_per_shot", "120", 0.65,
                                   "One observed hit displayed 120 damage.", "screen_observation", "hypothesis")
            memory.remember_belief("game", "weapon", "damage_per_shot", "150", 0.95,
                                   "User confirmed the damage stat is 150.", "conversation", "verified")
            beliefs = memory.learned_beliefs("game")
            self.assertEqual(len(beliefs), 1)
            self.assertEqual(beliefs[0]["value"], "150")
            self.assertEqual(beliefs[0]["status"], "verified")
            self.assertEqual(beliefs[0]["confidence"], 0.95)
            self.assertEqual(len(beliefs[0]["history"]), 1)
            self.assertEqual(beliefs[0]["history"][0]["value"], "120")
            with memory._connection() as db:
                encrypted = db.execute("SELECT encrypted_content FROM beliefs").fetchone()[0]
            self.assertNotIn(b"150", encrypted)
            memory.remember_belief("game", "weapon", "damage_per_shot", "unknown", 0.6,
                                   "Later ambiguous screenshot.", "screen_observation", "hypothesis")
            self.assertEqual(memory.learned_beliefs("game")[0]["value"], "150")


    def test_memory_retrieval_uses_active_topic_not_global_recency(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_knowledge("project", "Oblivion uses a Qwen chat model and Ollama inference.", 0.9, "conversation")
            memory.remember_knowledge("preference", "The user prefers concise screen warnings about chests.", 0.95, "correction")
            memory.remember_knowledge("fact", "The First Descendant modules use capacity costs.", 0.9, "research")
            relevant = memory.relevant_knowledge("Oblivion Ollama chat model", 10)
            self.assertEqual(len(relevant), 1)
            self.assertIn("Qwen", relevant[0]["content"])
            self.assertEqual(memory.relevant_knowledge("unrelated astronomy topic", 10), [])

    def test_belief_retrieval_ranks_against_active_topic(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_belief("game", "Warframe weapon", "critical chance", "30%", 0.9,
                                   "Visible arsenal stat confirmed by user.", "conversation", "verified")
            memory.remember_belief("game", "Pokemon team", "speed control", "Tailwind", 0.8,
                                   "Discussed in a separate team-building session.", "conversation", "observed")
            beliefs = memory.relevant_beliefs("Warframe weapon critical chance", 10)
            self.assertEqual(len(beliefs), 1)
            self.assertEqual(beliefs[0]["subject"], "Warframe weapon")

    def test_expired_hypotheses_are_excluded_but_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.remember_knowledge("hypothesis", "A temporary inferred game mechanic.", 0.6,
                                      "screen_observation", expires_in_days=0)
            self.assertEqual(memory.learned_knowledge(), [])
            self.assertEqual(len(memory.learned_knowledge(include_expired=True)), 1)
            memory.remember_belief("game", "enemy", "attack_pattern", "charges", 0.6,
                                   "One ambiguous observation.", "screen_observation", "hypothesis",
                                   expires_in_days=0)
            self.assertEqual(memory.learned_beliefs(), [])
            self.assertEqual(len(memory.learned_beliefs(include_expired=True)), 1)

    def test_screen_learning_keeps_visual_beliefs_as_hypotheses(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            config = ChatConfig("qwen3.5-9b-q4", "", "", "", "")
            runtime = Mock()
            runtime.complete.return_value = json.dumps({
                "memories": [],
                "beliefs": [{
                    "domain": "game", "subject": "weapon", "relation": "damage",
                    "value": "120", "confidence": 0.99, "status": "verified",
                    "evidence": "A single visible damage number was 120."
                }]
            })
            companion = Companion(config, memory, runtime)
            companion.learn_from_experience(
                "screen_observation", "Foreground game showed one hit for 120 damage.", "local"
            )
            belief = memory.learned_beliefs("game")[0]
            self.assertEqual(belief["status"], "hypothesis")
            self.assertLessEqual(belief["confidence"], 0.70)

    def test_identity_persists_across_companion_reconstruction_and_keeps_revisions(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            baseline = "Oblivion has a stable independent identity."
            self.assertEqual(memory.get_identity(baseline), baseline)
            revised = baseline + " She develops her perspective through experience."
            self.assertTrue(memory.revise_identity(
                revised, "A considered change in self-understanding.",
                "Repeated experience showed this is part of her continuing identity.",
            ))
            reopened = EncryptedMemory(Path(folder) / "memory.sqlite3")
            self.assertEqual(reopened.get_identity("A different bundled default."), revised)
            revisions = reopened.identity_revisions()
            self.assertEqual(len(revisions), 1)
            self.assertEqual(revisions[0]["previous_identity"], baseline)
            self.assertIn("considered change", revisions[0]["reason"])

    def test_live_traits_persist_and_are_clamped(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = self.make_memory(folder)
            memory.set_setting("trait_curiosity", 120)
            memory.set_setting("trait_initiative", 20)
            traits = memory.traits()
            self.assertEqual(traits["curiosity"], 100)
            self.assertEqual(traits["initiative"], 20)
            self.assertEqual(traits["warmth"], 65)


if __name__ == "__main__":
    unittest.main()
