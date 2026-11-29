import unittest
from unittest.mock import Mock, patch

from oblivion.companion import ChatConfig, Companion


class CompanionLearningTests(unittest.TestCase):
    def make_companion(self):
        memory = Mock()
        config = ChatConfig(
            ollama_url="http://127.0.0.1:11434",
            ollama_model="test-model",
            cloud_url="",
            cloud_model="",
            cloud_api_key="",
            user_name="",
        )
        return Companion(config, memory), memory

    @patch("oblivion.companion.requests.post")
    def test_extracts_only_confident_reusable_memories(self, post):
        response = Mock()
        response.json.return_value = {
            "message": {"content": '{"memories":['
                '{"category":"preference","content":"The user prefers concise technical answers.","confidence":0.95},'
                '{"category":"fact","content":"An uncertain guess about a passing car.","confidence":0.3}]}'
            }
        }
        post.return_value = response
        companion, memory = self.make_companion()

        count = companion.learn_from_experience("conversation", "A relevant conversation.")

        self.assertEqual(count, 1)
        memory.remember_knowledge.assert_called_once_with(
            "preference", "The user prefers concise technical answers.", 0.95, "conversation"
        )
        self.assertEqual(post.call_args.kwargs["json"]["format"], "json")

    @patch("oblivion.companion.requests.post")
    def test_learning_can_use_configured_cloud_provider(self, post):
        companion, memory = self.make_companion()
        companion.config = ChatConfig(
            ollama_url="http://127.0.0.1:11434", ollama_model="test-model",
            cloud_url="https://example.test/v1", cloud_model="test-cloud",
            cloud_api_key="test-key", user_name="",
        )
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": '{"memories": []}'}}]}
        post.return_value = response

        self.assertEqual(companion.learn_from_experience("conversation", "A useful exchange.", "cloud"), 0)
        self.assertIn("example.test/v1/chat/completions", post.call_args.args[0])
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")

    @patch("oblivion.companion.requests.post")
    def test_invalid_extraction_json_does_not_create_memory(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": "not json"}}
        post.return_value = response
        companion, memory = self.make_companion()

        self.assertEqual(companion.learn_from_experience("screen_observation", "A transient screen event."), 0)
        memory.remember_knowledge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
