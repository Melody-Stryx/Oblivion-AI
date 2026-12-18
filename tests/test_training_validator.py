import json
import tempfile
import unittest
from pathlib import Path

from training.train_qlora import load_jsonl


class TrainingValidatorTests(unittest.TestCase):
    def write_jsonl(self, records):
        temp = tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        )
        self.addCleanup(lambda: Path(temp.name).unlink(missing_ok=True))
        with temp:
            for record in records:
                temp.write(json.dumps(record) + "\n")
        return Path(temp.name)

    def test_valid_conversation(self):
        path = self.write_jsonl([{"messages": [
            {"role": "system", "content": "Be honest."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello."},
        ]}])
        self.assertEqual(len(load_jsonl(path)), 1)

    def test_rejects_consecutive_roles_and_missing_file(self):
        path = self.write_jsonl([{"messages": [
            {"role": "user", "content": "One"},
            {"role": "user", "content": "Two"},
            {"role": "assistant", "content": "Reply"},
        ]}])
        with self.assertRaises(ValueError):
            load_jsonl(path)
        with self.assertRaises(FileNotFoundError):
            load_jsonl(Path("does-not-exist.jsonl"))


if __name__ == "__main__":
    unittest.main()
