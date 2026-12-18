import unittest

from oblivion.sensitive import contains_sensitive_data, is_non_durable_memory


class SensitiveDataTests(unittest.TestCase):
    def test_blocks_actual_values(self):
        blocked = [
            "Password is hunter2",
            "My password hunter2",
            "API key: abcdefghijklmnop",
            "access token = abcdefghijklmnop",
            "PIN code is 1234",
            "CVV is 123",
            "seed phrase is alpha bravo charlie",
            "recovery code: 1234-5678",
            "SSN 123-45-6789",
            "IBAN GB29 NWBK 6016 1331 9268 19",
            "card 4242 4242 4242 4242",
            "-----BEGIN PRIVATE KEY-----",
            "Bearer abcdefghijklmnopqrstuvwxyz",
        ]
        for text in blocked:
            with self.subTest(text=text):
                self.assertTrue(contains_sensitive_data(text))

    def test_allows_mere_topics(self):
        allowed = [
            "Uses a password manager",
            "Never share passwords",
            "Password reset is required",
            "Secret key rotation policy",
            "Account number is unknown",
            "Prefers strong password hygiene",
            "Card 4242 4242 4242 4241 was declined",
        ]
        for text in allowed:
            with self.subTest(text=text):
                self.assertFalse(contains_sensitive_data(text))

    def test_non_durable_memories(self):
        self.assertTrue(is_non_durable_memory(
            "What is my favourite colour?", "What is my favourite colour?"
        ))
        self.assertTrue(is_non_durable_memory(
            "Likes tea", "Hypothetically, I like tea"
        ))
        self.assertTrue(is_non_durable_memory(
            "Likes tea", 'My friend said: "I like tea"'
        ))
        self.assertFalse(is_non_durable_memory(
            "Favourite colour is purple",
            "If I had to choose, my favourite colour is purple",
        ))


if __name__ == "__main__":
    unittest.main()
