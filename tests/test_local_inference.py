import unittest

from oblivion.providers import normalize_local_ollama_url


class LocalInferenceEndpointTests(unittest.TestCase):
    def test_default_endpoint_is_loopback(self):
        self.assertEqual(
            normalize_local_ollama_url(""),
            "http://127.0.0.1:11434",
        )

    def test_localhost_is_normalized_to_ipv4_loopback(self):
        self.assertEqual(
            normalize_local_ollama_url("http://localhost:11435"),
            "http://127.0.0.1:11435",
        )

    def test_ipv6_loopback_is_normalized(self):
        self.assertEqual(
            normalize_local_ollama_url("http://[::1]:11436"),
            "http://127.0.0.1:11436",
        )

    def test_remote_and_lan_hosts_are_rejected(self):
        for endpoint in (
            "http://192.168.1.20:11434",
            "http://10.0.0.5:11434",
            "http://0.0.0.0:11434",
            "https://example.com",
        ):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(
                    normalize_local_ollama_url(endpoint),
                    "http://127.0.0.1:11434",
                )

    def test_paths_and_credentials_are_rejected(self):
        for endpoint in (
            "http://127.0.0.1:11434/api",
            "http://user:pass@127.0.0.1:11434",
            "http://127.0.0.1:11434?remote=1",
        ):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(
                    normalize_local_ollama_url(endpoint),
                    "http://127.0.0.1:11434",
                )


if __name__ == "__main__":
    unittest.main()
