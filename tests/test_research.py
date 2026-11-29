import unittest
from unittest.mock import patch

from oblivion.research import research_sources


class ResearchSourceTests(unittest.TestCase):
    def test_empty_provider_exception_falls_back_to_another_backend(self):
        class FakeDDGS:
            def text(self, query, max_results, backend):
                if backend == "auto":
                    raise RuntimeError("No results found")
                return [{"title": "Useful result", "href": "https://example.com", "body": "Evidence"}]
        with patch("oblivion.research.DDGS", FakeDDGS), patch("oblivion.research.requests.get", side_effect=RuntimeError("offline")):
            results = research_sources("specific factual question", limit=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Useful result")

    def test_all_empty_providers_return_empty_list_without_raising(self):
        class FakeDDGS:
            def text(self, query, max_results, backend):
                raise RuntimeError("No results found")
        with patch("oblivion.research.DDGS", FakeDDGS):
            self.assertEqual(research_sources("specific factual question"), [])

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            research_sources("   ")


if __name__ == "__main__":
    unittest.main()
