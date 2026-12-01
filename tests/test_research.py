import unittest
from unittest.mock import patch

from oblivion.research import research_sources, verification_query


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


class VerificationQueryTests(unittest.TestCase):
    def test_buffy_requests_are_routed_to_specialist_canon_sources(self):
        query = verification_query("Continue the Buffy text adventure. Would Spike know this?")
        self.assertIn("Buffy the Vampire Slayer canon", query)
        self.assertIn("Buffyverse Wiki", query)

    def test_buffy_lore_questions_trigger_verification(self):
        query = verification_query("Is that actually Buffy canon?")
        self.assertIn("Buffyverse Wiki", query)

    def test_angel_series_requests_use_their_own_canon_sources(self):
        query = verification_query("Check Angel Investigations continuity")
        self.assertIn("Angel television series canon", query)

    def test_epic_seven_mechanics_trigger_game_source_verification(self):
        query = verification_query("Does Epic Seven Surin extend all debuffs?")
        self.assertIn("Epic Seven official game information", query)

    def test_explicit_verification_requests_are_searched(self):
        self.assertEqual(verification_query("Please fact-check this claim"), "Please fact-check this claim")

    def test_game_damage_questions_request_formula_research(self):
        for question, expected in (
            ("Calculate Pokémon DPS", "Pokémon official damage formula"),
            ("Optimize Warframe DPS", "Warframe official damage formula"),
            ("The First Descendant damage formula", "The First Descendant official damage formula"),
            ("Epic Seven DPS calculation", "Epic Seven official damage formula"),
        ):
            with self.subTest(question=question):
                self.assertIn(expected, verification_query(question))

    def test_general_factual_questions_trigger_source_verification(self):
        for question in (
            "What causes an aurora?",
            "Who invented the World Wide Web?",
            "How does a lithium-ion battery work?",
            "What's the latest version of Python?",
        ):
            with self.subTest(question=question):
                self.assertEqual(verification_query(question), question)

    def test_social_identity_questions_do_not_trigger_research(self):
        for question in ("Sup?", "How are you?", "What do you think?", "Who are you?"):
            with self.subTest(question=question):
                self.assertIsNone(verification_query(question))

    def test_unrelated_chat_does_not_trigger_research(self):
        self.assertIsNone(verification_query("That sounds good."))
