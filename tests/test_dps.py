import unittest

from oblivion.dps import FormulaError, evaluate_formula, optimize_dps, is_dps_request, analyse_sourced_profile


class DamageFormulaTests(unittest.TestCase):
    def test_evaluates_game_supplied_formula(self):
        # Illustrative formula only; actual game formulae must be researched.
        result = evaluate_formula(
            "base_damage * (1 + additive_bonus) * crit_multiplier * hits_per_second",
            {"base_damage": 100, "additive_bonus": 0.5, "crit_multiplier": 2, "hits_per_second": 2},
        )
        self.assertEqual(result, 600)

    def test_rejects_unknown_variables(self):
        with self.assertRaises(FormulaError):
            evaluate_formula("base_damage * unknown_stat", {"base_damage": 100})

    def test_rejects_code_execution(self):
        with self.assertRaises(FormulaError):
            evaluate_formula("__import__('os').system('echo unsafe')", {})

    def test_finds_best_combination_with_constraints(self):
        result = optimize_dps(
            "weapon_damage * (1 + damage_bonus) * fire_rate",
            {"damage_bonus": [0.1, 0.3, 0.5], "fire_rate": [1.0, 1.5, 2.0]},
            fixed_variables={"weapon_damage": 100},
            constraints=["damage_bonus + fire_rate <= 2.4"],
        )
        # 0.3 + 2.0 is legal and yields 260 DPS, beating 0.5 + 1.5 (225 DPS).
        self.assertEqual(result.variables["damage_bonus"], 0.3)
        self.assertEqual(result.variables["fire_rate"], 2.0)
        self.assertAlmostEqual(result.dps, 260)

    def test_rejects_oversized_search_space(self):
        with self.assertRaises(ValueError):
            optimize_dps("x", {"x": list(range(20))}, max_combinations=10)

    def test_sourced_profile_is_calculated_deterministically(self):
        class Source:
            excerpt = "Damage per second = weapon damage multiplied by fire rate."
        profile = {
            "game": "Example",
            "formula": "weapon_damage * fire_rate",
            "fixed_variables": {"weapon_damage": 100},
            "variable_options": {"fire_rate": [1, 2, 3]},
            "constraints": [],
            "formula_evidence": [{
                "source_index": 1,
                "quote": "Damage per second = weapon damage multiplied by fire rate.",
            }],
            "missing_inputs": [],
            "units": "damage/second",
        }
        result = analyse_sourced_profile(profile, [Source()])
        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["dps"], 300)
        self.assertEqual(result["variables"]["fire_rate"], 3)
        self.assertEqual(result["combinations_checked"], 3)

    def test_fixed_stat_profile_enforces_capacity_constraints(self):
        class Source:
            excerpt = "Damage per second = weapon damage multiplied by fire rate."
        profile = {
            "formula": "weapon_damage * fire_rate",
            "fixed_variables": {"weapon_damage": 100, "fire_rate": 2, "capacity": 70},
            "variable_options": {},
            "constraints": ["capacity <= 60"],
            "formula_evidence": [{
                "source_index": 1,
                "quote": "Damage per second = weapon damage multiplied by fire rate.",
            }],
        }
        result = analyse_sourced_profile(profile, [Source()])
        self.assertEqual(result["status"], "invalid")
        self.assertIn("No candidate build satisfies", result["reason"])

    def test_sourced_profile_rejects_unmatched_formula_quote(self):
        class Source:
            excerpt = "The weapon has a high rate of fire."
        profile = {
            "formula": "damage * rate",
            "fixed_variables": {"damage": 100, "rate": 2},
            "variable_options": {},
            "formula_evidence": [{"source_index": 1, "quote": "Damage equals damage times rate."}],
        }
        result = analyse_sourced_profile(profile, [Source()])
        self.assertEqual(result["status"], "unverified")

    def test_formula_quote_must_connect_named_variables(self):
        class Source:
            excerpt = "Weapon damage and fire rate are important weapon statistics."
        profile = {
            "formula": "weapon_damage * fire_rate",
            "fixed_variables": {"weapon_damage": 100, "fire_rate": 2},
            "variable_options": {},
            "formula_evidence": [{
                "source_index": 1,
                "quote": "Weapon damage and fire rate are important weapon statistics.",
            }],
        }
        result = analyse_sourced_profile(profile, [Source()])
        self.assertEqual(result["status"], "unverified")
        self.assertIn("calculation relationship", result["reason"])

    def test_missing_inputs_cannot_replace_an_unverified_formula(self):
        result = analyse_sourced_profile(
            {"formula": "", "missing_inputs": ["Weapon stats"]}, []
        )
        self.assertEqual(result["status"], "unverified")

    def test_sourced_profile_requests_missing_inputs_instead_of_guessing(self):
        class Source:
            excerpt = "Damage per second = weapon damage multiplied by fire rate."
        profile = {
            "formula": "weapon_damage * fire_rate",
            "fixed_variables": {"weapon_damage": 100},
            "variable_options": {},
            "formula_evidence": [{
                "source_index": 1,
                "quote": "Damage per second = weapon damage multiplied by fire rate.",
            }],
            "missing_inputs": ["Target resistance"],
        }
        result = analyse_sourced_profile(profile, [Source()])
        self.assertEqual(result["status"], "missing_inputs")
        self.assertEqual(result["missing_inputs"], ["Target resistance"])

    def test_detects_game_damage_optimization_requests(self):
        self.assertTrue(is_dps_request("Calculate Warframe DPS"))
        self.assertTrue(is_dps_request("Optimize my Epic Seven damage build"))
        self.assertFalse(is_dps_request("Tell me about Warframe"))

    def test_rejects_empty_candidate_lists(self):
        with self.assertRaises(ValueError):
            optimize_dps("x", {"x": []})


if __name__ == "__main__":
    unittest.main()
