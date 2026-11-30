import unittest

from oblivion.dps import FormulaError, evaluate_formula, optimize_dps, is_dps_request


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

    def test_detects_game_damage_optimization_requests(self):
        self.assertTrue(is_dps_request("Calculate Warframe DPS"))
        self.assertTrue(is_dps_request("Optimize my Epic Seven damage build"))
        self.assertFalse(is_dps_request("Tell me about Warframe"))

    def test_rejects_empty_candidate_lists(self):
        with self.assertRaises(ValueError):
            optimize_dps("x", {"x": []})


if __name__ == "__main__":
    unittest.main()
