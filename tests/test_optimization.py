import unittest

from oblivion.optimization import OptimizationPlan, optimize, validate_plan


class GeneralOptimizationTests(unittest.TestCase):
    def plan(self, **changes):
        values = dict(
            domain="pc_performance", objective="frames per second",
            direction="maximize", formula="base_fps * (1 - overhead)",
            variable_options={"overhead": [0.1, 0.2, 0.3]},
            fixed_variables={"base_fps": 100}, constraints=["overhead <= 0.25"],
            evidence=["Measured benchmark: test run 1"], assumptions=["Same scene and resolution"],
            units="FPS",
        )
        values.update(changes)
        return OptimizationPlan(**values)

    def test_optimizes_maximize_objective_with_constraints(self):
        result = optimize(self.plan())
        self.assertEqual(result.score, 90)
        self.assertEqual(result.variables["overhead"], 0.1)
        self.assertEqual(result.combinations_checked, 2)

    def test_supports_minimization(self):
        plan = self.plan(
            objective="input latency", direction="minimize",
            formula="latency_ms", variable_options={"latency_ms": [18, 12, 15]},
            fixed_variables={}, constraints=[],
        )
        self.assertEqual(optimize(plan).score, 12)

    def test_requires_source_evidence(self):
        with self.assertRaisesRegex(ValueError, "source evidence"):
            validate_plan(self.plan(evidence=[]))

    def test_rejects_unknown_domains_and_missing_candidates(self):
        with self.assertRaises(ValueError):
            validate_plan(self.plan(domain="made_up"))
        with self.assertRaises(ValueError):
            validate_plan(self.plan(variable_options={}))

    def test_rejects_non_finite_candidates(self):
        with self.assertRaises(ValueError):
            validate_plan(self.plan(variable_options={"overhead": [float("inf")]}))


if __name__ == "__main__":
    unittest.main()
