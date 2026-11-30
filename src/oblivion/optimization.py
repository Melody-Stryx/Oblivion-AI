from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from oblivion.dps import FormulaError, evaluate_formula


DOMAINS = frozenset({
    "gaming_build", "gameplay_session", "game_progression",
    "game_settings", "pc_performance", "workflow", "general",
})


@dataclass(frozen=True)
class OptimizationPlan:
    """A model-proposed plan whose mechanics and inputs must be independently grounded."""
    domain: str
    objective: str
    direction: str
    formula: str
    variable_options: Mapping[str, Sequence[float]]
    fixed_variables: Mapping[str, float]
    constraints: Sequence[str]
    evidence: Sequence[str]
    assumptions: Sequence[str] = ()
    units: str = ""


@dataclass(frozen=True)
class OptimizationResult:
    domain: str
    objective: str
    direction: str
    score: float
    variables: dict[str, float]
    combinations_checked: int
    units: str
    evidence: tuple[str, ...]
    assumptions: tuple[str, ...]


def validate_plan(plan: OptimizationPlan, *, require_evidence: bool = True) -> None:
    """Reject incomplete or ungrounded plans before any candidate is scored."""
    if plan.domain not in DOMAINS:
        raise ValueError(f"Unsupported optimization domain: {plan.domain}")
    if plan.direction not in {"maximize", "minimize"}:
        raise ValueError("Direction must be maximize or minimize.")
    if not plan.objective.strip() or not plan.formula.strip():
        raise ValueError("An objective and formula are required.")
    if not plan.variable_options:
        raise ValueError("At least one candidate variable is required.")
    if require_evidence and not plan.evidence:
        raise ValueError("No source evidence supports this optimization plan.")
    names = set(plan.variable_options)
    if names & set(plan.fixed_variables):
        raise ValueError("A variable cannot be both fixed and optimised.")
    if any(not values for values in plan.variable_options.values()):
        raise ValueError("Every candidate variable needs at least one value.")
    for name, value in plan.fixed_variables.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"Fixed variable {name} is not finite.")
    for name, values in plan.variable_options.items():
        if not name.isidentifier():
            raise ValueError(f"Invalid variable name: {name}")
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError(f"Candidate values for {name} must be finite.")


def optimize(plan: OptimizationPlan, *, max_combinations: int = 100_000) -> OptimizationResult:
    """Evaluate a grounded candidate space; this engine never invents game/PC mechanics."""
    validate_plan(plan)
    names = list(plan.variable_options)
    choices = [tuple(float(value) for value in plan.variable_options[name]) for name in names]
    total = math.prod(len(values) for values in choices)
    if total > max_combinations:
        raise ValueError(f"Search space has {total} combinations; limit is {max_combinations}.")

    best_values: dict[str, float] | None = None
    best_score: float | None = None
    checked = 0
    for combination in itertools.product(*choices):
        values = {**{k: float(v) for k, v in plan.fixed_variables.items()},
                  **dict(zip(names, combination))}
        if not all(_constraint(rule, values) for rule in plan.constraints):
            continue
        score = evaluate_formula(plan.formula, values)
        checked += 1
        better = best_score is None or (
            score > best_score if plan.direction == "maximize" else score < best_score
        )
        if better:
            best_score, best_values = score, values
    if best_score is None or best_values is None:
        raise ValueError("No candidate satisfies the supplied constraints.")
    return OptimizationResult(
        domain=plan.domain, objective=plan.objective, direction=plan.direction,
        score=best_score, variables=best_values, combinations_checked=checked,
        units=plan.units, evidence=tuple(plan.evidence),
        assumptions=tuple(plan.assumptions),
    )


def _constraint(expression: str, values: Mapping[str, float]) -> bool:
    """Parse a deliberately small constraint grammar without eval()."""
    import ast

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Invalid constraint: {exc.msg}") from exc

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = evaluate_formula(ast.unparse(node.left), values)
            right = evaluate_formula(ast.unparse(node.comparators[0]), values)
            op = node.ops[0]
            if isinstance(op, ast.Lt): return left < right
            if isinstance(op, ast.LtE): return left <= right
            if isinstance(op, ast.Gt): return left > right
            if isinstance(op, ast.GtE): return left >= right
            if isinstance(op, ast.Eq): return left == right
            if isinstance(op, ast.NotEq): return left != right
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            results = [bool(visit(item)) for item in node.values]
            return all(results) if isinstance(node.op, ast.And) else any(results)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not bool(visit(node.operand))
        raise FormulaError("Unsupported constraint syntax.")

    return bool(visit(tree))
