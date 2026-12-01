from __future__ import annotations

import ast
import itertools
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


_ALLOWED_FUNCTIONS = {
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "max": max,
    "min": min,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
}
_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
}
_UNARY = {ast.UAdd: lambda x: +x, ast.USub: lambda x: -x}


class FormulaError(ValueError):
    """Raised when a game damage formula is invalid or unsafe."""


def evaluate_formula(expression: str, variables: Mapping[str, float]) -> float:
    """Evaluate a numeric formula without eval(), arbitrary code, or attribute access.

    Supported: arithmetic, numeric constants, named variables, and a small set
    of mathematical functions. Game-specific formulae must be sourced first;
    this function only performs the arithmetic supplied to it.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Invalid formula: {exc.msg}") from exc

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise FormulaError(f"Missing formula variable: {node.id}")
            return float(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            try:
                return float(_BINARY[type(node.op)](visit(node.left), visit(node.right)))
            except (ArithmeticError, OverflowError) as exc:
                raise FormulaError(f"Formula arithmetic failed: {exc}") from exc
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return float(_UNARY[type(node.op)](visit(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCTIONS:
            if node.keywords:
                raise FormulaError("Keyword arguments are not supported.")
            return float(_ALLOWED_FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args)))
        raise FormulaError(f"Unsupported formula element: {type(node).__name__}")

    result = visit(tree)
    if not math.isfinite(result):
        raise FormulaError("Formula result is not finite.")
    return result


@dataclass(frozen=True)
class BuildResult:
    variables: dict[str, float]
    dps: float
    combinations_checked: int


def optimize_dps(
    formula: str,
    variable_options: Mapping[str, Sequence[float]],
    *,
    fixed_variables: Mapping[str, float] | None = None,
    constraints: Sequence[str] = (),
    max_combinations: int = 100_000,
) -> BuildResult:
    """Find the highest-DPS combination using a sourced game-specific formula.

    variable_options maps each build variable to the legal values available
    from candidate equipment, mods, stats, buffs, etc. Constraints are boolean
    expressions such as 'capacity <= 60' and are evaluated without eval().
    """
    if not variable_options:
        raise ValueError("At least one optimisable variable is required.")
    names = list(variable_options)
    choices = [tuple(float(value) for value in variable_options[name]) for name in names]
    if any(not values for values in choices):
        raise ValueError("Every optimisable variable needs at least one candidate value.")
    total = math.prod(len(values) for values in choices)
    if total > max_combinations:
        raise ValueError(f"Search space has {total} combinations; limit is {max_combinations}.")

    fixed = {key: float(value) for key, value in (fixed_variables or {}).items()}
    if set(names) & set(fixed):
        raise ValueError("A variable cannot be both fixed and optimised.")

    def constraint_passes(expression: str, values: Mapping[str, float]) -> bool:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"Invalid constraint: {exc.msg}") from exc

        def check(node: ast.AST) -> Any:
            if isinstance(node, ast.Expression):
                return check(node.body)
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                left, right = evaluate_formula(ast.unparse(node.left), values), evaluate_formula(ast.unparse(node.comparators[0]), values)
                op = node.ops[0]
                if isinstance(op, ast.Lt): return left < right
                if isinstance(op, ast.LtE): return left <= right
                if isinstance(op, ast.Gt): return left > right
                if isinstance(op, ast.GtE): return left >= right
                if isinstance(op, ast.Eq): return left == right
                if isinstance(op, ast.NotEq): return left != right
            if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
                results = [bool(check(item)) for item in node.values]
                return all(results) if isinstance(node.op, ast.And) else any(results)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                return not bool(check(node.operand))
            raise FormulaError("Unsupported constraint syntax.")

        return bool(check(tree))

    best: BuildResult | None = None
    checked = 0
    for combination in itertools.product(*choices):
        values = {**fixed, **dict(zip(names, combination))}
        if not all(constraint_passes(rule, values) for rule in constraints):
            continue
        score = evaluate_formula(formula, values)
        checked += 1
        if best is None or score > best.dps:
            best = BuildResult(dict(values), score, checked)
    if best is None:
        raise ValueError("No candidate build satisfies the supplied constraints.")
    return BuildResult(best.variables, best.dps, checked)



def is_dps_request(user_text: str) -> bool:
    """Recognise requests to calculate, compare, or optimise damage output."""
    text = " ".join(user_text.casefold().split())
    intent = (
        "dps", "damage per second", "damage calculation", "damage formula",
        "damage build", "damage optimization", "damage optimisation",
        "optimize damage", "optimise damage", "maximize damage", "maximise damage",
    )
    return any(term in text for term in intent)


def analyse_sourced_profile(profile: Mapping[str, Any], sources: Sequence[Any]) -> dict[str, Any]:
    """Validate a researched damage profile and calculate it only with source-backed formula evidence."""
    if not isinstance(profile, Mapping):
        return {"status": "invalid", "reason": "The calculation profile is not an object."}
    formula = str(profile.get("formula", "")).strip()
    if not formula:
        missing = profile.get("missing_inputs", [])
        return {
            "status": "unverified",
            "missing_inputs": [str(item)[:200] for item in missing[:12]] if isinstance(missing, list) else [],
            "reason": "No explicit source-backed damage formula was established; missing inputs cannot substitute for a formula.",
        }
    evidence = profile.get("formula_evidence", [])
    if not isinstance(evidence, list) or not evidence:
        return {"status": "unverified", "reason": "The formula has no directly quoted source evidence."}

    def normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    verified_quotes = []
    for item in evidence[:8]:
        if not isinstance(item, Mapping):
            continue
        try:
            source_index = int(item.get("source_index", 0))
        except (TypeError, ValueError):
            continue
        quote = str(item.get("quote", "")).strip()
        if source_index < 1 or source_index > len(sources) or len(quote) < 12:
            continue
        excerpt = str(getattr(sources[source_index - 1], "excerpt", ""))
        if normalize(quote) not in normalize(excerpt):
            continue
        verified_quotes.append({"source_index": source_index, "quote": quote[:500]})
    if not verified_quotes:
        return {"status": "unverified", "reason": "The quoted formula evidence could not be matched to retrieved source text."}

    try:
        formula_tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        return {"status": "invalid", "reason": f"Invalid formula syntax: {exc.msg}"}
    formula_terms = {
        node.id.replace("_", " ")
        for node in ast.walk(formula_tree)
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_FUNCTIONS
    }
    relationship_markers = (
        "=", "*", "×", "multiplied by", "times", "divided by",
        "damage per second", "is calculated", "equals",
    )
    supported_quotes = [
        item for item in verified_quotes
        if all(term in normalize(item["quote"]) for term in formula_terms)
        and any(marker in normalize(item["quote"]) for marker in relationship_markers)
    ]
    if not supported_quotes:
        return {
            "status": "unverified",
            "reason": "The source quotation does not explicitly connect the formula's named variables in a calculation relationship.",
        }
    verified_quotes = supported_quotes

    fixed_raw = profile.get("fixed_variables", {})
    options_raw = profile.get("variable_options", {})
    if not isinstance(fixed_raw, Mapping) or not isinstance(options_raw, Mapping):
        return {"status": "invalid", "reason": "Formula variables must be supplied as objects."}
    try:
        fixed = {str(key): float(value) for key, value in fixed_raw.items()}
        options = {
            str(key): [float(value) for value in values]
            for key, values in options_raw.items()
            if isinstance(values, list)
        }
        if any(not values for values in options.values()):
            return {"status": "invalid", "reason": "An optimisable variable has no candidate values."}
        if len(options) != len(options_raw):
            return {"status": "invalid", "reason": "Every optimisable variable must have a numeric candidate list."}
        if any(not math.isfinite(value) for value in fixed.values()):
            raise ValueError("Fixed variables must be finite.")
        if any(not math.isfinite(value) for values in options.values() for value in values):
            raise ValueError("Candidate values must be finite.")
    except (TypeError, ValueError) as exc:
        return {"status": "invalid", "reason": str(exc)}

    missing = profile.get("missing_inputs", [])
    if isinstance(missing, list) and missing:
        return {
            "status": "missing_inputs",
            "missing_inputs": [str(item)[:200] for item in missing[:12]],
            "formula": formula,
            "formula_evidence": verified_quotes,
        }
    if not fixed and not options:
        return {"status": "missing_inputs", "missing_inputs": ["Required character, weapon, target or build stats."],
                "formula": formula, "formula_evidence": verified_quotes}

    try:
        variable_names = {
            node.id for node in ast.walk(ast.parse(formula, mode="eval"))
            if isinstance(node, ast.Name) and node.id not in _ALLOWED_FUNCTIONS
        }
        available = set(fixed) | set(options)
        absent = sorted(variable_names - available)
        if absent:
            return {"status": "missing_inputs", "missing_inputs": absent,
                    "formula": formula, "formula_evidence": verified_quotes}
        constraints = profile.get("constraints", [])
        if not isinstance(constraints, list) or any(not isinstance(rule, str) for rule in constraints):
            return {"status": "invalid", "reason": "Constraints must be a list of expressions."}
        if options:
            result = optimize_dps(
                formula, options, fixed_variables=fixed, constraints=constraints,
                max_combinations=100_000,
            )
            calculation = {
                "dps": result.dps,
                "variables": result.variables,
                "combinations_checked": result.combinations_checked,
            }
        else:
            if constraints:
                checked = optimize_dps(
                    formula, {"__fixed_candidate": [0.0]},
                    fixed_variables=fixed, constraints=constraints,
                    max_combinations=1,
                )
                calculation = {
                    "dps": checked.dps,
                    "variables": fixed,
                    "combinations_checked": checked.combinations_checked,
                }
            else:
                calculation = {"dps": evaluate_formula(formula, fixed), "variables": fixed,
                               "combinations_checked": 1}
    except (FormulaError, ValueError, TypeError, OverflowError) as exc:
        return {"status": "invalid", "reason": str(exc), "formula": formula}

    return {
        "status": "calculated",
        "game": str(profile.get("game", "Unknown game"))[:100],
        "target": str(profile.get("target", "Unspecified target"))[:200],
        "version": str(profile.get("version", "Unspecified version"))[:100],
        "formula": formula,
        "units": str(profile.get("units", "DPS; confirm game-specific unit"))[:120],
        "assumptions": [str(item)[:300] for item in profile.get("assumptions", [])[:12]]
            if isinstance(profile.get("assumptions", []), list) else [],
        "formula_evidence": verified_quotes,
        **calculation,
    }
