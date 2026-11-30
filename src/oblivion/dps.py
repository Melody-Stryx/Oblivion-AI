from __future__ import annotations

import ast
import itertools
import math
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
