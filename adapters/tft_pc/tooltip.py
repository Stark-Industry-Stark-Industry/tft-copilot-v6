import ast
import operator
import re
from collections.abc import Mapping
from math import isfinite


TOKEN = re.compile(r"@([^@\r\n]{1,96})@")
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _hash_name(name: str) -> str:
    value = 2166136261
    for byte in name.lower().encode():
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return f"{{{value:08x}}}"


def tooltip_values(records: Mapping | list) -> dict:
    if isinstance(records, Mapping):
        return dict(records)
    return {record["name"]: record["value"] for record in records if "name" in record and "value" in record}


def _binary(operation, left, right):
    if not isinstance(left, tuple) and not isinstance(right, tuple):
        return operation(left, right)
    count = len(left) if isinstance(left, tuple) else len(right)
    first = left if isinstance(left, tuple) else (left,) * count
    second = right if isinstance(right, tuple) else (right,) * count
    return tuple(operation(a, b) for a, b in zip(first, second, strict=True))


def _number(value):
    if isinstance(value, (tuple, list)):
        if not value or any(type(part) not in (int, float) or not isfinite(part) for part in value):
            raise ValueError("variable must have finite numeric values")
        return tuple(value)
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("variable must be numeric")
    return value


def _interpret(node: ast.AST, variables: dict):
    if isinstance(node, ast.Name):
        name = node.id.casefold()
        return _number(variables[name] if name in variables else variables[_hash_name(name)])
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return _binary(OPERATORS[type(node.op)], _interpret(node.left, variables), _interpret(node.right, variables))
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        return _binary(operator.mul, sign, _interpret(node.operand, variables))
    raise ValueError("unsupported tooltip expression")


def _format(value) -> str:
    if isinstance(value, tuple):
        # CDragon champion values use indices 1–3 for the ordinary star levels.
        values = value[1:4] if len(value) == 7 else value
        return "/".join(_format(part) for part in values)
    if not isfinite(value):
        raise ValueError("result is not finite")
    normalized = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if normalized == "-0" else normalized


def resolve_tooltip(description: str, records: Mapping | list) -> tuple[str, tuple[str, ...]]:
    """Return substituted text and the exact unresolved tokens."""
    variables = {name.casefold(): value for name, value in tooltip_values(records).items()}
    unresolved = []

    def substitute(match: re.Match) -> str:
        expression = match.group(1).strip()
        try:
            if expression.casefold() in variables:
                return _format(_number(variables[expression.casefold()]))
            return _format(_interpret(ast.parse(expression, mode="eval").body, variables))
        except (ArithmeticError, KeyError, SyntaxError, TypeError, ValueError):
            unresolved.append(expression)
            return match.group()

    return TOKEN.sub(substitute, description), tuple(dict.fromkeys(unresolved))
