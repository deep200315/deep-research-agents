"""Exact arithmetic for the agents, so a sum, ratio or conversion is never the model's guess.

Only numbers (digits, a decimal point, `_` or `,` as thousands separators, an optional `%`
meaning /100), `+ - * / // %`, `**` with a small integer exponent and brackets are accepted, parsed
with `ast` and evaluated in `Decimal` at 28 significant digits. Names, calls, attributes, strings
and anything else are refused, so nothing but arithmetic can run.
"""

import ast
import re
from decimal import Decimal, DivisionByZero, InvalidOperation, getcontext

MAX_CHARS = 200
MAX_EXPONENT = 12
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])")  # "12%" but not the modulo in "7 % 3"


class CalcError(ValueError):
    pass


def _number(text: str) -> str:
    return text.replace(",", "").replace("_", "")


def _eval(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        match node.op:
            case ast.Add():
                return left + right
            case ast.Sub():
                return left - right
            case ast.Mult():
                return left * right
            case ast.Div():
                return left / right
            case ast.FloorDiv():
                return left // right
            case ast.Mod():
                return left % right
            case ast.Pow():
                if right != right.to_integral_value() or abs(right) > MAX_EXPONENT:
                    raise CalcError(f"exponents must be whole numbers up to {MAX_EXPONENT}")
                return left**right
    raise CalcError(f"only numbers and + - * / // % ** ( ) are allowed, not {type(node).__name__}")


def evaluate(expression: str) -> Decimal:
    if len(expression) > MAX_CHARS:
        raise CalcError(f"expressions are limited to {MAX_CHARS} characters")
    text = _PERCENT.sub(lambda m: f"({m.group(1)}/100)", expression)
    text = re.sub(r"\d[\d,_]*(?:\.\d+)?", lambda m: _number(m.group(0)), text)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise CalcError("not an arithmetic expression") from exc
    getcontext().prec = 28
    try:
        return _eval(tree)
    except (DivisionByZero, InvalidOperation, ZeroDivisionError) as exc:
        raise CalcError("division by zero or an undefined result") from exc


def render(value: Decimal) -> str:
    """Up to six decimals, trailing zeros dropped, with thousands separators."""
    text = f"{value.quantize(Decimal('0.000001')):,f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


# Unit constants an expression may use without a source: percent, thousand, lakh, million, crore.
UNIT_CONSTANTS = frozenset(
    Decimal(n)
    for n in ("1", "2", "10", "12", "100", "1000", "100000", "1000000", "10000000", "1000000000")
)
_NUMBER = re.compile(r"\d[\d,_]*(?:\.\d+)?")


def numbers_in(text: str) -> set[Decimal]:
    """Every number written in `text` (thousands separators dropped)."""
    out: set[Decimal] = set()
    for match in _NUMBER.findall(text):
        try:
            out.add(Decimal(_number(match)))
        except InvalidOperation:
            continue
    return out


def unsourced(expression: str, allowed: set[Decimal]) -> list[str]:
    """The numbers in `expression` that are neither in `allowed` nor unit constants."""
    missing: list[str] = []
    for match in _NUMBER.findall(expression):
        value = Decimal(_number(match))
        if value not in allowed and value not in UNIT_CONSTANTS and match not in missing:
            missing.append(match)
    return missing
