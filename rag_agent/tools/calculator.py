"""Small, bounded arithmetic and statistics tools. Expressions are parsed as data."""
from __future__ import annotations

import ast
import math
import operator
import re
import statistics
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

# Arithmetic is exact: typed decimals become fractions, so 0.3 % 0.1 is 0 and 0.1 * 3 - 0.3 is 0,
# where binary floats give 0.1 and 5.55e-17. Only the final result is rounded for display.
OPS: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
# Exact fractions can grow without bound in size while staying small in value ((1/3)**12)**12...).
MAX_BITS = 2048
# English thousands separators: 1,000 or 12,345.5 (not 1,5 or a list like 1,2,3).
THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])")
NumberList = list[float]
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
# Dates (12/25/2026, 2026-12-25), phone numbers and IDs (0412-345-678, 10-3-2) are not sums.
NOT_ARITHMETIC = re.compile(r"\d{1,4}([/-])\d{1,2}\1\d{1,4}|\d+(?:-\d+){2,}|\b0\d+-\d+")
STATS: dict[str, Callable[[NumberList], float]] = {
    "mean": statistics.mean, "average": statistics.mean, "median": statistics.median,
    "min": min, "max": max, "sum": math.fsum, "stdev": statistics.stdev,
    "variance": statistics.variance, "trung bình": statistics.mean, "trung vị": statistics.median,
}


def bounded(x: float) -> float:
    if not math.isfinite(x) or abs(x) > 1e15:
        raise ValueError("Number exceeds the calculator limit.")
    return x


def exact(x: Fraction) -> Fraction:
    """The same magnitude limit as bounded(), plus a size limit on the exact representation."""
    if abs(x) > 10**15 or max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS:
        raise ValueError("Number exceeds the calculator limit.")
    return x


def evaluate(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, (float, int)) and not isinstance(node.value, bool):
        # repr() is the shortest decimal that reads back as the same float, i.e. the typed literal.
        return exact(Fraction(node.value) if isinstance(node.value, int) else Fraction(repr(node.value)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        lhs, rhs = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(rhs) > 12 or rhs.denominator != 1:
                raise ValueError("Use a small integer exponent.")
            rhs = int(rhs)  # An integer power of a fraction stays an exact fraction.
        return exact(OPS[type(node.op)](lhs, rhs))
    raise ValueError("Only numbers and arithmetic operators are allowed.")


def _shown(result: Fraction | float) -> str:
    if isinstance(result, Fraction):
        return str(result.numerator) if result.denominator == 1 else f"{float(result):.12g}"
    return str(int(result)) if result.is_integer() else f"{result:.12g}"


def calculate(question: str) -> str | None:
    """Return None for a document lookup, and a formatted result for a calculation."""
    if NOT_ARITHMETIC.search(question):
        return None
    q = question.casefold().strip().rstrip("?").strip()
    raw = re.sub(r"^(?:calculate|compute|what is|tính|calc)\s*:?\s+", "", q)
    translated = raw
    for name, op in [("divided by", "/"), ("multiplied by", "*"), ("times", "*"),
                     ("plus", "+"), ("minus", "-"), ("nhân", "*"), ("chia", "/"),
                     ("cộng", "+"), ("trừ", "-")]:
        translated = re.sub(r",?\s+" + name + r"\s+", " " + op + " ", translated)
    percent_form = rf"({NUMBER})\s*%\s+(?:of|của)\s+({NUMBER})"
    grouped = THOUSANDS.sub(lambda m: m[0].replace(",", ""), translated)
    if re.fullmatch(r"[\d.+*/%() \t-]+", grouped) or re.fullmatch(percent_form, grouped):
        raw = grouped
    stat = re.fullmatch(r"(?:the )?(" + "|".join(STATS) + r")(?:\s+of|\s+của)?[\s:(]+(.+?)\)?", raw)
    percent = re.fullmatch(percent_form, raw)
    if not stat and not percent and not re.fullmatch(r"[\d.+*/%() \t-]+", raw):
        return None
    if not stat and not re.search(r"[+*/%-]", raw):
        return None
    if len(raw) > 240:
        raise ValueError("Calculation too long.")
    try:
        result: Fraction | float
        if percent:
            rate, amount = (exact(Fraction(value)) for value in percent.groups())
            result = exact(rate / 100 * amount)
        elif stat:
            numbers = stat[2].split(",")
            if not all(re.fullmatch(NUMBER, s.strip()) for s in numbers):
                return None
            result = bounded(STATS[stat[1]]([bounded(float(x)) for x in numbers]))
        else:
            tree = ast.parse(raw, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 64:
                raise ValueError("Too many operations.")
            result = evaluate(tree.body)
    except (ArithmeticError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Invalid or out-of-range calculation.") from exc
    return f"{raw} = {_shown(result)}"


def _single_seconds(evidence: str) -> Decimal | None:
    """Read a single unambiguous number, excluding ranges and mixed units."""
    text = evidence.casefold()
    matches = re.findall(r"(?<![\w.,+\-–—:/])(\d+(?:\.\d+)?)\s*(?:seconds?|giây)\b", text)
    if len(matches) != 1 or len(matches[0]) > 21:
        return None
    # Reject a second quantity, including the lower end of "5 to 12 seconds".
    if len(re.findall(r"\d+(?:\.\d+)?", text)) != 1:
        return None
    amount = Decimal(matches[0])
    return amount if amount <= 10**15 else None


def derive_duration(question: str, evidence: str) -> str | None:
    """Derive a same-day time difference or convert a single grounded duration."""
    q = question.casefold()
    clock = r"\b([01]?\d|2[0-3]):([0-5]\d)\b"
    times = [int(h) * 60 + int(m) for h, m in re.findall(clock, evidence)]
    arrivals = [int(h) * 60 + int(m) for h, m in re.findall(clock, q)]
    if len(times) == 2 and times[1] > times[0] and re.search(
        r"(?:minutes?|bao nhiêu phút|mấy phút|số tiếng|bao nhiêu tiếng|how (?:many hours|long)|bao lâu)", q
    ):
        start, end = times
        if len(arrivals) > 1:
            return None
        if arrivals:
            if not start <= arrivals[0] <= end:
                return None
            start = arrivals[0]
        minutes = end - start
        if "hours" in q or "tiếng" in q:
            return f"{minutes / 60:g} hours"
        return f"{minutes} minutes"
    amount = _single_seconds(evidence)
    if amount is None:
        return None
    value = format(amount.normalize(), "f")
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "hai": 2, "ba": 3, "bốn": 4, "năm": 5}
    multiple = re.search(r"\b(\d{1,5}|" + "|".join(words) + r")\s+(?:consecutive |sequential )?"
                         r"(?:requests|timeouts|times|yêu cầu|lần)\b", q)
    if multiple and re.search(r"total|in a row|consecutive|sequential|lần lượt|tổng", q):
        count = int(multiple[1]) if multiple[1].isdigit() else words[multiple[1]]
        total = count * amount
        if total <= 10**15:
            return f"{count} × {value} = {total.normalize():f} seconds"
        return None
    if re.search(r"\b(?:milliseconds?|ms|mili giây)\b", q):
        total = 1000 * amount
        if total <= 10**15:
            return f"{value} × 1000 = {total.normalize():f} ms"
    return None
