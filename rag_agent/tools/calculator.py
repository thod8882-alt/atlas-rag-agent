"""Small, bounded arithmetic and statistics tools. Expressions are parsed as data."""
from __future__ import annotations

import ast
import math
import operator
import re
import statistics
from collections.abc import Callable

OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b, ast.Mod: operator.mod, ast.Pow: math.pow,
}
NumberList = list[float]
STATS: dict[str, Callable[[NumberList], float]] = {
    "mean": statistics.mean, "average": statistics.mean, "median": statistics.median,
    "min": min, "max": max, "sum": math.fsum, "stdev": statistics.stdev,
    "variance": statistics.variance, "trung bình": statistics.mean, "trung vị": statistics.median,
}


def bounded(x: float) -> float:
    if not math.isfinite(x) or abs(x) > 1e15:
        raise ValueError("Number exceeds the calculator limit.")
    return x


def evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (float, int)) and not isinstance(node.value, bool):
        return bounded(float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        lhs, rhs = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(rhs) > 12 or not rhs.is_integer()):
            raise ValueError("Use a small integer exponent.")
        return bounded(OPS[type(node.op)](lhs, rhs))
    raise ValueError("Only numbers and arithmetic operators are allowed.")


def calculate(question: str) -> str | None:
    """Return None for a document lookup, and a formatted result for a calculation."""
    q = question.casefold().strip().rstrip("?").strip()
    raw = re.sub(r"^(?:calculate|compute|what is|tính|calc)\s*:?\s+", "", q)
    translated = raw
    for name, op in [("divided by", "/"), ("multiplied by", "*"), ("times", "*"),
                     ("plus", "+"), ("minus", "-"), ("nhân", "*"), ("chia", "/"),
                     ("cộng", "+"), ("trừ", "-")]:
        translated = re.sub(r",?\s+" + name + r"\s+", " " + op + " ", translated)
    if re.fullmatch(r"[\d.+*/%() \t-]+", translated):
        raw = translated
    stat = re.fullmatch(r"(?:the )?(" + "|".join(STATS) + r")(?:\s+of|\s+của)?[\s:(]+(.+?)\)?", raw)
    if not stat and not re.fullmatch(r"[\d.+*/%() \t-]+", raw):
        return None
    if not stat and not re.search(r"[+*/%-]", raw):
        return None
    if len(raw) > 240:
        raise ValueError("Calculation too long.")
    try:
        if stat:
            numbers = stat[2].split(",")
            if not all(re.fullmatch(r"\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*", s) for s in numbers):
                return None
            result = bounded(STATS[stat[1]]([bounded(float(x)) for x in numbers]))
        else:
            tree = ast.parse(raw, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 64:
                raise ValueError("Too many operations.")
            result = evaluate(tree.body)
    except (ArithmeticError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Invalid or out-of-range calculation.") from exc
    return f"{raw} = {result:.12g}"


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
    seconds = re.findall(r"(?<![\d.-])(\d+(?:\.\d+)?)\s*(?:seconds?|giây)\b", evidence.casefold())
    if len(seconds) != 1:
        return None
    amount = bounded(float(seconds[0]))
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "hai": 2, "ba": 3, "bốn": 4, "năm": 5}
    multiple = re.search(r"\b(\d{1,5}|" + "|".join(words) + r")\s+(?:consecutive |sequential )?"
                         r"(?:requests|timeouts|times|yêu cầu|lần)\b", q)
    if multiple and re.search(r"total|in a row|consecutive|sequential|lần lượt|tổng", q):
        count = int(multiple[1]) if multiple[1].isdigit() else words[multiple[1]]
        return f"{count} × {amount:g} = {bounded(count * amount):g} seconds"
    if re.search(r"\b(?:milliseconds?|ms|mili giây)\b", q):
        return f"{amount:g} × 1000 = {bounded(amount * 1000):g} ms"
    return None
