"""Local, evenly spaced time series forecasts and deterministic what-if scenarios."""

from __future__ import annotations

import csv
import math
import re
import shlex
from dataclasses import dataclass
from io import StringIO
from statistics import fmean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_agent.retrieval.library import Library


_FORECAST_HELP = (
    "Use /forecast 10,12,14,16,18,20 steps=3 or /forecast sales.csv column=units steps=3.\n"
    "Supply 6–10,000 observations in time order at equal intervals. CSV files need a header. "
    "Use steps=1 to 24. "
    "Add period=4 to compare a repeating four-step cycle."
)
_SIMULATE_HELP = (
    "Try /simulate 10,12,14,16,18,20 change=+10% steps=3 or "
    "/simulate stock=100 inflow=20 outflow=15 target=outflow change=+5 steps=4 start=2 end=3.\n"
    "Use change=+5 for an additive shift or change=-5% for a relative shift. "
    "The change applies from start through end, by default every step."
)
_MAX_ROWS = 10_000
_MAX_STEPS = 24


def _number(raw: str) -> float:
    try:
        number = float(raw)
    except ValueError:
        raise ValueError("Expected a numeric value.") from None
    if not math.isfinite(number) or abs(number) > 1e12:
        raise ValueError("Use finite numbers between -10¹² and 10¹².")
    return number


def csv_series(text: str, column: str | None = None) -> list[float]:
    """Parse CSV text in file order. Dates and other labels do not determine spacing."""
    rows = csv.reader(StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    try:
        header = [name.strip().casefold() for name in next(rows, list[str]())]
        if not header or len(set(header)) != len(header) or "" in header:
            raise ValueError("CSV needs a header row with unique, nonempty column names.")
        if column is None:
            if len(header) > 2:
                raise ValueError("Choose a CSV column with column=units.")
            index = len(header) - 1
            # Never silently discard an observation from a headerless time series.
            try:
                float(header[index])
            except ValueError:
                pass
            else:
                raise ValueError("CSV needs a header naming the measured column.")
        elif column.casefold() in header:
            index = header.index(column.casefold())
        else:
            raise ValueError("That column is missing from the CSV header.")
        values: list[float] = []
        for row in rows:
            if len(values) >= _MAX_ROWS:
                raise ValueError("CSV exceeds 10,000 observations.")
            if len(row) != len(header):
                raise ValueError(f"Wrong column count at CSV line {rows.line_num}.")
            try:
                values.append(_number(row[index]))
            except ValueError:
                raise ValueError(f"Expected a finite numeric observation at CSV line {rows.line_num}.") from None
        return values
    except csv.Error:
        raise ValueError("Invalid CSV. Check quotes and field lengths.") from None


def _series(data: str, column: str | None, library: Library | None) -> list[float]:
    if data.casefold().endswith(".csv"):
        if library is None or any(c in data for c in "\\:") or any(
            not part or part.startswith(".") for part in data.split("/")
        ):
            raise ValueError("Choose a plain CSV filename from your local library.")
        try:
            body = library.document_text(data)
        except (OSError, ValueError):
            raise ValueError("Could not read that CSV. Check the name in your local library.") from None
        return csv_series(body, column)
    if column is not None:
        raise ValueError("Use column= only with a CSV filename.")
    if not data:
        raise ValueError("Supply observations or a CSV filename.")
    return [_number(value) for value in re.split(r"\s*,\s*|\s+", data)]


@dataclass(frozen=True)
class Forecast:
    model: str
    mae: dict[str, float]
    origins: int
    values: list[float]
    widths: list[float]


def _models(history: list[float], steps: int, period: int) -> dict[str, list[float]]:
    """Fit each candidate using only observations available at this origin."""
    recent = history[-24:]
    center = (len(recent) - 1) / 2
    mean = fmean(recent)
    slope = math.fsum((i - center) * (v - mean) for i, v in enumerate(recent)) / math.fsum(
        (i - center) ** 2 for i in range(len(recent))
    )
    predictions = {
        "last": [recent[-1]] * steps,
        "mean(3)": [fmean(recent[-3:])] * steps,
        "linear": [mean + slope * (center + h) for h in range(1, steps + 1)],
    }
    if period:
        predictions[f"seasonal({period})"] = [history[-period + h % period] for h in range(steps)]
    return predictions


def forecast(values: list[float], steps: int = 3, period: int = 0) -> Forecast:
    """Select by rolling one-step MAE and estimate horizon-specific error bands."""
    if not 6 <= len(values) <= _MAX_ROWS or any(not math.isfinite(x) or abs(x) > 1e12 for x in values):
        raise ValueError("Supply 6–10,000 finite observations of magnitude at most 10¹².")
    if not 1 <= steps <= _MAX_STEPS:
        raise ValueError("Use steps=1 to 24.")
    if period and not 2 <= period <= min(120, len(values) // 2):
        raise ValueError("Use a period from 2 to 120 and supply at least two complete cycles.")
    predictions = _models(values, steps, period)
    errors: dict[str, list[list[float]]] = {model: [[] for _ in range(steps)] for model in predictions}
    # Bound work on long series and never use the target in the training window.
    for origin in range(max(3, period, len(values) - 60), len(values)):
        history = values[max(0, origin - max(24, period)):origin]
        truth = values[origin:origin + steps]
        for name, path in _models(history, len(truth), period).items():
            for i, (actual, estimate) in enumerate(zip(truth, path, strict=True)):
                errors[name][i].append(abs(actual - estimate))

    mae = {name: fmean(by_step[0]) for name, by_step in errors.items()}
    best = min(mae, key=mae.__getitem__)
    widths: list[float] = []
    for h, residuals in enumerate(errors[best], start=1):
        if h > 1 and len(residuals) < 5:
            widths.append(widths[0] * math.sqrt(h))
        else:
            widths.append(sorted(residuals)[math.ceil(0.9 * len(residuals)) - 1])
    return Forecast(best, mae, len(errors[best][0]), predictions[best], widths)


def _arguments(args: str) -> tuple[str, dict[str, str]]:
    if len(args) > 200_000 or "\\" in args:
        raise ValueError("Use plain filenames or inline observations without backslashes.")
    try:
        tokens = shlex.split(args)
    except ValueError:
        raise ValueError("Check quotation marks around your CSV filename or column.") from None
    data: list[str] = []
    options: dict[str, str] = {}
    for token in tokens:
        name, sep, value = token.partition("=")
        if sep:
            key = name.casefold()
            if not key or not value or key in options:
                raise ValueError("Give each option one value.")
            options[key] = value
        else:
            data.append(token)
    return " ".join(data), options


def _step(raw: str, limit: int) -> int:
    if not re.fullmatch(r"[0-9]{1,3}", raw) or not 1 <= int(raw) <= limit:
        raise ValueError(f"Use a whole number from 1 to {limit} for this step or period.")
    return int(raw)


def _report(data: str, values: list[float], result: Forecast, column: str | None) -> list[str]:
    source = "inline series"
    if data.casefold().endswith(".csv"):
        source = f"{data} • " + (f"column {column}" if column else "last column")
    scores = ", ".join(f"{name} {error:.5g}" for name, error in result.mae.items())
    return [
        f"{source} • {len(values)} observations. Assumes equal spacing in supplied order. "
        f"Mean {fmean(values):.6g}, range {min(values):.6g} to {max(values):.6g}, last {values[-1]:.6g}.",
        f"Observed net change {values[-1]-values[0]:+.6g}. "
        f"Projected baseline change over {len(result.values)} step(s) {result.values[-1]-values[-1]:+.6g}.",
        f"Rolling backtest over {result.origins} one-step predictions. "
        f"Mean absolute error (MAE), lower is better • {scores}.",
        f"Selected {result.model}. The linear fit uses up to 24 recent observations.",
    ]


def _simulate(data: str, opts: dict[str, str], steps: int, library: Library | None) -> str:
    """Compare a scheduled change against the same unchanged initial conditions."""
    start = _step(opts.pop("start", "1"), steps)
    end = _step(opts.pop("end", str(steps)), steps)
    if end < start:
        raise ValueError("The intervention must start on or before its end.")
    raw = opts.pop("change", "")
    if not raw:
        raise ValueError("Specify a change such as change=+5 or change=-10%.")
    shift = _number(raw.removesuffix("%"))

    def changed(value: float) -> float:
        return value * (1 + shift / 100) if raw.endswith("%") else value + shift

    if "stock" in opts:
        if data or not {"inflow", "outflow"} <= opts.keys() or opts.keys() - {
            "stock", "inflow", "outflow", "target"
        }:
            raise ValueError("Specify stock, inflow and outflow together with an optional target.")
        stock, incoming, outgoing = (_number(opts[key]) for key in ("stock", "inflow", "outflow"))
        target = opts.get("target", "outflow").casefold()
        if target not in ("inflow", "outflow"):
            raise ValueError("Choose target=inflow or target=outflow.")
        new_in = changed(incoming) if target == "inflow" else incoming
        new_out = changed(outgoing) if target == "outflow" else outgoing
        if min(stock, incoming, outgoing, new_in, new_out) < 0:
            raise ValueError("Initial stock and all flows must stay nonnegative.")
        lines = [
            f"Initial stock {stock:g}, inflow {incoming:g}, outflow {outgoing:g} per step.",
            "Each step adds inflow, then removes up to the outflow limit. Unmet outflow is discarded.",
        ]
        baseline: list[float] = []
        scenario: list[float] = []
        base = alternative = stock
        for h in range(1, steps + 1):
            base = max(0.0, base + incoming - outgoing)
            added, removed = (new_in, new_out) if start <= h <= end else (incoming, outgoing)
            alternative = max(0.0, alternative + added - removed)
            baseline.append(base)
            scenario.append(alternative)
    else:
        values, result = _fit(data, opts, steps, library)
        lines = _report(data, values, result, opts.get("column"))
        target = "forecast level"
        baseline = result.values
        scenario = [changed(v) if start <= h <= end else v for h, v in enumerate(baseline, 1)]
        lines.append("Each change applies independently to the baseline forecast, without compounding.")
    lines.append(f"Hypothetical {target} change {raw} for steps {start}–{end} inclusive.")
    lines.append("Step | Baseline | Scenario | Difference")
    for h, (a, b) in enumerate(zip(baseline, scenario, strict=True), 1):
        lines.append(f"+{h} | {a:.8g} | {b:.8g} | {b-a:+.8g}")
    return "\n".join(lines)


def _fit(data: str, opts: dict[str, str], steps: int, library: Library | None) -> tuple[list[float], Forecast]:
    if opts.keys() - {"column", "period"}:
        raise ValueError("Supported series options are column, steps and period.")
    period = _step(opts["period"], 120) if "period" in opts else 0
    values = _series(data, opts.get("column"), library)
    return values, forecast(values, steps, period)


def analyze(question: str, library: Library | None = None) -> str | None:
    parts = question.strip().split(maxsplit=1)
    if not parts or parts[0].casefold() not in {"/forecast", "/simulate"}:
        return None
    simulate = parts[0].casefold() == "/simulate"
    help_text = _SIMULATE_HELP if simulate else _FORECAST_HELP
    if len(parts) == 1 or parts[1].casefold() == "help":
        return help_text
    try:
        data, opts = _arguments(parts[1])
        steps = _step(opts.pop("steps", "3"), _MAX_STEPS)
        if simulate:
            return _simulate(data, opts, steps, library)
        values, result = _fit(data, opts, steps, library)
    except ValueError as exc:
        return f"{exc}\n{help_text}"
    lines = _report(data, values, result, opts.get("column"))
    lines.append("Step | Forecast | Approximate 90% interval")
    for h, (v, w) in enumerate(zip(result.values, result.widths, strict=True), 1):
        lines.append(f"+{h} | {v:.8g} | [{v-w:.8g}, {v+w:.8g}]")
    lines.append(
        "Bands use the 90th percentile of absolute backtest errors at each horizon. "
        "With fewer than five errors beyond step one, the one-step width scales by √step. "
        "Short histories, model selection and changing trends can make these bands too narrow."
    )
    if not any(result.widths):
        lines.append("A perfect backtest yields zero width. Future outcomes can still vary.")
    return "\n".join(lines)
