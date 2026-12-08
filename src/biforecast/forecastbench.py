"""forecastbench - honest rolling-origin comparison of simple forecasting methods.

Backtests naive, seasonal naive, moving average, simple exponential smoothing,
Holt linear trend, Holt-Winters additive and linear trend regression on the
same rolling forecast origins, reports MAE, RMSE, MAPE, sMAPE and MASE, ranks
the methods by one metric, then refits the best method on all data and
forecasts the next h periods.

At every origin a method sees only the data before that origin. Smoothing
parameters are chosen by grid search (one-step-ahead squared error) on that
training part alone, so no future value leaks into a backtest forecast.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
METRICS = ("mae", "rmse", "mape", "smape", "mase")
BENCHMARKS = ("naive", "seasonal_naive")
Fit = Tuple[List[float], Dict[str, float]]


def _need(train: Sequence[float], n: int, what: str) -> None:
    if len(train) < n:
        raise ValueError(f"{what} needs at least {n} training points, got {len(train)}")


def naive(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Repeat the last observed value."""
    _need(train, 1, "naive")
    return [train[-1]] * h, {}


def seasonal_naive(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Repeat the value from the same point of the last season."""
    _need(train, season, "seasonal naive")
    n = len(train)
    return [train[n - season + (k % season)] for k in range(h)], {}


def moving_average(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Flat forecast at the mean of the last `window` values."""
    _need(train, window, "moving average")
    return [sum(train[-window:]) / window] * h, {"window": window}


def _ses_run(y: Sequence[float], alpha: float) -> Tuple[float, float]:
    level, sse = y[0], 0.0
    for v in y[1:]:
        err = v - level
        sse += err * err
        level += alpha * err
    return sse, level


def ses(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Simple exponential smoothing with alpha chosen from GRID."""
    _need(train, 3, "simple exponential smoothing")
    alpha = min(GRID, key=lambda a: _ses_run(train, a)[0])
    return [_ses_run(train, alpha)[1]] * h, {"alpha": alpha}


def _holt_run(y: Sequence[float], alpha: float, beta: float) -> Tuple[float, float, float]:
    level, trend, sse = y[0], y[1] - y[0], 0.0
    for v in y[2:]:
        err = v - (level + trend)
        sse += err * err
        new_level = alpha * v + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return sse, level, trend


def holt(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Holt's linear trend method with alpha and beta chosen from GRID."""
    _need(train, 4, "Holt linear trend")
    alpha, beta = min(((a, b) for a in GRID for b in GRID), key=lambda p: _holt_run(train, *p)[0])
    _, level, trend = _holt_run(train, alpha, beta)
    return [level + k * trend for k in range(1, h + 1)], {"alpha": alpha, "beta": beta}


def _hw_run(y: Sequence[float], m: int, alpha: float, beta: float,
            gamma: float) -> Tuple[float, float, float, List[float]]:
    first, second = sum(y[:m]) / m, sum(y[m:2 * m]) / m
    level, trend = first, (second - first) / m
    seasonal = [y[i] - first for i in range(m)]
    sse = 0.0
    for t in range(m, len(y)):
        s = seasonal[t % m]
        err = y[t] - (level + trend + s)
        sse += err * err
        new_level = alpha * (y[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        seasonal[t % m] = gamma * (y[t] - new_level) + (1 - gamma) * s
        level = new_level
    return sse, level, trend, seasonal


def holt_winters(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Additive Holt-Winters with alpha, beta and gamma chosen from GRID."""
    _need(train, 2 * season + 1, "Holt-Winters (two full seasons)")
    best = min(((a, b, g) for a in GRID for b in GRID for g in GRID),
               key=lambda p: _hw_run(train, season, *p)[0])
    _, level, trend, seasonal = _hw_run(train, season, *best)
    n = len(train)
    forecast = [level + k * trend + seasonal[(n + k - 1) % season] for k in range(1, h + 1)]
    return forecast, dict(zip(("alpha", "beta", "gamma"), best))


def linear_trend(train: Sequence[float], h: int, season: int, window: int) -> Fit:
    """Ordinary least squares line through (t, y), extrapolated."""
    _need(train, 2, "linear trend")
    n = len(train)
    t_mean, y_mean = (n - 1) / 2, sum(train) / n
    sxx = sum((t - t_mean) ** 2 for t in range(n))
    slope = sum((t - t_mean) * (v - y_mean) for t, v in enumerate(train)) / sxx
    intercept = y_mean - slope * t_mean
    return [intercept + slope * (n - 1 + k) for k in range(1, h + 1)], {"slope": slope}


METHODS: Dict[str, Callable[[Sequence[float], int, int, int], Fit]] = {
    "naive": naive, "seasonal_naive": seasonal_naive, "moving_average": moving_average,
    "ses": ses, "holt": holt, "holt_winters": holt_winters, "linear_trend": linear_trend,
}


def accuracy(actual: Sequence[float], forecast: Sequence[float]) -> Dict[str, Optional[float]]:
    """MAE, RMSE, MAPE (zero actuals skipped) and sMAPE, the last two in percent."""
    errors = [a - f for a, f in zip(actual, forecast)]
    pct = [abs(e / a) for e, a in zip(errors, actual) if a != 0]
    sym = [2 * abs(e) / (abs(a) + abs(f)) for e, a, f in zip(errors, actual, forecast)
           if abs(a) + abs(f) > 0]
    return {
        "mae": sum(abs(e) for e in errors) / len(errors),
        "rmse": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "mape": 100 * sum(pct) / len(pct) if pct else None,
        "smape": 100 * sum(sym) / len(sym) if sym else None,
        "mape_skipped_zeros": len(errors) - len(pct),
    }


def mase_scale(train: Sequence[float], season: int) -> Optional[float]:
    """Mean absolute error of the in-sample seasonal naive forecast (lag 1 if too short)."""
    m = season if len(train) > season else 1
    diffs = [abs(train[t] - train[t - m]) for t in range(m, len(train))]
    scale = sum(diffs) / len(diffs) if diffs else 0.0
    return scale if scale > 0 else None


def compare(values: Sequence[float], horizon: int = 6, origins: int = 8, step: int = 1,
            season: int = 12, window: int = 3, metric: str = "mase",
            methods: Optional[Sequence[str]] = None) -> Dict:
    """Rolling-origin backtest of every method, ranked by `metric`, plus a
    forecast of the next `horizon` values from the best method refit on all data."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if min(horizon, origins, step, season, window) < 1:
        raise ValueError("horizon, origins, step, season and window must be positive")
    n = len(values)
    first_cut = n - horizon - (origins - 1) * step
    if first_cut < 3:
        raise ValueError(f"{n} points are too few for {origins} origins with horizon {horizon}")
    cuts = [first_cut + i * step for i in range(origins)]
    ranking, skipped = [], []
    for name in methods or METHODS:
        if name not in METHODS:
            raise ValueError(f"unknown method '{name}'; choose from {list(METHODS)}")
        actual, predicted, fold_mase = [], [], []
        try:
            for cut in cuts:
                train, test = values[:cut], values[cut:cut + horizon]
                forecast = METHODS[name](train, horizon, season, window)[0]
                actual += test
                predicted += forecast
                scale = mase_scale(train, season)
                if scale is not None:
                    fold_mase.append(accuracy(test, forecast)["mae"] / scale)
        except ValueError as exc:
            skipped.append({"method": name, "reason": str(exc)})
            continue
        scores = accuracy(actual, predicted)
        scores["mase"] = sum(fold_mase) / len(fold_mase) if fold_mase else None
        ranking.append({"method": name, **scores})
    if not ranking:
        raise ValueError("no method could be backtested on this series")
    ranking.sort(key=lambda r: (r[metric] is None, r[metric] or 0.0))
    best = ranking[0]["method"]
    forecast, params = METHODS[best](values, horizon, season, window)
    return {"n": n, "horizon": horizon, "origins": origins, "step": step, "season": season,
            "metric": metric, "ranking": ranking, "skipped": skipped, "best": best,
            "best_beats_benchmarks": best not in BENCHMARKS,
            "parameters": params, "forecast": forecast}


def _parse_date(text: str) -> Tuple[date, str]:
    text = text.strip()
    if len(text) == 7:
        return date(int(text[:4]), int(text[5:7]), 1), "%Y-%m"
    return date.fromisoformat(text), "%Y-%m-%d"


def future_dates(dates: Sequence[str], h: int) -> List[str]:
    """Continue a regular monthly (or multi-month) or fixed-day date sequence;
    fall back to labels t+1..t+h when the spacing is irregular."""
    parsed = [_parse_date(d) for d in dates]
    days, fmt = [p[0] for p in parsed], parsed[-1][1]
    last = days[-1]
    if len(days) >= 2:
        gaps = {(b.year - a.year) * 12 + b.month - a.month for a, b in zip(days, days[1:])}
        if len(gaps) == 1 and min(gaps) > 0 and len({d.day for d in days}) == 1:
            step = gaps.pop()
            try:
                return [date(last.year + (last.month - 1 + k * step) // 12,
                             (last.month - 1 + k * step) % 12 + 1, last.day).strftime(fmt)
                        for k in range(1, h + 1)]
            except ValueError:
                pass
        spans = {(b - a).days for a, b in zip(days, days[1:])}
        if len(spans) == 1 and min(spans) > 0:
            span = spans.pop()
            return [(last + timedelta(days=k * span)).strftime(fmt) for k in range(1, h + 1)]
    return [f"t+{k}" for k in range(1, h + 1)]


def read_series(path: str, date_col: str = "date", value_col: str = "value",
                series_col: Optional[str] = None) -> Dict[str, Tuple[List[str], List[float]]]:
    """Read one or several series from a CSV, each sorted by date."""
    rows: Dict[str, List[Tuple[date, str, float]]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        wanted = [c for c in (date_col, value_col, series_col) if c]
        missing = [c for c in wanted if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"columns not found in {path}: {missing}")
        for line, row in enumerate(reader, start=2):
            key = row[series_col].strip() if series_col else "(all)"
            try:
                when = _parse_date(row[date_col])[0]
                value = float(row[value_col])
            except (ValueError, TypeError):
                raise ValueError(f"line {line}: bad date or value") from None
            rows.setdefault(key, []).append((when, row[date_col].strip(), value))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    out = {}
    for key, items in rows.items():
        items.sort()
        if len({d for d, _, _ in items}) != len(items):
            raise ValueError(f"series '{key}' has duplicate dates (use --series-col?)")
        out[key] = ([s for _, s, _ in items], [v for _, _, v in items])
    return out


def _fmt(value: Optional[float], width: int = 8) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{value:>{width}.3f}"


def render(name: str, report: Dict) -> str:
    lines = [f"series: {name}  n={report['n']}  horizon={report['horizon']}  "
             f"origins={report['origins']}  season={report['season']}  "
             f"ranked by {report['metric'].upper()}", "",
             f"rank  {'method':<15}  {'MAE':>8}  {'RMSE':>8}  {'MAPE%':>8}  "
             f"{'sMAPE%':>8}  {'MASE':>8}"]
    for i, r in enumerate(report["ranking"], start=1):
        lines.append(f"{i:>4}  {r['method']:<15}  " + "  ".join(
            _fmt(r[m]) for m in ("mae", "rmse", "mape", "smape", "mase")))
    for s in report["skipped"]:
        lines.append(f"skipped {s['method']}: {s['reason']}")
    zeros = report["ranking"][0]["mape_skipped_zeros"]
    lines.append(f"MAPE skips zero actuals: {zeros} skipped." if zeros
                 else "MAPE skips zero actuals: none occurred.")
    params = ", ".join(f"{k}={v:.4g}" for k, v in report["parameters"].items()) or "none"
    lines += ["", f"best: {report['best']} refit on all {report['n']} points "
                  f"(parameters: {params})", f"{'date':<12}  forecast"]
    for when, value in zip(report["dates"], report["forecast"]):
        lines.append(f"{when:<12}  {value:>10.2f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="forecastbench", description=__doc__.split("\n\n")[0])
    p.add_argument("csv", help="CSV with date and value columns")
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="value")
    p.add_argument("--series-col", help="column naming several series to compare separately")
    p.add_argument("--horizon", type=int, default=6, help="forecast horizon h (default 6)")
    p.add_argument("--origins", type=int, default=8, help="number of rolling origins (default 8)")
    p.add_argument("--step", type=int, default=1, help="periods between origins (default 1)")
    p.add_argument("--season", type=int, default=12, help="season length (default 12)")
    p.add_argument("--window", type=int, default=3, help="moving-average window (default 3)")
    p.add_argument("--metric", choices=METRICS, default="mase", help="ranking metric")
    p.add_argument("--methods", help=f"comma-separated subset of {','.join(METHODS)}")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write the forecasts to this CSV file")
    p.add_argument("--fail-on-no-skill", action="store_true",
                   help="exit with status 1 if a naive benchmark ranks first for any series")
    args = p.parse_args(argv)
    try:
        methods = args.methods.split(",") if args.methods else None
        reports = {}
        for name, (dates, values) in read_series(args.csv, args.date_col, args.value_col,
                                                 args.series_col).items():
            report = compare(values, args.horizon, args.origins, args.step, args.season,
                             args.window, args.metric, methods)
            report["dates"] = future_dates(dates, args.horizon)
            reports[name] = report
        if args.out:
            with open(args.out, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["series", "date", "method", "forecast"])
                for name, r in reports.items():
                    for when, value in zip(r["dates"], r["forecast"]):
                        writer.writerow([name, when, r["best"], f"{value:.4f}"])
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        print("\n\n".join(render(name, r) for name, r in reports.items()))
    no_skill = any(not r["best_beats_benchmarks"] for r in reports.values())
    return 1 if args.fail_on_no_skill and no_skill else 0


if __name__ == "__main__":
    raise SystemExit(main())
