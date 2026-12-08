import json
import math
import os
import random
import tempfile
from decimal import Decimal

from biforecast import (accuracy, compare, compute_kpis, future_dates, mad_flags, monthly_mrr,
                        reconciles, track, waterfall)
from biforecast import forecastbench, kpitrack


def _seasonal_series(n=72, seed=0):
    r = random.Random(seed)
    return [100 + 0.8 * t + 20 * math.sin(2 * math.pi * t / 12) + r.gauss(0, 2) for t in range(n)]


def test_accuracy_metrics_and_mape_skips_zeros():
    scores = accuracy([0.0, 10.0, 20.0], [1.0, 12.0, 17.0])
    assert scores["mae"] == 2.0
    assert abs(scores["rmse"] - math.sqrt(14 / 3)) < 1e-12
    assert scores["mape_skipped_zeros"] == 1
    assert abs(scores["mape"] - 100 * (0.2 + 0.15) / 2) < 1e-12
    assert abs(scores["smape"] - 100 * (2 + 4 / 22 + 6 / 37) / 3) < 1e-12


def test_holt_winters_wins_on_trend_plus_seasonality():
    report = compare(_seasonal_series(), horizon=12, origins=6, season=12)
    ranking = [r["method"] for r in report["ranking"]]
    assert report["best"] == "holt_winters" and report["best_beats_benchmarks"]
    assert ranking.index("holt_winters") < ranking.index("seasonal_naive") < ranking.index("naive")
    assert report["ranking"][0]["mase"] < 0.5
    assert len(report["forecast"]) == 12


def test_backtest_never_sees_the_future():
    values = _seasonal_series(48, seed=3)
    # one-step naive forecasts from the last 4 origins: error = y[t] - y[t-1] exactly;
    # if a fold's target leaked into its training data the error would be zero
    report = compare(values, horizon=1, origins=4, methods=["naive"])
    expected = sum(abs(values[t] - values[t - 1]) for t in range(44, 48)) / 4
    assert abs(report["ranking"][0]["mae"] - expected) < 1e-9 and expected > 0
    # a two-step horizon scores both steps against the same origin's last value
    report = compare(values, horizon=2, origins=1, methods=["naive"])
    expected = (abs(values[46] - values[45]) + abs(values[47] - values[45])) / 2
    assert abs(report["ranking"][0]["mae"] - expected) < 1e-9


def test_short_series_skips_seasonal_methods_and_future_dates():
    report = compare(list(range(1, 21)), horizon=3, origins=3, season=12)
    skipped = {s["method"] for s in report["skipped"]}
    assert skipped == {"holt_winters"}  # needs 25 training points, the first origin has 15
    assert report["best"] in ("linear_trend", "holt")
    assert future_dates(["2025-11-01", "2025-12-01"], 2) == ["2026-01-01", "2026-02-01"]
    assert future_dates(["2025-10", "2026-01"], 1) == ["2026-04"]
    assert future_dates(["2025-01-01", "2025-01-08"], 1) == ["2025-01-15"]


def test_forecastbench_cli_series_col_json_and_bad_input(capsys):
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "sales.csv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("region,date,value\n")
        for region, seed in (("a", 1), ("b", 2)):
            for t, v in enumerate(_seasonal_series(48, seed)):
                fh.write(f"{region},{2021 + t // 12}-{t % 12 + 1:02d},{v:.3f}\n")
    out = os.path.join(folder, "forecast.csv")
    code = forecastbench.main([path, "--series-col", "region", "--horizon", "6",
                               "--json", "--out", out, "--fail-on-no-skill"])
    reports = json.loads(capsys.readouterr().out)
    assert code == 0 and set(reports) == {"a", "b"}
    assert reports["a"]["dates"][0] == "2025-01"
    assert len(open(out, encoding="utf-8").read().splitlines()) == 1 + 2 * 6
    assert forecastbench.main([path]) == 2  # duplicate dates without --series-col
    assert "duplicate dates" in capsys.readouterr().err


def _random_book(seed=5, customers=60, months=18):
    r = random.Random(seed)
    records = []
    for c in range(customers):
        mrr = Decimal(r.choice(["19.99", "49.50", "99.00", "0.10"]))
        start = r.randint(0, months // 2)
        for m in range(start, months):
            if r.random() < 0.05:
                break  # churned
            if r.random() < 0.1:
                mrr = (mrr * Decimal(str(r.uniform(0.5, 1.8)))).quantize(Decimal("0.01"))
            records.append((f"c{c}", f"2024-{m + 1:02d}" if m < 12 else f"2025-{m - 11:02d}", mrr))
    return records


def test_waterfall_reconciles_exactly_with_mrr_change():
    rows = compute_kpis(monthly_mrr(_random_book()))
    assert reconciles(rows)
    for prev, row in zip(rows, rows[1:]):
        bridge = (row["new_mrr"] + row["expansion_mrr"] - row["contraction_mrr"]
                  - row["churned_mrr"])
        assert row["mrr"] - prev["mrr"] == bridge == row["net_new_mrr"]
        assert isinstance(bridge, Decimal)
        assert row["arr"] == 12 * row["mrr"]


def test_waterfall_categories_and_retention():
    prev = {"a": Decimal(100), "b": Decimal(100), "c": Decimal(100), "d": Decimal(100)}
    cur = {"a": Decimal(150), "b": Decimal(60), "d": Decimal(100), "e": Decimal(40)}
    flows = waterfall(prev, cur)
    assert flows == {"new_mrr": 40, "expansion_mrr": 50, "contraction_mrr": 40,
                     "churned_mrr": 100, "churned_customers": 1}
    rows = compute_kpis({"2025-01": prev, "2025-02": cur})
    assert rows[0]["new_mrr"] is None
    assert rows[1]["logo_churn_rate"] == 0.25
    assert abs(rows[1]["grr"] - 260 / 400) < 1e-12 and abs(rows[1]["nrr"] - 310 / 400) < 1e-12
    assert rows[1]["active_customers"] == 4


def test_mad_flags_catch_a_churn_spike_only():
    rows = [{"month": f"m{i:02d}", "churned_mrr": 100 + (i % 3) * 5} for i in range(15)]
    rows[13]["churned_mrr"] = 400
    flags = mad_flags(rows, k=5, min_history=6, kpis=["churned_mrr"])
    assert [f["month"] for f in flags] == ["m13"]
    assert mad_flags(rows, k=5, min_history=14, kpis=["churned_mrr"]) == []


def test_kpitrack_cli_fail_on_flag_and_bad_input(capsys):
    folder = tempfile.mkdtemp()
    good = os.path.join(folder, "subs.csv")
    with open(good, "w", encoding="utf-8") as fh:
        fh.write("customer_id,month,mrr\n")
        for m in range(1, 17):
            for c in range(20):
                if m == 15 and c < 10:
                    continue  # half the customers churn in month 15
                if m == 16 and c < 10:
                    continue
                fh.write(f"c{c},2025-{m:02d},50\n" if m <= 12 else f"c{c},2026-{m - 12:02d},50\n")
            fh.write(f"n{m},{2025 if m <= 12 else 2026}-{(m - 1) % 12 + 1:02d},{10 + m % 3}\n")
    assert kpitrack.main([good, "--fail-on-flag"]) == 1
    assert "2026-03  churned_mrr" in capsys.readouterr().out
    assert kpitrack.main([good, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["reconciles"] and any(f["kpi"] == "churned_mrr" for f in report["flags"])
    bad = os.path.join(folder, "gap.csv")
    with open(bad, "w", encoding="utf-8") as fh:
        fh.write("customer_id,month,mrr\na,2025-01,10\na,2025-03,10\n")
    assert kpitrack.main([bad]) == 2
    assert "contiguous" in capsys.readouterr().err
