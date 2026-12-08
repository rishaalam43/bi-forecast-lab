"""Regenerate the synthetic example files (seeded, so the output is identical every run).

monthly_sales.csv   72 months of sales: linear trend + yearly seasonality + noise
regional_sales.csv  the same kind of series for two regions, for --series-col
subscriptions.csv   ~300 customers over 24 months with new business, expansion,
                    contraction and churn, plus one month of unusually heavy churn
"""
import csv
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))


def sales(rng: random.Random, base: float, slope: float, amplitude: float, noise: float):
    rows = []
    for t in range(72):
        year, month = 2020 + t // 12, t % 12 + 1
        value = base + slope * t + amplitude * math.sin(2 * math.pi * (month - 3) / 12)
        rows.append((f"{year}-{month:02d}-01", round(value + rng.gauss(0, noise), 2)))
    return rows


def write_sales() -> None:
    rng = random.Random(7)
    with open(os.path.join(HERE, "monthly_sales.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "value"])
        writer.writerows(sales(rng, 200.0, 1.5, 25.0, 8.0))
    with open(os.path.join(HERE, "regional_sales.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["region", "date", "value"])
        for region, args in (("north", (120.0, 0.8, 30.0, 6.0)), ("south", (90.0, 0.0, 5.0, 12.0))):
            writer.writerows((region, d, v) for d, v in sales(rng, *args))


def write_subscriptions() -> None:
    rng = random.Random(11)
    plans = [49, 99, 199, 499]
    active = {}
    next_id = 1
    rows = []
    for t in range(24):
        month = f"{2024 + t // 12}-{t % 12 + 1:02d}"
        if t > 0:
            churn_p = 0.16 if t == 15 else 0.025
            for cid in list(active):
                draw = rng.random()
                if draw < churn_p:
                    del active[cid]
                elif draw < churn_p + 0.05:
                    active[cid] = round(active[cid] * rng.uniform(1.15, 1.6), 2)
                elif draw < churn_p + 0.08:
                    active[cid] = round(active[cid] * rng.uniform(0.5, 0.9), 2)
        arrivals = 110 if t == 0 else rng.randint(5, 10)
        for _ in range(arrivals):
            active[f"C{next_id:04d}"] = float(rng.choices(plans, weights=[5, 4, 2, 1])[0])
            next_id += 1
        rows += [(cid, month, f"{mrr:.2f}") for cid, mrr in sorted(active.items())]
    with open(os.path.join(HERE, "subscriptions.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["customer_id", "month", "mrr"])
        writer.writerows(rows)


if __name__ == "__main__":
    write_sales()
    write_subscriptions()
