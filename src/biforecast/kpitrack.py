"""kpitrack - subscription KPIs with an MRR waterfall that reconciles exactly.

Reads monthly recurring revenue (MRR) per customer and month and reports, per
month: total MRR, ARR (12 x MRR), the MRR waterfall (new, expansion,
contraction, churned), active customers, logo churn rate, gross revenue
retention (GRR) and net revenue retention (NRR). The waterfall always
satisfies  MRR(this month) - MRR(last month) = new + expansion - contraction - churned
because amounts are kept as exact decimals, never binary floats.

Each monitored KPI is compared with its own history: a month is flagged when
the KPI lies more than k median absolute deviations (MAD) from the median of
all earlier months. Stock KPIs (MRR, customers) are monitored through their
monthly change (net new MRR), since a growing level is not an anomaly.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal, InvalidOperation
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MONITORED = ("net_new_mrr", "new_mrr", "expansion_mrr", "contraction_mrr", "churned_mrr",
             "logo_churn_rate", "grr", "nrr")
ZERO = Decimal(0)


def _month_index(month: str) -> int:
    year, mon = month.split("-")
    if len(year) != 4 or len(mon) != 2 or not 1 <= int(mon) <= 12:
        raise ValueError
    return int(year) * 12 + int(mon) - 1


def monthly_mrr(records: Iterable[Tuple[str, str, object]]) -> Dict[str, Dict[str, Decimal]]:
    """Group (customer_id, 'YYYY-MM', mrr) records into month -> customer -> MRR.
    Duplicate rows for the same customer and month are summed. Months must be
    contiguous; a month with no rows is treated as a data error, not as total churn."""
    by_month: Dict[str, Dict[str, Decimal]] = {}
    for customer, month, mrr in records:
        try:
            _month_index(month)
            amount = Decimal(str(mrr).strip())
        except (ValueError, InvalidOperation):
            raise ValueError(f"bad month or MRR for customer {customer}: {month!r}, {mrr!r}") from None
        if not amount.is_finite() or amount < 0:
            raise ValueError(f"MRR must be a non-negative number (customer {customer}, {month})")
        customers = by_month.setdefault(month, {})
        customers[customer] = customers.get(customer, ZERO) + amount
    if not by_month:
        raise ValueError("no subscription records")
    indexes = sorted(_month_index(m) for m in by_month)
    for a, b in zip(indexes, indexes[1:]):
        if b != a + 1:
            raise ValueError(f"no rows for month {(a + 1) // 12}-{(a + 1) % 12 + 1:02d}; "
                             "months must be contiguous")
    return {m: by_month[m] for m in sorted(by_month, key=_month_index)}


def waterfall(previous: Dict[str, Decimal], current: Dict[str, Decimal]) -> Dict[str, object]:
    """Split the MRR change between two months into new, expansion, contraction
    and churned MRR. Returning customers count as new."""
    flows = {"new_mrr": ZERO, "expansion_mrr": ZERO, "contraction_mrr": ZERO, "churned_mrr": ZERO}
    churned_logos = 0
    for customer in set(previous) | set(current):
        before, after = previous.get(customer, ZERO), current.get(customer, ZERO)
        if before == 0 and after > 0:
            flows["new_mrr"] += after
        elif before > 0 and after == 0:
            flows["churned_mrr"] += before
            churned_logos += 1
        elif after > before:
            flows["expansion_mrr"] += after - before
        elif after < before:
            flows["contraction_mrr"] += before - after
    return {**flows, "churned_customers": churned_logos}


def compute_kpis(by_month: Dict[str, Dict[str, Decimal]]) -> List[Dict[str, object]]:
    """One row of KPIs per month. The first month is the opening balance, so
    its waterfall and rates are None."""
    rows: List[Dict[str, object]] = []
    previous: Optional[Dict[str, Decimal]] = None
    for month, current in by_month.items():
        total = sum(current.values(), ZERO)
        row: Dict[str, object] = {
            "month": month, "mrr": total, "arr": total * 12,
            "active_customers": sum(1 for v in current.values() if v > 0),
            "net_new_mrr": None, "new_mrr": None, "expansion_mrr": None,
            "contraction_mrr": None, "churned_mrr": None, "churned_customers": None,
            "logo_churn_rate": None, "grr": None, "nrr": None,
        }
        if previous is not None:
            start = sum(previous.values(), ZERO)
            start_logos = sum(1 for v in previous.values() if v > 0)
            flows = waterfall(previous, current)
            row.update(flows)
            row["net_new_mrr"] = total - start
            if start_logos:
                row["logo_churn_rate"] = flows["churned_customers"] / start_logos
            if start > 0:
                kept = start - flows["contraction_mrr"] - flows["churned_mrr"]
                row["grr"] = float(kept / start)
                row["nrr"] = float((kept + flows["expansion_mrr"]) / start)
        rows.append(row)
        previous = current
    return rows


def reconciles(rows: Sequence[Dict[str, object]]) -> bool:
    """True if every month's MRR change equals new + expansion - contraction - churned."""
    for prev, row in zip(rows, rows[1:]):
        bridge = (row["new_mrr"] + row["expansion_mrr"] - row["contraction_mrr"]
                  - row["churned_mrr"])
        if row["mrr"] - prev["mrr"] != bridge:
            return False
    return True


def mad_flags(rows: Sequence[Dict[str, object]], k: float = 5.0, min_history: int = 12,
              kpis: Sequence[str] = MONITORED) -> List[Dict[str, object]]:
    """Flag months whose KPI is more than k MADs from the median of all earlier
    months. Needs `min_history` earlier values; skipped while the MAD is zero."""
    flags = []
    for kpi in kpis:
        history: List[float] = []
        for row in rows:
            value = row[kpi]
            if value is None:
                continue
            value = float(value)
            if len(history) >= min_history:
                centre = median(history)
                mad = median(abs(v - centre) for v in history)
                if mad > 0 and abs(value - centre) > k * mad:
                    flags.append({"month": row["month"], "kpi": kpi, "value": value,
                                  "median": centre, "mad": mad,
                                  "mads": abs(value - centre) / mad})
            history.append(value)
    flags.sort(key=lambda f: (f["month"], f["kpi"]))
    return flags


def track(by_month: Dict[str, Dict[str, Decimal]], k: float = 5.0, min_history: int = 12) -> Dict:
    """KPI table, reconciliation check and MAD flags in one report."""
    rows = compute_kpis(by_month)
    return {"months": rows, "reconciles": reconciles(rows), "k": k,
            "min_history": min_history, "flags": mad_flags(rows, k, min_history)}


def read_subscriptions(path: str) -> Dict[str, Dict[str, Decimal]]:
    """Read a CSV with columns customer_id, month (YYYY-MM) and mrr."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in ("customer_id", "month", "mrr") if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"columns not found in {path}: {missing}")
        records = [(r["customer_id"].strip(), r["month"].strip(), r["mrr"]) for r in reader]
    return monthly_mrr(records)


def _money(value: object) -> str:
    return f"{'-':>10}" if value is None else f"{float(value):>10,.2f}"


def _pct(value: object) -> str:
    return f"{'-':>7}" if value is None else f"{100 * float(value):>6.1f}%"


def render(report: Dict) -> str:
    lines = [f"{'month':<7}  {'MRR':>10}  {'ARR':>12}  {'new':>10}  {'expansion':>10}  "
             f"{'contraction':>11}  {'churned':>10}  {'net new':>10}  {'cust':>5}  "
             f"{'churn':>7}  {'GRR':>7}  {'NRR':>7}"]
    for r in report["months"]:
        lines.append(f"{r['month']:<7}  {_money(r['mrr'])}  {float(r['arr']):>12,.2f}  "
                     f"{_money(r['new_mrr'])}  {_money(r['expansion_mrr'])}  "
                     f" {_money(r['contraction_mrr'])}  {_money(r['churned_mrr'])}  "
                     f"{_money(r['net_new_mrr'])}  {r['active_customers']:>5}  "
                     f"{_pct(r['logo_churn_rate'])}  {_pct(r['grr'])}  {_pct(r['nrr'])}")
    lines += ["", "waterfall reconciles with MRR change every month: "
              + ("yes" if report["reconciles"] else "NO"), ""]
    if not report["flags"]:
        lines.append(f"flags (k={report['k']:g} MADs, min history {report['min_history']}): none")
    else:
        lines.append(f"flags (k={report['k']:g} MADs, min history {report['min_history']}):")
        for f in report["flags"]:
            lines.append(f"  {f['month']}  {f['kpi']:<16} {f['value']:>12,.4g}  "
                         f"median {f['median']:,.4g}  MAD {f['mad']:,.4g}  ({f['mads']:.1f} MADs)")
    return "\n".join(lines)


def _json_default(obj: object) -> object:
    if isinstance(obj, Decimal):
        return float(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kpitrack", description=__doc__.split("\n\n")[0])
    p.add_argument("csv", help="CSV with customer_id, month (YYYY-MM) and mrr columns")
    p.add_argument("--k", type=float, default=5.0,
                   help="flag a KPI more than k MADs from its history median (default 5)")
    p.add_argument("--min-history", type=int, default=12,
                   help="earlier months needed before a KPI can be flagged (default 12)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--fail-on-flag", action="store_true",
                   help="exit with status 1 if any month is flagged")
    args = p.parse_args(argv)
    if args.k <= 0 or args.min_history < 2:
        print("error: --k must be positive and --min-history at least 2", file=sys.stderr)
        return 2
    try:
        report = track(read_subscriptions(args.csv), args.k, args.min_history)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=_json_default) if args.json else render(report))
    return 1 if args.fail_on_flag and report["flags"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
