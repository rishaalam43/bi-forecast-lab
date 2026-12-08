"""bi-forecast-lab: rolling-origin forecast comparison and subscription KPI tracking for BI teams."""
from .forecastbench import accuracy, compare, future_dates, mase_scale, read_series
from .kpitrack import compute_kpis, mad_flags, monthly_mrr, reconciles, track, waterfall

__version__ = "0.1.0"
__all__ = ["accuracy", "compare", "future_dates", "mase_scale", "read_series",
           "compute_kpis", "mad_flags", "monthly_mrr", "reconciles", "track", "waterfall"]
