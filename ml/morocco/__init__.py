"""Moroccan agro-climatic modeling package (FAO-56 Penman-Monteith ET0)."""

from ml.morocco.eto import (
    compute_fao56_eto_daily,
    compute_marrakech_eto_series,
    get_marrakech_eto_summary,
)

__all__ = [
    "compute_fao56_eto_daily",
    "compute_marrakech_eto_series",
    "get_marrakech_eto_summary",
]
