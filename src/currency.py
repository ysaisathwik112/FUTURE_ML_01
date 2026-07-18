"""
Indian Rupee (₹) currency formatting.

Two formats are used throughout the app:
  - format_inr_full(): full Indian digit grouping, e.g. ₹12,45,000
    Used for exact/smaller amounts where precision matters.
  - format_inr_compact(): Lakh/Crore suffix, e.g. ₹54.80 Lakh, ₹8.42 Cr
    Used for headline KPIs and chart axis ticks where a compact,
    at-a-glance figure reads better than a long grouped number.

This module only formats numbers for display — it does not touch any
calculation, model output, or stored value.
"""

from __future__ import annotations

ONE_LAKH = 1_00_000
ONE_CRORE = 1_00_00_000


def _indian_group(int_str: str) -> str:
    """Group digits Indian-style: last 3 digits, then pairs of 2.
    e.g. '1245000' -> '12,45,000'."""
    if len(int_str) <= 3:
        return int_str
    last_three = int_str[-3:]
    remainder = int_str[:-3]
    groups = []
    while len(remainder) > 2:
        groups.insert(0, remainder[-2:])
        remainder = remainder[:-2]
    if remainder:
        groups.insert(0, remainder)
    return ",".join(groups + [last_three])


def format_inr_full(value: float, decimals: int = 0) -> str:
    """Full Indian-grouped rupee string, e.g. format_inr_full(1245000) -> '₹12,45,000'."""
    if value is None:
        return "₹0"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if decimals > 0:
        whole = int(value)
        frac = round((value - whole) * (10 ** decimals))
        return f"{sign}₹{_indian_group(str(whole))}.{frac:0{decimals}d}"
    return f"{sign}₹{_indian_group(str(int(round(value))))}"


def format_inr_compact(value: float, decimals: int = 2) -> str:
    """
    Compact rupee string using Lakh/Crore suffixes for large values:
      < ₹1,000        -> ₹840
      ₹1,000–₹99,999   -> ₹24,500          (Indian-grouped)
      ₹1 Lakh–₹99 Lakh -> ₹54.80 Lakh
      >= ₹1 Crore      -> ₹8.42 Cr
    """
    if value is None:
        return "₹0"
    sign = "-" if value < 0 else ""
    v = abs(value)

    if v >= ONE_CRORE:
        return f"{sign}₹{v / ONE_CRORE:.{decimals}f} Cr"
    if v >= ONE_LAKH:
        return f"{sign}₹{v / ONE_LAKH:.{decimals}f} Lakh"
    if v >= 1000:
        return f"{sign}{format_inr_full(v)}"
    return f"{sign}₹{v:,.0f}"


def format_inr_axis_tick(value: float, _pos=None) -> str:
    """Matplotlib FuncFormatter-compatible tick label — compact INR, no decimals
    for readability on a crowded axis."""
    return format_inr_compact(value, decimals=1)
