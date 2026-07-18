import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.currency import format_inr_axis_tick, format_inr_compact, format_inr_full


def test_format_inr_full_indian_grouping():
    assert format_inr_full(1245000) == "\u20b912,45,000"
    assert format_inr_full(500) == "\u20b9500"
    assert format_inr_full(24500) == "\u20b924,500"


def test_format_inr_compact_crore():
    assert format_inr_compact(84000000) == "\u20b98.40 Cr"


def test_format_inr_compact_lakh():
    assert format_inr_compact(5480000) == "\u20b954.80 Lakh"


def test_format_inr_compact_thousands_uses_full_grouping():
    assert format_inr_compact(24500) == "\u20b924,500"


def test_format_inr_compact_small_value():
    assert format_inr_compact(840) == "\u20b9840"


def test_format_inr_negative_value():
    result = format_inr_compact(-5000)
    assert result.startswith("-\u20b9")


def test_format_inr_none_and_zero():
    assert format_inr_full(0) == "\u20b90"
    assert format_inr_compact(None) == "\u20b90"


def test_axis_tick_formatter_signature():
    # Matplotlib calls formatters with (value, position)
    assert format_inr_axis_tick(5480000, 0) == "\u20b954.8 Lakh"
