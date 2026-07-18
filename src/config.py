"""
Central configuration for the Sales & Demand Forecasting Platform.
Keeping constants here avoids hardcoding values across modules.
"""

from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ROOT_DIR / "models_store"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"

for _dir in (DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

SAMPLE_DATA_PATH = DATA_DIR / "sample_sales_data.csv"

# ----------------------------------------------------------------------
# Expected / recognized dataset columns
# A dataset only needs a date column and a target (Sales/Revenue/Units)
# column; everything else is optional and used opportunistically.
# ----------------------------------------------------------------------
REQUIRED_COLUMNS = ["Date"]
TARGET_CANDIDATES = ["Sales", "Revenue", "Units_Sold", "Demand"]
OPTIONAL_GROUP_COLUMNS = ["Store", "Region", "Product", "Category"]
OPTIONAL_FEATURE_COLUMNS = [
    "Price", "Discount", "Inventory", "Promotion", "Holiday", "Weather",
]

RANDOM_SEED = 42

# ----------------------------------------------------------------------
# Forecast horizon presets (in days)
# ----------------------------------------------------------------------
HORIZON_PRESETS = {
    "Next 7 Days": 7,
    "Next 30 Days": 30,
    "Next 90 Days": 90,
    "Next 6 Months": 182,
    "Next 12 Months": 365,
    "Custom Forecast Horizon": None,
}

# ----------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------
LAG_DAYS = [1, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]
MIN_ROWS_TO_TRAIN = 60
TEST_SPLIT_FRACTION = 0.2

APP_TITLE = "Enterprise Sales & Demand Forecasting Platform"
APP_ICON = "📈"
