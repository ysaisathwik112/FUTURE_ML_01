"""
End-to-end UI test using Streamlit's AppTest — drives the actual app.py
through every page and every primary action a user would take, in the
real Streamlit script-runner. This is the strongest available check that
the redesigned UI is functional and error-free, short of a browser.

Run with: python3 tests/test_app_walkthrough.py
(kept as a standalone script, not a pytest test, since AppTest sessions
are slow and stateful across many .run() calls)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest


def assert_no_exception(at: AppTest, step: str) -> None:
    if at.exception:
        for exc in at.exception:
            print(f"EXCEPTION at step '{step}':\n{exc}")
        raise AssertionError(f"Unhandled exception at step: {step}")
    print(f"OK  — {step}")


def click_button_containing(at: AppTest, text: str) -> bool:
    for b in at.button:
        if text.lower() in b.label.lower():
            b.click().run()
            return True
    return False


def main() -> None:
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    assert_no_exception(at, "Initial load (Home)")

    # ---- Home: load sample dataset ----
    assert click_button_containing(at, "sample dataset")
    assert_no_exception(at, "Load sample dataset")

    # ---- Dataset Upload: validate + confirm column roles ----
    at.sidebar.radio[0].set_value("Dataset Upload").run()
    assert_no_exception(at, "Navigate to Dataset Upload")
    assert len(at.selectbox) >= 2, "Expected date/target selectboxes on Dataset Upload"

    # ---- Data Explorer ----
    at.sidebar.radio[0].set_value("Data Explorer").run()
    assert_no_exception(at, "Navigate to Data Explorer")

    # ---- Data Cleaning ----
    at.sidebar.radio[0].set_value("Data Cleaning").run()
    assert_no_exception(at, "Navigate to Data Cleaning")
    assert click_button_containing(at, "Run cleaning pipeline")
    assert_no_exception(at, "Run cleaning pipeline")

    # ---- Feature Engineering ----
    at.sidebar.radio[0].set_value("Feature Engineering").run()
    assert_no_exception(at, "Navigate to Feature Engineering")
    assert click_button_containing(at, "Generate features")
    assert_no_exception(at, "Generate features")

    # ---- Model Training ----
    at.sidebar.radio[0].set_value("Model Training").run()
    assert_no_exception(at, "Navigate to Model Training")
    # Use only fast linear models here — this test verifies UI wiring, not
    # training performance on the full 40k+ row multi-series dataset.
    if at.multiselect:
        at.multiselect[0].set_value(["Linear Regression", "Ridge Regression"]).run()
    assert click_button_containing(at, "Train models")
    assert_no_exception(at, "Train models")

    # ---- Model Comparison ----
    at.sidebar.radio[0].set_value("Model Comparison").run()
    assert_no_exception(at, "Navigate to Model Comparison")
    assert len(at.dataframe) >= 1, "Expected a model ranking table"

    # ---- Forecast Dashboard ----
    at.sidebar.radio[0].set_value("Forecast Dashboard").run()
    assert_no_exception(at, "Navigate to Forecast Dashboard")
    assert click_button_containing(at, "Generate forecast")
    assert_no_exception(at, "Generate forecast")

    # ---- Business Insights ----
    at.sidebar.radio[0].set_value("Business Insights").run()
    assert_no_exception(at, "Navigate to Business Insights")
    assert click_button_containing(at, "Generate insights")
    assert_no_exception(at, "Generate insights")

    # ---- Downloads ----
    at.sidebar.radio[0].set_value("Downloads").run()
    assert_no_exception(at, "Navigate to Downloads")
    download_buttons = at.get("download_button")
    assert len(download_buttons) >= 1, "Expected at least one download button"
    print(f"     Found {len(download_buttons)} download button(s)")

    # ---- About ----
    at.sidebar.radio[0].set_value("About").run()
    assert_no_exception(at, "Navigate to About")

    print("\nALL PAGES WALKED THROUGH SUCCESSFULLY — NO EXCEPTIONS, ALL SECTIONS FUNCTIONAL")


if __name__ == "__main__":
    main()
