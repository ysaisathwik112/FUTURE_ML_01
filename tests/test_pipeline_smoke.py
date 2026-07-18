import sys
sys.path.append(".")

import pandas as pd
from src.data_validation import validate_dataset
from src.data_cleaning import clean_dataset
from src.feature_engineering import engineer_features
from src.modeling import train_and_evaluate
from src.forecasting import recursive_forecast
from src.insights import generate_insights

df = pd.read_csv("data/sample_sales_data.csv")
print("Loaded:", df.shape)

report = validate_dataset(df)
print("Validation warnings:", report.warnings)
print("Detected target:", report.detected_target, "date:", report.date_column, "groups:", report.detected_group_columns)

clean = clean_dataset(df, date_column="Date", target_column="Units_Sold", group_columns=["Store", "Product"])
print("Cleaning actions:", clean.actions_taken)
print("Cleaned shape:", clean.df.shape)

# Test on a smaller single-series subset for speed
subset = clean.df[(clean.df["Store"] == clean.df["Store"].iloc[0]) & (clean.df["Product"] == clean.df["Product"].iloc[0])].copy()
print("Subset shape:", subset.shape)

fe = engineer_features(subset, date_column="Date", target_column="Units_Sold", group_columns=[])
print("Features:", len(fe.feature_columns))
print(fe.df[fe.feature_columns].isna().sum().sum(), "total NaNs across features")

training_report = train_and_evaluate(
    fe.df, feature_columns=fe.feature_columns, target_column="Units_Sold",
    models_to_run=["Linear Regression", "Random Forest", "XGBoost"]
)
for r in training_report.results:
    print(f"{r.name}: RMSE={r.rmse:.3f} MAE={r.mae:.3f} R2={r.r2:.3f} MAPE={r.mape:.2f}%")
print("Best:", training_report.best_model_name)

best = next(r for r in training_report.results if r.name == training_report.best_model_name)
forecast = recursive_forecast(
    model=best.model, history_df=fe.df, date_column="Date", target_column="Units_Sold",
    feature_columns=fe.feature_columns, horizon_days=14, residual_std=5.0,
)
print("Forecast head:")
print(forecast.forecast_df.head())

insights = generate_insights(
    fe.df, date_col="Date", target_col="Units_Sold", forecast_df=forecast.forecast_df,
    promotion_col="Promotion", inventory_col="Inventory",
)
print("Headline:", insights.headline_metrics)
print("Recommendations:", insights.recommendations)

print("\nALL SMOKE TESTS PASSED")
