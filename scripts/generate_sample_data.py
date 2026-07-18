"""
Generates a realistic synthetic retail sales dataset for development
and demo purposes. Produces data/sample_sales_data.csv.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

REGIONS = ["North", "South", "East", "West", "Central"]
STORES = [f"Store_{i:02d}" for i in range(1, 11)]
CATEGORIES = ["Electronics", "Grocery", "Apparel", "Home & Kitchen", "Beauty"]
PRODUCTS = {
    "Electronics": ["Wireless Earbuds", "Smart Watch", "Bluetooth Speaker", "Laptop Stand"],
    "Grocery": ["Organic Coffee", "Snack Box", "Cereal Pack", "Bottled Water Case"],
    "Apparel": ["Running Shoes", "Denim Jacket", "Cotton T-Shirt", "Winter Scarf"],
    "Home & Kitchen": ["Non-Stick Pan", "LED Desk Lamp", "Storage Bin", "Blender"],
    "Beauty": ["Face Moisturizer", "Shampoo", "Lip Balm Set", "Sunscreen SPF50"],
}

HOLIDAYS = pd.to_datetime([
    "2022-01-01", "2022-07-04", "2022-11-24", "2022-12-25",
    "2023-01-01", "2023-07-04", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-07-04", "2024-11-28", "2024-12-25",
])


def build_dataset(start="2022-01-01", end="2024-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start, end=end, freq="D")
    rows = []

    for region in REGIONS:
        region_stores = RNG.choice(STORES, size=2, replace=False)
        for store in region_stores:
            for category in CATEGORIES:
                for product in RNG.choice(PRODUCTS[category], size=1, replace=False):
                    base_demand = RNG.uniform(15, 60)
                    trend = RNG.uniform(0.0005, 0.004)
                    price = round(RNG.uniform(8, 250), 2)

                    for i, date in enumerate(dates):
                        # occasionally skip rows to simulate real-world gaps
                        if RNG.random() < 0.01:
                            continue

                        seasonal = 1 + 0.25 * np.sin(2 * np.pi * date.dayofyear / 365.25)
                        weekly = 1.15 if date.dayofweek >= 5 else 1.0
                        holiday_boost = 1.6 if date.normalize() in HOLIDAYS else 1.0
                        promo = RNG.random() < 0.08
                        promo_boost = 1.4 if promo else 1.0
                        discount = round(RNG.uniform(0.05, 0.30), 2) if promo else 0.0

                        noise = RNG.normal(1.0, 0.12)
                        trend_factor = 1 + trend * i

                        units = max(
                            0,
                            round(
                                base_demand
                                * seasonal
                                * weekly
                                * holiday_boost
                                * promo_boost
                                * trend_factor
                                * noise
                            ),
                        )

                        effective_price = round(price * (1 - discount), 2)
                        revenue = round(units * effective_price, 2)
                        inventory = max(0, round(units * RNG.uniform(1.2, 3.0)))

                        rows.append({
                            "Date": date.strftime("%Y-%m-%d"),
                            "Store": store,
                            "Region": region,
                            "Category": category,
                            "Product": product,
                            "Units_Sold": units,
                            "Price": price,
                            "Discount": discount,
                            "Revenue": revenue,
                            "Inventory": inventory,
                            "Promotion": int(promo),
                            "Holiday": int(date.normalize() in HOLIDAYS),
                        })

    df = pd.DataFrame(rows)

    # Inject a small amount of realistic messiness for the data-quality demo
    dirty_idx = RNG.choice(df.index, size=int(0.01 * len(df)), replace=False)
    df.loc[dirty_idx[: len(dirty_idx) // 2], "Units_Sold"] = np.nan
    df.loc[dirty_idx[len(dirty_idx) // 2:], "Revenue"] = np.nan

    dup_idx = RNG.choice(df.index, size=50, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    df = df.sort_values("Date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    dataset = build_dataset()
    dataset.to_csv("data/sample_sales_data.csv", index=False)
    print(f"Generated {len(dataset):,} rows -> data/sample_sales_data.csv")
    print(dataset.head())
