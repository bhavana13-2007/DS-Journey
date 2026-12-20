from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = BASE_DIR / "transactions.csv"

MERCHANTS_BY_CATEGORY: dict[str, list[str]] = {
    "Food & Dining": ["Swiggy", "Zomato", "Darshini Cafe", "Local Bakery"],
    "Transport": ["RTC Bus", "Metro Rail", "Rapido", "Uber Auto"],
    "Groceries": ["DMart", "Reliance Fresh", "BigBasket", "Kirana Store"],
    "Utilities": ["Airtel", "Jio", "Electricity Board", "Broadband"],
    "Shopping": ["Myntra", "Amazon", "Flipkart", "Zudio"],
    "Health & Fitness": ["Apollo Pharmacy", "Cult Fit", "Clinic"],
}


def generate_transactions(n: int = 1000, seed: int = 42) -> list[dict[str, object]]:
    rng = random.Random(seed)
    start_date = date(2026, 1, 1)
    span_days = 330

    categories = list(MERCHANTS_BY_CATEGORY.keys())
    category_weights = [0.28, 0.16, 0.22, 0.10, 0.14, 0.10]

    rows: list[dict[str, object]] = []
    for _ in range(n):
        category = rng.choices(categories, weights=category_weights, k=1)[0]
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        tx_date = start_date + timedelta(days=rng.randint(0, span_days))

        if category == "Transport":
            amount = round(rng.uniform(25.0, 350.0), 2)
        elif category == "Food & Dining":
            amount = round(rng.uniform(80.0, 950.0), 2)
        elif category == "Utilities":
            amount = round(rng.uniform(299.0, 1800.0), 2)
        else:
            amount = round(rng.uniform(120.0, 2600.0), 2)

        rows.append(
            {
                "date": tx_date.isoformat(),
                "merchant": merchant,
                "category": category,
                "amount": amount,
            }
        )

    rows.sort(key=lambda r: str(r["date"]))
    return rows


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["date", "merchant", "category", "amount"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_with_dicts(rows: list[dict[str, object]]) -> tuple[dict[str, float], dict[str, float], list[tuple[str, float]]]:
    category_totals: dict[str, float] = defaultdict(float)
    monthly_totals: dict[str, float] = defaultdict(float)
    merchant_totals: dict[str, float] = defaultdict(float)

    for row in rows:
        amount = float(row["amount"])
        category = str(row["category"])
        merchant = str(row["merchant"])
        month_key = str(row["date"])[:7]  # YYYY-MM

        category_totals[category] += amount
        monthly_totals[month_key] += amount
        merchant_totals[merchant] += amount

    sorted_categories = {k: round(v, 2) for k, v in sorted(category_totals.items())}
    sorted_months = {k: round(v, 2) for k, v in sorted(monthly_totals.items())}
    top_merchants = sorted(
        ((k, round(v, 2)) for k, v in merchant_totals.items()),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    return sorted_categories, sorted_months, top_merchants


def analyze_with_pandas(csv_path: Path) -> tuple[dict[str, float], dict[str, float], list[tuple[str, float]]]:
    df = pd.read_csv(csv_path)
    df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")

    cat_series = df.groupby("category")["amount"].sum().sort_index().round(2)
    month_series = df.groupby("month")["amount"].sum().sort_index().round(2)
    merchant_series = (
        df.groupby("merchant")["amount"].sum().sort_values(ascending=False).head(5).round(2)
    )

    return (
        cat_series.to_dict(),
        month_series.to_dict(),
        list(merchant_series.items()),
    )


def verify_parity(
    dict_cats: dict[str, float],
    pd_cats: dict[str, float],
    dict_months: dict[str, float],
    pd_months: dict[str, float],
    dict_merchants: list[tuple[str, float]],
    pd_merchants: list[tuple[str, float]],
) -> None:
    assert dict_cats.keys() == pd_cats.keys(), "Category keys mismatch"
    for k in dict_cats:
        assert math.isclose(dict_cats[k], pd_cats[k], rel_tol=1e-6, abs_tol=0.02), f"Category mismatch: {k}"

    assert dict_months.keys() == pd_months.keys(), "Month keys mismatch"
    for k in dict_months:
        assert math.isclose(dict_months[k], pd_months[k], rel_tol=1e-6, abs_tol=0.02), f"Month mismatch: {k}"

    assert [m for m, _ in dict_merchants] == [m for m, _ in pd_merchants], "Top merchant order mismatch"
    for (m1, v1), (m2, v2) in zip(dict_merchants, pd_merchants):
        assert m1 == m2 and math.isclose(v1, v2, rel_tol=1e-6, abs_tol=0.02), f"Merchant total mismatch: {m1}"


def main() -> None:
    rows = generate_transactions(n=1000, seed=42)
    save_csv(rows, OUTPUT_CSV)

    d_cats, d_months, d_merchants = analyze_with_dicts(rows)
    p_cats, p_months, p_merchants = analyze_with_pandas(OUTPUT_CSV)

    verify_parity(d_cats, p_cats, d_months, p_months, d_merchants, p_merchants)

    print(f"Saved {len(rows)} transactions to {OUTPUT_CSV.name}")
    print("\nCategory Totals (INR):", p_cats)
    print("\nMonthly Trend (INR):", p_months)
    print("\nTop 5 Merchants (INR):", p_merchants)
    print("\nParity check passed: dict and pandas results match.")


if __name__ == "__main__":
    main()