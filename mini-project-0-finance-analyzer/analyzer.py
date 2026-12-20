from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analyzer import (
    analyze_with_dicts,
    analyze_with_pandas,
    generate_transactions,
    plot_category_spend,
    save_csv,
    verify_parity,
)


def test_generate_transactions_schema_and_count() -> None:
    rows = generate_transactions(n=50, seed=42)
    assert len(rows) == 50
    expected_keys = {"date", "merchant", "category", "amount"}
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert float(row["amount"]) > 0


def test_generate_transactions_is_deterministic_with_seed() -> None:
    rows_a = generate_transactions(n=100, seed=42)
    rows_b = generate_transactions(n=100, seed=42)
    assert rows_a == rows_b


def test_dict_and_pandas_parity_on_temp_csv(tmp_path: Path) -> None:
    rows = generate_transactions(n=250, seed=42)
    csv_file = tmp_path / "sample.csv"
    save_csv(rows, csv_file)

    d_cats, d_months, d_merchants = analyze_with_dicts(rows)
    p_cats, p_months, p_merchants = analyze_with_pandas(csv_file)

    verify_parity(d_cats, p_cats, d_months, p_months, d_merchants, p_merchants)


def test_analyze_with_dicts_known_values() -> None:
    sample_rows = [
        {"date": "2026-01-05", "merchant": "Swiggy", "category": "Food & Dining", "amount": 200.0},
        {"date": "2026-01-20", "merchant": "Swiggy", "category": "Food & Dining", "amount": 300.0},
        {"date": "2026-02-10", "merchant": "DMart", "category": "Groceries", "amount": 450.5},
    ]
    cats, months, top_merchants = analyze_with_dicts(sample_rows)

    assert cats == {"Food & Dining": 500.0, "Groceries": 450.5}
    assert months == {"2026-01": 500.0, "2026-02": 450.5}
    assert top_merchants == [("Swiggy", 500.0), ("DMart", 450.5)]


def test_plot_category_spend_creates_nonempty_png(tmp_path: Path) -> None:
    chart_file = tmp_path / "reports" / "category_spend.png"
    sample_cats = {"Groceries": 311217.48, "Shopping": 207446.97, "Transport": 30727.48}

    saved = plot_category_spend(sample_cats, chart_file)
    assert saved.exists()
    assert saved.stat().st_size > 1000