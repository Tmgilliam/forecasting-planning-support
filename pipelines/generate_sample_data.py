"""Generate synthetic ERP data for local development and portfolio demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def generate_order_history(n_skus: int = 50, days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Generate ERP order history with realistic stockout demand suppression."""
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp("2024-01-01")
    rows = []

    for sku_idx in range(n_skus):
        sku_id = f"SKU{sku_idx + 1:04d}"
        base_demand = rng.integers(5, 80)
        stockout_prob = rng.uniform(0.05, 0.20)

        for day in range(days):
            order_date = base_date + pd.Timedelta(days=day)
            dow_factor = 1.2 if order_date.dayofweek < 5 else 0.7
            month_factor = 1.15 if order_date.month in [3, 6, 9, 12] else 1.0

            stockout = int(rng.random() < stockout_prob)
            if stockout:
                order_qty = int(base_demand * rng.uniform(0.1, 0.4) * dow_factor)
            else:
                order_qty = int(
                    max(1, rng.normal(base_demand * dow_factor * month_factor, base_demand * 0.2))
                )

            if order_qty > 0:
                rows.append(
                    {
                        "sku_id": sku_id,
                        "order_date": order_date,
                        "order_qty": order_qty,
                        "stockout_flag": stockout,
                    }
                )

    return pd.DataFrame(rows)


def generate_po_history(n_pos: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate ERP purchase order history with vendor lead time variance."""
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp("2024-01-01")
    vendors = [f"VENDOR{idx:03d}" for idx in range(1, 26)]
    vendor_base_lt = {v: rng.integers(7, 28) for v in vendors}
    vendor_std = {v: rng.uniform(1.5, 5.0) for v in vendors}

    rows = []
    for i in range(n_pos):
        vendor_id = rng.choice(vendors)
        order_date = base_date + pd.Timedelta(days=int(rng.integers(0, 365)))
        order_qty = int(rng.integers(50, 5000))

        quarter_end_boost = 3 if order_date.month in [3, 6, 9, 12] else 0
        size_effect = min(5, order_qty / 1000)
        lead_time = max(
            1,
            int(
                rng.normal(
                    vendor_base_lt[vendor_id] + quarter_end_boost + size_effect,
                    vendor_std[vendor_id],
                )
            ),
        )
        receipt_date = order_date + pd.Timedelta(days=lead_time)
        promised_date = order_date + pd.Timedelta(days=vendor_base_lt[vendor_id])

        rows.append(
            {
                "po_id": f"PO{100000 + i}",
                "vendor_id": vendor_id,
                "order_date": order_date,
                "receipt_date": receipt_date,
                "promised_delivery_date": promised_date,
                "order_qty": order_qty,
            }
        )

    return pd.DataFrame(rows)


def generate_inventory(n_skus: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate current inventory positions."""
    rng = np.random.default_rng(seed)
    rows = []
    for sku_idx in range(n_skus):
        sku_id = f"SKU{sku_idx + 1:04d}"
        rows.append(
            {
                "sku_id": sku_id,
                "current_stock": int(rng.integers(0, 500)),
                "on_order_qty": int(rng.integers(0, 300)),
            }
        )
    return pd.DataFrame(rows)


def generate_open_pos(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate open purchase orders for fill rate and lead time risk scoring."""
    rng = np.random.default_rng(seed)
    vendors = [f"VENDOR{idx:03d}" for idx in range(1, 26)]
    base_date = pd.Timestamp.today().normalize()

    rows = []
    for i in range(n):
        vendor_id = rng.choice(vendors)
        promised = base_date - pd.Timedelta(days=int(rng.integers(0, 20)))
        rows.append(
            {
                "po_id": f"OPEN{200000 + i}",
                "vendor_id": vendor_id,
                "sku_id": f"SKU{rng.integers(1, 51):04d}",
                "order_qty": int(rng.integers(50, 2000)),
                "promised_delivery_date": promised,
                "days_outstanding": max(0, (base_date - promised).days),
            }
        )
    return pd.DataFrame(rows)


def write_all() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    generate_order_history().to_csv(DATA_DIR / "order_history.csv", index=False)
    generate_po_history().to_csv(DATA_DIR / "po_history.csv", index=False)
    generate_inventory().to_csv(DATA_DIR / "inventory.csv", index=False)
    generate_open_pos().to_csv(DATA_DIR / "open_pos.csv", index=False)
    print(f"Sample data written to {DATA_DIR}")


if __name__ == "__main__":
    write_all()
