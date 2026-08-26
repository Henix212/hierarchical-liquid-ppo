# Data layout

Market panels expected by `shared/data_loaders.py`:

| File | Description |
|------|-------------|
| `processed/df_price_cleaned.parquet` | Daily close prices (datetime index, assets as columns) |
| `processed/df_vol_cleaned.parquet` | Daily volumes (same index/columns) |
| `processed/df_mkt_cap_cleaned.parquet` | Daily market caps (same index/columns) |
| `processed/filtered_cryptos.txt` | Universe tickers / ids, one per line |

Parquet panels are **not** committed (large binaries). Place them locally before running clustering or walk-forward.

`filtered_cryptos.txt` is tracked so the default research universe is reproducible.

## Format notes

- Index: timezone-naive or UTC datetimes, sorted ascending.
- Columns: asset identifiers matching `filtered_cryptos.txt`.
- Coverage: assets should span the train→test chronology in `shared/config.yaml` (2019–2024 by default).
- Cleaning (outliers, missingness, listing filters) should be done **upstream**; this repo consumes cleaned panels.
