"""Download the real 13.98M-row Criteo Uplift v2.1 randomized A/B test dataset and convert to Parquet."""

from __future__ import annotations

import subprocess
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_GZ = ROOT / "data" / "raw" / "criteo-research-uplift-v2.1.csv.gz"
OUT_PARQUET = ROOT / "data" / "processed" / "criteo_uplift_14m.parquet"
URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"


def main() -> None:
    RAW_GZ.parent.mkdir(parents=True, exist_ok=True)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    if not RAW_GZ.exists() or RAW_GZ.stat().st_size < 100_000_000:
        print(f"Downloading real 13.98M-row Criteo A/B dataset from {URL}...")
        subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-o", str(RAW_GZ), URL], check=True)
    else:
        print(f"[skip] Raw file already present: {RAW_GZ} ({RAW_GZ.stat().st_size / 1e6:.1f} MB)")

    if not OUT_PARQUET.exists():
        print("Converting gzipped CSV to ZSTD Parquet via DuckDB...")
        con = duckdb.connect()
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(f0 AS FLOAT) AS f0,
                    CAST(f1 AS FLOAT) AS f1,
                    CAST(f2 AS FLOAT) AS f2,
                    CAST(f3 AS FLOAT) AS f3,
                    CAST(f4 AS FLOAT) AS f4,
                    CAST(f5 AS FLOAT) AS f5,
                    CAST(f6 AS FLOAT) AS f6,
                    CAST(f7 AS FLOAT) AS f7,
                    CAST(f8 AS FLOAT) AS f8,
                    CAST(f9 AS FLOAT) AS f9,
                    CAST(f10 AS FLOAT) AS f10,
                    CAST(f11 AS FLOAT) AS f11,
                    CAST(treatment AS TINYINT) AS treatment,
                    CAST(conversion AS TINYINT) AS conversion,
                    CAST(visit AS TINYINT) AS visit,
                    CAST(exposure AS TINYINT) AS exposure
                FROM read_csv_auto('{RAW_GZ.as_posix()}', header=true)
            )
            TO '{OUT_PARQUET.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        n_rows = con.execute(f"SELECT COUNT(*) FROM '{OUT_PARQUET.as_posix()}'").fetchone()[0]
        con.close()
        print(f"[done] Wrote {n_rows:,} rows to {OUT_PARQUET} ({OUT_PARQUET.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[skip] Parquet already present: {OUT_PARQUET}")


if __name__ == "__main__":
    main()
