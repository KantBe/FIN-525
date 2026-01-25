import polars as pl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------------------------------------
# parameters
# -------------------------------------------------
TIMEFRAMES_MIN = [1, 5, 30, 60]  # minutes
TIMEFRAMES_MIN = sorted(set(TIMEFRAMES_MIN))

TOPDIR = Path(__file__).resolve().parent
BBO_DIR = TOPDIR / "bbo"

ASSETS = [
    "HSBA.L", "BARC.L", "LLOY.L", "BP.L", "RIO.L", "ULVR.L", "GSK.L", "AZN.L",
    "SAN.MC", "BBVA.MC", "IBE.MC", "ITX.MC", "REP.MC", "ACS.MC", "ANA.MC", "TEF.MC",
    "ENI.MI", "ISP.MI",
    "MRK.DE", "ASML.AS", "KPN.AS",
    "ABI.BR", "SOLB.BR", "UCB.BR",
    "VIV.PA"
]

# -------------------------------------------------
# core processing function (single file, one timeframe)
# -------------------------------------------------
def process_bbo_file(infile: Path, outfile: Path, bin_minutes: int):
    bin_days = bin_minutes / (24 * 60)

    df = pl.read_parquet(infile)

    df = (
        df
        .filter(
            (pl.col("bid-price").cast(pl.Utf8, strict=False) != "()") &
            (pl.col("ask-price").cast(pl.Utf8, strict=False) != "()")
        )
        .with_columns([
            pl.col("xltime").cast(pl.Float64).alias("xltime"),
            pl.col("bid-price").cast(pl.Float64, strict=False).alias("bid"),
            pl.col("ask-price").cast(pl.Float64, strict=False).alias("ask"),
        ])
        .filter(pl.col("bid").is_not_null() & pl.col("ask").is_not_null())
        .with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
        .select(["xltime", "bid", "ask", "mid"])
        .filter(
            pl.col("mid").is_finite() &
            (pl.col("mid") > 0) &
            pl.col("xltime").is_finite()
        )
    )

    df_binned = (
        df.with_columns(
            (pl.col("xltime") / bin_days).floor().mul(bin_days).alias("xltime")
        )
        .group_by("xltime")
        .agg([
            pl.col("bid").last().alias("bid"),
            pl.col("ask").last().alias("ask"),
            pl.col("mid").last().alias("mid"),
        ])
        .with_columns(((pl.col("ask") - pl.col("bid")) / (2 * pl.col("mid"))).alias("halfspread"))
        .sort("xltime")
        .with_columns(pl.col("mid").log().diff().alias("ret"))
        .drop_nulls()
        .select(["xltime", "ret", "halfspread"])
    )

    outfile.parent.mkdir(parents=True, exist_ok=True)
    df_binned.write_parquet(outfile)

# -------------------------------------------------
# per-asset worker (coarse granularity)
# -------------------------------------------------
def process_asset(asset: str) -> tuple[str, int, int]:
    in_dir = BBO_DIR / asset

    if not in_dir.exists():
        return (asset, 0, 0)

    files = sorted(in_dir.glob("*.parquet"))
    if not files:
        return (asset, 0, 0)

    done, skipped = 0, 0

    for bin_minutes in TIMEFRAMES_MIN:
        out_base = TOPDIR / f"results-{bin_minutes}m"
        out_dir = out_base / asset

        for f in files:
            # remove timeframe suffix from filename:
            # e.g. something-bbo.parquet -> something-ret.parquet
            out_file = out_dir / f.name.replace("-bbo", "-ret")

            if out_file.exists():
                skipped += 1
                continue

            process_bbo_file(f, out_file, bin_minutes=bin_minutes)
            done += 1

    return (asset, done, skipped)

# -------------------------------------------------
# main (threads, one job per asset)
# -------------------------------------------------
if __name__ == "__main__":
    max_workers = min(12, len(ASSETS))  # threads are fine here; disk is likely the limit
    print(f"[INFO] Timeframes (min): {TIMEFRAMES_MIN}")
    print(f"[INFO] Using {max_workers} threads (one task per asset)")

    failures = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(process_asset, a): a for a in ASSETS}

        for fut in as_completed(futures):
            asset = futures[fut]
            try:
                asset, done, skipped = fut.result()
                print(f"[OK] {asset}: processed {done}, skipped {skipped}")
            except Exception as e:
                failures += 1
                print(f"[ERR] {asset}: {e!r}")

    print(f"Done. Failures: {failures}")
