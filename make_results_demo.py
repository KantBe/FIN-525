import shutil
import polars as pl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------------------------------------
# parameters
# -------------------------------------------------
TIMEFRAMES_MIN = [5]  # minutes

DEMO_DATES = {"2016-06-01", "2016-06-02", "2016-06-03"}  # keep only files whose name starts with this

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
# delete results-* dirs
# -------------------------------------------------
def delete_results_outputs_dirs():
    for p in list(TOPDIR.glob("results-*")) + list(TOPDIR.glob("outputs-*")):
        if p.is_dir():
            print(f"[DEMO] Deleting directory: {p}")
            shutil.rmtree(p)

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
# per-asset worker (demo-filtered)
# -------------------------------------------------
def process_asset_demo(asset: str) -> tuple[str, int, int]:
    in_dir = BBO_DIR / asset
    if not in_dir.exists():
        return (asset, 0, 0)

    # Only June 2016 files: bbo/{asset}/2016-06-XX-{asset}-bbo.parquet
    files_all = sorted(in_dir.glob("*.parquet"))
    files = [
        f for f in files_all
        if f.name[:10] in DEMO_DATES
    ]
    if not files:
        return (asset, 0, 0)

    done, skipped = 0, 0

    for bin_minutes in TIMEFRAMES_MIN:
        out_base = TOPDIR / f"results-{bin_minutes}m"
        out_dir = out_base / asset

        for f in files:
            out_file = out_dir / f.name.replace("-bbo", "-ret")

            if out_file.exists():
                skipped += 1
                continue

            process_bbo_file(f, out_file, bin_minutes=bin_minutes)
            done += 1

    return (asset, done, skipped)

# -------------------------------------------------
# main
# -------------------------------------------------
if __name__ == "__main__":
    print(f"[DEMO] Timeframes (min): {TIMEFRAMES_MIN}")
    print(f"[DEMO] Month filter prefix: {DEMO_DATES}")

    delete_results_outputs_dirs()

    max_workers = min(12, len(ASSETS))
    print(f"[DEMO] Using {max_workers} threads (one task per asset)")

    failures = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(process_asset_demo, a): a for a in ASSETS}

        for fut in as_completed(futures):
            asset = futures[fut]
            try:
                asset, done, skipped = fut.result()
                print(f"[OK] {asset}: processed {done}, skipped {skipped}")
            except Exception as e:
                failures += 1
                print(f"[ERR] {asset}: {e!r}")

    print(f"[DEMO] Done. Failures: {failures}")
