import polars as pl
from pathlib import Path

TOPDIR = Path(__file__).resolve().parent
RES_DIR = TOPDIR / "results"

ASSETS = [
    "HSBA.L", "BARC.L", "LLOY.L", "BP.L", "RIO.L", "ULVR.L", "GSK.L", "AZN.L",
    "SAN.MC", "BBVA.MC", "IBE.MC", "ITX.MC", "REP.MC", "ACS.MC", "ANA.MC", "TEF.MC",
    "ENI.MI", "ISP.MI",
    "MRK.DE", "ASML.AS", "KPN.AS",
    "ABI.BR", "SOLB.BR", "UCB.BR",
    "VIV.PA"
]

# ----------------------------
# 1) Load + concatenate per asset
# ----------------------------
def load_asset_returns(asset: str) -> pl.DataFrame:
    files = sorted((RES_DIR / asset).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No result files found for asset {asset} in {RES_DIR/asset}")

    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")

    # ensure unique timestamps (some days may overlap if files are weird)
    df = (
        df.group_by("xltime_5m")
          .agg(pl.col("ret").last().alias(asset))
          .sort("xltime_5m")
    )
    return df

rets = []
for a in ASSETS:
    print(f"[INFO] Loading {a}")
    rets.append(load_asset_returns(a))

# ----------------------------
# 2) Inner join into wide return matrix
# ----------------------------
R = rets[0]
for df in rets[1:]:
    R = R.join(df, on="xltime_5m", how="inner")

print("[INFO] Wide matrix shape:", R.shape)
print(R.head())

# ----------------------------
# 3) Build a simple "market" proxy + daily realized vol (stress indicator)
# ----------------------------
# market proxy = equal-weight average return across assets at each 5-min timestamp
asset_cols = [c for c in R.columns if c != "xltime_5m"]

R = R.with_columns(
    pl.mean_horizontal([pl.col(c) for c in asset_cols]).alias("mkt_ret")
)

# day index in xltime units (integer day number)
R = R.with_columns(
    pl.col("xltime_5m").floor().cast(pl.Int64).alias("day")
)

# daily realized volatility: sqrt(sum r^2)
daily = (
    R.group_by("day")
     .agg(
         (pl.col("mkt_ret") ** 2).sum().sqrt().alias("rv"),
         pl.len().alias("n_5m")
     )
     .sort("day")
)

# define stress days as top 10% realized vol
rv_threshold = daily.select(pl.col("rv").quantile(0.90)).item()
daily = daily.with_columns(
    (pl.col("rv") >= rv_threshold).alias("is_stress")
)

print("[INFO] Stress RV threshold (90%):", rv_threshold)
print(daily.head())

# join stress label back to intraday table
R = R.join(daily.select(["day", "is_stress"]), on="day", how="left")

# ----------------------------
# 4) Quick POC outputs
#   - average pairwise correlation in a rolling window (cheap proxy)
#   - compare calm vs stress
# ----------------------------
# For POC simplicity: compute correlation of each asset with market proxy (rolling)
# and then average it across assets.
# Window: 1 trading day of 5-min bars ~ 78 bars (6.5h). Use 80 as a round number.
WIN = 80

# rolling corr(x, y) needs both rolling cov and rolling std.
# We'll compute corr(asset, mkt_ret) for each asset and average.
corr_cols = []
for c in asset_cols:
    corr_name = f"corr_{c}"
    corr_cols.append(corr_name)
    R = R.with_columns(
        pl.rolling_corr(pl.col(c), pl.col("mkt_ret"), window_size=WIN).alias(corr_name)
    )

R = R.with_columns(
    pl.mean_horizontal([pl.col(c) for c in corr_cols]).alias("avg_corr_to_mkt")
)

# summary calm vs stress
summary = (
    R.group_by("is_stress")
     .agg(
         pl.col("avg_corr_to_mkt").mean().alias("mean_avg_corr_to_mkt"),
         pl.col("avg_corr_to_mkt").median().alias("median_avg_corr_to_mkt"),
         pl.col("avg_corr_to_mkt").std().alias("std_avg_corr_to_mkt"),
         pl.len().alias("n_rows")
     )
)

print("\n[POC] Calm vs Stress summary (avg corr to market):")
print(summary)

# optional: write out a compact dataset for plotting elsewhere
out = TOPDIR / "outputs"
out.mkdir(exist_ok=True)

R.select(["xltime_5m", "day", "is_stress", "mkt_ret", "avg_corr_to_mkt"]).write_parquet(out / "intraday_metrics.parquet")
daily.write_parquet(out / "daily_rv.parquet")

print(f"\n[INFO] Wrote outputs to: {out}")