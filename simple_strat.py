import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# paths
# -----------------------------
TOPDIR = Path(__file__).resolve().parent
RES_DIR = TOPDIR / "results-5m"
OUTDIR = TOPDIR / "outputs-5m-simple"
OUTDIR.mkdir(exist_ok=True)

# -----------------------------
# universe
# -----------------------------
ASSETS = [
    "HSBA.L", "BARC.L", "LLOY.L", "BP.L", "RIO.L", "ULVR.L", "GSK.L", "AZN.L",
    "SAN.MC", "BBVA.MC", "IBE.MC", "ITX.MC", "REP.MC", "ACS.MC", "ANA.MC", "TEF.MC",
    "ENI.MI", "ISP.MI",
    "MRK.DE", "ASML.AS", "KPN.AS",
    "ABI.BR", "SOLB.BR", "UCB.BR",
    "VIV.PA"
]

# -----------------------------
# strategy params
# -----------------------------
# Costs: use observed halfspread; multiplier lets you stress-test slippage/impact
SPREAD_MULT = 1.0

# DCA: buy 1 unit once per day (at first bar of each day), hold to end
INCLUDE_FINAL_LIQUIDATION = True  # charge halfspread to sell all at the end

# Drawdown strategy params
DD_ENTER = 0.05   # enter if drawdown <= -5%
DD_EXIT  = 0.02   # exit if drawdown >= -2% (partial recovery)
DD_MAX_HOLD_BARS = 160  # ~1 trading day if 5-min bars
DD_COOLDOWN_BARS = 0    # optional


# -----------------------------
# data loading
# -----------------------------
def load_asset_series(asset: str) -> pl.DataFrame:
    files = sorted((RES_DIR / asset).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No result files for {asset} in {RES_DIR/asset}")

    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")

    # keep last value if duplicates
    df = (
        df.group_by("xltime")
          .agg([
              pl.col("ret").last().alias("ret"),
              pl.col("halfspread").last().alias("halfspread"),
          ])
          .sort("xltime")
          .with_columns(pl.col("xltime").floor().cast(pl.Int64).alias("day"))
    )
    return df


# -----------------------------
# backtests
# -----------------------------
def backtest_dca_daily(df: pl.DataFrame) -> float:
    """
    Buy 1 unit at first bar of each day, hold until end.
    PnL is computed in "return units": sum(pos_t * ret_t) minus spread costs on trades.
    """
    ret = df["ret"].to_numpy()
    hs = df["halfspread"].to_numpy()
    day = df["day"].to_numpy()

    pos = 0.0
    total_pnl = 0.0

    # identify first bar of each day
    is_first_of_day = np.zeros(len(day), dtype=bool)
    is_first_of_day[0] = True
    is_first_of_day[1:] = (day[1:] != day[:-1])

    for i in range(len(ret)):
        # accrue pnl for this bar with current position
        total_pnl += pos * ret[i]

        # DCA buy at first bar of each day
        if is_first_of_day[i]:
            # buy 1 unit
            pos += 1.0
            total_pnl -= SPREAD_MULT * hs[i]  # crossing halfspread once for a buy

    # liquidate at end (optional)
    if INCLUDE_FINAL_LIQUIDATION and pos > 0:
        total_pnl -= SPREAD_MULT * pos * hs[-1]  # sell pos units at end

    return float(total_pnl)


def backtest_drawdown(df: pl.DataFrame) -> float:
    """
    Dip-buy based on drawdown from running peak.
    - Build pseudo price: P_t = exp(cumsum(ret))
    - drawdown = P / peak - 1
    - Enter long (1 unit) when drawdown <= -DD_ENTER and flat
    - Exit when drawdown >= -DD_EXIT or hold >= DD_MAX_HOLD_BARS
    Costs: halfspread at entry/exit.
    """
    ret = df["ret"].to_numpy()
    hs = df["halfspread"].to_numpy()

    # pseudo price path (start 1.0)
    logp = np.cumsum(ret)
    p = np.exp(logp)
    peak = np.maximum.accumulate(p)
    dd = p / peak - 1.0

    pos = 0.0
    hold = 0
    cooldown = 0

    total_pnl = 0.0

    for i in range(len(ret)):
        # pnl accrual
        total_pnl += pos * ret[i]

        # cooldown (optional)
        if cooldown > 0:
            cooldown -= 1

        if pos == 0.0:
            hold = 0
            if cooldown == 0 and dd[i] <= -DD_ENTER:
                # enter long 1 unit
                pos = 1.0
                total_pnl -= SPREAD_MULT * hs[i]
        else:
            hold += 1
            # exit on partial recovery or time stop
            if dd[i] >= -DD_EXIT or hold >= DD_MAX_HOLD_BARS:
                total_pnl -= SPREAD_MULT * hs[i]  # sell
                pos = 0.0
                hold = 0
                cooldown = DD_COOLDOWN_BARS

    # liquidate if still holding at end
    if pos > 0:
        total_pnl -= SPREAD_MULT * hs[-1]
        pos = 0.0

    return float(total_pnl)


# -----------------------------
# plotting (1 x N heatmap)
# -----------------------------
def plot_1xN_heatmap(values: np.ndarray, title: str, filename: str, assets: list[str]):
    values = values.reshape(1, -1)

    plt.figure(figsize=(14, 2.2))
    im = plt.imshow(values, aspect="auto")
    plt.colorbar(im, fraction=0.05, pad=0.02)

    plt.yticks([0], [""])
    plt.xticks(range(len(assets)), assets, rotation=90, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.show()


# -----------------------------
# main
# -----------------------------
if __name__ == "__main__":
    dca_pnl = np.full(len(ASSETS), np.nan, dtype=float)
    dd_pnl = np.full(len(ASSETS), np.nan, dtype=float)

    for k, a in enumerate(ASSETS):
        print(f"[INFO] Loading {a}")
        df = load_asset_series(a)

        dca_pnl[k] = backtest_dca_daily(df)
        dd_pnl[k] = backtest_drawdown(df)

        print(f"  DCA pnl={dca_pnl[k]:.6f} | Drawdown pnl={dd_pnl[k]:.6f}")

    # save raw arrays
    np.save(OUTDIR / f"dca_pnl_spreadmult_{SPREAD_MULT}.npy", dca_pnl)
    np.save(OUTDIR / f"drawdown_pnl_spreadmult_{SPREAD_MULT}.npy", dd_pnl)

    # plot heatmaps
    plot_1xN_heatmap(
        dca_pnl,
        title=f"DCA (daily buy+hold) total PnL, SPREAD_MULT={SPREAD_MULT}",
        filename=f"heatmap_1xN_dca_spreadmult_{SPREAD_MULT}.png",
        assets=ASSETS
    )

    plot_1xN_heatmap(
        dd_pnl,
        title=f"Drawdown dip-buy total PnL, enter={DD_ENTER:.0%}, exit={DD_EXIT:.0%}, SPREAD_MULT={SPREAD_MULT}",
        filename=f"heatmap_1xN_drawdown_spreadmult_{SPREAD_MULT}.png",
        assets=ASSETS
    )

    print(f"[INFO] Saved outputs in {OUTDIR}")
