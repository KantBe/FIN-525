import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
import re

# -----------------------------
# parameters
# -----------------------------
TIME_COL = "xltime"  # bar timestamp column produced by the resampler

# -----------------------------
# paths
# -----------------------------
TOPDIR = Path(__file__).resolve().parent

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
# strategy params (freeze these)
# -----------------------------
WIN_BETA = 80
WIN_Z = 80
Z_EXT = 4.0
Z_ENTER = 2.5
Z_EXIT = 0.5
MAX_HOLD_BARS = 160
COOLDOWN_BARS = 12  # keep 0 unless you really want it

# cost model: observed halfspread
SPREAD_MULT = 1.0  # try 1.0 and 2.0 for robustness

# -----------------------------
# helpers
# -----------------------------
def discover_results_dirs(topdir: Path) -> list[tuple[float, str, Path]]:
    """
    Returns list of (minutes_as_float, label, res_dir) for every results-*m dir.
    Example: results-5m -> (5.0, "5m", Path(.../results-5m))
    """
    out = []
    rx = re.compile(r"^results-(\d+(?:\.\d+)?)m$")

    for p in topdir.iterdir():
        if not p.is_dir():
            continue
        m = rx.match(p.name)
        if not m:
            continue
        minutes = float(m.group(1))
        label = f"{m.group(1)}m"  # preserves "0.5m" if it exists
        out.append((minutes, label, p))

    out.sort(key=lambda t: t[0])
    return out

def load_asset_data(asset: str, res_dir: Path) -> pl.DataFrame:
    files = sorted((res_dir / asset).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No result files for {asset} in {res_dir/asset}")

    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")

    # Expect columns: xltime, ret, halfspread
    df = (
        df.group_by(TIME_COL)
          .agg([
              pl.col("ret").last().alias(asset),
              pl.col("halfspread").last().alias(f"hs_{asset}"),
          ])
          .sort(TIME_COL)
    )
    return df


def build_wide_table(assets: list[str], res_dir: Path) -> pl.DataFrame:
    # Inner-join all assets on xltime so every pair sees aligned timestamps.
    dfs = []
    for a in assets:
        print(f"[INFO] Loading {a} from {res_dir.name}")
        dfs.append(load_asset_data(a, res_dir=res_dir))

    R = dfs[0]
    for df in dfs[1:]:
        R = R.join(df, on=TIME_COL, how="inner")

    R = R.sort(TIME_COL).with_columns(
        pl.col(TIME_COL).floor().cast(pl.Int64).alias("day")
    )
    print("[INFO] Wide table shape:", R.shape)
    return R


def pair_pnl_variantA_halfspread(Rwide: pl.DataFrame, ax: str, ay: str) -> float:
    """
    Computes total PnL (sum of bar pnl) for pair (ax, ay) using:
    - rolling beta on returns: Cov(x,y)/Var(y)
    - spread = x - beta*y
    - z-score on spread
    - Variant A confirmation entry (extreme then revert inside)
    - cost = SPREAD_MULT * (hs_x + |beta| * hs_y) on entry/exit
    """
    x = pl.col(ax)
    y = pl.col(ay)

    mean_x = x.rolling_mean(WIN_BETA)
    mean_y = y.rolling_mean(WIN_BETA)

    cov_xy = ((x - mean_x) * (y - mean_y)).rolling_mean(WIN_BETA)
    var_y = ((y - mean_y) ** 2).rolling_mean(WIN_BETA)

    df = (
        Rwide
        .select([
            TIME_COL, "day",
            pl.col(ax).alias("rx"),
            pl.col(ay).alias("ry"),
            pl.col(f"hs_{ax}").alias("hsx"),
            pl.col(f"hs_{ay}").alias("hsy"),
            (cov_xy / var_y).alias("beta"),
        ])
        .with_columns(
            (pl.col("rx") - pl.col("beta") * pl.col("ry")).alias("spread")
        )
        .with_columns([
            pl.col("spread").rolling_mean(WIN_Z).alias("mu"),
            pl.col("spread").rolling_std(WIN_Z).alias("sig"),
        ])
        .with_columns(
            ((pl.col("spread") - pl.col("mu")) / pl.col("sig")).alias("z")
        )
        .select(["day", "rx", "ry", "hsx", "hsy", "beta", "z"])
        .drop_nulls()
    )

    # Convert to numpy for fast looping
    rx = df["rx"].to_numpy()
    ry = df["ry"].to_numpy()
    hsx = df["hsx"].to_numpy()
    hsy = df["hsy"].to_numpy()
    beta = df["beta"].to_numpy()
    z = df["z"].to_numpy()

    pos = 0
    hold = 0
    armed = 0
    cooldown = 0

    total_pnl = 0.0

    for i in range(1, len(z)):
        trade_event = 0

        # spread return this bar
        r_spread = rx[i] - beta[i] * ry[i]

        # pnl using current pos
        pnl_bar = pos * r_spread

        # cooldown
        if cooldown > 0:
            cooldown -= 1

        # exit
        if pos != 0:
            hold += 1
            if abs(z[i]) <= Z_EXIT or hold >= MAX_HOLD_BARS:
                pos = 0
                hold = 0
                armed = 0
                trade_event = 1
                cooldown = COOLDOWN_BARS

        # arm + confirmation entry (Variant A)
        if pos == 0 and cooldown == 0:
            if z[i] >= Z_EXT:
                armed = +1
            elif z[i] <= -Z_EXT:
                armed = -1

            if armed == +1 and z[i] <= Z_ENTER:
                pos = -1
                trade_event = 1
                cooldown = COOLDOWN_BARS
            elif armed == -1 and z[i] >= -Z_ENTER:
                pos = +1
                trade_event = 1
                cooldown = COOLDOWN_BARS

        # costs on entry/exit (halfspread-based)
        if trade_event == 1:
            cost = SPREAD_MULT * (hsx[i] + abs(beta[i]) * hsy[i])
            pnl_bar -= cost

        total_pnl += pnl_bar

    return float(total_pnl)


def run_for_results_dir(label: str, res_dir: Path):
    if not res_dir.exists():
        print(f"[WARN] Missing {res_dir}. Skipping.")
        return

    outdir = TOPDIR / f"outputs-{label}"
    outdir.mkdir(exist_ok=True)

    print(f"\n[INFO] === Timeframe: {label} ===")
    print(f"[INFO] Reading from: {res_dir}")
    print(f"[INFO] Writing to : {outdir}")

    Rwide = build_wide_table(ASSETS, res_dir=res_dir)

    n = len(ASSETS)
    M = np.full((n, n), np.nan, dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            ax = ASSETS[i]
            ay = ASSETS[j]
            pnl = pair_pnl_variantA_halfspread(Rwide, ax, ay)
            M[j, i] = pnl
            print(f"[OK] {ax} vs {ay}: pnl={pnl:.6f}")

    np.save(outdir / f"pair_pnl_matrix_spreadmult_{SPREAD_MULT}.npy", M)

    cmap = LinearSegmentedColormap.from_list(
        "balanced_gyr",
        ["#d7301f", "#ffd92f", "#2ca25f"]
    )

    plt.figure(figsize=(12, 10))
    im = plt.imshow(M, aspect="equal", cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f"Pair strategy total PnL heatmap ({label}, SPREAD_MULT={SPREAD_MULT})")

    plt.xticks(range(n), ASSETS, rotation=90, fontsize=7)
    plt.yticks(range(n), ASSETS, fontsize=7)

    plt.tight_layout()
    plt.savefig(outdir / f"pair_pnl_heatmap_spreadmult_{SPREAD_MULT}.png", dpi=200)
    plt.show()

    dfM = pd.DataFrame(M, index=ASSETS, columns=ASSETS)
    dfM.to_csv(outdir / f"pair_pnl_matrix_spreadmult_{SPREAD_MULT}.csv", float_format="%.10f")

    print(f"[INFO] Saved outputs in {outdir}")


# -----------------------------
# main: loop timeframes
# -----------------------------
if __name__ == "__main__":
    found = discover_results_dirs(TOPDIR)
    if not found:
        print("[WARN] No results-*m directories found. Nothing to do.")
        raise SystemExit(0)

    print("[INFO] Found result directories:")
    for minutes, label, res_dir in found:
        print(f"  - {res_dir.name} -> outputs-{label}")

    for _, label, res_dir in found:
        run_for_results_dir(label, res_dir)
