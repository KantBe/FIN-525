import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product
from matplotlib.colors import LinearSegmentedColormap

# -----------------------------
# paths
# -----------------------------
TOPDIR = Path(__file__).resolve().parent
RES_DIR = TOPDIR / "results"
OUTDIR = TOPDIR / "outputs"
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
# extended analysis toggles
# -----------------------------
RUN_HEATMAP_ALL = True       # original full-pair heatmap
RUN_HEATMAP_FILTERED = True  # filtered by PAIR_FILTER_SAME_GROUP
RUN_BREAKDOWN = True
RUN_SWEEP = True
RUN_VISUALS = True

# pair filtering (stronger economic ties)
PAIR_FILTER_SAME_GROUP = True

# trade regime filter
TRADE_REGIME = "all"  # "all", "stress", "calm"
EXIT_ON_REGIME_FLIP = True

# volatility scaling (risk targeting)
USE_VOL_SCALING = True
VOL_WIN = 80
VOL_TARGET = 0.002
VOL_MAX_LEVERAGE = 3.0

# stress regime (market proxy)
STRESS_Q = 0.90  # top 10% realized vol days

# breakdown detection (rolling corr)
WIN_CORR = 80       # ~1 trading day of 5-min bars
WIN_CORR_STAT = 160 # baseline window for corr z-score
Z_BREAK = 2.0       # corr z-score threshold for breakdown

# strategy parameter grid (for sweeps)
PARAM_GRID = {
    "WIN_BETA": [60, 80],
    "WIN_Z": [60, 80],
    "Z_EXT": [3.5, 4.0],
    "Z_ENTER": [2.0, 2.5],
    "Z_EXIT": [0.5],
    "MAX_HOLD_BARS": [80, 160],
    "COOLDOWN_BARS": [0],
    "SPREAD_MULT": [1.0],
}

# asset grouping by exchange suffix (coarse proxy for economic linkage)
PAIR_GROUPS = {
    "L": "UK",
    "MC": "ES",
    "MI": "IT",
    "DE": "DE",
    "AS": "NL",
    "BR": "BE",
    "PA": "FR",
}

# -----------------------------
# helpers
# -----------------------------
def iter_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*[grid[k] for k in keys])]


def load_asset_data(asset: str) -> pl.DataFrame:
    files = sorted((RES_DIR / asset).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No result files for {asset} in {RES_DIR/asset}")

    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
    # Expect columns: xltime_5m, ret, halfspread
    df = (
        df.group_by("xltime_5m")
          .agg([
              pl.col("ret").last().alias(asset),
              pl.col("halfspread").last().alias(f"hs_{asset}"),
          ])
          .sort("xltime_5m")
    )
    return df


def build_wide_table(assets: list[str]) -> pl.DataFrame:
    # Inner-join all assets on xltime_5m so every pair sees aligned timestamps.
    # This is simplest/robust for a heatmap.
    dfs = []
    for a in assets:
        print(f"[INFO] Loading {a}")
        dfs.append(load_asset_data(a))

    R = dfs[0]
    for df in dfs[1:]:
        R = R.join(df, on="xltime_5m", how="inner")

    R = R.sort("xltime_5m").with_columns(
        pl.col("xltime_5m").floor().cast(pl.Int64).alias("day")
    )
    print("[INFO] Wide table shape:", R.shape)
    return R


def asset_group(asset: str) -> str:
    suffix = asset.split(".")[-1]
    return PAIR_GROUPS.get(suffix, suffix)


def build_pairs(assets: list[str], same_group_only: bool | None = None) -> list[tuple[str, str]]:
    if same_group_only is None:
        same_group_only = PAIR_FILTER_SAME_GROUP
    pairs = []
    n = len(assets)
    for i in range(n):
        for j in range(i + 1, n):
            ax = assets[i]
            ay = assets[j]
            if same_group_only and asset_group(ax) != asset_group(ay):
                continue
            pairs.append((ax, ay))
    return pairs


def pairs_to_df(pairs: list[tuple[str, str]]) -> pl.DataFrame:
    return pl.DataFrame({
        "asset_x": [ax for ax, _ in pairs],
        "asset_y": [ay for _, ay in pairs],
    })


def filter_pairs_df(df: pl.DataFrame, pairs_df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return df
    return df.join(pairs_df, on=["asset_x", "asset_y"], how="inner")


def add_market_stress(Rwide: pl.DataFrame, assets: list[str]) -> tuple[pl.DataFrame, pl.DataFrame, float]:
    asset_cols = [c for c in assets if c in Rwide.columns]
    Rwide = (
        Rwide
        .with_columns(
            pl.mean_horizontal([pl.col(c) for c in asset_cols]).alias("mkt_ret"),
            pl.col("xltime_5m").floor().cast(pl.Int64).alias("day"),
        )
    )

    daily = (
        Rwide.group_by("day")
             .agg(
                 (pl.col("mkt_ret") ** 2).sum().sqrt().alias("rv"),
                 pl.len().alias("n_5m"),
             )
             .sort("day")
    )
    rv_threshold = daily.select(pl.col("rv").quantile(STRESS_Q)).item()
    daily = daily.with_columns((pl.col("rv") >= rv_threshold).alias("is_stress"))

    Rwide = Rwide.join(daily.select(["day", "is_stress"]), on="day", how="left")
    return Rwide, daily, rv_threshold


def pair_breakdown_stats(Rwide: pl.DataFrame, ax: str, ay: str) -> dict:
    df = (
        Rwide
        .select([
            "is_stress",
            pl.col(ax).alias("rx"),
            pl.col(ay).alias("ry"),
        ])
        .with_columns(
            pl.rolling_corr(pl.col("rx"), pl.col("ry"), window_size=WIN_CORR).alias("corr")
        )
        .with_columns([
            pl.col("corr").rolling_mean(WIN_CORR_STAT).alias("corr_mu"),
            pl.col("corr").rolling_std(WIN_CORR_STAT).alias("corr_sig"),
        ])
        .with_columns(
            ((pl.col("corr") - pl.col("corr_mu")) / pl.col("corr_sig")).alias("corr_z")
        )
        .select(["corr", "corr_z", "is_stress"])
        .drop_nulls()
    )

    if df.is_empty():
        return {
            "corr_mean": np.nan,
            "breakdown_rate": np.nan,
            "breakdown_rate_stress": np.nan,
            "breakdown_rate_calm": np.nan,
            "breakdown_events": 0,
        }

    corr = df["corr"].to_numpy()
    corr_z = df["corr_z"].to_numpy()
    is_stress = df["is_stress"].to_numpy()

    breakdown = corr_z <= -Z_BREAK
    breakdown_rate = float(breakdown.mean())

    stress_mask = is_stress.astype(bool)
    if stress_mask.any():
        breakdown_rate_stress = float(breakdown[stress_mask].mean())
    else:
        breakdown_rate_stress = np.nan

    calm_mask = ~stress_mask
    if calm_mask.any():
        breakdown_rate_calm = float(breakdown[calm_mask].mean())
    else:
        breakdown_rate_calm = np.nan

    breakdown_events = int(np.sum(breakdown[1:] & ~breakdown[:-1]))

    return {
        "corr_mean": float(np.nanmean(corr)),
        "breakdown_rate": breakdown_rate,
        "breakdown_rate_stress": breakdown_rate_stress,
        "breakdown_rate_calm": breakdown_rate_calm,
        "breakdown_events": breakdown_events,
    }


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
            "xltime_5m", "day",
            pl.col(ax).alias("rx"),
            pl.col(ay).alias("ry"),
            pl.col(f"hs_{ax}").alias("hsx"),
            pl.col(f"hs_{ay}").alias("hsy"),
            (cov_xy / var_y).alias("beta"),
            pl.col("is_stress") if "is_stress" in Rwide.columns else pl.lit(False).alias("is_stress"),
        ])
        .with_columns(
            (pl.col("rx") - pl.col("beta") * pl.col("ry")).alias("spread")
        )
        .with_columns([
            pl.col("spread").rolling_mean(WIN_Z).alias("mu"),
            pl.col("spread").rolling_std(WIN_Z).alias("sig"),
        ])
        .with_columns(
            pl.col("spread").rolling_std(VOL_WIN).alias("spread_vol")
        )
        .with_columns(
            pl.when(pl.col("spread_vol") > 0)
              .then(pl.lit(VOL_TARGET) / pl.col("spread_vol"))
              .otherwise(None)
              .alias("pos_raw")
        )
        .with_columns(
            pl.when(pl.col("pos_raw") > VOL_MAX_LEVERAGE)
              .then(VOL_MAX_LEVERAGE)
              .otherwise(pl.col("pos_raw"))
              .alias("pos_size")
        )
        .with_columns(
            ((pl.col("spread") - pl.col("mu")) / pl.col("sig")).alias("z")
        )
        .select(["day", "rx", "ry", "hsx", "hsy", "beta", "z", "is_stress", "pos_size"])
        .drop_nulls()
    )

    # Convert to numpy for fast looping
    rx = df["rx"].to_numpy()
    ry = df["ry"].to_numpy()
    hsx = df["hsx"].to_numpy()
    hsy = df["hsy"].to_numpy()
    beta = df["beta"].to_numpy()
    z = df["z"].to_numpy()
    is_stress = df["is_stress"].to_numpy().astype(bool)
    pos_size = df["pos_size"].to_numpy()

    pos = 0
    hold = 0
    armed = 0
    cooldown = 0

    total_pnl = 0.0

    for i in range(1, len(z)):
        trade_event = 0
        trade_size = 1.0

        # spread return this bar
        r_spread = rx[i] - beta[i] * ry[i]

        # pnl using current pos
        pnl_bar = pos * r_spread

        regime_ok = True
        if TRADE_REGIME == "stress":
            regime_ok = bool(is_stress[i])
        elif TRADE_REGIME == "calm":
            regime_ok = not bool(is_stress[i])

        # cooldown
        if cooldown > 0:
            cooldown -= 1

        # exit
        if pos != 0:
            hold += 1
            if EXIT_ON_REGIME_FLIP and not regime_ok:
                trade_size = abs(pos)
                pos = 0
                hold = 0
                armed = 0
                trade_event = 1
                cooldown = COOLDOWN_BARS
            elif abs(z[i]) <= Z_EXIT or hold >= MAX_HOLD_BARS:
                trade_size = abs(pos)
                pos = 0
                hold = 0
                armed = 0
                trade_event = 1
                cooldown = COOLDOWN_BARS

        # arm + confirmation entry (Variant A)
        if pos == 0 and cooldown == 0 and regime_ok:
            if z[i] >= Z_EXT:
                armed = +1
            elif z[i] <= -Z_EXT:
                armed = -1

            if armed == +1 and z[i] <= Z_ENTER:
                # Vol scaling keeps risk comparable across pairs.
                pos = -1 * (pos_size[i] if USE_VOL_SCALING else 1.0)
                trade_size = abs(pos)
                trade_event = 1
                cooldown = COOLDOWN_BARS
            elif armed == -1 and z[i] >= -Z_ENTER:
                pos = +1 * (pos_size[i] if USE_VOL_SCALING else 1.0)
                trade_size = abs(pos)
                trade_event = 1
                cooldown = COOLDOWN_BARS

        # costs on entry/exit (halfspread-based)
        if trade_event == 1:
            cost = SPREAD_MULT * trade_size * (hsx[i] + abs(beta[i]) * hsy[i])
            pnl_bar -= cost

        total_pnl += pnl_bar

    return float(total_pnl)


def pair_pnl_variantA_halfspread_stats(Rwide: pl.DataFrame, ax: str, ay: str, params: dict) -> dict:
    win_beta = params["WIN_BETA"]
    win_z = params["WIN_Z"]
    z_ext = params["Z_EXT"]
    z_enter = params["Z_ENTER"]
    z_exit = params["Z_EXIT"]
    max_hold = params["MAX_HOLD_BARS"]
    cooldown_bars = params["COOLDOWN_BARS"]
    spread_mult = params["SPREAD_MULT"]

    x = pl.col(ax)
    y = pl.col(ay)

    mean_x = x.rolling_mean(win_beta)
    mean_y = y.rolling_mean(win_beta)

    cov_xy = ((x - mean_x) * (y - mean_y)).rolling_mean(win_beta)
    var_y = ((y - mean_y) ** 2).rolling_mean(win_beta)

    df = (
        Rwide
        .select([
            "is_stress",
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
            pl.col("spread").rolling_mean(win_z).alias("mu"),
            pl.col("spread").rolling_std(win_z).alias("sig"),
        ])
        .with_columns(
            pl.col("spread").rolling_std(VOL_WIN).alias("spread_vol")
        )
        .with_columns(
            pl.when(pl.col("spread_vol") > 0)
              .then(pl.lit(VOL_TARGET) / pl.col("spread_vol"))
              .otherwise(None)
              .alias("pos_raw")
        )
        .with_columns(
            pl.when(pl.col("pos_raw") > VOL_MAX_LEVERAGE)
              .then(VOL_MAX_LEVERAGE)
              .otherwise(pl.col("pos_raw"))
              .alias("pos_size")
        )
        .with_columns(
            ((pl.col("spread") - pl.col("mu")) / pl.col("sig")).alias("z")
        )
        .select(["rx", "ry", "hsx", "hsy", "beta", "z", "is_stress", "pos_size"])
        .drop_nulls()
    )

    if df.is_empty():
        return {
            "pnl_total": np.nan,
            "pnl_stress": np.nan,
            "pnl_calm": np.nan,
            "n_entries": 0,
            "n_bars": 0,
        }

    rx = df["rx"].to_numpy()
    ry = df["ry"].to_numpy()
    hsx = df["hsx"].to_numpy()
    hsy = df["hsy"].to_numpy()
    beta = df["beta"].to_numpy()
    z = df["z"].to_numpy()
    is_stress = df["is_stress"].to_numpy().astype(bool)
    pos_size = df["pos_size"].to_numpy()

    pos = 0
    hold = 0
    armed = 0
    cooldown = 0
    n_entries = 0

    total_pnl = 0.0
    pnl_stress = 0.0
    pnl_calm = 0.0

    for i in range(1, len(z)):
        trade_event = 0
        trade_size = 1.0

        r_spread = rx[i] - beta[i] * ry[i]
        pnl_bar = pos * r_spread

        regime_ok = True
        if TRADE_REGIME == "stress":
            regime_ok = bool(is_stress[i])
        elif TRADE_REGIME == "calm":
            regime_ok = not bool(is_stress[i])

        if cooldown > 0:
            cooldown -= 1

        if pos != 0:
            hold += 1
            if EXIT_ON_REGIME_FLIP and not regime_ok:
                trade_size = abs(pos)
                pos = 0
                hold = 0
                armed = 0
                trade_event = 1
                cooldown = cooldown_bars
            elif abs(z[i]) <= z_exit or hold >= max_hold:
                trade_size = abs(pos)
                pos = 0
                hold = 0
                armed = 0
                trade_event = 1
                cooldown = cooldown_bars

        if pos == 0 and cooldown == 0 and regime_ok:
            if z[i] >= z_ext:
                armed = +1
            elif z[i] <= -z_ext:
                armed = -1

            if armed == +1 and z[i] <= z_enter:
                pos = -1 * (pos_size[i] if USE_VOL_SCALING else 1.0)
                trade_size = abs(pos)
                n_entries += 1
                trade_event = 1
                cooldown = cooldown_bars
            elif armed == -1 and z[i] >= -z_enter:
                pos = +1 * (pos_size[i] if USE_VOL_SCALING else 1.0)
                trade_size = abs(pos)
                n_entries += 1
                trade_event = 1
                cooldown = cooldown_bars

        if trade_event == 1:
            cost = spread_mult * trade_size * (hsx[i] + abs(beta[i]) * hsy[i])
            pnl_bar -= cost

        total_pnl += pnl_bar
        if is_stress[i]:
            pnl_stress += pnl_bar
        else:
            pnl_calm += pnl_bar

    return {
        "pnl_total": float(total_pnl),
        "pnl_stress": float(pnl_stress),
        "pnl_calm": float(pnl_calm),
        "n_entries": int(n_entries),
        "n_bars": int(len(z)),
    }


def plot_breakdown_heatmap(breakdown_df: pl.DataFrame, assets: list[str], filename: str):
    if breakdown_df.is_empty():
        return

    n = len(assets)
    asset_idx = {a: i for i, a in enumerate(assets)}
    M = np.full((n, n), np.nan, dtype=float)

    for row in breakdown_df.iter_rows(named=True):
        ax = row["asset_x"]
        ay = row["asset_y"]
        i = asset_idx[ax]
        j = asset_idx[ay]
        M[j, i] = row["breakdown_rate"]

    plt.figure(figsize=(12, 10))
    im = plt.imshow(M, aspect="equal", cmap="magma")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Breakdown rate")
    plt.title("Pair correlation breakdown rate (z <= -Z_BREAK)")
    plt.xticks(range(n), assets, rotation=90, fontsize=7)
    plt.yticks(range(n), assets, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


def plot_sweep_top_params(sweep_df: pl.DataFrame, filename: str, top_n: int = 10):
    if sweep_df.is_empty():
        return

    param_cols = list(PARAM_GRID.keys())
    agg = (
        sweep_df.group_by(param_cols)
                .agg([
                    pl.col("pnl_total").mean().alias("mean_pnl"),
                    pl.col("pnl_stress").mean().alias("mean_pnl_stress"),
                    pl.col("pnl_calm").mean().alias("mean_pnl_calm"),
                    pl.len().alias("n_pairs"),
                ])
                .sort("mean_pnl", descending=True)
                .head(top_n)
    )

    rows = agg.to_dicts()
    labels = []
    values = []
    for r in rows:
        label = (
            f"WB={r['WIN_BETA']}, WZ={r['WIN_Z']}\n"
            f"Zext={r['Z_EXT']}, Zent={r['Z_ENTER']}, Zexit={r['Z_EXIT']}\n"
            f"Hold={r['MAX_HOLD_BARS']}"
        )
        labels.append(label)
        values.append(r["mean_pnl"])

    plt.figure(figsize=(10, 5))
    y = np.arange(len(labels))
    plt.barh(y, values, color="#2ca25f")
    plt.yticks(y, labels, fontsize=8)
    plt.axvline(0.0, color="#333333", linewidth=0.8)
    plt.title("Top parameter sets by mean PnL (across pairs)")
    plt.xlabel("Mean PnL")
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


def plot_sweep_scatter_best(sweep_df: pl.DataFrame, filename: str):
    if sweep_df.is_empty():
        return

    param_cols = list(PARAM_GRID.keys())
    agg = (
        sweep_df.group_by(param_cols)
                .agg(pl.col("pnl_total").mean().alias("mean_pnl"))
                .sort("mean_pnl", descending=True)
                .head(1)
    )
    if agg.is_empty():
        return

    best = agg.to_dicts()[0]
    filt = sweep_df
    for c in param_cols:
        filt = filt.filter(pl.col(c) == best[c])

    x = filt["breakdown_rate"].to_numpy()
    y = filt["pnl_total"].to_numpy()

    plt.figure(figsize=(6.5, 5))
    plt.scatter(x, y, s=20, alpha=0.7, color="#2b8cbe")
    plt.axhline(0.0, color="#333333", linewidth=0.8)
    plt.title("Breakdown rate vs PnL (best parameter set)")
    plt.xlabel("Breakdown rate")
    plt.ylabel("Total PnL")
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


def compute_pnl_matrix(
    Rwide: pl.DataFrame,
    pairs: list[tuple[str, str]],
    assets: list[str],
    label: str,
) -> np.ndarray:
    n = len(assets)
    M = np.full((n, n), np.nan, dtype=float)
    asset_idx = {a: i for i, a in enumerate(assets)}

    for ax, ay in pairs:
        pnl = pair_pnl_variantA_halfspread(Rwide, ax, ay)
        i = asset_idx[ax]
        j = asset_idx[ay]
        M[j, i] = pnl
        print(f"[OK] {label} {ax} vs {ay}: pnl={pnl:.6f}")

    return M


def plot_pnl_heatmap(M: np.ndarray, assets: list[str], title: str, filename: str):
    # Keep the same colormap for comparability across runs.
    cmap = LinearSegmentedColormap.from_list(
        "balanced_gyr",
        [
            "#d7301f",  # strong red, not fluorescent
            "#ffd92f",  # vivid but not harsh yellow
            "#2ca25f",  # stronger green
            ]
        )

    plt.figure(figsize=(12, 10))
    im = plt.imshow(M, aspect="equal", cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xticks(range(len(assets)), assets, rotation=90, fontsize=7)
    plt.yticks(range(len(assets)), assets, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.show()


def compute_breakdown_df(Rwide: pl.DataFrame, pairs: list[tuple[str, str]]) -> pl.DataFrame:
    rows = []
    for ax, ay in pairs:
        stats = pair_breakdown_stats(Rwide, ax, ay)
        row = {"asset_x": ax, "asset_y": ay, **stats}
        rows.append(row)
    return pl.DataFrame(rows)


def breakdown_df_to_dict(breakdown_df: pl.DataFrame) -> dict:
    stats = {}
    if breakdown_df.is_empty():
        return stats
    for row in breakdown_df.iter_rows(named=True):
        stats[(row["asset_x"], row["asset_y"])] = {
            "corr_mean": row["corr_mean"],
            "breakdown_rate": row["breakdown_rate"],
            "breakdown_rate_stress": row["breakdown_rate_stress"],
            "breakdown_rate_calm": row["breakdown_rate_calm"],
            "breakdown_events": row["breakdown_events"],
        }
    return stats


def compute_sweep_df(
    Rwide: pl.DataFrame,
    pairs: list[tuple[str, str]],
    breakdown_stats: dict,
) -> pl.DataFrame:
    sweep_rows = []
    grid = iter_grid(PARAM_GRID)
    print(f"[INFO] Running sweep with {len(grid)} parameter sets")

    for k, params in enumerate(grid, start=1):
        print(f"[INFO] Param set {k}/{len(grid)}: {params}")
        for ax, ay in pairs:
            pnl = pair_pnl_variantA_halfspread_stats(Rwide, ax, ay, params)
            stats = breakdown_stats[(ax, ay)]

            row = {
                "asset_x": ax,
                "asset_y": ay,
                **params,
                **stats,
                **pnl,
            }
            sweep_rows.append(row)

    return pl.DataFrame(sweep_rows)


# -----------------------------
# main: compute matrix + plot
# -----------------------------
if __name__ == "__main__":
    Rwide = build_wide_table(ASSETS)
    breakdown_df = pl.DataFrame()
    sweep_df = pl.DataFrame()

    breakdown_csv = OUTDIR / "pair_breakdown_stats.csv"
    sweep_csv = OUTDIR / "pair_strategy_sweep.csv"
    pairs_all = build_pairs(ASSETS, same_group_only=False)
    pairs_filtered = build_pairs(ASSETS, same_group_only=True)
    pairs_df = pairs_to_df(pairs_filtered)

    # Use cached outputs where possible to avoid recomputation.
    need_heatmap = RUN_HEATMAP_ALL or RUN_HEATMAP_FILTERED
    need_breakdown = RUN_BREAKDOWN or RUN_SWEEP or RUN_VISUALS
    need_breakdown_compute = need_breakdown and not breakdown_csv.exists()
    need_sweep_compute = RUN_SWEEP and not sweep_csv.exists()
    need_stress = (
        need_breakdown_compute
        or need_sweep_compute
        or (need_heatmap and TRADE_REGIME != "all")
    )

    if need_stress:
        Rwide, daily, rv_threshold = add_market_stress(Rwide, ASSETS)
        daily.write_parquet(OUTDIR / "daily_rv.parquet")
        print(f"[INFO] Stress RV threshold (q={STRESS_Q:.2f}): {rv_threshold:.6f}")

    if need_breakdown:
        if breakdown_csv.exists() and not need_breakdown_compute:
            breakdown_df = pl.read_csv(breakdown_csv)
            if PAIR_FILTER_SAME_GROUP:
                breakdown_df = filter_pairs_df(breakdown_df, pairs_df)
        else:
            breakdown_df = compute_breakdown_df(Rwide, pairs_filtered)
            if RUN_BREAKDOWN:
                breakdown_df.write_csv(breakdown_csv)
                print(f"[INFO] Wrote breakdown stats to {breakdown_csv}")

    breakdown_stats = breakdown_df_to_dict(breakdown_df)

    if RUN_HEATMAP_ALL:
        M_all = compute_pnl_matrix(Rwide, pairs_all, ASSETS, label="[ALL]")
        np.save(OUTDIR / f"pair_pnl_matrix_spreadmult_{SPREAD_MULT}.npy", M_all)
        plot_pnl_heatmap(
            M_all,
            ASSETS,
            f"Pair strategy total PnL heatmap (SPREAD_MULT={SPREAD_MULT})",
            f"pair_pnl_heatmap_spreadmult_{SPREAD_MULT}.png",
        )
        print(f"[INFO] Saved full heatmap outputs in {OUTDIR}")

    if RUN_HEATMAP_FILTERED and PAIR_FILTER_SAME_GROUP:
        M_filt = compute_pnl_matrix(Rwide, pairs_filtered, ASSETS, label="[FILTERED]")
        np.save(OUTDIR / f"pair_pnl_matrix_filtered_spreadmult_{SPREAD_MULT}.npy", M_filt)
        plot_pnl_heatmap(
            M_filt,
            ASSETS,
            f"Pair strategy total PnL heatmap (filtered, SPREAD_MULT={SPREAD_MULT})",
            f"pair_pnl_heatmap_filtered_spreadmult_{SPREAD_MULT}.png",
        )
        print(f"[INFO] Saved filtered heatmap outputs in {OUTDIR}")

    if RUN_SWEEP:
        if sweep_csv.exists() and not need_sweep_compute:
            print(f"[INFO] Sweep file exists, skipping rerun: {sweep_csv}")
            sweep_df = pl.read_csv(sweep_csv)
            if PAIR_FILTER_SAME_GROUP:
                sweep_df = filter_pairs_df(sweep_df, pairs_df)
        else:
            sweep_df = compute_sweep_df(Rwide, pairs_filtered, breakdown_stats)
            sweep_df.write_csv(sweep_csv)
            print(f"[INFO] Wrote sweep results to {sweep_csv}")

    if RUN_VISUALS:
        if breakdown_df.is_empty() and breakdown_csv.exists():
            breakdown_df = pl.read_csv(breakdown_csv)
        if not breakdown_df.is_empty():
            plot_breakdown_heatmap(breakdown_df, ASSETS, "pair_breakdown_rate_heatmap.png")
            print(f"[INFO] Wrote breakdown heatmap to {OUTDIR/'pair_breakdown_rate_heatmap.png'}")

        if sweep_df.is_empty() and sweep_csv.exists():
            sweep_df = pl.read_csv(sweep_csv)
        if not sweep_df.is_empty():
            plot_sweep_top_params(sweep_df, "sweep_top_params.png")
            plot_sweep_scatter_best(sweep_df, "sweep_breakdown_vs_pnl_best.png")
            print(f"[INFO] Wrote sweep visuals to {OUTDIR}")
