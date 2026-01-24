"""
pair_dislocation_a_final.py (final, validated + OOS + event study)

Purpose
- Quantify intraday co-movement instability (rolling correlation breakdowns) and differences in stress vs calm regimes.
- Backtest a simple cross-asset mean-reversion rule that is explicitly gated by correlation breakdown episodes.
- Produce interpretable outputs: (group-sorted) heatmaps, per-pair performance diagnostics, train/test (OOS), and event windows.

Dataset coverage (intersection across assets): 2009-05-07 .. 2016-12-30
Recommended OOS split chosen for your story:
- TRAIN_END_DATE = 2014-09-14
  Train contains Eurozone 2011; Test contains Oil 2014–2015 (mostly) and Brexit 2016.

Notes / updates in this version
- FIX: Transaction costs are forced non-negative by taking abs(halfspread) everywhere it is used
  (load step, thresholding, liquidity filter, and cost computation). This prevents negative cost_total.
- FIX: OOS hygiene: halfspread liquidity threshold for TRAIN/TEST (and event study) is computed on TRAIN only
  to avoid leakage from TEST/event periods. Full-sample outputs still use the full-sample threshold.
- Polars dependency safety: never references columns created in the same with_columns call.
- Uses halfspread-based costs (as in your pipeline).
- Uses breakdown gating: entries only allowed when corr_z <= -Z_BREAK.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime, date, timedelta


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
# grouping for filtering/plots
# -----------------------------
PAIR_GROUPS = {
    "L": "UK",
    "MC": "ES",
    "MI": "IT",
    "DE": "DE",
    "AS": "NL",
    "BR": "BE",
    "PA": "FR",
}
PAIR_FILTER_SAME_GROUP = True


def asset_group(asset: str) -> str:
    suffix = asset.split(".")[-1]
    return PAIR_GROUPS.get(suffix, suffix)


def reorder_assets_by_group(assets: List[str]) -> List[str]:
    # group first, then ticker for determinism
    return sorted(assets, key=lambda a: (asset_group(a), a))


# -----------------------------
# time / Excel serial helpers
# -----------------------------
EXCEL_EPOCH = date(1899, 12, 30)  # Excel 1900 system epoch


def iso_to_xlday(d: str) -> int:
    dt = datetime.strptime(d, "%Y-%m-%d").date()
    return (dt - EXCEL_EPOCH).days


def xlday_to_iso(xlday: int) -> str:
    return (EXCEL_EPOCH + timedelta(days=int(xlday))).isoformat()


# -----------------------------
# regime / stress definition
# -----------------------------
STRESS_Q = 0.90  # top 10% daily realized vol days are stress

USE_INTRADAY_STRESS = False
INTRADAY_STRESS_WIN = 80
INTRADAY_STRESS_Q = 0.90


# -----------------------------
# breakdown definition
# -----------------------------
WIN_CORR = 80
WIN_CORR_STAT = 160
Z_BREAK = 2.0


# -----------------------------
# spread / strategy definition
# -----------------------------
USE_LOGPRICE_SPREAD = True  # classic pairs signal on pseudo log-prices

WIN_BETA = 80
WIN_Z = 80

Z_EXT = 4.0
Z_ENTER = 2.5
Z_EXIT = 0.5

USE_VOL_SCALING = True
VOL_WIN = 80
VOL_TARGET = 0.002
VOL_MAX_LEVERAGE = 3.0

MAX_HOLD_BARS = 160
COOLDOWN_BARS = 12
ARM_MAX_AGE_BARS = 200

USE_Z_STOP = True
Z_STOP = 6.0

TRADE_REGIME = "all"  # "all", "stress", "calm"
EXIT_ON_REGIME_FLIP = True

SPREAD_MULT = 1.0

USE_HALFDSPREAD_FILTER = True
HALFSPREAD_MAX_PCTL = 0.98

USE_SPREADVOL_FILTER = False
SPREADVOL_MAX_PCTL = 0.995


# -----------------------------
# numerical stability
# -----------------------------
EPS_VAR = 1e-12
EPS_STD = 1e-12


# -----------------------------
# evaluation settings
# -----------------------------
RUN_HEATMAP_ALL = True
RUN_HEATMAP_FILTERED = True
RUN_BREAKDOWN = True
RUN_SWEEP = True
RUN_VISUALS = True

# Out-of-sample evaluation
RUN_OOS = True
TRAIN_END_DATE = "2014-09-14"  # chosen from your coverage summary to keep oil+brexit in test

# Event study windows (validated inside your dataset coverage)
EVENTS = [
    {"name": "Eurozone_2011", "start": "2011-07-01", "end": "2011-12-31"},
    {"name": "Oil_2014_2015", "start": "2014-09-01", "end": "2015-03-31"},
    {"name": "Brexit_2016", "start": "2016-06-01", "end": "2016-07-31"},
]
RUN_EVENT_STUDY = True

# Sweep grid (small, interpretable)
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


# -----------------------------
# sharpe proxy scaling
# -----------------------------
BARS_PER_DAY = 78
TRADING_DAYS = 252
SHARPE_ANNUAL_FACTOR = float(np.sqrt(BARS_PER_DAY * TRADING_DAYS))


def warmup_bars_required() -> int:
    return int(max(WIN_BETA, WIN_Z, WIN_CORR, WIN_CORR_STAT, VOL_WIN) + 5)


# -----------------------------
# helper functions
# -----------------------------
def iter_grid(grid: Dict[str, List]) -> List[Dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*[grid[k] for k in keys])]


def _finite_filters(df: pl.DataFrame, cols: List[str]) -> pl.DataFrame:
    cond = None
    for c in cols:
        this = pl.col(c).is_not_null() & pl.col(c).is_finite()
        cond = this if cond is None else (cond & this)
    return df.filter(cond) if cond is not None else df


def _rolling_beta(col_x: pl.Expr, col_y: pl.Expr, win: int) -> pl.Expr:
    mx = col_x.rolling_mean(win)
    my = col_y.rolling_mean(win)
    cov = ((col_x - mx) * (col_y - my)).rolling_mean(win)
    var = ((col_y - my) ** 2).rolling_mean(win)
    return pl.when(var > pl.lit(EPS_VAR)).then(cov / var).otherwise(None)


def _rolling_z(col: pl.Expr, win: int) -> pl.Expr:
    mu = col.rolling_mean(win)
    sig = col.rolling_std(win)
    return pl.when(sig > pl.lit(EPS_STD)).then((col - mu) / sig).otherwise(None)


def load_asset_data(asset: str) -> pl.DataFrame:
    files = sorted((RES_DIR / asset).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No result files for {asset} in {RES_DIR/asset}")

    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
    # FIX: force halfspread non-negative at ingest
    df = (
        df.group_by("xltime_5m")
          .agg([
              pl.col("ret").last().alias(asset),
              pl.col("halfspread").last().abs().alias(f"hs_{asset}"),
          ])
          .sort("xltime_5m")
    )
    return df


def build_wide_table(assets: List[str]) -> pl.DataFrame:
    dfs = []
    for a in assets:
        print(f"[INFO] Loading {a}")
        dfs.append(load_asset_data(a))

    if not dfs:
        raise RuntimeError("No asset data loaded. Check RES_DIR and ASSETS list.")

    R = dfs[0]
    for df in dfs[1:]:
        R = R.join(df, on="xltime_5m", how="inner")

    R = (
        R.sort("xltime_5m")
         .with_columns(pl.col("xltime_5m").floor().cast(pl.Int64).alias("day"))
    )
    print("[INFO] Wide table shape:", R.shape)
    return R


def add_stress_labels(Rwide: pl.DataFrame, assets: List[str]) -> Tuple[pl.DataFrame, pl.DataFrame, float]:
    asset_cols = [c for c in assets if c in Rwide.columns]
    if not asset_cols:
        raise RuntimeError("No asset return columns found in Rwide.")

    Rwide = Rwide.with_columns(
        pl.mean_horizontal([pl.col(c) for c in asset_cols]).alias("mkt_ret"),
        pl.col("xltime_5m").floor().cast(pl.Int64).alias("day"),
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
    daily = daily.with_columns((pl.col("rv") >= rv_threshold).alias("is_stress_day"))

    Rwide = Rwide.join(daily.select(["day", "is_stress_day"]), on="day", how="left")

    if USE_INTRADAY_STRESS:
        Rwide = Rwide.with_columns(
            (pl.col("mkt_ret") ** 2).rolling_sum(INTRADAY_STRESS_WIN).sqrt().alias("rv_roll")
        )
        thr = Rwide.select(pl.col("rv_roll").drop_nulls().quantile(INTRADAY_STRESS_Q)).item()
        Rwide = Rwide.with_columns((pl.col("rv_roll") >= pl.lit(thr)).alias("is_stress"))
        return Rwide, daily, rv_threshold

    Rwide = Rwide.with_columns(pl.col("is_stress_day").alias("is_stress"))
    return Rwide, daily, rv_threshold


def add_logprices(Rwide: pl.DataFrame, assets: List[str]) -> pl.DataFrame:
    # pseudo log-prices via cumulative sum of log returns
    exprs = []
    for a in assets:
        if a in Rwide.columns:
            exprs.append(pl.col(a).cum_sum().alias(f"logp_{a}"))
    return Rwide.with_columns(exprs)


def compute_halfspread_threshold(Rwide: pl.DataFrame, assets: List[str], pctl: float) -> float:
    hs_cols = [f"hs_{a}" for a in assets if f"hs_{a}" in Rwide.columns]
    if not hs_cols:
        return float("inf")
    vals = Rwide.select([pl.col(c) for c in hs_cols]).to_numpy().reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("inf")
    # FIX: abs in case upstream data had sign issues; safe even if already positive
    vals = np.abs(vals)
    return float(np.quantile(vals, pctl))


def build_pairs(assets: List[str], same_group_only: Optional[bool] = None) -> List[Tuple[str, str]]:
    if same_group_only is None:
        same_group_only = PAIR_FILTER_SAME_GROUP
    pairs: List[Tuple[str, str]] = []
    n = len(assets)
    for i in range(n):
        for j in range(i + 1, n):
            ax, ay = assets[i], assets[j]
            if same_group_only and asset_group(ax) != asset_group(ay):
                continue
            pairs.append((ax, ay))
    return pairs


def pairs_to_df(pairs: List[Tuple[str, str]]) -> pl.DataFrame:
    return pl.DataFrame({"asset_x": [x for x, _ in pairs], "asset_y": [y for _, y in pairs]})


def filter_pairs_df(df: pl.DataFrame, pairs_df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return df
    return df.join(pairs_df, on=["asset_x", "asset_y"], how="inner")


def slice_by_day_range_with_warmup(Rwide: pl.DataFrame, start_day: int, end_day: int) -> pl.DataFrame:
    warmup_days = int(np.ceil(warmup_bars_required() / BARS_PER_DAY) + 5)
    start_day_warm = start_day - warmup_days
    return Rwide.filter((pl.col("day") >= pl.lit(start_day_warm)) & (pl.col("day") <= pl.lit(end_day)))


# -----------------------------
# breakdown stats
# -----------------------------
def pair_breakdown_stats(Rwide: pl.DataFrame, ax: str, ay: str) -> Dict[str, float]:
    df = (
        Rwide.select([
            "is_stress",
            pl.col(ax).alias("rx"),
            pl.col(ay).alias("ry"),
        ])
        .with_columns(
            pl.rolling_corr(pl.col("rx"), pl.col("ry"), window_size=WIN_CORR).alias("corr")
        )
    )

    corr_mu_raw = pl.col("corr").rolling_mean(WIN_CORR_STAT)
    corr_sig_raw = pl.col("corr").rolling_std(WIN_CORR_STAT)

    df = (
        df.with_columns([
            corr_mu_raw.alias("corr_mu"),
            corr_sig_raw.alias("corr_sig"),
            pl.when(corr_sig_raw > pl.lit(EPS_STD))
              .then((pl.col("corr") - corr_mu_raw) / corr_sig_raw)
              .otherwise(None)
              .alias("corr_z"),
        ])
        .select(["corr", "corr_z", "is_stress"])
        .drop_nulls()
    )

    df = _finite_filters(df, ["corr", "corr_z"])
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
    is_stress = df["is_stress"].to_numpy().astype(bool)

    breakdown = corr_z <= -Z_BREAK
    breakdown_rate = float(breakdown.mean())
    breakdown_rate_stress = float(breakdown[is_stress].mean()) if is_stress.any() else np.nan
    breakdown_rate_calm = float(breakdown[~is_stress].mean()) if (~is_stress).any() else np.nan
    breakdown_events = int(np.sum(breakdown[1:] & ~breakdown[:-1]))

    return {
        "corr_mean": float(np.nanmean(corr)),
        "breakdown_rate": breakdown_rate,
        "breakdown_rate_stress": breakdown_rate_stress,
        "breakdown_rate_calm": breakdown_rate_calm,
        "breakdown_events": breakdown_events,
    }


# -----------------------------
# trading + diagnostics
# -----------------------------
@dataclass
class TradeStats:
    pnl_total: float
    pnl_gross: float
    cost_total: float
    pnl_stress: float
    pnl_calm: float

    n_trades: int
    hit_rate: float
    avg_trade_pnl: float
    med_trade_pnl: float
    avg_duration: float
    med_duration: float
    cost_share: float

    mean_bar_pnl: float
    std_bar_pnl: float
    sharpe_proxy: float
    exposure: float
    n_bars: int


def pair_backtest(
    Rwide: pl.DataFrame,
    ax: str,
    ay: str,
    *,
    win_beta: int = WIN_BETA,
    win_z: int = WIN_Z,
    z_ext: float = Z_EXT,
    z_enter: float = Z_ENTER,
    z_exit: float = Z_EXIT,
    max_hold: int = MAX_HOLD_BARS,
    cooldown_bars: int = COOLDOWN_BARS,
    spread_mult: float = SPREAD_MULT,
    halfspread_thr: float = float("inf"),
) -> TradeStats:
    # Signal series x/y
    if USE_LOGPRICE_SPREAD:
        x = pl.col(f"logp_{ax}")
        y = pl.col(f"logp_{ay}")
    else:
        x = pl.col(ax)
        y = pl.col(ay)

    beta_expr = _rolling_beta(x, y, win_beta)
    spread_expr = (x - beta_expr * y).alias("spread")

    # FIX: force hsx/hsy non-negative before any filtering / cost computations
    df = (
        Rwide.select([
            "is_stress",
            pl.col(ax).alias("rx"),
            pl.col(ay).alias("ry"),
            pl.col(f"hs_{ax}").abs().alias("hsx"),
            pl.col(f"hs_{ay}").abs().alias("hsy"),
            beta_expr.alias("beta"),
            spread_expr,
            pl.rolling_corr(pl.col(ax), pl.col(ay), window_size=WIN_CORR).alias("corr"),
        ])
        .with_columns(_rolling_z(pl.col("spread"), win_z).alias("z"))
    )

    corr_mu_raw = pl.col("corr").rolling_mean(WIN_CORR_STAT)
    corr_sig_raw = pl.col("corr").rolling_std(WIN_CORR_STAT)

    df = df.with_columns(
        pl.when(corr_sig_raw > pl.lit(EPS_STD))
          .then((pl.col("corr") - corr_mu_raw) / corr_sig_raw)
          .otherwise(None)
          .alias("corr_z")
    )

    df = df.with_columns(pl.col("spread").rolling_std(VOL_WIN).alias("spread_vol"))

    df = df.with_columns(
        pl.when(pl.col("spread_vol") > pl.lit(EPS_STD))
          .then(pl.lit(VOL_TARGET) / pl.col("spread_vol"))
          .otherwise(None)
          .alias("pos_raw")
    )

    df = df.with_columns(
        pl.when(pl.col("pos_raw") > pl.lit(VOL_MAX_LEVERAGE))
          .then(pl.lit(VOL_MAX_LEVERAGE))
          .otherwise(pl.col("pos_raw"))
          .alias("pos_size")
    )

    df = df.select([
        "rx", "ry", "hsx", "hsy", "beta", "z", "corr_z", "is_stress", "pos_size", "spread_vol"
    ]).drop_nulls()

    df = _finite_filters(df, ["rx", "ry", "hsx", "hsy", "beta", "z", "corr_z", "pos_size", "spread_vol"])

    if df.is_empty():
        return TradeStats(
            pnl_total=np.nan, pnl_gross=np.nan, cost_total=np.nan,
            pnl_stress=np.nan, pnl_calm=np.nan,
            n_trades=0, hit_rate=np.nan,
            avg_trade_pnl=np.nan, med_trade_pnl=np.nan,
            avg_duration=np.nan, med_duration=np.nan,
            cost_share=np.nan,
            mean_bar_pnl=np.nan, std_bar_pnl=np.nan, sharpe_proxy=np.nan,
            exposure=np.nan, n_bars=0
        )

    rx = df["rx"].to_numpy()
    ry = df["ry"].to_numpy()
    hsx = df["hsx"].to_numpy()
    hsy = df["hsy"].to_numpy()
    beta = df["beta"].to_numpy()
    z = df["z"].to_numpy()
    corr_z = df["corr_z"].to_numpy()
    is_stress = df["is_stress"].to_numpy().astype(bool)
    pos_size = df["pos_size"].to_numpy()
    spread_vol = df["spread_vol"].to_numpy()

    if USE_SPREADVOL_FILTER:
        sv_thr = float(np.quantile(spread_vol, SPREADVOL_MAX_PCTL))
    else:
        sv_thr = float("inf")

    def regime_ok(i: int) -> bool:
        if TRADE_REGIME == "stress":
            return bool(is_stress[i])
        if TRADE_REGIME == "calm":
            return not bool(is_stress[i])
        return True

    def breakdown_ok(i: int) -> bool:
        return corr_z[i] <= -Z_BREAK

    def liquid_ok(i: int) -> bool:
        if not USE_HALFDSPREAD_FILTER:
            return True
        # hsx/hsy already abs'ed; keep conservative
        return (hsx[i] <= halfspread_thr) and (hsy[i] <= halfspread_thr)

    def bar_ok(i: int) -> bool:
        return (spread_vol[i] <= sv_thr) and liquid_ok(i)

    pos = 0.0
    hold = 0
    cooldown = 0
    armed = 0
    armed_age = 0

    pnl_total = 0.0
    pnl_gross = 0.0
    cost_total = 0.0
    pnl_stress_sum = 0.0
    pnl_calm_sum = 0.0

    bar_pnls: List[float] = []
    exposure_bars = 0

    in_trade = False
    trade_pnl = 0.0
    trade_dur = 0
    trade_pnls: List[float] = []
    trade_durs: List[int] = []

    for i in range(1, len(z)):
        # gross pnl
        r_spread = rx[i] - beta[i] * ry[i]
        pnl_bar_gross = pos * r_spread
        pnl_bar = pnl_bar_gross
        pnl_gross += pnl_bar_gross

        if pos != 0.0:
            exposure_bars += 1

        if in_trade:
            trade_pnl += pnl_bar
            trade_dur += 1

        # timers
        if cooldown > 0:
            cooldown -= 1

        if armed != 0:
            armed_age += 1
            if armed_age > ARM_MAX_AGE_BARS:
                armed = 0
                armed_age = 0

        ok_regime = regime_ok(i)

        # exit?
        exit_now = False
        if pos != 0.0:
            hold += 1
            if USE_Z_STOP and abs(z[i]) >= Z_STOP:
                exit_now = True
            elif EXIT_ON_REGIME_FLIP and not ok_regime:
                exit_now = True
            elif abs(z[i]) <= z_exit or hold >= max_hold:
                exit_now = True

        if exit_now:
            trade_size = abs(pos)
            # FIX: costs forced non-negative (hs already abs'ed; abs(beta) for hedge leg)
            cost = spread_mult * trade_size * (hsx[i] + abs(beta[i]) * hsy[i])
            if cost < 0:
                cost = 0.0

            pnl_bar -= cost
            cost_total += cost

            if in_trade:
                trade_pnl -= cost
                trade_pnls.append(trade_pnl)
                trade_durs.append(max(trade_dur, 1))
                in_trade = False
                trade_pnl = 0.0
                trade_dur = 0

            pos = 0.0
            hold = 0
            armed = 0
            armed_age = 0
            cooldown = cooldown_bars

        # entry? (only if flat)
        enter_now = False
        enter_dir = 0
        if pos == 0.0 and cooldown == 0 and ok_regime and bar_ok(i):
            if z[i] >= z_ext:
                armed = +1
                armed_age = 0
            elif z[i] <= -z_ext:
                armed = -1
                armed_age = 0

            if armed == +1 and (z[i] <= z_enter) and breakdown_ok(i):
                enter_now = True
                enter_dir = -1
            elif armed == -1 and (z[i] >= -z_enter) and breakdown_ok(i):
                enter_now = True
                enter_dir = +1

        if enter_now:
            size = float(pos_size[i] if USE_VOL_SCALING else 1.0)
            pos = float(enter_dir) * size
            hold = 0

            trade_size = abs(pos)
            cost = spread_mult * trade_size * (hsx[i] + abs(beta[i]) * hsy[i])
            if cost < 0:
                cost = 0.0

            pnl_bar -= cost
            cost_total += cost

            in_trade = True
            trade_pnl = -cost
            trade_dur = 0

            cooldown = cooldown_bars

        pnl_total += pnl_bar
        if is_stress[i]:
            pnl_stress_sum += pnl_bar
        else:
            pnl_calm_sum += pnl_bar

        bar_pnls.append(pnl_bar)

    if in_trade:
        trade_pnls.append(trade_pnl)
        trade_durs.append(max(trade_dur, 1))

    n_trades = len(trade_pnls)
    if n_trades > 0:
        hit_rate = float(np.mean(np.array(trade_pnls) > 0.0))
        avg_trade_pnl = float(np.mean(trade_pnls))
        med_trade_pnl = float(np.median(trade_pnls))
        avg_dur = float(np.mean(trade_durs))
        med_dur = float(np.median(trade_durs))
    else:
        hit_rate = np.nan
        avg_trade_pnl = np.nan
        med_trade_pnl = np.nan
        avg_dur = np.nan
        med_dur = np.nan

    denom = abs(pnl_gross) + cost_total
    cost_share = float(cost_total / denom) if denom > 0 else np.nan

    if len(bar_pnls) > 1:
        mean_bar = float(np.mean(bar_pnls))
        std_bar = float(np.std(bar_pnls, ddof=1))
        sharpe_proxy = float((mean_bar / std_bar) * SHARPE_ANNUAL_FACTOR) if std_bar > 0 else np.nan
    else:
        mean_bar = np.nan
        std_bar = np.nan
        sharpe_proxy = np.nan

    exposure = float(exposure_bars / max(len(bar_pnls), 1))

    return TradeStats(
        pnl_total=float(pnl_total),
        pnl_gross=float(pnl_gross),
        cost_total=float(cost_total),
        pnl_stress=float(pnl_stress_sum),
        pnl_calm=float(pnl_calm_sum),
        n_trades=int(n_trades),
        hit_rate=float(hit_rate) if np.isfinite(hit_rate) else np.nan,
        avg_trade_pnl=float(avg_trade_pnl) if np.isfinite(avg_trade_pnl) else np.nan,
        med_trade_pnl=float(med_trade_pnl) if np.isfinite(med_trade_pnl) else np.nan,
        avg_duration=float(avg_dur) if np.isfinite(avg_dur) else np.nan,
        med_duration=float(med_dur) if np.isfinite(med_dur) else np.nan,
        cost_share=float(cost_share) if np.isfinite(cost_share) else np.nan,
        mean_bar_pnl=float(mean_bar) if np.isfinite(mean_bar) else np.nan,
        std_bar_pnl=float(std_bar) if np.isfinite(std_bar) else np.nan,
        sharpe_proxy=float(sharpe_proxy) if np.isfinite(sharpe_proxy) else np.nan,
        exposure=float(exposure) if np.isfinite(exposure) else np.nan,
        n_bars=int(len(bar_pnls)),
    )


# -----------------------------
# reporting DF per pair
# -----------------------------
def compute_pair_perf_df(
    Rwide: pl.DataFrame,
    pairs: List[Tuple[str, str]],
    *,
    halfspread_thr: float,
    params: Optional[Dict[str, Any]] = None,
    include_breakdown: bool = True,
) -> pl.DataFrame:
    rows: List[Dict[str, Any]] = []
    p = params or {}

    for ax, ay in pairs:
        try:
            perf = pair_backtest(
                Rwide, ax, ay,
                win_beta=int(p.get("WIN_BETA", WIN_BETA)),
                win_z=int(p.get("WIN_Z", WIN_Z)),
                z_ext=float(p.get("Z_EXT", Z_EXT)),
                z_enter=float(p.get("Z_ENTER", Z_ENTER)),
                z_exit=float(p.get("Z_EXIT", Z_EXIT)),
                max_hold=int(p.get("MAX_HOLD_BARS", MAX_HOLD_BARS)),
                cooldown_bars=int(p.get("COOLDOWN_BARS", COOLDOWN_BARS)),
                spread_mult=float(p.get("SPREAD_MULT", SPREAD_MULT)),
                halfspread_thr=halfspread_thr,
            )
            row: Dict[str, Any] = {
                "asset_x": ax,
                "asset_y": ay,
                "group": asset_group(ax),

                "pnl_total": perf.pnl_total,
                "pnl_gross": perf.pnl_gross,
                "cost_total": perf.cost_total,
                "cost_share": perf.cost_share,

                "pnl_stress": perf.pnl_stress,
                "pnl_calm": perf.pnl_calm,

                "n_trades": perf.n_trades,
                "hit_rate": perf.hit_rate,
                "avg_duration": perf.avg_duration,
                "med_duration": perf.med_duration,
                "avg_trade_pnl": perf.avg_trade_pnl,
                "med_trade_pnl": perf.med_trade_pnl,

                "mean_bar_pnl": perf.mean_bar_pnl,
                "std_bar_pnl": perf.std_bar_pnl,
                "sharpe_proxy": perf.sharpe_proxy,
                "exposure": perf.exposure,
                "n_bars": perf.n_bars,
            }
            if include_breakdown:
                row.update(pair_breakdown_stats(Rwide, ax, ay))
            rows.append(row)
        except Exception as e:
            rows.append({
                "asset_x": ax, "asset_y": ay,
                "group": asset_group(ax),
                "pnl_total": np.nan,
                "error": repr(e),
            })

    return pl.DataFrame(rows)


# -----------------------------
# plotting
# -----------------------------
def compute_pnl_matrix_from_perf(perf_df: pl.DataFrame, assets: List[str]) -> np.ndarray:
    n = len(assets)
    idx = {a: i for i, a in enumerate(assets)}
    M = np.full((n, n), np.nan, dtype=float)
    if perf_df.is_empty():
        return M
    for r in perf_df.iter_rows(named=True):
        ax = r["asset_x"]
        ay = r["asset_y"]
        if ax in idx and ay in idx:
            M[idx[ay], idx[ax]] = r.get("pnl_total", np.nan)
    return M


def plot_pnl_heatmap(M: np.ndarray, assets: List[str], title: str, filename: str):
    cmap = LinearSegmentedColormap.from_list("balanced_gyr", ["#d7301f", "#ffd92f", "#2ca25f"])
    plt.figure(figsize=(12, 10))
    im = plt.imshow(M, aspect="equal", cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xticks(range(len(assets)), assets, rotation=90, fontsize=7)
    plt.yticks(range(len(assets)), assets, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


def plot_breakdown_heatmap(breakdown_df: pl.DataFrame, assets: List[str], filename: str):
    if breakdown_df.is_empty():
        return
    n = len(assets)
    idx = {a: i for i, a in enumerate(assets)}
    M = np.full((n, n), np.nan, dtype=float)

    for row in breakdown_df.iter_rows(named=True):
        ax, ay = row["asset_x"], row["asset_y"]
        if ax in idx and ay in idx:
            M[idx[ay], idx[ax]] = row["breakdown_rate"]

    plt.figure(figsize=(12, 10))
    im = plt.imshow(M, aspect="equal", cmap="magma")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Breakdown rate (corr_z <= -Z_BREAK)")
    plt.title("Pair correlation breakdown rate")
    plt.xticks(range(n), assets, rotation=90, fontsize=7)
    plt.yticks(range(n), assets, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


def plot_scatter(perf_df: pl.DataFrame, xcol: str, ycol: str, title: str, filename: str):
    if perf_df.is_empty() or xcol not in perf_df.columns or ycol not in perf_df.columns:
        return
    x = perf_df[xcol].to_numpy()
    y = perf_df[ycol].to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() == 0:
        return

    plt.figure(figsize=(6.5, 5))
    plt.scatter(x[mask], y[mask], s=20, alpha=0.7)
    plt.axhline(0.0, linewidth=0.8)
    plt.title(title)
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.tight_layout()
    plt.savefig(OUTDIR / filename, dpi=200)
    plt.close()


# -----------------------------
# sweep + best param selection
# -----------------------------
def compute_sweep_df(
    Rwide: pl.DataFrame,
    pairs: List[Tuple[str, str]],
    *,
    halfspread_thr: float,
) -> pl.DataFrame:
    rows: List[Dict[str, Any]] = []
    grid = iter_grid(PARAM_GRID)
    print(f"[INFO] Running sweep with {len(grid)} parameter sets")

    for k, params in enumerate(grid, start=1):
        print(f"[INFO] Param set {k}/{len(grid)}: {params}")
        for ax, ay in pairs:
            perf = pair_backtest(
                Rwide, ax, ay,
                win_beta=params["WIN_BETA"],
                win_z=params["WIN_Z"],
                z_ext=params["Z_EXT"],
                z_enter=params["Z_ENTER"],
                z_exit=params["Z_EXIT"],
                max_hold=params["MAX_HOLD_BARS"],
                cooldown_bars=params["COOLDOWN_BARS"],
                spread_mult=params["SPREAD_MULT"],
                halfspread_thr=halfspread_thr,
            )
            b = pair_breakdown_stats(Rwide, ax, ay)
            rows.append({
                "asset_x": ax,
                "asset_y": ay,
                **params,
                **b,
                "pnl_total": perf.pnl_total,
                "sharpe_proxy": perf.sharpe_proxy,
                "n_trades": perf.n_trades,
                "cost_share": perf.cost_share,
            })

    return pl.DataFrame(rows)


def select_best_params(sweep_df: pl.DataFrame, metric: str = "pnl_total") -> Dict[str, Any]:
    if sweep_df.is_empty():
        return {}

    param_cols = list(PARAM_GRID.keys())
    if metric not in sweep_df.columns:
        metric = "pnl_total"

    agg = (
        sweep_df.group_by(param_cols)
                .agg([
                    pl.col(metric).mean().alias("mean_metric"),
                    pl.col("n_trades").mean().alias("mean_trades"),
                    pl.col("cost_share").mean().alias("mean_cost_share"),
                    pl.len().alias("n_rows"),
                ])
                .sort("mean_metric", descending=True)
                .head(1)
    )
    if agg.is_empty():
        return {}

    best = agg.to_dicts()[0]
    out = {k: best[k] for k in param_cols}
    out["_selected_metric"] = metric
    out["_mean_metric"] = best["mean_metric"]
    out["_mean_trades"] = best["mean_trades"]
    out["_mean_cost_share"] = best["mean_cost_share"]
    return out


# -----------------------------
# main
# -----------------------------
if __name__ == "__main__":
    # 1) reorder assets for block-diagonal readability
    ASSETS_ORDERED = reorder_assets_by_group(ASSETS)

    # 2) load wide table
    Rwide = build_wide_table(ASSETS_ORDERED)

    # 3) stress labels
    Rwide, daily, rv_threshold = add_stress_labels(Rwide, ASSETS_ORDERED)
    daily.write_parquet(OUTDIR / "daily_rv.parquet")
    print(f"[INFO] Stress RV threshold (q={STRESS_Q:.2f}): {rv_threshold:.6f}")
    if USE_INTRADAY_STRESS:
        print("[INFO] Using intraday rolling stress label.")

    # 4) pseudo log prices for price-level spread signal
    if USE_LOGPRICE_SPREAD:
        Rwide = add_logprices(Rwide, ASSETS_ORDERED)
        print("[INFO] Added pseudo log-price columns for price-level spread signal.")

    # 5) halfspread threshold for liquidity filter (full sample)
    if USE_HALFDSPREAD_FILTER:
        hs_thr_full = compute_halfspread_threshold(Rwide, ASSETS_ORDERED, HALFSPREAD_MAX_PCTL)
        print(f"[INFO] Halfspread filter threshold FULL (pctl={HALFSPREAD_MAX_PCTL:.3f}): {hs_thr_full:.6e}")
    else:
        hs_thr_full = float("inf")

    # 6) pairs
    pairs_all = build_pairs(ASSETS_ORDERED, same_group_only=False)
    pairs_filtered = build_pairs(ASSETS_ORDERED, same_group_only=True)
    pairs_df = pairs_to_df(pairs_filtered)
    base_pairs = pairs_filtered if PAIR_FILTER_SAME_GROUP else pairs_all

    # 7) breakdown stats (cached)
    breakdown_csv = OUTDIR / "pair_breakdown_stats.csv"
    if RUN_BREAKDOWN:
        if breakdown_csv.exists():
            breakdown_df = pl.read_csv(breakdown_csv)
            if PAIR_FILTER_SAME_GROUP:
                breakdown_df = filter_pairs_df(breakdown_df, pairs_df)
            print(f"[INFO] Loaded breakdown stats from {breakdown_csv}")
        else:
            breakdown_rows = []
            for ax, ay in base_pairs:
                breakdown_rows.append({"asset_x": ax, "asset_y": ay, **pair_breakdown_stats(Rwide, ax, ay)})
            breakdown_df = pl.DataFrame(breakdown_rows)
            breakdown_df.write_csv(breakdown_csv)
            print(f"[INFO] Wrote breakdown stats to {breakdown_csv}")
    else:
        breakdown_df = pl.DataFrame()

    # 8) full-sample per-pair performance table (uses full-sample halfspread threshold)
    perf_full = compute_pair_perf_df(Rwide, base_pairs, halfspread_thr=hs_thr_full, params=None, include_breakdown=True)
    perf_full.write_csv(OUTDIR / "pair_perf_fullsample.csv")
    print(f"[INFO] Wrote per-pair performance: {OUTDIR/'pair_perf_fullsample.csv'}")

    # 9) heatmaps (full sample)
    if RUN_HEATMAP_ALL:
        perf_all = compute_pair_perf_df(Rwide, pairs_all, halfspread_thr=hs_thr_full, params=None, include_breakdown=False)
        M_all = compute_pnl_matrix_from_perf(perf_all, ASSETS_ORDERED)
        plot_pnl_heatmap(
            M_all,
            ASSETS_ORDERED,
            f"Pair strategy total PnL heatmap (ALL, SPREAD_MULT={SPREAD_MULT})",
            f"pair_pnl_heatmap_all_spreadmult_{SPREAD_MULT}.png",
        )

    if RUN_HEATMAP_FILTERED and PAIR_FILTER_SAME_GROUP:
        perf_filt = compute_pair_perf_df(Rwide, pairs_filtered, halfspread_thr=hs_thr_full, params=None, include_breakdown=False)
        M_filt = compute_pnl_matrix_from_perf(perf_filt, ASSETS_ORDERED)
        plot_pnl_heatmap(
            M_filt,
            ASSETS_ORDERED,
            f"Pair strategy total PnL heatmap (FILTERED, SPREAD_MULT={SPREAD_MULT})",
            f"pair_pnl_heatmap_filtered_spreadmult_{SPREAD_MULT}.png",
        )

    # 10) visuals (full sample)
    if RUN_VISUALS:
        if not breakdown_df.is_empty():
            plot_breakdown_heatmap(breakdown_df, ASSETS_ORDERED, "pair_breakdown_rate_heatmap.png")
        plot_scatter(perf_full, "breakdown_rate", "pnl_total",
                     "Breakdown rate vs PnL (full sample)", "scatter_breakdown_vs_pnl_full.png")
        plot_scatter(perf_full, "breakdown_rate", "sharpe_proxy",
                     "Breakdown rate vs Sharpe proxy (full sample)", "scatter_breakdown_vs_sharpe_full.png")

    # 11) sweep (full sample cache) - uses full-sample threshold
    sweep_csv = OUTDIR / "pair_strategy_sweep.csv"
    if RUN_SWEEP:
        if sweep_csv.exists():
            sweep_df = pl.read_csv(sweep_csv)
            if PAIR_FILTER_SAME_GROUP:
                sweep_df = filter_pairs_df(sweep_df, pairs_df)
            print(f"[INFO] Loaded sweep results from {sweep_csv}")
        else:
            sweep_df = compute_sweep_df(Rwide, base_pairs, halfspread_thr=hs_thr_full)
            sweep_df.write_csv(sweep_csv)
            print(f"[INFO] Wrote sweep results to {sweep_csv}")
    else:
        sweep_df = pl.DataFrame()

    # 12) OOS: select params on TRAIN, evaluate on TEST (uses TRAIN-only halfspread threshold)
    best_params: Dict[str, Any] = {}
    hs_thr_train: float = hs_thr_full

    if RUN_OOS:
        split_day = iso_to_xlday(TRAIN_END_DATE)
        R_train = Rwide.filter(pl.col("day") < pl.lit(split_day))
        R_test = Rwide.filter(pl.col("day") >= pl.lit(split_day))
        print(f"[INFO] OOS split at {TRAIN_END_DATE} (xlday={split_day}). "
              f"Train rows={R_train.height}, Test rows={R_test.height}")

        if USE_HALFDSPREAD_FILTER:
            hs_thr_train = compute_halfspread_threshold(R_train, ASSETS_ORDERED, HALFSPREAD_MAX_PCTL)
            print(f"[INFO] Halfspread filter threshold TRAIN (pctl={HALFSPREAD_MAX_PCTL:.3f}): {hs_thr_train:.6e}")
        else:
            hs_thr_train = float("inf")

        sweep_train_csv = OUTDIR / "pair_strategy_sweep_train.csv"
        if RUN_SWEEP:
            if sweep_train_csv.exists():
                sweep_train = pl.read_csv(sweep_train_csv)
                if PAIR_FILTER_SAME_GROUP:
                    sweep_train = filter_pairs_df(sweep_train, pairs_df)
                print(f"[INFO] Loaded TRAIN sweep from {sweep_train_csv}")
            else:
                sweep_train = compute_sweep_df(R_train, base_pairs, halfspread_thr=hs_thr_train)
                sweep_train.write_csv(sweep_train_csv)
                print(f"[INFO] Wrote TRAIN sweep to {sweep_train_csv}")

            best_params = select_best_params(sweep_train, metric="pnl_total")
            print(f"[INFO] Best TRAIN params: {best_params}")

        perf_train = compute_pair_perf_df(R_train, base_pairs, halfspread_thr=hs_thr_train, params=best_params, include_breakdown=True)
        perf_test = compute_pair_perf_df(R_test, base_pairs, halfspread_thr=hs_thr_train, params=best_params, include_breakdown=True)

        perf_train.write_csv(OUTDIR / "pair_perf_train_bestparams.csv")
        perf_test.write_csv(OUTDIR / "pair_perf_test_bestparams.csv")
        print("[INFO] Wrote OOS pair performance CSVs (train/test).")

        if RUN_VISUALS:
            plot_scatter(perf_test, "breakdown_rate", "pnl_total",
                         "Breakdown rate vs PnL (TEST, best train params)", "scatter_breakdown_vs_pnl_test.png")
            plot_scatter(perf_test, "breakdown_rate", "sharpe_proxy",
                         "Breakdown rate vs Sharpe proxy (TEST, best train params)", "scatter_breakdown_vs_sharpe_test.png")

        if RUN_HEATMAP_FILTERED and PAIR_FILTER_SAME_GROUP:
            M_test = compute_pnl_matrix_from_perf(perf_test, ASSETS_ORDERED)
            plot_pnl_heatmap(M_test, ASSETS_ORDERED,
                             "Pair strategy PnL heatmap (TEST, best train params)",
                             "pair_pnl_heatmap_test_bestparams.png")

    # 13) Event study (uses best_params if available, else defaults)
    # Uses TRAIN halfspread threshold when RUN_OOS is enabled (to avoid leakage).
    if RUN_EVENT_STUDY:
        hs_thr_events = hs_thr_train if RUN_OOS else hs_thr_full

        for ev in EVENTS:
            name = ev["name"]
            sday = iso_to_xlday(ev["start"])
            eday = iso_to_xlday(ev["end"])

            R_ev = slice_by_day_range_with_warmup(Rwide, sday, eday)
            perf_ev = compute_pair_perf_df(R_ev, base_pairs, halfspread_thr=hs_thr_events, params=best_params, include_breakdown=True)
            out_csv = OUTDIR / f"pair_perf_event_{name}.csv"
            perf_ev.write_csv(out_csv)
            print(f"[INFO] Wrote event performance: {out_csv}")

            if RUN_VISUALS:
                plot_scatter(perf_ev, "breakdown_rate", "pnl_total",
                             f"Breakdown rate vs PnL ({name})", f"scatter_breakdown_vs_pnl_{name}.png")

    print("[INFO] Done.")