#!/usr/bin/env python3
"""
Deep Feature & Style Research on NSE:PRESTIGE to test whether RSI, MACD, ADX, MFI,
OBV, NR4/NR7, Inside Day, Gap, Intraday Mid-Day entries, and Partial-TP/Trailing
can legitimately lift Win Rate >= 70% in BOTH In-Sample AND Blind Out-of-Sample.

Strict Zero-Lookahead Protocol:
  IS  : < 2025-11-27
  OOS : >= 2025-11-27
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"
COST_PCT = 0.08

VALID_15M_TIMES = {
    "09:15", "09:30", "09:45", "10:00", "10:15", "10:30", "10:45",
    "11:00", "11:15", "11:30", "11:45", "12:00", "12:15", "12:30",
    "12:45", "13:00", "13:15", "13:30", "13:45", "14:00", "14:15",
    "14:30", "14:45", "15:00", "15:15",
}


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_dn = dn.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_up / avg_dn.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ef = close.ewm(span=fast, adjust=False).mean()
    es = close.ewm(span=slow, adjust=False).mean()
    macd = ef - es
    signal = macd.ewm(span=sig, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    up_move = high - high.shift(1)
    dn_move = low.shift(1) - low
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_mfi(high: pd.Series, low: pd.Series, close: pd.Series, vol: pd.Series, period: int = 14) -> pd.Series:
    tp = (high + low + close) / 3.0
    mf = tp * vol
    pos = np.where(tp > tp.shift(1), mf, 0.0)
    neg = np.where(tp < tp.shift(1), mf, 0.0)
    pos_s = pd.Series(pos, index=close.index).rolling(period).sum()
    neg_s = pd.Series(neg, index=close.index).rolling(period).sum()
    mfr = pos_s / neg_s.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + mfr))


def load_15m_clean(symbol: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{symbol}_15m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    df = df[df["hhmm"].isin(VALID_15M_TIMES)].copy().sort_values("dt").reset_index(drop=True)
    counts = df.groupby("date")["hhmm"].transform("count")
    df = df[counts >= 24].copy().reset_index(drop=True)
    return df


def build_rich_dataset() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    # 1. Daily indicators (strictly shifted by +1 day for zero-lookahead!)
    ddf = pd.read_csv(DATA_DIR / "PRESTIGE_day.csv")
    ddf["date"] = ddf["timestamp"].str.slice(0, 10)
    ddf = ddf.sort_values("date").reset_index(drop=True)

    fdf = pd.read_csv(DATA_DIR / "PRESTIGE_FUT_day.csv")
    fdf["date"] = fdf["timestamp"].str.slice(0, 10)
    fdf = fdf.sort_values("date").reset_index(drop=True)
    fdf["fut_oi_chg"] = fdf["oi"].pct_change() * 100.0
    ddf = ddf.merge(fdf[["date", "fut_oi_chg"]], on="date", how="left")

    c, h, l, o, v = ddf["close"], ddf["high"], ddf["low"], ddf["open"], ddf["volume"]
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr14_pct = (atr14 / c) * 100.0
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    bbw20 = (4.0 * std20 / sma20) * 100.0
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    rsi14 = compute_rsi(c, 14)
    macd, macd_sig, macd_hist = compute_macd(c, 12, 26, 9)
    adx14, pdi14, mdi14 = compute_adx(h, l, c, 14)
    mfi14 = compute_mfi(h, l, c, v, 14)
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    obv_z = (obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, np.nan)

    rng = (h - l)
    rng_safe = rng.replace(0, np.nan)
    vr10 = (v / v.rolling(10).mean()) * 100.0
    nr4 = rng == rng.rolling(4).min()
    nr7 = rng == rng.rolling(7).min()
    inside_day = (h < h.shift(1)) & (l > l.shift(1))

    # Daily NIFTY 50 regime
    ndf = pd.read_csv(DATA_DIR / "NIFTY50_day.csv")
    ndf["date"] = ndf["timestamp"].str.slice(0, 10)
    ndf = ndf.sort_values("date").reset_index(drop=True)
    ndf["n_rsi14"] = compute_rsi(ndf["close"], 14)
    ndf["n_z_ema20"] = (ndf["close"] - ndf["close"].ewm(span=20, adjust=False).mean()) / ndf["close"] * 100.0
    ndf["p_n_rsi14"] = ndf["n_rsi14"].shift(1)
    ndf["p_n_z20"] = ndf["n_z_ema20"].shift(1)

    daily = pd.DataFrame({
        "date": ddf["date"],
        "prev_close": prev_c,
        "prev_high": h.shift(1),
        "prev_low": l.shift(1),
        "p_atr_pct": atr14_pct.shift(1),
        "p_bbw": bbw20.shift(1),
        "p_vr10": vr10.shift(1),
        "p_lw": ((np.minimum(o, c) - l) / rng_safe).shift(1),
        "p_uw": ((h - np.maximum(o, c)) / rng_safe).shift(1),
        "p_body": ((c - o) / rng_safe).shift(1),
        "p_rsi14": rsi14.shift(1),
        "p_rsi_slope3": (rsi14 - rsi14.shift(3)).shift(1),
        "p_macd": (macd / c * 100.0).shift(1),
        "p_macd_hist": (macd_hist / c * 100.0).shift(1),
        "p_macd_hist_rising": (macd_hist > macd_hist.shift(1)).shift(1),
        "p_macd_above_sig": (macd > macd_sig).shift(1),
        "p_adx14": adx14.shift(1),
        "p_di_diff": (pdi14 - mdi14).shift(1),
        "p_mfi14": mfi14.shift(1),
        "p_obv_z": obv_z.shift(1),
        "p_ema9_gt_20": (ema9 > ema20).shift(1),
        "p_c_gt_ema20": (c > ema20).shift(1),
        "p_c_gt_ema50": (c > ema50).shift(1),
        "p_z_ema20": ((c - ema20) / atr14.replace(0, np.nan)).shift(1),
        "p_nr4": nr4.shift(1),
        "p_nr7": nr7.shift(1),
        "p_inside": inside_day.shift(1),
        "p_ret1": (c.pct_change(1) * 100.0).shift(1),
        "p_ret3": (c.pct_change(3) * 100.0).shift(1),
        "p_ret5": (c.pct_change(5) * 100.0).shift(1),
        "p_h20_rat": (c / h.rolling(20).max()).shift(1),
        "p_l20_rat": (c / l.rolling(20).min()).shift(1),
        "p_fut_oi_chg": ddf["fut_oi_chg"].shift(1),
        "dow": pd.to_datetime(ddf["date"]).dt.dayofweek,
    }).merge(ndf[["date", "p_n_rsi14", "p_n_z20"]], on="date", how="left")

    # 2. Continuous 15m technicals (RSI14, MACD, EMA9/20 across sessions — zero intraday leakage!)
    p15 = load_15m_clean("PRESTIGE")
    p15["rsi14_15m"] = compute_rsi(p15["close"], 14)
    m15, ms15, mh15 = compute_macd(p15["close"], 12, 26, 9)
    p15["macd_15m"] = m15 / p15["close"] * 100.0
    p15["macd_hist_15m"] = mh15 / p15["close"] * 100.0
    p15["ema9_15m"] = p15["close"].ewm(span=9, adjust=False).mean()
    p15["ema20_15m"] = p15["close"].ewm(span=20, adjust=False).mean()

    tp = (p15["high"] + p15["low"] + p15["close"]) / 3.0
    p15["tp_vol"] = tp * p15["volume"]
    p15["cum_tp_vol"] = p15.groupby("date")["tp_vol"].cumsum()
    p15["cum_vol"] = p15.groupby("date")["volume"].cumsum()
    p15["vwap"] = np.where(p15["cum_vol"] > 0, p15["cum_tp_vol"] / p15["cum_vol"], p15["close"])

    n15 = load_15m_clean("NIFTY50")
    n15["rsi14_15m"] = compute_rsi(n15["close"], 14)
    _, _, nmh15 = compute_macd(n15["close"], 12, 26, 9)
    n15["macd_hist_15m"] = nmh15 / n15["close"] * 100.0
    n_days = {d: g.set_index("hhmm") for d, g in n15.groupby("date")}

    peer_maps = {}
    for sym in ["LODHA", "GODREJPROP", "OBEROIRLTY"]:
        pf = load_15m_clean(sym)
        peer_maps[sym] = {d: g.set_index("hhmm") for d, g in pf.groupby("date")}

    b0_vols = p15[p15["hhmm"] == "09:15"][["date", "volume"]].set_index("date")["volume"].sort_index()
    b0_med20 = b0_vols.rolling(20, min_periods=10).median().shift(1).to_dict()

    p_days = {d: g.reset_index(drop=True) for d, g in p15.groupby("date")}
    dmap = daily.set_index("date").to_dict(orient="index")

    def bar_ret(mapper, d, hhmm):
        if d not in mapper or hhmm not in mapper[d].index or "09:15" not in mapper[d].index:
            return np.nan
        o0 = float(mapper[d].loc["09:15", "open"])
        ct = float(mapper[d].loc[hhmm, "close"])
        return (ct - o0) / o0 * 100.0 if o0 > 0 else np.nan

    rows = []
    for d in sorted(p_days.keys()):
        if d not in dmap or d not in n_days:
            continue
        dm = dmap[d]
        if pd.isna(dm["p_atr_pct"]) or pd.isna(dm["p_bbw"]) or pd.isna(dm["p_adx14"]):
            continue
        df = p_days[d]
        if df.iloc[0]["hhmm"] != "09:15" or df.iloc[1]["hhmm"] != "09:30":
            continue

        b0, b1 = df.iloc[0], df.iloc[1]
        b3 = df.iloc[3] if len(df) > 3 else b1   # 10:00-10:15
        gap_pct = (b0["open"] - dm["prev_close"]) / dm["prev_close"] * 100.0
        b0_pos = (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6)
        b0_ret = (b0["close"] - b0["open"]) / b0["open"] * 100.0
        med0 = b0_med20.get(d, np.nan)
        b0_vp = (b0["volume"] / med0 * 100.0) if (med0 and not pd.isna(med0) and med0 > 0) else np.nan
        b0_vwap_d = (b0["close"] - b0["vwap"]) / b0["vwap"] * 100.0

        b01_hi, b01_lo = max(b0["high"], b1["high"]), min(b0["low"], b1["low"])
        b01_pos = (b1["close"] - b01_lo) / max(b01_hi - b01_lo, 1e-6)
        b01_ret = (b1["close"] - b0["open"]) / b0["open"] * 100.0
        b1_vwap_d = (b1["close"] - b1["vwap"]) / b1["vwap"] * 100.0
        vol_ratio_b1_b0 = (b1["volume"] / b0["volume"]) if b0["volume"] > 0 else np.nan

        n_b0 = bar_ret(n_days, d, "09:15")
        n_b01 = bar_ret(n_days, d, "09:30")
        pr0 = [bar_ret(pm, d, "09:15") for pm in peer_maps.values()]
        peer_b0 = float(np.nanmean(pr0)) if any(not pd.isna(x) for x in pr0) else np.nan

        eod_c = float(df.iloc[-1]["close"])
        row = dict(dm)
        row.update({
            "date": d,
            "is_oos": d >= OOS_CUTOFF,
            "gap_pct": gap_pct,
            "b0_pos": b0_pos,
            "b0_ret": b0_ret,
            "b0_vp": b0_vp,
            "b0_vwap_d": b0_vwap_d,
            "b0_rsi15": float(b0["rsi14_15m"]),
            "b0_mh15": float(b0["macd_hist_15m"]),
            "b0_gt_ema20_15m": float(b0["close"]) > float(b0["ema20_15m"]),
            "b01_pos": b01_pos,
            "b01_ret": b01_ret,
            "b1_vwap_d": b1_vwap_d,
            "b1_rsi15": float(b1["rsi14_15m"]),
            "b1_mh15": float(b1["macd_hist_15m"]),
            "b1_mh15_rising": float(b1["macd_hist_15m"]) > float(b0["macd_hist_15m"]),
            "vol_b1_b0": vol_ratio_b1_b0,
            "n_b0_ret": n_b0,
            "n_b01_ret": n_b01,
            "n_b0_rsi15": float(n_days[d].loc["09:15", "rsi14_15m"]) if "09:15" in n_days[d].index else np.nan,
            "n_b0_mh15": float(n_days[d].loc["09:15", "macd_hist_15m"]) if "09:15" in n_days[d].index else np.nan,
            "peer_b0_ret": peer_b0,
            "rel_peers_0": b0_ret - peer_b0 if not pd.isna(peer_b0) else np.nan,
            "ret_0915_eod": (eod_c - float(b0["open"])) / float(b0["open"]) * 100.0,
            "ret_0930_eod": (eod_c - float(b1["open"])) / float(b1["open"]) * 100.0,
        })
        rows.append(row)

    return pd.DataFrame(rows), p_days


def sim(
    dates: List[str],
    p_days: Dict[str, pd.DataFrame],
    smap: Dict[str, dict],
    direction: str,
    entry_bar: int,
    sl_mult: float = 0.75,
    tp_pct: Optional[float] = None,
    be_trigger_pct: Optional[float] = None,  # Move SL to entry after +X% favorable!
    partial_tp: Optional[Tuple[float, float]] = None,  # (tp1_pct, weight_tp1) rest to EOD/SL
    exit_hhmm: str = "15:15",
    cost_pct: float = COST_PCT,
) -> pd.DataFrame:
    rows = []
    for d in dates:
        df, sm = p_days.get(d), smap.get(d)
        if df is None or sm is None or entry_bar >= len(df):
            continue
        entry = float(df.iloc[entry_bar]["open"])
        atr_pct = float(sm["p_atr_pct"])
        if direction == "LONG":
            sl_px = entry * (1.0 - sl_mult * atr_pct / 100.0)
            tp_px = entry * (1.0 + tp_pct / 100.0) if tp_pct else 1e9
        else:
            sl_px = entry * (1.0 + sl_mult * atr_pct / 100.0)
            tp_px = entry * (1.0 - tp_pct / 100.0) if tp_pct else -1e9

        booked_partial = False
        ex_px = None
        for idx in range(entry_bar, len(df)):
            bar = df.iloc[idx]
            hi, lo, cl, hhmm = float(bar["high"]), float(bar["low"]), float(bar["close"]), str(bar["hhmm"])
            if direction == "LONG":
                if lo <= sl_px:
                    ex_px = sl_px; break
                if partial_tp and not booked_partial and hi >= entry * (1.0 + partial_tp[0] / 100.0):
                    booked_partial = True
                    sl_px = max(sl_px, entry * 1.0005)  # lock BE
                if be_trigger_pct and hi >= entry * (1.0 + be_trigger_pct / 100.0):
                    sl_px = max(sl_px, entry * 1.0005)
                if hi >= tp_px:
                    ex_px = tp_px; break
            else:
                if hi >= sl_px:
                    ex_px = sl_px; break
                if partial_tp and not booked_partial and lo <= entry * (1.0 - partial_tp[0] / 100.0):
                    booked_partial = True
                    sl_px = min(sl_px, entry * 0.9995)
                if be_trigger_pct and lo <= entry * (1.0 - be_trigger_pct / 100.0):
                    sl_px = min(sl_px, entry * 0.9995)
                if lo <= tp_px:
                    ex_px = tp_px; break
            if hhmm >= exit_hhmm:
                ex_px = cl; break

        if ex_px is None:
            ex_px = float(df.iloc[-1]["close"])

        raw_runner = ((ex_px - entry) / entry * 100.0) if direction == "LONG" else ((entry - ex_px) / entry * 100.0)
        if partial_tp and booked_partial:
            w1 = partial_tp[1]
            raw = w1 * partial_tp[0] + (1.0 - w1) * raw_runner
        else:
            raw = raw_runner
        rows.append({"date": d, "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - cost_pct})
    return pd.DataFrame(rows)


def stats(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "exp": 0.0}
    v = df["net_pnl"].values
    w, l = v[v > 0], v[v <= 0]
    gp, gl = float(w.sum()) if len(w) else 0.0, float(np.abs(l.sum())) if len(l) else 0.0
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    return {"n": len(v), "wr": len(w) / len(v) * 100.0, "pf": pf, "net": float(v.sum()), "exp": float(v.mean())}


def show(label: str, df: pd.DataFrame):
    sa = stats(df)
    si = stats(df[~df["is_oos"]])
    so = stats(df[df["is_oos"]])
    print(
        f"  {label:<54} | ALL[n={sa['n']:3d} WR={sa['wr']:5.1f}% PF={sa['pf']:4.2f} Net={sa['net']:+5.1f}% Exp={sa['exp']:+5.2f}%]"
        f" | IS[n={si['n']:2d} WR={si['wr']:5.1f}% PF={si['pf']:4.2f}] | OOS[n={so['n']:2d} WR={so['wr']:5.1f}% PF={so['pf']:4.2f} Net={so['net']:+5.1f}%]"
    )


def analyze_pre_move_anatomy(sess: pd.DataFrame):
    print("\n=== 1. RSI / MACD / ADX / MFI / OBV / SQUEEZE BEFORE SIGNIFICANT MOVES ===")
    cols = [
        "p_rsi14", "p_rsi_slope3", "p_macd_hist", "p_adx14", "p_di_diff",
        "p_mfi14", "p_obv_z", "p_vr10", "p_bbw", "b0_rsi15", "b0_mh15",
        "b0_vp", "b0_pos", "vol_b1_b0", "p_nr7", "p_inside"
    ]
    for lbl, cond in [
        ("BIG UP  (>=+2.5%)", sess["ret_0915_eod"] >= 2.5),
        ("BIG DN  (<=-2.5%)", sess["ret_0915_eod"] <= -2.5),
        ("FLAT    (|ret|<1%)", sess["ret_0915_eod"].abs() < 1.0),
    ]:
        g = sess[cond]
        print(f"\n  {lbl} (n={len(g)}):")
        print(
            f"    Daily: RSI14={g['p_rsi14'].mean():.1f} RSI_slp3={g['p_rsi_slope3'].mean():+.1f} "
            f"MACD_h={g['p_macd_hist'].mean():+.3f} ADX={g['p_adx14'].mean():.1f} DI_diff={g['p_di_diff'].mean():+.1f} "
            f"MFI={g['p_mfi14'].mean():.1f} OBV_z={g['p_obv_z'].mean():+.2f}"
        )
        print(
            f"    Squeeze/15m: NR7={g['p_nr7'].mean()*100:.1f}% Inside={g['p_inside'].mean()*100:.1f}% "
            f"0915_RSI15={g['b0_rsi15'].mean():.1f} 0915_MACDh={g['b0_mh15'].mean():+.3f} vol_b1/b0={g['vol_b1_b0'].mean():.2f}"
        )


def test_upgrades_and_partials(sess: pd.DataFrame, p_days: Dict[str, pd.DataFrame]):
    print("\n=== 2. CAN FIXED TP / PARTIAL-BOOK / INDICATOR FILTERS PUSH WR >= 70%? ===")
    smap = sess.set_index("date").to_dict(orient="index")

    print("\n--- A. Trade Management (TP / Partial Book + Breakeven) on L1, L2, S1, S2 ---")
    l1_dates = sess.loc[(sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35), "date"].tolist()
    show("L1 Base (SL0.75ATR, EOD)", sim(l1_dates, p_days, smap, "LONG", 2, 0.75))
    show("L1 TP=1.5% (SL0.75ATR)", sim(l1_dates, p_days, smap, "LONG", 2, 0.75, tp_pct=1.5))
    show("L1 TP=1.2% (SL0.75ATR)", sim(l1_dates, p_days, smap, "LONG", 2, 0.75, tp_pct=1.2))
    show("L1 Book 50% @ +1.2%, BE SL, Rest EOD", sim(l1_dates, p_days, smap, "LONG", 2, 0.75, partial_tp=(1.2, 0.5)))
    show("L1 Book 50% @ +1.0%, BE SL, TP2.5%", sim(l1_dates, p_days, smap, "LONG", 2, 0.75, tp_pct=2.5, partial_tp=(1.0, 0.5)))

    l2_dates = sess.loc[(sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35), "date"].tolist()
    show("L2 Base (TP=2.0%, SL0.75ATR)", sim(l2_dates, p_days, smap, "LONG", 1, 0.75, tp_pct=2.0))
    show("L2 TP=1.5% (SL0.75ATR)", sim(l2_dates, p_days, smap, "LONG", 1, 0.75, tp_pct=1.5))
    show("L2 Book 50% @ +1.0%, BE SL, TP2.5%", sim(l2_dates, p_days, smap, "LONG", 1, 0.75, tp_pct=2.5, partial_tp=(1.0, 0.5)))

    s1_dates = sess.loc[sess["p_bbw"] < 9.0, "date"].tolist()
    show("S1 Base (TP=1.5%, SL0.75ATR)", sim(s1_dates, p_days, smap, "SHORT", 0, 0.75, tp_pct=1.5))
    show("S1 TP=1.0% (SL0.75ATR)", sim(s1_dates, p_days, smap, "SHORT", 0, 0.75, tp_pct=1.0))
    show("S1 Book 50% @ +1.0%, BE SL, TP2.0%", sim(s1_dates, p_days, smap, "SHORT", 0, 0.75, tp_pct=2.0, partial_tp=(1.0, 0.5)))

    s2_dates = sess.loc[(sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0.0), "date"].tolist()
    show("S2 Base (TP=2.0%, SL0.75ATR)", sim(s2_dates, p_days, smap, "SHORT", 1, 0.75, tp_pct=2.0))
    show("S2 TP=1.2% (SL0.75ATR)", sim(s2_dates, p_days, smap, "SHORT", 1, 0.75, tp_pct=1.2))
    show("S2 Book 50% @ +1.0%, BE SL, TP2.0%", sim(s2_dates, p_days, smap, "SHORT", 1, 0.75, tp_pct=2.0, partial_tp=(1.0, 0.5)))

    print("\n--- B. Single Indicator Overlays on L1 & L2 & S2 (Testing RSI/MACD/ADX/MFI/OBV/15m) ---")
    overlays_ce = [
        ("L1 + p_rsi14 < 60", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["p_rsi14"] < 60)),
        ("L1 + p_rsi14 in [40,65]", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["p_rsi14"].between(40, 65))),
        ("L1 + p_macd_hist_rising", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["p_macd_hist_rising"] == True)),
        ("L1 + b1_mh15 > b0_mh15", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["b1_mh15_rising"] == True)),
        ("L1 + p_obv_z > 0", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["p_obv_z"] > 0)),
        ("L1 + p_c_gt_ema50", (sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35) & (sess["p_c_gt_ema50"] == True)),
        ("L2 + p_rsi14 < 60", (sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35) & (sess["p_rsi14"] < 60)),
        ("L2 + p_obv_z > 0", (sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35) & (sess["p_obv_z"] > 0)),
        ("L2 + b0_rsi15 < 55", (sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35) & (sess["b0_rsi15"] < 55)),
        ("L2 + p_mfi14 < 65", (sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35) & (sess["p_mfi14"] < 65)),
    ]
    for lbl, cond in overlays_ce:
        eb = 2 if lbl.startswith("L1") else 1
        tp = None if lbl.startswith("L1") else 2.0
        show(lbl, sim(sess.loc[cond.fillna(False), "date"].tolist(), p_days, smap, "LONG", eb, 0.75, tp_pct=tp))

    overlays_pe = [
        ("S2 + b0_pos>=0.75 & n_b0<0", (sess["b0_pos"] >= 0.75) & (sess["n_b0_ret"] < 0)),
        ("S2 + p_rsi14 > 55", (sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0) & (sess["p_rsi14"] > 55)),
        ("S2 + b0_mh15 < 0", (sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0) & (sess["b0_mh15"] < 0)),
        ("S2 + p_adx14 < 25", (sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0) & (sess["p_adx14"] < 25)),
        ("S2 + p_vr10 <= 90", (sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0) & (sess["p_vr10"] <= 90)),
    ]
    for lbl, cond in overlays_pe:
        show(lbl, sim(sess.loc[cond.fillna(False), "date"].tolist(), p_days, smap, "SHORT", 1, 0.75, tp_pct=2.0))


def test_new_styles_and_70wr_miner(sess: pd.DataFrame, p_days: Dict[str, pd.DataFrame]):
    print("\n=== 3. ALTERNATIVE TRADING STYLES (MID-DAY VWAP / MACD-RSI CROSS / NR7 / SQUEEZE) ===")
    smap = sess.set_index("date").to_dict(orient="index")

    # Style A: Mid-day VWAP Reclaim / MACD Hist Flip (bars 4..14 = 10:15..12:45)
    # Enter next bar open after first cross above VWAP with RSI15 in 50..65 & MACD hist > 0
    for direction in ["LONG", "SHORT"]:
        for req_pvr in [False, True]:
            trades = []
            for _, row in sess.iterrows():
                if req_pvr and row["p_vr10"] < 100:
                    continue
                d = row["date"]
                df = p_days[d]
                entered = False
                for idx in range(4, min(16, len(df) - 2)):
                    b_prev, b = df.iloc[idx - 1], df.iloc[idx]
                    if direction == "LONG":
                        cond = (b_prev["close"] <= b_prev["vwap"]) and (b["close"] > b["vwap"]) and (b["macd_hist_15m"] > 0) and (50 <= b["rsi14_15m"] <= 68)
                    else:
                        cond = (b_prev["close"] >= b_prev["vwap"]) and (b["close"] < b["vwap"]) and (b["macd_hist_15m"] < 0) and (32 <= b["rsi14_15m"] <= 50)
                    if cond:
                        res = sim([d], p_days, smap, direction, idx + 1, 0.75, tp_pct=1.8)
                        if len(res):
                            trades.append(res.iloc[0])
                        entered = True
                        break
            tdf = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["date", "is_oos", "net_pnl"])
            show(f"MidDay VWAP+MACD+RSI {direction} (p_vr>=100={req_pvr})", tdf)

    # Style B: Inside Day / NR7 Breakout at 09:30 or 09:45
    show("NR7 + 0915>VWAP -> 09:30 CE (TP2%)", sim(sess.loc[(sess["p_nr7"] == True) & (sess["b0_vwap_d"] > 0), "date"].tolist(), p_days, smap, "LONG", 1, 0.75, tp_pct=2.0))
    show("NR7 + 0915<VWAP -> 09:30 PE (TP2%)", sim(sess.loc[(sess["p_nr7"] == True) & (sess["b0_vwap_d"] < 0), "date"].tolist(), p_days, smap, "SHORT", 1, 0.75, tp_pct=2.0))
    show("InsideDay + p_vr<=80 -> 09:30 PE (TP1.8%)", sim(sess.loc[(sess["p_inside"] == True) & (sess["p_vr10"] <= 80), "date"].tolist(), p_days, smap, "SHORT", 1, 0.75, tp_pct=1.8))

    # Style C: Strict IS-Only 2-Feature High-Win-Rate Miner (>=68% IS WR, n>=25, using NEW RSI/MACD/MFI/OBV/ADX/15m features!)
    print("\n=== 4. STRICT IS-ONLY >=68% WIN-RATE RULE MINER (WITH RSI / MACD / ADX / MFI / OBV) ===")
    all_dates = sess["date"].tolist()
    pre = {}
    for direction in ["LONG", "SHORT"]:
        for eb, elab in [(1, "09:30"), (2, "09:45")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0"), (None, "EOD")]:
                pre[(direction, elab, clab)] = sim(all_dates, p_days, smap, direction, eb, 0.75, tp_pct=tp_p).set_index("date")

    feats = {
        "p_rsi<45": sess["p_rsi14"] < 45, "p_rsi>60": sess["p_rsi14"] > 60, "p_rsi45_65": sess["p_rsi14"].between(45, 65),
        "p_rsi_up": sess["p_rsi_slope3"] > 0, "p_rsi_dn": sess["p_rsi_slope3"] < 0,
        "p_mh>0": sess["p_macd_hist"] > 0, "p_mh<0": sess["p_macd_hist"] < 0,
        "p_mh_rise": sess["p_macd_hist_rising"] == True, "p_mh_fall": sess["p_macd_hist_rising"] == False,
        "p_macd>sig": sess["p_macd_above_sig"] == True, "p_macd<sig": sess["p_macd_above_sig"] == False,
        "p_adx<22": sess["p_adx14"] < 22, "p_adx>=25": sess["p_adx14"] >= 25,
        "p_di>0": sess["p_di_diff"] > 0, "p_di<0": sess["p_di_diff"] < 0,
        "p_mfi<45": sess["p_mfi14"] < 45, "p_mfi>60": sess["p_mfi14"] > 60,
        "p_obv>0": sess["p_obv_z"] > 0, "p_obv<0": sess["p_obv_z"] < 0,
        "p_bbw<10": sess["p_bbw"] < 10, "p_bbw>=15": sess["p_bbw"] >= 15,
        "p_vr>=105": sess["p_vr10"] >= 105, "p_vr<=80": sess["p_vr10"] <= 80,
        "p_lw>=0.35": sess["p_lw"] >= 0.35, "p_uw>=0.35": sess["p_uw"] >= 0.35,
        "near20H": sess["p_h20_rat"] >= 0.96, "p_ema9>20": sess["p_ema9_gt_20"] == True,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65, "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "b0_vp>=125": sess["b0_vp"] >= 125, "b0_vp<=80": sess["b0_vp"] <= 80,
        "b0_rsi<45": sess["b0_rsi15"] < 45, "b0_rsi>60": sess["b0_rsi15"] > 60,
        "b0_mh>0": sess["b0_mh15"] > 0, "b0_mh<0": sess["b0_mh15"] < 0,
        "n_b0<0": sess["n_b0_ret"] < 0, "n_b0>0": sess["n_b0_ret"] > 0,
        "p_n_rsi>60": sess["p_n_rsi14"] > 60, "p_n_rsi<45": sess["p_n_rsi14"] < 45,
        "b01_pos<=0.35": sess["b01_pos"] <= 0.35, "b1_mh_rise": sess["b1_mh15_rising"] == True,
    }
    keys = list(feats.keys())
    masks = {k: feats[k].fillna(False).values for k in keys}
    is_m, oos_m = (~sess["is_oos"]).values, sess["is_oos"].values
    dates_arr = sess["date"].values

    for direction in ["LONG", "SHORT"]:
        cands = []
        for elab in ["09:30", "09:45"]:
            for clab in ["TP1.5", "TP2.0", "EOD"]:
                pnl = pre[(direction, elab, clab)].reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        if elab == "09:30" and (keys[i].startswith("b01") or keys[j].startswith("b01") or keys[i].startswith("b1_") or keys[j].startswith("b1_")):
                            continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi = pnl[m & is_m]
                        if len(vi) < 25:
                            continue
                        wri = (vi > 0).mean() * 100.0
                        gpi, gli = vi[vi > 0].sum(), np.abs(vi[vi <= 0].sum())
                        pfi = gpi / gli if gli > 1e-9 else 99.0
                        if wri >= 68.0 and pfi >= 1.75:
                            vo = pnl[m & oos_m]
                            if len(vo) < 12:
                                continue
                            wro = (vo > 0).mean() * 100.0
                            gpo, glo = vo[vo > 0].sum(), np.abs(vo[vo <= 0].sum())
                            pfo = gpo / glo if glo > 1e-9 else (99.0 if gpo > 0 else 0.0)
                            cands.append({
                                "rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}",
                                "n_is": len(vi), "wr_is": wri, "pf_is": pfi,
                                "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum()),
                            })
        if not cands:
            print(f"  {direction}: 0 rules met IS WR>=68% & OOS n>=12.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["wr_is", "pf_is"], ascending=False)
        surv70 = (cdf["wr_oos"] >= 65.0).mean() * 100.0
        surv_pf = (cdf["pf_oos"] >= 1.50).mean() * 100.0
        print(f"  {direction}: {len(cdf)} IS>=68% WR rules | OOS WR>=65% rate={surv70:.1f}% | OOS PF>=1.50 rate={surv_pf:.1f}% | Median OOS WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f}")
        print("    Top by IS WR:")
        for _, r in cdf.head(8).iterrows():
            print(f"      {r['rule']:<50} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")
        print("    Strongest OOS among IS>=68% WR winners:")
        for _, r in cdf.sort_values(["wr_oos", "pf_oos"], ascending=False).head(8).iterrows():
            print(f"      {r['rule']:<50} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


def main():
    sess, p_days = build_rich_dataset()
    print(f"Loaded {len(sess)} clean sessions ({sess['date'].min()} -> {sess['date'].max()})")
    analyze_pre_move_anatomy(sess)
    test_upgrades_and_partials(sess, p_days)
    test_new_styles_and_70wr_miner(sess, p_days)


if __name__ == "__main__":
    main()
