#!/usr/bin/env python3
"""
Systematic, strictly zero-lookahead IS vs Blind OOS decoder for NSE:PRESTIGE.
IS  : 2023-11-28 -> 2025-11-26
OOS : 2025-11-27 -> 2026-11-27 (OOS_CUTOFF = "2025-11-27")
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"
COST_PCT = 0.08  # conservative round-trip friction (slippage + STT + brokerage + taxes)

VALID_15M_TIMES = {
    "09:15", "09:30", "09:45", "10:00", "10:15", "10:30", "10:45",
    "11:00", "11:15", "11:30", "11:45", "12:00", "12:15", "12:30",
    "12:45", "13:00", "13:15", "13:30", "13:45", "14:00", "14:15",
    "14:30", "14:45", "15:00", "15:15",
}


def load_15m_clean(symbol: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{symbol}_15m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    df = df[df["hhmm"].isin(VALID_15M_TIMES)].copy()
    df = df.sort_values("dt").reset_index(drop=True)
    # Keep full regular sessions only (>= 24 bars)
    counts = df.groupby("date")["hhmm"].transform("count")
    df = df[counts >= 24].copy().reset_index(drop=True)
    return df


def load_5m_clean(symbol: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{symbol}_5m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    # Regular session 09:15 .. 15:25
    df = df[(df["hhmm"] >= "09:15") & (df["hhmm"] <= "15:25")].copy()
    df = df.sort_values("dt").reset_index(drop=True)
    counts = df.groupby("date")["hhmm"].transform("count")
    df = df[counts >= 70].copy().reset_index(drop=True)
    return df


def compute_daily_features() -> pd.DataFrame:
    ddf = pd.read_csv(DATA_DIR / "PRESTIGE_day.csv")
    ddf["date"] = ddf["timestamp"].str.slice(0, 10)
    ddf = ddf.sort_values("date").reset_index(drop=True)

    # Futures daily (starts 2024-11-29)
    fdf = pd.read_csv(DATA_DIR / "PRESTIGE_FUT_day.csv")
    fdf["date"] = fdf["timestamp"].str.slice(0, 10)
    fdf = fdf.sort_values("date").reset_index(drop=True)
    fdf["fut_oi_chg_pct"] = fdf["oi"].pct_change() * 100.0
    fdf["fut_ret"] = fdf["close"].pct_change() * 100.0
    fdf = fdf[["date", "close", "oi", "fut_oi_chg_pct", "fut_ret"]].rename(
        columns={"close": "fut_close", "oi": "fut_oi"}
    )

    ddf = ddf.merge(fdf, on="date", how="left")

    # Technicals strictly on each day, then shifted by 1 for zero-lookahead!
    c = ddf["close"]
    h = ddf["high"]
    l = ddf["low"]
    o = ddf["open"]
    v = ddf["volume"]

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr14_pct = (atr14 / c) * 100.0

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    bbw20 = (4.0 * std20 / sma20) * 100.0  # full BB width %
    ema20 = c.ewm(span=20, adjust=False).mean()
    z_ema20 = (c - ema20) / atr14

    vr10 = (v / v.rolling(10).mean()) * 100.0
    rng = (h - l).replace(0, np.nan)
    upper_wick = (h - np.maximum(o, c)) / rng
    lower_wick = (np.minimum(o, c) - l) / rng
    body_pct = (c - o) / rng  # +1 full green, -1 full red
    ret_1d = c.pct_change(1) * 100.0
    ret_3d = c.pct_change(3) * 100.0
    ret_5d = c.pct_change(5) * 100.0
    high20_ratio = c / h.rolling(20).max()
    low20_ratio = c / l.rolling(20).min()
    fut_basis_pct = ((ddf["fut_close"] - c) / c) * 100.0

    feats = pd.DataFrame({
        "date": ddf["date"],
        "day_open": o,
        "day_high": h,
        "day_low": l,
        "day_close": c,
        "prev_close": prev_c,
        "prev_high": h.shift(1),
        "prev_low": l.shift(1),
        "p_atr_pct": atr14_pct.shift(1),
        "p_atr_abs": atr14.shift(1),
        "p_bbw": bbw20.shift(1),
        "p_z_ema20": z_ema20.shift(1),
        "p_vr10": vr10.shift(1),
        "p_uw": upper_wick.shift(1),
        "p_lw": lower_wick.shift(1),
        "p_body": body_pct.shift(1),
        "p_ret1": ret_1d.shift(1),
        "p_ret3": ret_3d.shift(1),
        "p_ret5": ret_5d.shift(1),
        "p_h20_rat": high20_ratio.shift(1),
        "p_l20_rat": low20_ratio.shift(1),
        "p_fut_oi_chg": ddf["fut_oi_chg_pct"].shift(1),
        "p_fut_ret": ddf["fut_ret"].shift(1),
        "p_fut_basis": fut_basis_pct.shift(1),
    })
    feats["dow"] = pd.to_datetime(feats["date"]).dt.dayofweek  # 0=Mon..4=Fri
    return feats


def build_session_table() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    p15 = load_15m_clean("PRESTIGE")
    n15 = load_15m_clean("NIFTY50")
    l15 = load_15m_clean("LODHA")
    g15 = load_15m_clean("GODREJPROP")
    o15 = load_15m_clean("OBEROIRLTY")

    daily = compute_daily_features()

    # Precompute VWAP per day for each instrument
    def add_vwap_and_index(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        df["tp_vol"] = tp * df["volume"]
        df["cum_tp_vol"] = df.groupby("date")["tp_vol"].cumsum()
        df["cum_vol"] = df.groupby("date")["volume"].cumsum()
        df["vwap"] = np.where(df["cum_vol"] > 0, df["cum_tp_vol"] / df["cum_vol"], df["close"])
        return {d: g.reset_index(drop=True) for d, g in df.groupby("date")}

    p_days = add_vwap_and_index(p15)
    n_days = {d: g.set_index("hhmm") for d, g in n15.groupby("date")}
    l_days = {d: g.set_index("hhmm") for d, g in l15.groupby("date")}
    g_days = {d: g.set_index("hhmm") for d, g in g15.groupby("date")}
    o_days = {d: g.set_index("hhmm") for d, g in o15.groupby("date")}

    # Causal 20d median of 09:15 and 09:30 bar volumes
    b0_vols = p15[p15["hhmm"] == "09:15"][["date", "volume"]].set_index("date")["volume"].sort_index()
    b0_med20 = b0_vols.rolling(20, min_periods=10).median().shift(1).to_dict()
    b1_vols = p15[p15["hhmm"] == "09:30"][["date", "volume"]].set_index("date")["volume"].sort_index()
    b1_med20 = b1_vols.rolling(20, min_periods=10).median().shift(1).to_dict()

    daily_map = daily.set_index("date").to_dict(orient="index")
    rows = []

    for d in sorted(p_days.keys()):
        if d not in daily_map or d not in n_days:
            continue
        dm = daily_map[d]
        if pd.isna(dm["p_atr_pct"]) or pd.isna(dm["p_bbw"]) or pd.isna(dm["prev_close"]):
            continue
        df = p_days[d]
        if df.iloc[0]["hhmm"] != "09:15" or df.iloc[1]["hhmm"] != "09:30":
            continue

        b0 = df.iloc[0]
        b1 = df.iloc[1]
        b2 = df.iloc[2] if len(df) > 2 else b1
        b3 = df.iloc[3] if len(df) > 3 else b2

        gap_pct = (b0["open"] - dm["prev_close"]) / dm["prev_close"] * 100.0
        b0_rng = max(b0["high"] - b0["low"], 1e-6)
        b0_pos = (b0["close"] - b0["low"]) / b0_rng
        b0_ret = (b0["close"] - b0["open"]) / b0["open"] * 100.0
        b0_rng_atr = b0_rng / max(dm["p_atr_abs"], 1e-6)
        med0 = b0_med20.get(d, np.nan)
        b0_vp = (b0["volume"] / med0 * 100.0) if (med0 and not pd.isna(med0) and med0 > 0) else np.nan
        b0_vwap_d = (b0["close"] - b0["vwap"]) / b0["vwap"] * 100.0

        # By 09:45 (end of bar 1 = 09:30..09:45)
        b01_hi = max(b0["high"], b1["high"])
        b01_lo = min(b0["low"], b1["low"])
        b01_rng = max(b01_hi - b01_lo, 1e-6)
        b01_pos = (b1["close"] - b01_lo) / b01_rng
        b01_ret = (b1["close"] - b0["open"]) / b0["open"] * 100.0
        b1_vwap_d = (b1["close"] - b1["vwap"]) / b1["vwap"] * 100.0
        med1 = b1_med20.get(d, np.nan)
        b1_vp = (b1["volume"] / med1 * 100.0) if (med1 and not pd.isna(med1) and med1 > 0) else np.nan

        # By 10:00 (bars 0..2)
        b02_ret = (b2["close"] - b0["open"]) / b0["open"] * 100.0
        b2_vwap_d = (b2["close"] - b2["vwap"]) / b2["vwap"] * 100.0

        # Nifty & Peers on 09:15 and 09:30
        def get_bar_ret(mapper, hhmm):
            if d not in mapper or hhmm not in mapper[d].index:
                return np.nan
            sub = mapper[d]
            o0 = sub.loc["09:15", "open"] if "09:15" in sub.index else np.nan
            c_t = sub.loc[hhmm, "close"]
            if pd.isna(o0) or pd.isna(c_t) or o0 <= 0:
                return np.nan
            return (c_t - o0) / o0 * 100.0

        n_b0_ret = get_bar_ret(n_days, "09:15")
        n_b01_ret = get_bar_ret(n_days, "09:30")
        peer_rets0 = [get_bar_ret(m, "09:15") for m in (l_days, g_days, o_days)]
        peer_rets01 = [get_bar_ret(m, "09:30") for m in (l_days, g_days, o_days)]
        peer_b0_ret = float(np.nanmean(peer_rets0)) if any(not pd.isna(x) for x in peer_rets0) else np.nan
        peer_b01_ret = float(np.nanmean(peer_rets01)) if any(not pd.isna(x) for x in peer_rets01) else np.nan

        # Intraday forward benchmark returns (raw)
        eod_c = df.iloc[-1]["close"]
        ret_0915_eod = (eod_c - b0["open"]) / b0["open"] * 100.0
        ret_0930_eod = (eod_c - b1["open"]) / b1["open"] * 100.0
        ret_0945_eod = (eod_c - b2["open"]) / b2["open"] * 100.0

        row = dict(dm)
        row.update({
            "date": d,
            "is_oos": d >= OOS_CUTOFF,
            "gap_pct": gap_pct,
            "b0_open": b0["open"],
            "b0_high": b0["high"],
            "b0_low": b0["low"],
            "b0_close": b0["close"],
            "b0_pos": b0_pos,
            "b0_ret": b0_ret,
            "b0_rng_atr": b0_rng_atr,
            "b0_vp": b0_vp,
            "b0_vwap_d": b0_vwap_d,
            "b0_brk_ph": b0["close"] > dm["prev_high"],
            "b0_brk_pl": b0["close"] < dm["prev_low"],
            "b1_open": b1["open"],
            "b1_close": b1["close"],
            "b1_vp": b1_vp,
            "b01_pos": b01_pos,
            "b01_ret": b01_ret,
            "b1_vwap_d": b1_vwap_d,
            "b02_ret": b02_ret,
            "b2_vwap_d": b2_vwap_d,
            "n_b0_ret": n_b0_ret,
            "n_b01_ret": n_b01_ret,
            "peer_b0_ret": peer_b0_ret,
            "peer_b01_ret": peer_b01_ret,
            "rel_peers_0": b0_ret - peer_b0_ret if not pd.isna(peer_b0_ret) else np.nan,
            "rel_peers_01": b01_ret - peer_b01_ret if not pd.isna(peer_b01_ret) else np.nan,
            "rel_nifty_0": b0_ret - n_b0_ret if not pd.isna(n_b0_ret) else np.nan,
            "rel_nifty_01": b01_ret - n_b01_ret if not pd.isna(n_b01_ret) else np.nan,
            "ret_0915_eod": ret_0915_eod,
            "ret_0930_eod": ret_0930_eod,
            "ret_0945_eod": ret_0945_eod,
        })
        rows.append(row)

    sess = pd.DataFrame(rows)
    return sess, p_days


def simulate_trades(
    dates: List[str],
    p_days: Dict[str, pd.DataFrame],
    sess_map: Dict[str, dict],
    direction: str = "LONG",
    entry_bar_idx: int = 1,      # 0=09:15 Open, 1=09:30 Open, 2=09:45 Open
    sl_atr_mult: Optional[float] = 0.75,
    tp_pct: Optional[float] = None,
    exit_hhmm: str = "15:15",    # close of bar <= exit_hhmm (default EOD)
    trail_cfg: Optional[Tuple[float, float]] = None,  # (activate_pct, giveback_pct)
    sl_bar0_extreme: bool = False,  # SL at 09:15 low (LONG) or 09:15 high (SHORT)
    cost_pct: float = COST_PCT,
) -> pd.DataFrame:
    results = []
    for d in dates:
        df = p_days.get(d)
        sm = sess_map.get(d)
        if df is None or sm is None or entry_bar_idx >= len(df):
            continue
        entry = float(df.iloc[entry_bar_idx]["open"])
        atr_pct = float(sm["p_atr_pct"])
        if direction == "LONG":
            sl_px = entry * (1.0 - (sl_atr_mult * atr_pct / 100.0)) if sl_atr_mult else -1e9
            if sl_bar0_extreme:
                sl_px = max(sl_px, float(sm["b0_low"]) * 0.999)
            tp_px = entry * (1.0 + tp_pct / 100.0) if tp_pct else 1e9
        else:
            sl_px = entry * (1.0 + (sl_atr_mult * atr_pct / 100.0)) if sl_atr_mult else 1e9
            if sl_bar0_extreme:
                sl_px = min(sl_px, float(sm["b0_high"]) * 1.001)
            tp_px = entry * (1.0 - tp_pct / 100.0) if tp_pct else -1e9

        exit_px = None
        exit_reason = "EOD"
        best_fav = 0.0

        for idx in range(entry_bar_idx, len(df)):
            bar = df.iloc[idx]
            hi = float(bar["high"])
            lo = float(bar["low"])
            cl = float(bar["close"])
            hhmm = str(bar["hhmm"])

            if direction == "LONG":
                # Worst-case first: SL checked before TP inside same bar
                if lo <= sl_px:
                    exit_px = sl_px
                    exit_reason = "SL"
                    break
                if hi >= tp_px:
                    exit_px = tp_px
                    exit_reason = "TP"
                    break
                fav = (hi - entry) / entry * 100.0
                if fav > best_fav:
                    best_fav = fav
                if trail_cfg and best_fav >= trail_cfg[0]:
                    trail_stop = entry * (1.0 + (best_fav - trail_cfg[1]) / 100.0)
                    if lo <= trail_stop and idx > entry_bar_idx:
                        exit_px = trail_stop
                        exit_reason = "TRAIL"
                        break
            else:
                if hi >= sl_px:
                    exit_px = sl_px
                    exit_reason = "SL"
                    break
                if lo <= tp_px:
                    exit_px = tp_px
                    exit_reason = "TP"
                    break
                fav = (entry - lo) / entry * 100.0
                if fav > best_fav:
                    best_fav = fav
                if trail_cfg and best_fav >= trail_cfg[0]:
                    trail_stop = entry * (1.0 - (best_fav - trail_cfg[1]) / 100.0)
                    if hi >= trail_stop and idx > entry_bar_idx:
                        exit_px = trail_stop
                        exit_reason = "TRAIL"
                        break

            if hhmm >= exit_hhmm:
                exit_px = cl
                exit_reason = "TIME" if exit_hhmm != "15:15" else "EOD"
                break

        if exit_px is None:
            exit_px = float(df.iloc[-1]["close"])

        raw_pnl = ((exit_px - entry) / entry * 100.0) if direction == "LONG" else ((entry - exit_px) / entry * 100.0)
        net_pnl = raw_pnl - cost_pct
        results.append({
            "date": d,
            "is_oos": d >= OOS_CUTOFF,
            "raw_pnl": raw_pnl,
            "net_pnl": net_pnl,
            "reason": exit_reason,
        })
    return pd.DataFrame(results)


def metrics_str(df: pd.DataFrame, col: str = "net_pnl") -> Tuple[str, dict]:
    if df is None or len(df) == 0:
        return "n=0", {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "exp": 0.0, "pval": 1.0}
    vals = df[col].values
    n = len(vals)
    wins = vals[vals > 0]
    losses = vals[vals <= 0]
    wr = len(wins) / n * 100.0
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(np.abs(losses.sum())) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    net = float(vals.sum())
    exp = float(vals.mean())
    # Exact one-sided binomial p-value vs p=0.50 on wins
    k = len(wins)
    pval = 0.0
    for i in range(k, n + 1):
        pval += math.comb(n, i) * (0.5 ** n)
    s = f"n={n:3d} WR={wr:5.1f}% PF={pf:4.2f} Net={net:+6.1f}% Exp={exp:+5.2f}% p={pval:.3f}"
    return s, {"n": n, "wr": wr, "pf": pf, "net": net, "exp": exp, "pval": pval}


def report_split(name: str, res: pd.DataFrame):
    is_df = res[~res["is_oos"]]
    oos_df = res[res["is_oos"]]
    s_all, _ = metrics_str(res)
    s_is, _ = metrics_str(is_df)
    s_oos, _ = metrics_str(oos_df)
    print(f"{name:<48} | ALL[{s_all}] | IS[{s_is}] | OOS[{s_oos}]")


def print_hourly_anatomy(sess: pd.DataFrame, p_days: Dict[str, pd.DataFrame]):
    print("\n=== SECTION 1: TIME-OF-DAY & EXIT ANATOMY (STRICTLY IN-SAMPLE vs OOS) ===")
    times = ["09:45", "10:15", "10:45", "11:30", "12:30", "13:30", "14:30", "15:15"]
    for split_name, sub in [("IS (<2025-11-27)", sess[~sess["is_oos"]]), ("OOS (>=2025-11-27)", sess[sess["is_oos"]])]:
        print(f"\n[{split_name}] Unconditional 09:30 Open -> HH:MM Close Mean Ret & Up%:")
        line = []
        for hhmm in times:
            rets = []
            for _, row in sub.iterrows():
                df = p_days[row["date"]]
                e = float(df.iloc[1]["open"])
                m = df[df["hhmm"] == hhmm]
                if len(m):
                    c = float(m.iloc[0]["close"])
                    rets.append((c - e) / e * 100.0)
            arr = np.array(rets)
            line.append(f"{hhmm}:{arr.mean():+.2f}%({(arr>0).mean()*100:.0f}%)")
        print("  " + " | ".join(line))

    # Also conditional on 09:15 strong green vs weak red in IS
    is_sub = sess[~sess["is_oos"]]
    for label, cond in [
        ("IS 09:15 Strong Green (pos>=0.65 & vp>=125%)", (is_sub["b0_pos"] >= 0.65) & (is_sub["b0_vp"] >= 125)),
        ("IS 09:15 Weak Red (pos<=0.25)", is_sub["b0_pos"] <= 0.25),
        ("IS Tight BBW<8.5% (from 09:15 Open)", is_sub["p_bbw"] < 8.5),
    ]:
        grp = is_sub[cond]
        idx_entry = 0 if "09:15 Open" in label else 1
        print(f"\n  {label} (n={len(grp)}):")
        line = []
        for hhmm in times:
            rets = []
            for _, row in grp.iterrows():
                df = p_days[row["date"]]
                e = float(df.iloc[idx_entry]["open"])
                m = df[df["hhmm"] == hhmm]
                if len(m):
                    c = float(m.iloc[0]["close"])
                    rets.append((c - e) / e * 100.0)
            arr = np.array(rets)
            line.append(f"{hhmm}:{arr.mean():+.2f}%({(arr>0).mean()*100:.0f}%)")
        print("    " + " | ".join(line))


def test_targeted_hypotheses(sess: pd.DataFrame, p_days: Dict[str, pd.DataFrame]):
    print("\n=== SECTION 2: TARGETED HYPOTHESES (COST = 0.08% ROUND-TRIP) ===")
    smap = sess.set_index("date").to_dict(orient="index")

    def run_mask(title: str, mask, direction: str, entry_bar: int, sl_mult, tp=None, exit_hhmm="15:15", trail=None, bar0_sl=False):
        dates = sess.loc[mask, "date"].tolist()
        res = simulate_trades(
            dates, p_days, smap,
            direction=direction, entry_bar_idx=entry_bar,
            sl_atr_mult=sl_mult, tp_pct=tp, exit_hhmm=exit_hhmm,
            trail_cfg=trail, sl_bar0_extreme=bar0_sl, cost_pct=COST_PCT
        )
        report_split(title, res)

    print("\n--- H1: Wide-BBW + Uptrend + 09:15 Expansion CE (Entry 09:30 Open) ---")
    h1_base = (sess["p_bbw"] >= 14.0) & (sess["p_z_ema20"] > 0.0) & (sess["b0_pos"] >= 0.65) & (sess["b0_vp"] >= 125.0)
    run_mask("H1a: WideBBW+Up+0915Exp | SL=0.75ATR EOD", h1_base, "LONG", 1, 0.75)
    run_mask("H1b: WideBBW+Up+0915Exp | SL=1.0ATR TP=2.5%", h1_base, "LONG", 1, 1.0, tp=2.5)
    run_mask("H1c: WideBBW+Up+0915Exp | SL=0915Low Trail1.5/0.6", h1_base, "LONG", 1, 1.2, trail=(1.5, 0.6), bar0_sl=True)
    run_mask("H1d: WideBBW+Up+0915Exp | SL=0.75ATR Exit12:30", h1_base, "LONG", 1, 0.75, exit_hhmm="12:30")
    h1_strict = (sess["p_bbw"] >= 15.0) & (sess["p_z_ema20"] > 0.2) & (sess["b0_pos"] >= 0.65) & (sess["b0_vp"] >= 120.0) & (sess["b0_ret"] > 0.4)
    run_mask("H1e: Strict WideBBW>=15+z>0.2+0915Exp", h1_strict, "LONG", 1, 0.85, tp=2.5)

    print("\n--- H2: 09:15 Weak Close PE (Entry 09:30 Open directly) ---")
    h2_base = (sess["b0_pos"] <= 0.25) & (sess["b0_vwap_d"] < 0)
    run_mask("H2a: 0915 Weak<=0.25 & <VWAP | SL=0.75ATR", h2_base, "SHORT", 1, 0.75)
    run_mask("H2b: + WideBBW>=14% | SL=0.75ATR TP=2.0%", h2_base & (sess["p_bbw"] >= 14.0), "SHORT", 1, 0.75, tp=2.0)
    run_mask("H2c: + VolDry<=85% | SL=0.75ATR EOD", h2_base & (sess["p_vr10"] <= 85.0), "SHORT", 1, 0.75)
    run_mask("H2d: + VolDry<=85% | SL=0.75ATR Exit12:30", h2_base & (sess["p_vr10"] <= 85.0), "SHORT", 1, 0.75, exit_hhmm="12:30")

    print("\n--- H3: Direct Open / 09:30 PE on Consistent Daily Bears ---")
    h3_bbw = sess["p_bbw"] < 8.5
    run_mask("H3a: TightBBW<8.5% -> 09:15 Open PE (SL=0.75ATR)", h3_bbw, "SHORT", 0, 0.75)
    run_mask("H3b: TightBBW<8.5% -> 09:15 Open PE (TP=1.5%)", h3_bbw, "SHORT", 0, 0.85, tp=1.5)
    run_mask("H3c: TightBBW<8.5% & 0915!Strong -> 09:30 PE", h3_bbw & (sess["b0_pos"] < 0.65), "SHORT", 1, 0.75)
    h3_uw = sess["p_uw"] > 0.45
    run_mask("H3d: PrevUW>0.45 -> 09:15 Open PE (SL=0.75ATR)", h3_uw, "SHORT", 0, 0.75)
    run_mask("H3e: PrevUW>0.45 & 0915!Strong -> 09:30 PE", h3_uw & (sess["b0_pos"] < 0.65), "SHORT", 1, 0.75)
    h3_lag = (sess["rel_peers_0"] < -0.5) & (sess["peer_b0_ret"] > 0.2)
    run_mask("H3f: LaggingPeers0<-0.5&Peers>0.2 -> 09:30 PE", h3_lag, "SHORT", 1, 0.75)

    print("\n--- H4: Intraday Mean-Reversion / Fade Tests ---")
    # Big 09:15 high-volume red flush bounce vs big green fade
    run_mask("H4a: 0915 Panic Red (vp>=180 & pos<=0.3) -> 09:30 CE", (sess["b0_vp"] >= 180) & (sess["b0_pos"] <= 0.30), "LONG", 1, 0.85)
    run_mask("H4b: Gap<-1.0% -> 09:15 Open CE (SL=0.85ATR)", sess["gap_pct"] < -1.0, "LONG", 0, 0.85)
    run_mask("H4c: Gap>+1.0% & Near20H -> 09:15 Open PE", (sess["gap_pct"] > 1.0) & (sess["p_h20_rat"] >= 0.96), "SHORT", 0, 0.75)
    run_mask("H4d: Near20H>=96% & 0915<VWAP -> 09:30 PE", (sess["p_h20_rat"] >= 0.96) & (sess["b0_vwap_d"] < 0), "SHORT", 1, 0.75)


def run_exhaustive_is_miner(sess: pd.DataFrame, p_days: Dict[str, pd.DataFrame]):
    print("\n=== SECTION 3: STRICT IS-ONLY 2-FEATURE RULE MINER -> BLIND OOS CHECK ===")
    print("Note: All candidate selection uses ONLY IS (<2025-11-27) with n>=35. Then tested ONCE on OOS.")
    smap = sess.set_index("date").to_dict(orient="index")

    # Precompute daily/09:15 trade PnL matrix for fast screening across exit configs:
    # We'll test 09:30 Open entry (entry_bar=1) and 09:45 Open entry (entry_bar=2)
    all_dates = sess["date"].tolist()
    precomp = {}
    for direction in ["LONG", "SHORT"]:
        for entry_bar, label_e in [(1, "09:30"), (2, "09:45")]:
            for sl_m, tp_p, ex_t, cfg_name in [
                (0.75, None, "15:15", "SL0.75_EOD"),
                (0.75, 2.0, "15:15", "SL0.75_TP2.0"),
                (0.75, None, "12:30", "SL0.75_1230"),
            ]:
                df_sim = simulate_trades(
                    all_dates, p_days, smap,
                    direction=direction, entry_bar_idx=entry_bar,
                    sl_atr_mult=sl_m, tp_pct=tp_p, exit_hhmm=ex_t, cost_pct=COST_PCT
                ).set_index("date")
                precomp[(direction, label_e, cfg_name)] = df_sim

    # Atomic features available at 09:30 (using daily + bar0)
    feats_0930 = {
        "p_bbw>=14": sess["p_bbw"] >= 14.0,
        "p_bbw<10": sess["p_bbw"] < 10.0,
        "p_z>0": sess["p_z_ema20"] > 0.0,
        "p_z<0": sess["p_z_ema20"] < 0.0,
        "p_vr<=75": sess["p_vr10"] <= 75.0,
        "p_vr>=110": sess["p_vr10"] >= 110.0,
        "p_uw>0.35": sess["p_uw"] > 0.35,
        "p_lw>0.35": sess["p_lw"] > 0.35,
        "p_ret3>2": sess["p_ret3"] > 2.0,
        "p_ret3<-2": sess["p_ret3"] < -2.0,
        "near20H": sess["p_h20_rat"] >= 0.96,
        "near20L": sess["p_l20_rat"] <= 1.04,
        "gap>0.3": sess["gap_pct"] > 0.3,
        "gap<-0.3": sess["gap_pct"] < -0.3,
        "gap_flat": sess["gap_pct"].abs() <= 0.4,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65,
        "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "b0_vp>=125": sess["b0_vp"] >= 125.0,
        "b0_vp<=80": sess["b0_vp"] <= 80.0,
        "b0>vwap": sess["b0_vwap_d"] > 0.0,
        "b0<vwap": sess["b0_vwap_d"] < 0.0,
        "n_b0>0": sess["n_b0_ret"] > 0.0,
        "n_b0<0": sess["n_b0_ret"] < 0.0,
        "peers0>0.2": sess["peer_b0_ret"] > 0.2,
        "peers0<-0.2": sess["peer_b0_ret"] < -0.2,
        "relP0>0.3": sess["rel_peers_0"] > 0.3,
        "relP0<-0.3": sess["rel_peers_0"] < -0.3,
    }

    feats_0945 = dict(feats_0930)
    feats_0945.update({
        "b01_pos>=0.65": sess["b01_pos"] >= 0.65,
        "b01_pos<=0.35": sess["b01_pos"] <= 0.35,
        "b1>vwap": sess["b1_vwap_d"] > 0.0,
        "b1<vwap": sess["b1_vwap_d"] < 0.0,
        "relP01>0.3": sess["rel_peers_01"] > 0.3,
        "relP01<-0.3": sess["rel_peers_01"] < -0.3,
        "reclaim_vwap": (sess["b0_vwap_d"] < 0.0) & (sess["b1_vwap_d"] > 0.0),
        "fail_vwap": (sess["b0_vwap_d"] > 0.0) & (sess["b1_vwap_d"] < 0.0),
    })

    is_mask = (~sess["is_oos"]).values
    oos_mask = sess["is_oos"].values
    dates_arr = sess["date"].values

    for direction in ["LONG", "SHORT"]:
        print(f"\n--- Top IS-Discovered {direction} 2-Feature Rules (min IS n=35, min IS PF=1.50) ---")
        candidates = []
        for entry_label, fdict in [("09:30", feats_0930), ("09:45", feats_0945)]:
            keys = list(fdict.keys())
            masks = {k: fdict[k].fillna(False).values for k in keys}
            for cfg_name in ["SL0.75_EOD", "SL0.75_TP2.0", "SL0.75_1230"]:
                sim_df = precomp[(direction, entry_label, cfg_name)]
                # Align arrays to sess order
                pnl_arr = sim_df.reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    k1 = keys[i]
                    m1 = masks[k1]
                    for j in range(i + 1, len(keys)):
                        k2 = keys[j]
                        m = m1 & masks[k2]
                        m_is = m & is_mask
                        n_is = int(m_is.sum())
                        if n_is < 35:
                            continue
                        vals_is = pnl_arr[m_is]
                        gp = vals_is[vals_is > 0].sum()
                        gl = np.abs(vals_is[vals_is <= 0].sum())
                        pf_is = gp / gl if gl > 1e-9 else 99.0
                        wr_is = (vals_is > 0).mean() * 100.0
                        if pf_is >= 1.50 and wr_is >= 54.0:
                            m_oos = m & oos_mask
                            vals_oos = pnl_arr[m_oos]
                            n_oos = len(vals_oos)
                            gp_o = vals_oos[vals_oos > 0].sum() if n_oos else 0.0
                            gl_o = np.abs(vals_oos[vals_oos <= 0].sum()) if n_oos else 0.0
                            pf_oos = (gp_o / gl_o) if gl_o > 1e-9 else (99.0 if gp_o > 0 else 0.0)
                            wr_oos = (vals_oos > 0).mean() * 100.0 if n_oos else 0.0
                            net_oos = vals_oos.sum() if n_oos else 0.0
                            candidates.append({
                                "rule": f"{entry_label} [{cfg_name}] {k1} & {k2}",
                                "n_is": n_is, "wr_is": wr_is, "pf_is": pf_is, "net_is": float(vals_is.sum()),
                                "n_oos": n_oos, "wr_oos": wr_oos, "pf_oos": pf_oos, "net_oos": float(net_oos),
                            })

        if not candidates:
            print("  No rules met IS threshold.")
            continue

        cdf = pd.DataFrame(candidates).sort_values(["pf_is", "net_is"], ascending=False)
        print(f"  Total rules passing IS threshold: {len(cdf)}")
        oos_pos = cdf[cdf["n_oos"] >= 10]
        if len(oos_pos):
            surv = (oos_pos["pf_oos"] >= 1.25).mean() * 100.0
            pos_net = (oos_pos["net_oos"] > 0).mean() * 100.0
            print(f"  Across ALL {len(oos_pos)} IS-winners with OOS n>=10: Median OOS PF={oos_pos['pf_oos'].median():.2f} | % PF>=1.25 = {surv:.1f}% | % Net>0 = {pos_net:.1f}%")

        print("  Top 12 by IS PF:")
        for _, r in cdf.head(12).iterrows():
            print(f"    {r['rule']:<56} | IS: n={r['n_is']:3d} WR={r['wr_is']:4.1f}% PF={r['pf_is']:4.2f} Net={r['net_is']:+5.1f}% | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:4.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")

        # Also check best OOS among IS-winners just to see if ANY cluster works
        best_oos = oos_pos.sort_values(["pf_oos", "net_oos"], ascending=False).head(5)
        if len(best_oos):
            print("  Best OOS among IS-winners (beware selection bias, inspect for economic sense):")
            for _, r in best_oos.iterrows():
                print(f"    {r['rule']:<56} | IS: n={r['n_is']:3d} WR={r['wr_is']:4.1f}% PF={r['pf_is']:4.2f} Net={r['net_is']:+5.1f}% | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:4.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


def run_5m_and_oi_deep_dive(sess: pd.DataFrame):
    print("\n=== SECTION 4: 5-MINUTE MICROSTRUCTURE (2024-11-27 -> 2026-11-27) & FUTURES OI ===")
    p5 = load_5m_clean("PRESTIGE")
    smap = sess.set_index("date").to_dict(orient="index")
    p5_days = {d: g.reset_index(drop=True) for d, g in p5.groupby("date")}

    # Causal 20d median of first 5m bar volume
    b0_5 = p5[p5["hhmm"] == "09:15"][["date", "volume"]].set_index("date")["volume"].sort_index()
    b0_5_med = b0_5.rolling(20, min_periods=8).median().shift(1).to_dict()

    def sim_5m(name: str, builder: Callable[[pd.DataFrame, dict, float], Optional[Tuple[str, int, float, Optional[float], Optional[float]]]]):
        res = []
        for d in sorted(p5_days.keys()):
            if d not in smap:
                continue
            df = p5_days[d]
            sm = smap[d]
            med = b0_5_med.get(d, np.nan)
            out = builder(df, sm, med)
            if out is None:
                continue
            direction, e_idx, sl_px, tp_px, exit_hhmm_or_none = out
            entry = float(df.iloc[e_idx]["open"])
            ex_px = None
            for idx in range(e_idx, len(df)):
                bar = df.iloc[idx]
                hi, lo, cl, hhmm = float(bar["high"]), float(bar["low"]), float(bar["close"]), str(bar["hhmm"])
                if direction == "LONG":
                    if lo <= sl_px:
                        ex_px = sl_px; break
                    if tp_px is not None and hi >= tp_px:
                        ex_px = tp_px; break
                else:
                    if hi >= sl_px:
                        ex_px = sl_px; break
                    if tp_px is not None and lo <= tp_px:
                        ex_px = tp_px; break
                if exit_hhmm_or_none and hhmm >= exit_hhmm_or_none:
                    ex_px = cl; break
            if ex_px is None:
                ex_px = float(df.iloc[-1]["close"])
            raw = ((ex_px - entry) / entry * 100.0) if direction == "LONG" else ((entry - ex_px) / entry * 100.0)
            res.append({"date": d, "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - COST_PCT})
        rdf = pd.DataFrame(res)
        report_split(name, rdf)

    # 1. 5m ORB Breakouts (bar 0 = 09:15-09:20)
    def orb5_long(df, sm, med):
        b0 = df.iloc[0]
        if (b0["close"] - b0["open"]) / b0["open"] * 100.0 > 0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) >= 0.7:
            e = float(df.iloc[1]["open"])
            return ("LONG", 1, e * (1 - 0.65 * sm["p_atr_pct"] / 100.0), e * 1.02, "15:20")
        return None

    def orb5_short(df, sm, med):
        b0 = df.iloc[0]
        if (b0["close"] - b0["open"]) / b0["open"] * 100.0 < -0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) <= 0.3:
            e = float(df.iloc[1]["open"])
            return ("SHORT", 1, e * (1 + 0.65 * sm["p_atr_pct"] / 100.0), e * 0.98, "15:20")
        return None

    # 2. First-5m extreme spike fade! (Algo stop-hunt trap at open)
    def spike5_fade_short(df, sm, med):
        b0 = df.iloc[0]
        ret0 = (b0["close"] - b0["open"]) / b0["open"] * 100.0
        if ret0 >= 1.2:
            e = float(df.iloc[1]["open"])
            return ("SHORT", 1, float(b0["high"]) * 1.002, e * 0.985, "12:30")
        return None

    def flush5_fade_long(df, sm, med):
        b0 = df.iloc[0]
        ret0 = (b0["close"] - b0["open"]) / b0["open"] * 100.0
        if ret0 <= -1.2:
            e = float(df.iloc[1]["open"])
            return ("LONG", 1, float(b0["low"]) * 0.998, e * 1.015, "12:30")
        return None

    # 3. 15m Opening Trap Reversal: 09:15-09:20 pushes up above prev high, then 09:20-09:30 breaks below 09:15 open!
    def trap_up_pe(df, sm, med):
        b0, b1, b2 = df.iloc[0], df.iloc[1], df.iloc[2]
        if b0["high"] > sm["prev_high"] and b2["close"] < b0["open"] and b2["close"] < b1["low"]:
            e = float(df.iloc[3]["open"])
            return ("SHORT", 3, float(max(b0["high"], b1["high"])) * 1.002, e * 0.98, "15:20")
        return None

    def trap_dn_ce(df, sm, med):
        b0, b1, b2 = df.iloc[0], df.iloc[1], df.iloc[2]
        if b0["low"] < sm["prev_low"] and b2["close"] > b0["open"] and b2["close"] > b1["high"]:
            e = float(df.iloc[3]["open"])
            return ("LONG", 3, float(min(b0["low"], b1["low"])) * 0.998, e * 1.02, "15:20")
        return None

    sim_5m("5m ORB Strong Green -> 09:20 CE (TP=2%)", orb5_long)
    sim_5m("5m ORB Strong Red   -> 09:20 PE (TP=2%)", orb5_short)
    sim_5m("5m Open Spike >=+1.2% -> 09:20 Fade PE", spike5_fade_short)
    sim_5m("5m Open Flush <=-1.2% -> 09:20 Bounce CE", flush5_fade_long)
    sim_5m("5m Bull-Trap above PrevH -> 09:30 PE", trap_up_pe)
    sim_5m("5m Bear-Trap below PrevL -> 09:30 CE", trap_dn_ce)

    # Futures OI Regime Breakdown on 15m session data (since 2024-12-02)
    fut_sess = sess[sess["p_fut_oi_chg"].notna()].copy()
    print(f"\nFutures Daily OI Regimes (n={len(fut_sess)} days, 2024-12 -> 2026-11):")
    for lbl, cond in [
        ("Prev Short Buildup (Ret<-0.5% & OI>+2%)", (fut_sess["p_ret1"] < -0.5) & (fut_sess["p_fut_oi_chg"] > 2.0)),
        ("Prev Long Buildup  (Ret>+0.5% & OI>+2%)", (fut_sess["p_ret1"] > 0.5) & (fut_sess["p_fut_oi_chg"] > 2.0)),
        ("Prev Short Covering(Ret>+0.5% & OI<-2%)", (fut_sess["p_ret1"] > 0.5) & (fut_sess["p_fut_oi_chg"] < -2.0)),
        ("Prev Long Unwinding(Ret<-0.5% & OI<-2%)", (fut_sess["p_ret1"] < -0.5) & (fut_sess["p_fut_oi_chg"] < -2.0)),
    ]:
        g = fut_sess[cond]
        g_is = g[~g["is_oos"]]
        g_oos = g[g["is_oos"]]
        print(
            f"  {lbl:<42}: ALL(n={len(g):2d}) O->C={g['ret_0915_eod'].mean():+.2f}% Up={(g['ret_0915_eod']>0).mean()*100:4.1f}%"
            f" | IS(n={len(g_is):2d})={g_is['ret_0915_eod'].mean():+.2f}%"
            f" | OOS(n={len(g_oos):2d})={g_oos['ret_0915_eod'].mean():+.2f}% Up={(g_oos['ret_0915_eod']>0).mean()*100 if len(g_oos) else 0:4.1f}%"
        )


def main():
    sess, p_days = build_session_table()
    print(f"Loaded {len(sess)} clean regular sessions ({sess['date'].min()} -> {sess['date'].max()})")
    print(f"IS sessions : {(~sess['is_oos']).sum()} | OOS sessions: {sess['is_oos'].sum()}")
    print_hourly_anatomy(sess, p_days)
    test_targeted_hypotheses(sess, p_days)
    run_exhaustive_is_miner(sess, p_days)
    run_5m_and_oi_deep_dive(sess)


if __name__ == "__main__":
    main()
