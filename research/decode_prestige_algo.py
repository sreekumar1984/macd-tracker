"""
Algo Decoder for PRESTIGE:
Systematically scans 25+ microstructure, compression, wick, divergence, calendar,
and time-of-day features across In-Sample (2023-11..2025-11) and Blind OOS (2025-11..2026-11)
to see which edges actually hold across BOTH periods.
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "/Users/sree/macd_momentum_tracker/research/data"
OOS_CUTOFF = "2025-11-27"
COST = 0.06


def load_clean_15m(name: str) -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/{name}_15m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    valid = {f"{(9*60+15+15*k)//60:02d}:{(9*60+15+15*k)%60:02d}" for k in range(25)}
    df = df[df["hhmm"].isin(valid)].sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["cum_pv"] = (tp * df["volume"]).groupby(df["date"]).cumsum()
    df["cum_vol"] = df["volume"].groupby(df["date"]).cumsum()
    df["vwap"] = df["cum_pv"] / df["cum_vol"].replace(0, np.nan)
    df["vwap_dist"] = (df["close"] - df["vwap"]) / df["vwap"] * 100.0
    return df


def main():
    p15 = load_clean_15m("PRESTIGE")
    n15 = load_clean_15m("NIFTY50")[["date", "hhmm", "close", "open", "vwap_dist"]].rename(
        columns={"close": "n_c", "open": "n_o", "vwap_dist": "n_vwap_d"}
    )
    l15 = load_clean_15m("LODHA")[["date", "hhmm", "vwap_dist", "close", "open"]].rename(
        columns={"vwap_dist": "l_vwap_d", "close": "l_c", "open": "l_o"}
    )
    g15 = load_clean_15m("GODREJPROP")[["date", "hhmm", "vwap_dist", "close", "open"]].rename(
        columns={"vwap_dist": "g_vwap_d", "close": "g_c", "open": "g_o"}
    )
    o15 = load_clean_15m("OBEROIRLTY")[["date", "hhmm", "vwap_dist", "close", "open"]].rename(
        columns={"vwap_dist": "o_vwap_d", "close": "o_c", "open": "o_o"}
    )

    df1d = pd.read_csv(f"{DATA_DIR}/PRESTIGE_day.csv")
    df1d["date"] = df1d["timestamp"].str.slice(0, 10)
    df1d = df1d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    rng = (df1d["high"] - df1d["low"]).replace(0, np.nan)
    df1d["ret_1d"] = df1d["close"].pct_change() * 100.0
    df1d["ret_3d"] = df1d["close"].pct_change(3) * 100.0
    df1d["ret_5d"] = df1d["close"].pct_change(5) * 100.0
    df1d["atr14"] = rng.rolling(14).mean()
    df1d["atr_pct"] = df1d["atr14"] / df1d["close"] * 100.0
    df1d["ema20"] = df1d["close"].ewm(span=20, adjust=False).mean()
    df1d["z_ema20"] = (df1d["close"] - df1d["ema20"]) / df1d["atr14"]
    df1d["vr"] = df1d["volume"] / df1d["volume"].rolling(20).mean() * 100.0
    df1d["upper_wick"] = (df1d["high"] - df1d[["open", "close"]].max(axis=1)) / rng
    df1d["lower_wick"] = (df1d[["open", "close"]].min(axis=1) - df1d["low"]) / rng
    df1d["body_pct"] = (df1d["close"] - df1d["open"]).abs() / rng
    df1d["bb_mid"] = df1d["close"].rolling(20).mean()
    df1d["bb_std"] = df1d["close"].rolling(20).std()
    df1d["bb_width"] = (4 * df1d["bb_std"]) / df1d["bb_mid"] * 100.0

    prev = pd.DataFrame({"date": df1d["date"]})
    for c in ["close", "high", "low", "ret_1d", "ret_3d", "ret_5d", "atr_pct", "z_ema20", "vr", "upper_wick", "lower_wick", "body_pct", "bb_width"]:
        prev[f"p_{c}"] = df1d[c].shift(1)
    prev["p_dow"] = pd.to_datetime(prev["date"]).dt.dayofweek  # 0=Mon..4=Fri

    p15 = p15.merge(prev, on="date", how="left")
    p15 = p15.merge(n15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(l15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(g15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(o15, on=["date", "hhmm"], how="left")

    p15["bar_idx"] = p15.groupby("date").cumcount()
    p15["day_open"] = p15.groupby("date")["open"].transform("first")
    p15["day_close"] = p15.groupby("date")["close"].transform("last")
    p15["open_hi"] = p15.groupby("date")["high"].transform("first")
    p15["open_lo"] = p15.groupby("date")["low"].transform("first")
    p15["gap_pct"] = (p15["day_open"] - p15["p_close"]) / p15["p_close"] * 100.0
    p15["from_open"] = (p15["close"] - p15["day_open"]) / p15["day_open"] * 100.0
    p15["bar_pos"] = (p15["close"] - p15["low"]) / (p15["high"] - p15["low"]).replace(0, np.nan)
    p15["bar_rng_pct"] = (p15["high"] - p15["low"]) / p15["open"] * 100.0
    p15["tod_med_vol"] = p15.groupby("hhmm")["cum_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    p15["vol_pace"] = p15["cum_vol"] / p15["tod_med_vol"].replace(0, np.nan) * 100.0

    # Rolling intraday compression & momentum
    p15["rng_4bar"] = (p15.groupby("date")["high"].transform(lambda s: s.rolling(4).max()) - p15.groupby("date")["low"].transform(lambda s: s.rolling(4).min())) / p15["close"] * 100.0
    p15["hi_4bar_prev"] = p15.groupby("date")["high"].transform(lambda s: s.shift(1).rolling(4).max())
    p15["lo_4bar_prev"] = p15.groupby("date")["low"].transform(lambda s: s.shift(1).rolling(4).min())
    p15["peer_avg_vwap_d"] = p15[["l_vwap_d", "g_vwap_d", "o_vwap_d"]].mean(axis=1)
    p15["rel_vs_peers"] = p15["vwap_dist"] - p15["peer_avg_vwap_d"]
    p15["rel_vs_nifty"] = p15["vwap_dist"] - p15["n_vwap_d"]

    # Forward returns (next 4 bars = 1h, next 8 bars = 2h, and to EOD)
    p15["next_open"] = p15.groupby("date")["open"].shift(-1)
    p15["fwd_1h"] = (p15.groupby("date")["close"].shift(-4) - p15["next_open"]) / p15["next_open"] * 100.0
    p15["fwd_2h"] = (p15.groupby("date")["close"].shift(-8) - p15["next_open"]) / p15["next_open"] * 100.0
    p15["fwd_eod"] = (p15["day_close"] - p15["next_open"]) / p15["next_open"] * 100.0

    # Day-level summary for daily/calendar effects
    days = p15[p15["bar_idx"] == 0].copy()
    days["oc_ret"] = (days["day_close"] - days["day_open"]) / days["day_open"] * 100.0

    print("=== 1. DAY-OF-WEEK INTRADAY BIAS (Open -> Close) ===")
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for d in range(5):
        sub = days[days["p_dow"] == d]
        is_s, oos_s = sub[sub["date"] < OOS_CUTOFF], sub[sub["date"] >= OOS_CUTOFF]
        print(f"  {names[d]}: ALL n={len(sub):3d} O->C={sub['oc_ret'].mean():+.2f}% Up={(sub['oc_ret']>0).mean()*100:4.1f}% | IS={is_s['oc_ret'].mean():+.2f}% | OOS={oos_s['oc_ret'].mean():+.2f}%")

    print("\n=== 2. DAILY ANATOMY HYPOTHESIS SCAN (Both IS & OOS same sign?) ===")
    daily_tests = [
        ("Prev Upper Wick > 0.45 (rejection)", days["p_upper_wick"] > 0.45),
        ("Prev Lower Wick > 0.45 (support)",   days["p_lower_wick"] > 0.45),
        ("Overbought z_ema20 > +1.5",          days["p_z_ema20"] > 1.5),
        ("Oversold z_ema20 < -1.0",            days["p_z_ema20"] < -1.0),
        ("Tight BB Width (< 8%)",              days["p_bb_width"] < 8.0),
        ("Wide BB Width (> 16%)",              days["p_bb_width"] > 16.0),
        ("After Huge Green Day (ret_1d > +3%)",days["p_ret_1d"] > 3.0),
        ("After Sharp Red Day (ret_1d < -2.5%)",days["p_ret_1d"] < -2.5),
        ("Gap > +0.8% & z_ema20 > 1.0",        (days["gap_pct"] > 0.8) & (days["p_z_ema20"] > 1.0)),
        ("Gap < -0.5% & z_ema20 < -0.5",       (days["gap_pct"] < -0.5) & (days["p_z_ema20"] < -0.5)),
    ]
    for lbl, cond in daily_tests:
        sub = days[cond]
        is_s, oos_s = sub[sub["date"] < OOS_CUTOFF], sub[sub["date"] >= OOS_CUTOFF]
        if len(is_s) < 8 or len(oos_s) < 5: continue
        same = (is_s["oc_ret"].mean() * oos_s["oc_ret"].mean()) > 0
        flag = "✅ CONSISTENT" if same else "❌ FLIPPED"
        print(f"  {lbl:38s}: IS({len(is_s):2d})={is_s['oc_ret'].mean():+.2f}% ({(is_s['oc_ret']>0).mean()*100:4.1f}%) | OOS({len(oos_s):2d})={oos_s['oc_ret'].mean():+.2f}% ({(oos_s['oc_ret']>0).mean()*100:4.1f}%) | {flag}")

    print("\n=== 3. INTRADAY MICROSTRUCTURE & DIVERGENCE SCAN (15m Bars, fwd_2h & fwd_eod) ===")
    intra_tests = [
        ("Tight 1h Coil (<1.0%) Break Up (>4bar Hi, Vol>130)", (p15["bar_idx"].between(5, 16)) & (p15["rng_4bar"] < 1.2) & (p15["close"] > p15["hi_4bar_prev"]) & (p15["vol_pace"] >= 130) & (p15["bar_pos"] >= 0.65)),
        ("Tight 1h Coil (<1.2%) Break Dn (<4bar Lo, Vol>130)", (p15["bar_idx"].between(5, 16)) & (p15["rng_4bar"] < 1.2) & (p15["close"] < p15["lo_4bar_prev"]) & (p15["vol_pace"] >= 130) & (p15["bar_pos"] <= 0.35)),
        ("Lagging Realty Peers (rel<-0.8% & Peer>0.3 & Bar>0.6)", (p15["bar_idx"].between(2, 12)) & (p15["rel_vs_peers"] < -0.8) & (p15["peer_avg_vwap_d"] > 0.3) & (p15["bar_pos"] >= 0.60)),
        ("Leading Realty Peers (rel>+0.8% & Peer<0 & Bar<0.4)",  (p15["bar_idx"].between(2, 12)) & (p15["rel_vs_peers"] > 0.8) & (p15["peer_avg_vwap_d"] < 0.0) & (p15["bar_pos"] <= 0.40)),
        ("Stretched Above VWAP (+1.8%) + Red Bar (<0.3)",       (p15["bar_idx"].between(2, 15)) & (p15["vwap_dist"] > 1.8) & (p15["bar_pos"] <= 0.30)),
        ("Stretched Below VWAP (-1.8%) + Green Bar (>0.7)",     (p15["bar_idx"].between(2, 15)) & (p15["vwap_dist"] < -1.8) & (p15["bar_pos"] >= 0.70)),
        ("Afternoon Trend Continuation (13:00-14:15 >VWAP+Peer)", (p15["bar_idx"].between(15, 20)) & (p15["vwap_dist"] > 0.5) & (p15["peer_avg_vwap_d"] > 0.3) & (p15["n_vwap_d"] > 0.1) & (p15["bar_pos"] >= 0.65)),
        ("Afternoon Breakdown (13:00-14:15 <VWAP+Peer+Nifty)",   (p15["bar_idx"].between(15, 20)) & (p15["vwap_dist"] < -0.5) & (p15["peer_avg_vwap_d"] < -0.3) & (p15["n_vwap_d"] < -0.1) & (p15["bar_pos"] <= 0.35)),
    ]
    for lbl, cond in intra_tests:
        sub = p15[cond].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first").dropna(subset=["fwd_eod"])
        is_s, oos_s = sub[sub["date"] < OOS_CUTOFF], sub[sub["date"] >= OOS_CUTOFF]
        if len(is_s) < 8 or len(oos_s) < 5:
            print(f"  {lbl:52s}: too few (IS={len(is_s)}, OOS={len(oos_s)})")
            continue
        same = (is_s["fwd_eod"].mean() * oos_s["fwd_eod"].mean()) > 0
        flag = "✅ CONSISTENT" if same else "❌ FLIPPED"
        print(f"  {lbl:52s}: IS({len(is_s):3d})={is_s['fwd_eod'].mean():+.2f}% (2h={is_s['fwd_2h'].mean():+.2f}%) | OOS({len(oos_s):2d})={oos_s['fwd_eod'].mean():+.2f}% (2h={oos_s['fwd_2h'].mean():+.2f}%) | {flag}")


if __name__ == "__main__":
    main()
