"""
Phase 2: Deep Exploratory DNA Profiling for PRESTIGE across 3 years of Kite 15m & 1D data.
Zero lookahead: all daily context features are strictly prior-day shifted.
"""
import numpy as np
import pandas as pd

DATA_DIR = "/Users/sree/macd_momentum_tracker/research/data"


def load_15m(name: str) -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/{name}_15m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    df = df.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["cum_pv"] = (tp * df["volume"]).groupby(df["date"]).cumsum()
    df["cum_vol"] = df["volume"].groupby(df["date"]).cumsum()
    df["vwap"] = df["cum_pv"] / df["cum_vol"].replace(0, np.nan)
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)
    return df


def main():
    p15 = load_15m("PRESTIGE")
    n15 = load_15m("NIFTY50")[["date", "hhmm", "close", "open"]].rename(columns={"close": "nifty_c", "open": "nifty_o"})
    l15 = load_15m("LODHA")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "lodha_vwap"})
    g15 = load_15m("GODREJPROP")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "godrej_vwap"})
    o15 = load_15m("OBEROIRLTY")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "oberoi_vwap"})

    df1d = pd.read_csv(f"{DATA_DIR}/PRESTIGE_day.csv")
    df1d["date"] = df1d["timestamp"].str.slice(0, 10)
    df1d = df1d.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    # Prior-day daily features (strictly shifted by 1)
    rng = df1d["high"] - df1d["low"]
    df1d["ret_1d"] = df1d["close"].pct_change() * 100.0
    df1d["ret_3d"] = df1d["close"].pct_change(3) * 100.0
    df1d["atr_pct"] = (rng.rolling(14).mean() / df1d["close"]) * 100.0
    df1d["vavg20"] = df1d["volume"].rolling(20).mean()
    df1d["vr"] = df1d["volume"] / df1d["vavg20"] * 100.0
    df1d["ema20"] = df1d["close"].ewm(span=20, adjust=False).mean()
    df1d["ema50"] = df1d["close"].ewm(span=50, adjust=False).mean()
    df1d["high20"] = df1d["high"].rolling(20).max()
    df1d["low20"] = df1d["low"].rolling(20).min()
    df1d["near_h20"] = df1d["close"] / df1d["high20"] * 100.0
    df1d["near_l20"] = df1d["close"] / df1d["low20"] * 100.0
    df1d["nr4"] = (rng == rng.rolling(4).min()).astype(int)
    df1d["inside"] = ((df1d["high"] < df1d["high"].shift(1)) & (df1d["low"] > df1d["low"].shift(1))).astype(int)
    df1d["day_pos"] = (df1d["close"] - df1d["low"]) / rng.replace(0, np.nan)

    # Futures OI daily context
    fut1d = pd.read_csv(f"{DATA_DIR}/PRESTIGE_FUT_day.csv")
    fut1d["date"] = fut1d["timestamp"].str.slice(0, 10)
    fut1d = fut1d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fut1d["fut_oi_chg"] = fut1d["oi"].pct_change() * 100.0
    fut1d["fut_ret"] = fut1d["close"].pct_change() * 100.0
    df1d = df1d.merge(fut1d[["date", "fut_oi_chg", "fut_ret"]], on="date", how="left")

    prev_cols = [
        "close", "high", "low", "ret_1d", "ret_3d", "atr_pct", "vr", "ema20", "ema50",
        "near_h20", "near_l20", "nr4", "inside", "day_pos", "fut_oi_chg", "fut_ret"
    ]
    prev_df = pd.DataFrame({"date": df1d["date"]})
    for col in prev_cols:
        prev_df[f"prev_{col}"] = df1d[col].shift(1)
    prev_df["prev_above_ema20"] = (df1d["close"].shift(1) > df1d["ema20"].shift(1)).astype(int)
    prev_df["prev_above_ema50"] = (df1d["close"].shift(1) > df1d["ema50"].shift(1)).astype(int)

    # Merge 15m data + peers + Nifty
    p15 = p15.merge(prev_df, on="date", how="left")
    p15 = p15.merge(n15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(l15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(g15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(o15, on=["date", "hhmm"], how="left")
    p15["realty_peers_vwap"] = p15[["lodha_vwap", "godrej_vwap", "oberoi_vwap"]].sum(axis=1)

    p15["bar_idx"] = p15.groupby("date").cumcount()
    p15["day_open"] = p15.groupby("date")["open"].transform("first")
    p15["day_close"] = p15.groupby("date")["close"].transform("last")
    p15["open_bar_hi"] = p15.groupby("date")["high"].transform("first")
    p15["open_bar_lo"] = p15.groupby("date")["low"].transform("first")
    p15["gap_pct"] = (p15["day_open"] - p15["prev_close"]) / p15["prev_close"] * 100.0
    p15["intraday_ret"] = (p15["day_close"] - p15["day_open"]) / p15["day_open"] * 100.0
    p15["bar_ret"] = (p15["close"] - p15["open"]) / p15["open"] * 100.0
    p15["bar_rng_pct"] = (p15["high"] - p15["low"]) / p15["open"] * 100.0
    p15["bar_pos"] = (p15["close"] - p15["low"]) / (p15["high"] - p15["low"]).replace(0, np.nan)
    p15["tod_med_vol"] = p15.groupby("hhmm")["cum_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    p15["vol_pace"] = p15["cum_vol"] / p15["tod_med_vol"].replace(0, np.nan) * 100.0

    # Nifty intraday change from day open
    n_open = p15.groupby("date")["nifty_o"].transform("first")
    p15["nifty_intraday"] = (p15["nifty_c"] - n_open) / n_open * 100.0

    days = p15.groupby("date").first().reset_index()
    print(f"=== PRESTIGE 3-YEAR DATASET: {len(days)} trading days ({days['date'].min()} -> {days['date'].max()}) ===")
    print(f"Mean Gap: {days['gap_pct'].mean():+.3f}% | Mean Open->Close: {days['intraday_ret'].mean():+.3f}% (Win>0: {(days['intraday_ret']>0).mean()*100:.1f}%)")
    print(f"Median Prev ATR14%: {days['prev_atr_pct'].median():.2f}% | Median 09:15 Range: {p15[p15['bar_idx']==0]['bar_rng_pct'].median():.2f}%")

    print("\n=== 1. SESSION CLOCK PROFILE (15m bars) ===")
    for hhmm, grp in p15.groupby("hhmm"):
        # Future return from this bar's close to EOD
        rem_ret = (grp["day_close"] - grp["close"]) / grp["close"] * 100.0
        print(f"  {hhmm}: bar_ret={grp['bar_ret'].mean():+.3f}% (pos={(grp['bar_ret']>0).mean()*100:4.1f}%) | rng={grp['bar_rng_pct'].mean():.2f}% | rem_to_EOD={rem_ret.mean():+.3f}%")

    print("\n=== 2. GAP BEHAVIOR (Open -> Close) ===")
    bins = [(-99, -1.0, "Gap < -1.0%"), (-1.0, -0.2, "Gap [-1.0,-0.2]"), (-0.2, 0.3, "Flat [-0.2,+0.3]"), (0.3, 1.0, "Gap [+0.3,+1.0]"), (1.0, 99, "Gap > +1.0%")]
    for lo, hi, lbl in bins:
        sub = days[(days["gap_pct"] > lo) & (days["gap_pct"] <= hi)]
        print(f"  {lbl:18s}: n={len(sub):3d} | Mean O->C={sub['intraday_ret'].mean():+.2f}% | Up%={(sub['intraday_ret']>0).mean()*100:4.1f}%")

    print("\n=== 3. OPENING 09:15 BAR DIRECTION -> REST OF DAY (09:30 Open to EOD) ===")
    b0 = p15[p15["bar_idx"] == 0].copy()
    b1 = p15[p15["bar_idx"] == 1][["date", "open"]].rename(columns={"open": "open_0930"})
    b0 = b0.merge(b1, on="date")
    b0["rest_ret"] = (b0["day_close"] - b0["open_0930"]) / b0["open_0930"] * 100.0
    for lbl, cond in [
        ("09:15 Strong Green (pos>=0.70)", b0["bar_pos"] >= 0.70),
        ("09:15 Strong Red   (pos<=0.30)", b0["bar_pos"] <= 0.30),
        ("09:15 Close > Prev Day High", b0["close"] > b0["prev_high"]),
        ("09:15 Close < Prev Day Low",  b0["close"] < b0["prev_low"]),
        ("09:15 VolPace >= 180% & Green", (b0["vol_pace"] >= 180) & (b0["bar_ret"] > 0)),
        ("09:15 VolPace >= 180% & Red",   (b0["vol_pace"] >= 180) & (b0["bar_ret"] < 0)),
    ]:
        s = b0[cond]
        print(f"  {lbl:34s}: n={len(s):3d} | 09:30->EOD={s['rest_ret'].mean():+.2f}% | Win(>0)={(s['rest_ret']>0).mean()*100:4.1f}%")

    print("\n=== 4. DAILY PRE-CONDITION EFFECTS ON NEXT-DAY INTRADAY (Open->Close) ===")
    for lbl, cond in [
        ("After High-Vol Flat (VR>=160, |ret|<=2%)", (days["prev_vr"] >= 160) & (days["prev_ret_1d"].abs() <= 2.0)),
        ("After Vol Dry-up (VR<=65%)",               days["prev_vr"] <= 65),
        ("After NR4 Narrow Range",                   days["prev_nr4"] == 1),
        ("After Inside Day",                         days["prev_inside"] == 1),
        ("Above EMA20 & EMA50",                      (days["prev_above_ema20"] == 1) & (days["prev_above_ema50"] == 1)),
        ("Below EMA20 & EMA50",                      (days["prev_above_ema20"] == 0) & (days["prev_above_ema50"] == 0)),
        ("Near 20d High (>=96%)",                    days["prev_near_h20"] >= 96.0),
        ("Near 20d Low (<=104%)",                    days["prev_near_l20"] <= 104.0),
        ("Prior 3d Run > +5% (Extended)",            days["prev_ret_3d"] > 5.0),
        ("Prior 3d Drop < -5% (Oversold)",           days["prev_ret_3d"] < -5.0),
        ("FUT Long Buildup (ret>0.5, OI>2%)",        (days["prev_fut_ret"] > 0.5) & (days["prev_fut_oi_chg"] > 2.0)),
        ("FUT Short Buildup (ret<-0.5, OI>2%)",      (days["prev_fut_ret"] < -0.5) & (days["prev_fut_oi_chg"] > 2.0)),
    ]:
        s = days[cond]
        if len(s) < 5: continue
        print(f"  {lbl:42s}: n={len(s):3d} | Mean O->C={s['intraday_ret'].mean():+.2f}% | Up%={(s['intraday_ret']>0).mean()*100:4.1f}%")

    print("\n=== 5. REALTY PEER & NIFTY ALIGNMENT AT 09:45 (Bar 2) ===")
    b2 = p15[p15["bar_idx"] == 2].copy()
    b3 = p15[p15["bar_idx"] == 3][["date", "open"]].rename(columns={"open": "open_1000"})
    b2 = b2.merge(b3, on="date")
    b2["ret_1000_eod"] = (b2["day_close"] - b2["open_1000"]) / b2["open_1000"] * 100.0
    for lbl, cond in [
        ("PRESTIGE > VWAP & 3 Peers > VWAP & NIFTY > 0", (b2["above_vwap"]==1) & (b2["realty_peers_vwap"]==3) & (b2["nifty_intraday"]>0)),
        ("PRESTIGE > VWAP & <=1 Peer > VWAP",            (b2["above_vwap"]==1) & (b2["realty_peers_vwap"]<=1)),
        ("PRESTIGE < VWAP & 0 Peers > VWAP & NIFTY < 0", (b2["above_vwap"]==0) & (b2["realty_peers_vwap"]==0) & (b2["nifty_intraday"]<0)),
        ("PRESTIGE < VWAP & >=2 Peers > VWAP",           (b2["above_vwap"]==0) & (b2["realty_peers_vwap"]>=2)),
    ]:
        s = b2[cond]
        print(f"  {lbl:48s}: n={len(s):3d} | 10:00->EOD={s['ret_1000_eod'].mean():+.2f}% | Up%={(s['ret_1000_eod']>0).mean()*100:4.1f}%")


if __name__ == "__main__":
    main()
