"""
Phase 3: PRESTIGE-Specific Pattern Discovery (2y In-Sample: 2023-11..2025-11)
and Blind Out-of-Sample Test (1y OOS: 2025-11-27..2026-11-27).
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "/Users/sree/macd_momentum_tracker/research/data"
COST_PCT = 0.06
OOS_CUTOFF = "2025-11-27"

VALID_15M = {
    f"{(9*60+15 + 15*k)//60:02d}:{(9*60+15 + 15*k)%60:02d}"
    for k in range(25)
}


def load_15m(name: str) -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/{name}_15m.csv")
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.strftime("%H:%M")
    df = df[df["hhmm"].isin(VALID_15M)].sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["cum_pv"] = (tp * df["volume"]).groupby(df["date"]).cumsum()
    df["cum_vol"] = df["volume"].groupby(df["date"]).cumsum()
    df["vwap"] = df["cum_pv"] / df["cum_vol"].replace(0, np.nan)
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)
    return df


def prepare():
    p15 = load_15m("PRESTIGE")
    n15 = load_15m("NIFTY50")[["date", "hhmm", "close", "open"]].rename(columns={"close": "nifty_c", "open": "nifty_o"})
    l15 = load_15m("LODHA")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "lodha_vwap"})
    g15 = load_15m("GODREJPROP")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "godrej_vwap"})
    o15 = load_15m("OBEROIRLTY")[["date", "hhmm", "above_vwap"]].rename(columns={"above_vwap": "oberoi_vwap"})

    df1d = pd.read_csv(f"{DATA_DIR}/PRESTIGE_day.csv")
    df1d["date"] = df1d["timestamp"].str.slice(0, 10)
    df1d = df1d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    rng = df1d["high"] - df1d["low"]
    df1d["ret_1d"] = df1d["close"].pct_change() * 100.0
    df1d["ret_3d"] = df1d["close"].pct_change(3) * 100.0
    df1d["atr_pct"] = (rng.rolling(14).mean() / df1d["close"]) * 100.0
    df1d["vr"] = df1d["volume"] / df1d["volume"].rolling(20).mean() * 100.0
    df1d["ema20"] = df1d["close"].ewm(span=20, adjust=False).mean()
    df1d["high20"] = df1d["high"].rolling(20).max()
    df1d["low20"] = df1d["low"].rolling(20).min()
    df1d["near_h20"] = df1d["close"] / df1d["high20"] * 100.0
    df1d["near_l20"] = df1d["close"] / df1d["low20"] * 100.0

    prev_df = pd.DataFrame({
        "date": df1d["date"],
        "prev_close": df1d["close"].shift(1),
        "prev_high": df1d["high"].shift(1),
        "prev_low": df1d["low"].shift(1),
        "prev_atr_pct": df1d["atr_pct"].shift(1),
        "prev_vr": df1d["vr"].shift(1),
        "prev_ret_3d": df1d["ret_3d"].shift(1),
        "prev_near_h20": df1d["near_h20"].shift(1),
        "prev_near_l20": df1d["near_l20"].shift(1),
    })

    p15 = p15.merge(prev_df, on="date", how="left")
    p15 = p15.merge(n15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(l15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(g15, on=["date", "hhmm"], how="left")
    p15 = p15.merge(o15, on=["date", "hhmm"], how="left")
    p15["realty_peers_vwap"] = p15[["lodha_vwap", "godrej_vwap", "oberoi_vwap"]].sum(axis=1)

    p15["bar_idx"] = p15.groupby("date").cumcount()
    p15["day_open"] = p15.groupby("date")["open"].transform("first")
    p15["open_bar_hi"] = p15.groupby("date")["high"].transform("first")
    p15["open_bar_lo"] = p15.groupby("date")["low"].transform("first")
    p15["open_bar_ret"] = p15.groupby("date")["close"].transform("first") - p15["day_open"]
    p15["gap_pct"] = (p15["day_open"] - p15["prev_close"]) / p15["prev_close"] * 100.0
    p15["bar_ret"] = (p15["close"] - p15["open"]) / p15["open"] * 100.0
    p15["bar_pos"] = (p15["close"] - p15["low"]) / (p15["high"] - p15["low"]).replace(0, np.nan)
    p15["close_prev1"] = p15.groupby("date")["close"].shift(1)
    p15["vwap_prev1"] = p15.groupby("date")["vwap"].shift(1)
    p15["tod_med_vol"] = p15.groupby("hhmm")["cum_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    p15["vol_pace"] = p15["cum_vol"] / p15["tod_med_vol"].replace(0, np.nan) * 100.0
    p15["open_vol_pace"] = p15.groupby("date")["vol_pace"].transform("first")
    p15["cum_max_hi"] = p15.groupby("date")["high"].cummax()
    p15["cum_min_lo"] = p15.groupby("date")["low"].cummin()

    n_open = p15.groupby("date")["nifty_o"].transform("first")
    p15["nifty_intraday"] = (p15["nifty_c"] - n_open) / n_open * 100.0

    day_slices = {}
    for dt, df_day in p15.groupby("date", sort=False):
        if len(df_day) < 10:
            continue
        day_slices[dt] = {
            "open": df_day["open"].values,
            "high": df_day["high"].values,
            "low": df_day["low"].values,
            "close": df_day["close"].values,
            "hhmm": df_day["hhmm"].values,
        }
    return p15, day_slices


def simulate(cands, day_slices, direction="LONG", sl_mult=0.45, trail=(2.5, 0.5, 4.0, 1.5), tp_pct=None):
    rows = []
    for row in cands.itertuples(index=False):
        d = day_slices.get(row.date)
        if d is None:
            continue
        ei = int(row.bar_idx) + 1
        if ei >= len(d["open"]):
            continue
        ep = float(d["open"][ei])
        if ep <= 0:
            continue
        atr = float(row.prev_atr_pct) if pd.notna(row.prev_atr_pct) else 3.5
        sl_pct = min(2.8, max(1.0, sl_mult * atr))
        is_short = (direction == "SHORT")
        sl_px = ep * (1.0 + sl_pct / 100.0) if is_short else ep * (1.0 - sl_pct / 100.0)
        tp_px = (ep * (1.0 - tp_pct / 100.0) if is_short else ep * (1.0 + tp_pct / 100.0)) if tp_pct else None
        ex = float(d["close"][-1])
        mfe, mae = 0.0, 0.0
        a1, l1, a2, l2 = trail
        for j in range(ei, len(d["open"])):
            hi, lo, op = float(d["high"][j]), float(d["low"][j]), float(d["open"][j])
            if is_short:
                if hi >= sl_px:
                    ex = op if op > sl_px else sl_px
                    break
                if tp_px and lo <= tp_px:
                    ex = op if op < tp_px else tp_px
                    break
                mfe = max(mfe, (ep - lo) / ep * 100.0)
                mae = min(mae, (ep - hi) / ep * 100.0)
                if mfe >= a2:
                    sl_px = min(sl_px, ep * (1.0 - l2 / 100.0))
                elif mfe >= a1:
                    sl_px = min(sl_px, ep * (1.0 - l1 / 100.0))
            else:
                if lo <= sl_px:
                    ex = op if op < sl_px else sl_px
                    break
                if tp_px and hi >= tp_px:
                    ex = op if op > tp_px else tp_px
                    break
                mfe = max(mfe, (hi - ep) / ep * 100.0)
                mae = min(mae, (lo - ep) / ep * 100.0)
                if mfe >= a2:
                    sl_px = max(sl_px, ep * (1.0 + l2 / 100.0))
                elif mfe >= a1:
                    sl_px = max(sl_px, ep * (1.0 + l1 / 100.0))
        raw = (ep - ex) / ep * 100.0 if is_short else (ex - ep) / ep * 100.0
        net = raw - COST_PCT
        rows.append({"date": row.date, "hhmm": d["hhmm"][ei], "ret": net, "win": 1 if net > 0 else 0, "mfe": mfe, "mae": mae})
    return pd.DataFrame(rows)


def print_eval(name, df):
    if df.empty:
        print(f"{name}: n=0")
        return
    is_df = df[df["date"] < OOS_CUTOFF]
    oos_df = df[df["date"] >= OOS_CUTOFF]

    def fmt(sub):
        if len(sub) == 0:
            return "n=0"
        w = sub[sub["ret"] > 0]["ret"].sum()
        l = abs(sub[sub["ret"] <= 0]["ret"].sum())
        pf = w / l if l > 0 else 99.0
        return f"n={len(sub):3d} WR={sub['win'].mean()*100:5.1f}% PF={pf:4.2f} Net={sub['ret'].sum():+6.1f}% Avg={sub['ret'].mean():+.2f}%"

    pval = stats.binomtest(int(df["win"].sum()), len(df), 0.5).pvalue
    print(f"{name}")
    print(f"  ALL (3y) : {fmt(df)} | p(vs 50%)={pval:.4f}")
    print(f"  IS  (2y) : {fmt(is_df)}")
    print(f"  OOS (1y) : {fmt(oos_df)}")


def main():
    p15, day_slices = prepare()

    # Baseline 0: Generic ORB15 on PRESTIGE alone
    m_orb_base = (
        (p15["bar_idx"].between(1, 4)) &
        (p15["close"] > p15["open_bar_hi"]) & (p15["close_prev1"] <= p15["open_bar_hi"]) &
        (p15["close"] > p15["vwap"]) & (p15["bar_pos"] >= 0.60) & (p15["vol_pace"] >= 135)
    )
    c_orb = p15[m_orb_base].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("0. Generic Call ORB15 (PRESTIGE alone)", simulate(c_orb, day_slices, "LONG"))

    # CE Pattern 1: Gap-Down or Opening Panic Flush Reclaim of VWAP
    m_ce_flush = (
        (p15["bar_idx"].between(1, 8)) &
        ((p15["gap_pct"] <= -0.5) | ((p15["open_bar_ret"] < 0) & (p15["open_vol_pace"] >= 160))) &
        (p15["close"] > p15["vwap"]) & (p15["close_prev1"] <= p15["vwap_prev1"]) &
        (p15["bar_pos"] >= 0.60) & (p15["bar_ret"] > 0.15)
    )
    c_flush = p15[m_ce_flush].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("1. CE Flush-Reclaim VWAP (Gap<=-0.5% or Red OpenVol>=160% -> VWAP Reclaim)", simulate(c_flush, day_slices, "LONG"))

    # CE Pattern 1B: Deeper Flush Reclaim (Gap<=-0.8% or Open Drop + Peer>=1)
    m_ce_flush2 = (
        (p15["bar_idx"].between(1, 10)) &
        ((p15["gap_pct"] <= -0.8) | ((p15["open_bar_ret"] < 0) & (p15["open_vol_pace"] >= 150))) &
        (p15["close"] > p15["vwap"]) & (p15["close_prev1"] <= p15["vwap_prev1"]) &
        (p15["bar_pos"] >= 0.60) & (p15["realty_peers_vwap"] >= 1)
    )
    c_flush2 = p15[m_ce_flush2].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("1B. CE Flush-Reclaim VWAP + >=1 Realty Peer > VWAP", simulate(c_flush2, day_slices, "LONG"))

    # CE Pattern 2: Gap < -1.0% + 09:15 Close or 09:30 Reclaim
    m_ce_gap = (
        (p15["bar_idx"].between(0, 4)) &
        (p15["gap_pct"] <= -1.0) &
        (p15["bar_ret"] > 0.2) & (p15["bar_pos"] >= 0.60) & (p15["close"] > p15["vwap"])
    )
    c_gap = p15[m_ce_gap].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("2. CE Deep Gap-Down Reversal (Gap <= -1.0% -> Green > VWAP)", simulate(c_gap, day_slices, "LONG"))

    # PE Pattern 3: Near 20d High (or Dry-Up) Opening Pop Fade (< VWAP)
    m_pe_fade = (
        (p15["bar_idx"].between(1, 6)) &
        (p15["prev_near_h20"] >= 95.0) &
        (p15["gap_pct"].between(-0.5, 1.5)) &
        (p15["cum_max_hi"] > p15["prev_high"]) &
        (p15["close"] < p15["vwap"]) & (p15["close_prev1"] >= p15["vwap_prev1"]) &
        (p15["bar_pos"] <= 0.40) & (p15["bar_ret"] < -0.15)
    )
    c_fade = p15[m_pe_fade].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("3. PE Near-20dH Pop-Above-PrevHi Failed -> Lose VWAP", simulate(c_fade, day_slices, "SHORT"))

    # PE Pattern 4: Near 20d High / Dry-up Weak Break (< 09:15 Low & < VWAP)
    m_pe_brk = (
        (p15["bar_idx"].between(1, 6)) &
        ((p15["prev_near_h20"] >= 95.0) | (p15["prev_vr"] <= 75.0)) &
        (p15["gap_pct"].between(-0.5, 1.2)) &
        (p15["close"] < p15["open_bar_lo"]) & (p15["close_prev1"] >= p15["open_bar_lo"]) &
        (p15["close"] < p15["vwap"]) & (p15["bar_pos"] <= 0.40) & (p15["realty_peers_vwap"] <= 1)
    )
    c_brk = p15[m_pe_brk].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("4. PE Near-20dH/DryUp Breakdown (< 09:15 Low & VWAP, Peers<=1)", simulate(c_brk, day_slices, "SHORT"))

    # PE Pattern 5: Flat Open Rejection (< 09:15 Low OR < VWAP after popping green) + Nifty < 0
    m_pe_rej = (
        (p15["bar_idx"].between(1, 6)) &
        (p15["gap_pct"].between(-0.3, 1.0)) &
        (p15["close"] < p15["open_bar_lo"]) & (p15["close_prev1"] >= p15["open_bar_lo"]) &
        (p15["close"] < p15["vwap"]) & (p15["bar_pos"] <= 0.35) & (p15["nifty_intraday"] < 0)
    )
    c_rej = p15[m_pe_rej].sort_values(["date", "bar_idx"]).drop_duplicates("date", keep="first")
    print_eval("5. PE Flat-Open Breakdown (< 09:15 Low & VWAP, Nifty<0)", simulate(c_rej, day_slices, "SHORT"))


if __name__ == "__main__":
    main()
