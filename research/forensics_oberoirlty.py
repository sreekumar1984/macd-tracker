#!/usr/bin/env python3
"""
Forensic Institutional-Print Decoder for NSE:OBEROIRLTY.
Compares 45+ causal features BEFORE Big Ups (>=+2.5%), Big Downs (<=-2.5%), and Chop,
tests multi-day sequences, Sector Lead-Lag (t-1 & t0), Liquidity Sweeps (PDH/PDL),
Time-of-Day exits, 5m opening-sweep traps, and runs an expanded IS-only discovery.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/sree/macd_momentum_tracker/research")
sys.path.insert(0, "/Users/sree/.agents/skills/fno-algo-decoder")

import probe_institutional_flows as pf
from lib.data_loader import load_15m_clean, load_5m_clean
from lib.indicators import compute_adx, compute_macd, compute_rsi
from lib.simulator import calc_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def build_forensic_table() -> tuple:
    sess, p15_days, p5_days = pf.build_institutional_table("OBEROIRLTY", ["PRESTIGE", "GODREJPROP", "LODHA"])

    # Daily extended features (multi-day streaks, vol dry-up + expansion, MFI, OBV, EMA50, PDH/PDL sweeps)
    od = pd.read_csv(DATA_DIR / "OBEROIRLTY_day.csv")
    od["date"] = od["timestamp"].str.slice(0, 10)
    od = od.sort_values("date").reset_index(drop=True)

    fd = pd.read_csv(DATA_DIR / "OBEROIRLTY_FUT_day.csv")
    fd["date"] = fd["timestamp"].str.slice(0, 10)
    fd = fd.sort_values("date").reset_index(drop=True)
    od = od.merge(fd[["date", "close", "volume", "oi"]].rename(columns={"close": "fc", "volume": "fv", "oi": "foi"}), on="date", how="left")

    # Peer daily returns for Yesterday Sector Lead-Lag (strictly t-1)
    peer_d = []
    for sym in ["PRESTIGE", "GODREJPROP", "LODHA"]:
        pdf = pd.read_csv(DATA_DIR / f"{sym}_day.csv")
        pdf["date"] = pdf["timestamp"].str.slice(0, 10)
        pdf = pdf.sort_values("date").reset_index(drop=True)
        pdf[f"{sym}_ret1"] = pdf["close"].pct_change(1) * 100.0
        peer_d.append(pdf[["date", f"{sym}_ret1"]])
    pm = peer_d[0].merge(peer_d[1], on="date", how="outer").merge(peer_d[2], on="date", how="outer")
    pm["peer_avg_ret1"] = pm[["PRESTIGE_ret1", "GODREJPROP_ret1", "LODHA_ret1"]].mean(axis=1)
    od = od.merge(pm[["date", "peer_avg_ret1"]], on="date", how="left")

    c, h, l, o, v = od["close"], od["high"], od["low"], od["open"], od["volume"]
    ret1 = c.pct_change(1) * 100.0
    ret3 = c.pct_change(3) * 100.0
    ret5 = c.pct_change(5) * 100.0
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    dist_ema20 = (c - ema20) / ema20 * 100.0
    dist_ema50 = (c - ema50) / ema50 * 100.0
    vr10 = (v / v.rolling(10).mean()) * 100.0
    vr3_vs_20 = (v.rolling(3).mean() / v.rolling(20).mean()) * 100.0
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    obv_z20 = (obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, np.nan)
    adx14, pdi14, mdi14 = compute_adx(h, l, c, 14)

    # Consecutive down / up days before today
    down_streak = (ret1 < 0).astype(int)
    consec_dn = down_streak * (down_streak.groupby((down_streak != down_streak.shift()).cumsum()).cumcount() + 1)
    up_streak = (ret1 > 0).astype(int)
    consec_up = up_streak * (up_streak.groupby((up_streak != up_streak.shift()).cumsum()).cumcount() + 1)

    # Yesterday relative return vs peers & vs Nifty
    nd = pd.read_csv(DATA_DIR / "NIFTY50_day.csv")
    nd["date"] = nd["timestamp"].str.slice(0, 10)
    nd = nd.sort_values("date").reset_index(drop=True)
    nd["n_ret1"] = nd["close"].pct_change(1) * 100.0
    nd["n_ret5"] = nd["close"].pct_change(5) * 100.0
    od = od.merge(nd[["date", "n_ret1", "n_ret5"]], on="date", how="left")

    # OI velocity: 2-day roll-safe OI change
    oi_2d = (od["foi"].pct_change(2) * 100.0)
    oi_2d_clean = oi_2d.where(oi_2d.abs() <= 40.0, np.nan)
    # Futures volume z-score vs 20d
    fv_z = (od["fv"] / od["fv"].rolling(20).mean()) * 100.0

    ext = pd.DataFrame({
        "date": od["date"],
        "p_ret5": ret5.shift(1),
        "p_dist_ema20": dist_ema20.shift(1),
        "p_dist_ema50": dist_ema50.shift(1),
        "p_vr3_20": vr3_vs_20.shift(1),
        "p_obv_z20": obv_z20.shift(1),
        "p_adx14_d": adx14.shift(1),
        "p_di_diff_d": (pdi14 - mdi14).shift(1),
        "p_consec_dn": consec_dn.shift(1),
        "p_consec_up": consec_up.shift(1),
        "p_peer_ret1": od["peer_avg_ret1"].shift(1),
        "p_rel_peer1": (ret1 - od["peer_avg_ret1"]).shift(1),
        "p_n_ret1": od["n_ret1"].shift(1),
        "p_n_ret5": od["n_ret5"].shift(1),
        "p_rel_n1": (ret1 - od["n_ret1"]).shift(1),
        "p_oi_2d": oi_2d_clean.shift(1),
        "p_fut_vr20": fv_z.shift(1),
        "p_vr_t2": vr10.shift(2),  # 2 days ago volume ratio!
        "p_ret_t2": ret1.shift(2),
    })

    sess = sess.merge(ext, on="date", how="left")
    sess["half"] = sess["date"].str.slice(0, 4) + np.where(sess["date"].str.slice(5, 7) <= "06", "-H1", "-H2")

    # Intraday PDH/PDL sweeps on first 15m/30m + mid-day levels
    sweep_up_fail, sweep_dn_reclaim, b0_above_pdh, b0_below_pdl = [], [], [], []
    for _, row in sess.iterrows():
        df = p15_days.get(row["date"])
        if df is None or len(df) < 3:
            sweep_up_fail.append(False); sweep_dn_reclaim.append(False)
            b0_above_pdh.append(False); b0_below_pdl.append(False)
            continue
        b0, b1 = df.iloc[0], df.iloc[1]
        ph, pl = float(row["prev_high"]), float(row["prev_low"])
        # Liquidity sweep: pokes above prev_high in bar0, closes back below prev_high (or bar1 closes below b0_open)
        sweep_up_fail.append((float(b0["high"]) > ph) and (float(b0["close"]) < ph))
        sweep_dn_reclaim.append((float(b0["low"]) < pl) and (float(b0["close"]) > pl))
        b0_above_pdh.append(float(b0["close"]) > ph)
        b0_below_pdl.append(float(b0["close"]) < pl)

    sess["sweep_pdh_fail"] = sweep_up_fail
    sess["sweep_pdl_reclaim"] = sweep_dn_reclaim
    sess["b0_gt_pdh"] = b0_above_pdh
    sess["b0_lt_pdl"] = b0_below_pdl
    return sess, p15_days, p5_days


def print_is_feature_separation(sess: pd.DataFrame):
    print("=== 1. STRICT IN-SAMPLE FORENSICS: WHAT SEPARATES BIG UP / BIG DN / NORMAL? ===")
    is_s = sess[~sess["is_oos"]].copy()
    up = is_s[is_s["ret_0915_eod"] >= 2.2]
    dn = is_s[is_s["ret_0915_eod"] <= -2.2]
    nm = is_s[is_s["ret_0915_eod"].abs() < 1.2]
    print(f"IS Sample Counts: BIG UP (>=+2.2%) n={len(up)} | BIG DN (<=-2.2%) n={len(dn)} | FLAT (<1.2%) n={len(nm)}\n")

    cols = [
        "gap_pct", "p_bbw", "p_atr_pct", "p_vr10_d", "p_vr_t2", "p_vr3_20", "p_fut_vr20",
        "p_rng_atr", "p_clv", "p_cmf5", "p_cmf20", "p_lw", "p_uw", "p_rsi14", "p_macd_hist",
        "p_ret1_d", "p_ret3", "p_ret5", "p_dist_ema20", "p_dist_ema50", "p_obv_z20", "p_adx14_d",
        "p_di_diff_d", "p_consec_dn", "p_consec_up", "p_peer_ret1", "p_rel_peer1", "p_n_ret1",
        "p_n_rsi14", "p_rel_n1", "p_oi_2d", "p_oi_5d", "p_basis_z", "p_fut_spot_z",
        "b0_vp", "b0_pos", "b0_ret", "m5_block_rat", "m5_delta_030",
    ]
    rows = []
    for c in cols:
        if c not in is_s.columns:
            continue
        mu_u, mu_d, mu_n = up[c].mean(), dn[c].mean(), nm[c].mean()
        sd = is_s[c].std()
        z_ud = abs(mu_u - mu_d) / sd if (sd and not pd.isna(sd) and sd > 0) else 0.0
        rows.append((z_ud, c, mu_u, mu_d, mu_n))
    rows.sort(reverse=True)
    print(f"  {'Feature':<16} | {'|U-D|/sd':>8} | {'BIG UP':>9} | {'BIG DN':>9} | {'FLAT':>9}")
    print("  " + "-" * 62)
    for z, c, u, d, n in rows[:22]:
        print(f"  {c:<16} | {z:8.2f} | {u:+9.2f} | {d:+9.2f} | {n:+9.2f}")


def main():
    sess, p15_days, p5_days = build_forensic_table()
    smap = sess.set_index("date").to_dict(orient="index")

    print_is_feature_separation(sess)

    print("\n=== 2. TIME-OF-DAY & DAY-OF-WEEK DRIFT CURVES (IS vs OOS) ===")
    times = ["09:45", "10:30", "11:30", "12:30", "13:30", "14:30", "15:15"]
    for sname, sub in [("IS", sess[~sess["is_oos"]]), ("OOS", sess[sess["is_oos"]])]:
        pts = []
        for t in times:
            vals = []
            for d in sub["date"]:
                df = p15_days[d]
                m = df[df["hhmm"] == t]
                if len(m): vals.append((float(m.iloc[0]["close"]) - float(df.iloc[0]["open"])) / float(df.iloc[0]["open"]) * 100.0)
            arr = np.array(vals)
            pts.append(f"{t}:{arr.mean():+.2f}%({(arr>0).mean()*100:.0f}%)")
        print(f"  [{sname} 09:15->HH:MM] " + " | ".join(pts))

    print("\n  Day-of-Week O->C Drift:")
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for dow in range(5):
        g = sess[sess["dow"] == dow]
        gi, go = g[~g["is_oos"]], g[g["is_oos"]]
        print(f"    {names[dow]}: IS(n={len(gi):3d})={gi['ret_0915_eod'].mean():+.2f}%({(gi['ret_0915_eod']>0).mean()*100:4.1f}%) | OOS(n={len(go):2d})={go['ret_0915_eod'].mean():+.2f}%({(go['ret_0915_eod']>0).mean()*100:4.1f}%)")

    print("\n=== 3. TARGETED HYPOTHESES FROM OBEROIRLTY PRINTS (LIQUIDITY SWEEPS / PEER CATCHUP / VOL WAKEUP) ===")
    tests = [
        ("PE: PDH Sweep & Close<PDH -> 09:30 PE TP2%", "SHORT", 1, 2.0, sess["sweep_pdh_fail"]),
        ("CE: PDL Sweep & Close>PDL -> 09:30 CE TP2%", "LONG", 1, 2.0, sess["sweep_pdl_reclaim"]),
        ("CE: Vol Wakeup (p_vr<80 & b0_vp>=160 & pos>=0.6)->0930 CE", "LONG", 1, 2.0, (sess["p_vr10_d"] < 80) & (sess["b0_vp"] >= 160) & (sess["b0_pos"] >= 0.60)),
        ("PE: Vol Wakeup Red(p_vr<80 & b0_vp>=160 & pos<=0.4)->PE", "SHORT", 1, 2.0, (sess["p_vr10_d"] < 80) & (sess["b0_vp"] >= 160) & (sess["b0_pos"] <= 0.40)),
        ("CE: Lagged Realty Yest (rel_peer1<-1.0 & peer>0.5)->0915 CE", "LONG", 0, 2.0, (sess["p_rel_peer1"] < -1.0) & (sess["p_peer_ret1"] > 0.5)),
        ("PE: Led Realty Yest    (rel_peer1>+1.0 & peer<0)  ->0915 PE", "SHORT", 0, 2.0, (sess["p_rel_peer1"] > 1.0) & (sess["p_peer_ret1"] < 0)),
        ("CE: 3+ Down Streak (p_consec_dn>=3) -> 09:15 CE TP2%", "LONG", 0, 2.0, sess["p_consec_dn"] >= 3),
        ("PE: 3+ Up Streak   (p_consec_up>=3) -> 09:15 PE TP2%", "SHORT", 0, 2.0, sess["p_consec_up"] >= 3),
        ("PE: High Fut Vol Surge (p_fut_vr20>=130 & ret1>0)->0915 PE", "SHORT", 0, 2.0, (sess["p_fut_vr20"] >= 130) & (sess["p_ret1_d"] > 0)),
        ("CE: High Fut Vol Surge (p_fut_vr20>=130 & ret1<0)->0915 CE", "LONG", 0, 2.0, (sess["p_fut_vr20"] >= 130) & (sess["p_ret1_d"] < 0)),
        ("PE: Overbought EMA20 (>+4%) & Gap>0 -> 09:15 PE TP2%", "SHORT", 0, 2.0, (sess["p_dist_ema20"] > 4.0) & (sess["gap_pct"] > 0)),
        ("CE: Oversold EMA20 (<-4%) & 0915>VWAP -> 09:30 CE TP2%", "LONG", 1, 2.0, (sess["p_dist_ema20"] < -4.0) & (sess["b0_vwap_d"] > 0)),
        ("PE: Thu/Fri & Gap>0.15 -> 09:15 PE TP2%", "SHORT", 0, 2.0, sess["dow"].isin([3, 4]) & (sess["gap_pct"] > 0.15)),
        ("CE: Mon/Tue & Gap<-0.3 -> 09:15 CE TP2%", "LONG", 0, 2.0, sess["dow"].isin([0, 1]) & (sess["gap_pct"] < -0.3)),
    ]
    for lbl, d_dir, eb, tp, cond in tests:
        dates = sess.loc[cond.fillna(False), "date"].tolist()
        pf.show(lbl, simulate_trades(dates, p15_days, smap, d_dir, eb, 0.85, tp, "15:15", 0.08, OOS_CUTOFF))

    print("\n=== 4. FORENSIC IS-ONLY MINER ON NEW FEATURES (min IS n=25, WR>=65%) ===")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(0, "09:15"), (1, "09:30")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0"), (None, "EOD")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p15_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")

    feats = {
        "dist20>2": sess["p_dist_ema20"] > 2.0, "dist20<-2": sess["p_dist_ema20"] < -2.0,
        "dist50>3": sess["p_dist_ema50"] > 3.0, "dist50<-3": sess["p_dist_ema50"] < -3.0,
        "vr3_20>110": sess["p_vr3_20"] > 110, "vr3_20<85": sess["p_vr3_20"] < 85,
        "obv_z>0.5": sess["p_obv_z20"] > 0.5, "obv_z<-0.5": sess["p_obv_z20"] < -0.5,
        "futvr>=120": sess["p_fut_vr20"] >= 120, "futvr<=80": sess["p_fut_vr20"] <= 80,
        "relPeer1<-0.5": sess["p_rel_peer1"] < -0.5, "relPeer1>0.5": sess["p_rel_peer1"] > 0.5,
        "relN1<-0.5": sess["p_rel_n1"] < -0.5, "relN1>0.5": sess["p_rel_n1"] > 0.5,
        "consecDn>=2": sess["p_consec_dn"] >= 2, "consecUp>=2": sess["p_consec_up"] >= 2,
        "n_ret5>1": sess["p_n_ret5"] > 1.0, "n_ret5<-1": sess["p_n_ret5"] < -1.0,
        "adx<20": sess["p_adx14_d"] < 20, "adx>=25": sess["p_adx14_d"] >= 25,
        "p_bbw>=13": sess["p_bbw"] >= 13, "p_bbw<11": sess["p_bbw"] < 11,
        "p_uw>=0.3": sess["p_uw"] >= 0.3, "p_lw>=0.3": sess["p_lw"] >= 0.3,
        "gap>0.15": sess["gap_pct"] > 0.15, "gap<-0.2": sess["gap_pct"] < -0.2,
        "b0_pos>=0.6": sess["b0_pos"] >= 0.6, "b0_pos<=0.4": sess["b0_pos"] <= 0.4,
        "b0_vp>=140": sess["b0_vp"] >= 140,
    }
    keys = list(feats.keys())
    masks = {k: feats[k].fillna(False).values for k in keys}
    is_m, oos_m = (~sess["is_oos"]).values, sess["is_oos"].values
    dates_arr = sess["date"].values

    for d_dir in ["LONG", "SHORT"]:
        cands = []
        for elab in ["09:15", "09:30"]:
            for clab in ["TP1.5", "TP2.0", "EOD"]:
                pnl = pre[(d_dir, elab, clab)].reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    if elab == "09:15" and keys[i].startswith("b0"): continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:15" and keys[j].startswith("b0"): continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 25 or len(vo) < 12: continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 65.0 and pfi >= 1.65:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules met IS>=65% & PF>=1.65.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["pf_oos", "wr_oos"], ascending=False)
        print(f"  {d_dir}: {len(cdf)} IS>=65% rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={(cdf['pf_oos']>=1.50).mean()*100:.1f}%")
        for _, r in cdf.head(10).iterrows():
            print(f"    {r['rule']:<46} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


if __name__ == "__main__":
    main()
