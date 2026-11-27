#!/usr/bin/env python3
"""
Deep Retrospective & 70% Win-Rate Quest on NSE:GODREJPROP.
Strictly zero-lookahead IS (< 2025-11-27) vs Blind OOS (>= 2025-11-27).

Checks:
1. Year-by-year & Half-year regime anatomy (why IS shorts failed OOS).
2. M1 Momentum Breakout neighborhood, SL/TP, Partial+BE, and RSI/MACD/OI/Peer filters.
3. 5m Pullback/ORB microstructure using 36,908 5m bars (2y IS/OOS).
4. Full 3-year Futures OI regime behavior (745 daily OI bars!).
5. Expanded IS-only high-WR miner + mid-day VWAP/MACD continuation styles.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SKILL_ROOT = Path("/Users/sree/.agents/skills/fno-algo-decoder")
sys.path.insert(0, str(SKILL_ROOT))

from lib.data_loader import build_session_table, load_15m_clean, load_5m_clean
from lib.indicators import compute_adx, compute_macd, compute_rsi
from lib.simulator import calc_stats, fmt_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def build_godrej_enriched() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    sess, p_days = build_session_table("GODREJPROP", DATA_DIR, OOS_CUTOFF, peers=["PRESTIGE", "LODHA", "OBEROIRLTY"])

    # Compute 15m continuous MACD / RSI / EMA20 cleanly
    g15 = load_15m_clean(DATA_DIR / "GODREJPROP_15m.csv")
    g15["rsi15"] = compute_rsi(g15["close"], 14)
    _, _, mh15 = compute_macd(g15["close"], 12, 26, 9)
    g15["mh15"] = mh15 / g15["close"] * 100.0
    tp = (g15["high"] + g15["low"] + g15["close"]) / 3.0
    g15["tpv"] = tp * g15["volume"]
    g15["vwap"] = g15.groupby("date")["tpv"].cumsum() / g15.groupby("date")["volume"].cumsum().replace(0, np.nan)
    g_map = {d: g.reset_index(drop=True) for d, g in g15.groupby("date")}

    b0_rsi, b0_mh, b1_mh_rise = [], [], []
    for d in sess["date"]:
        df = g_map.get(d)
        if df is None or len(df) < 2:
            b0_rsi.append(np.nan); b0_mh.append(np.nan); b1_mh_rise.append(False)
        else:
            b0_rsi.append(float(df.iloc[0]["rsi15"]))
            b0_mh.append(float(df.iloc[0]["mh15"]))
            b1_mh_rise.append(float(df.iloc[1]["mh15"]) > float(df.iloc[0]["mh15"]))

    sess["b0_rsi15"] = b0_rsi
    sess["b0_mh15"] = b0_mh
    sess["b1_mh15_rise"] = b1_mh_rise
    return sess, g_map


def show(label: str, df: pd.DataFrame):
    sa = calc_stats(df)
    si = calc_stats(df[~df["is_oos"]]) if len(df) else calc_stats(df)
    so = calc_stats(df[df["is_oos"]]) if len(df) else calc_stats(df)
    hy_p = sum(calc_stats(g)["net"] > 0 for _, g in df.groupby("half")) if len(df) else 0
    hy_t = int(df["half"].nunique()) if len(df) else 0
    print(f"  {label:<52} | ALL[{fmt_stats(sa)}] | IS[WR={si['wr']:4.1f}% PF={si['pf']:4.2f}({si['n']:2d})] | OOS[WR={so['wr']:4.1f}% PF={so['pf']:4.2f} Net={so['net']:+5.1f}%({so['n']:2d})] HY={hy_p}/{hy_t}")


def main():
    sess, p_days = build_godrej_enriched()
    smap = sess.set_index("date").to_dict(orient="index")

    print("=== 1. GODREJPROP REGIME ANATOMY BY HALF-YEAR (WHY SHORTS FLIPPED IN OOS) ===")
    sess["half"] = sess["date"].str.slice(0, 4) + np.where(sess["date"].str.slice(5, 7) <= "06", "-H1", "-H2")
    for h, g in sess.groupby("half"):
        print(f"  {h} (n={len(g):3d}): MeanGap={g['gap_pct'].mean():+.2f}% Mean O->C={g['ret_0915_eod'].mean():+.2f}% Up%={(g['ret_0915_eod']>0).mean()*100:4.1f}% ATR%={g['p_atr_pct'].median():.2f}%")

    print("\n=== 2. FULL 3-YEAR FUTURES OI REGIMES (GODREJPROP_FUT_day.csv) ===")
    fut = sess[sess["p_fut_oi_chg"].notna()].copy()
    print(f"Futures OI days available: {len(fut)} (IS={(~fut['is_oos']).sum()}, OOS={fut['is_oos'].sum()})")
    for lbl, c in [
        ("Prev Long Buildup  (Ret>+0.5 & OI>+2%)", (fut["p_ret1"] > 0.5) & (fut["p_fut_oi_chg"] > 2.0)),
        ("Prev Short Buildup (Ret<-0.5 & OI>+2%)", (fut["p_ret1"] < -0.5) & (fut["p_fut_oi_chg"] > 2.0)),
        ("Prev Short Covering(Ret>+0.5 & OI<-2%)", (fut["p_ret1"] > 0.5) & (fut["p_fut_oi_chg"] < -2.0)),
        ("Prev Long Unwinding(Ret<-0.5 & OI<-2%)", (fut["p_ret1"] < -0.5) & (fut["p_fut_oi_chg"] < -2.0)),
        ("Heavy OI Spike (>+5% prev day)", fut["p_fut_oi_chg"] > 5.0),
    ]:
        g = fut[c]
        gi, go = g[~g["is_oos"]], g[g["is_oos"]]
        print(f"  {lbl:<40}: ALL(n={len(g):3d}) O->C={g['ret_0915_eod'].mean():+.2f}% Up={(g['ret_0915_eod']>0).mean()*100:4.1f}% | IS={gi['ret_0915_eod'].mean():+.2f}%({len(gi)}) | OOS={go['ret_0915_eod'].mean():+.2f}%({len(go)})")

    print("\n=== 3. RETROSPECTIVE ON M1 (ORB15 > VWAP BREAKOUT CE) — CAN IT HIT 70% WR? ===")
    m1 = (sess["b0_pos"] >= 0.65) & (sess["b0_vp"] >= 125.0) & (sess["b0_ret"] > 0.3) & (sess["b0_vwap_d"] > 0.0)
    m1_dates = sess.loc[m1, "date"].tolist()
    print("--- 3A. Exit & SL/TP & Partial+BE Grid on M1 ---")
    for lbl, sl, tp, ex, ptp in [
        ("M1 Base (SL0.75 TP2.5%)", 0.75, 2.5, "15:15", None),
        ("M1 SL1.00 TP2.5%", 1.00, 2.5, "15:15", None),
        ("M1 SL1.00 TP1.5%", 1.00, 1.5, "15:15", None),
        ("M1 SL1.00 TP1.2%", 1.00, 1.2, "15:15", None),
        ("M1 SL0.75 TP1.5%", 0.75, 1.5, "15:15", None),
        ("M1 SL0.85 EOD", 0.85, None, "15:15", None),
        ("M1 SL0.85 Exit13:30", 0.85, None, "13:30", None),
        ("M1 Book 50%@+0.8%, BE, TP2.5% (SL0.85)", 0.85, 2.5, "15:15", (0.8, 0.5)),
        ("M1 Book 50%@+1.0%, BE, TP2.5% (SL1.00)", 1.00, 2.5, "15:15", (1.0, 0.5)),
        ("M1 Book 50%@+0.8%, BE, EOD (SL1.00)", 1.00, None, "15:15", (0.8, 0.5)),
    ]:
        show(lbl, simulate_trades(m1_dates, p_days, smap, "LONG", 1, sl, tp, ex, 0.08, OOS_CUTOFF, partial_tp=ptp))

    print("\n--- 3B. Neighborhood Check: Relaxing/Tightening M1 + Peer/NIFTY/RSI/MACD Overlays ---")
    for lbl, cond in [
        ("vp>=110 & pos>=0.60 & b0_ret>0.2 (SL0.85 TP2.0%)", (sess["b0_vp"] >= 110) & (sess["b0_pos"] >= 0.60) & (sess["b0_ret"] > 0.2)),
        ("vp>=125 & pos>=0.65 (SL0.85 TP2.0%)", (sess["b0_vp"] >= 125) & (sess["b0_pos"] >= 0.65)),
        ("vp>=125 & pos>=0.65 & n_b0>0 (SL0.85 TP2.0%)", (sess["b0_vp"] >= 125) & (sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] > 0)),
        ("vp>=125 & pos>=0.65 & peers0>0 (SL0.85 TP2.0%)", (sess["b0_vp"] >= 125) & (sess["b0_pos"] >= 0.65) & (sess["peer_b0_ret"] > 0)),
        ("vp>=110 & pos>=0.60 & relPeers>0 (SL0.85 TP2.0%)", (sess["b0_vp"] >= 110) & (sess["b0_pos"] >= 0.60) & (sess["rel_peers_0"] > 0)),
        ("M1 + p_rsi14 < 65 (SL0.85 TP2.0%)", m1 & (sess["p_rsi14"] < 65)),
        ("M1 + p_macd_hist > 0 (SL0.85 TP2.0%)", m1 & (sess["p_macd_hist"] > 0)),
        ("M1 + p_vr10 >= 100 (SL0.85 TP2.0%)", m1 & (sess["p_vr10"] >= 100)),
        ("M1 + p_fut_oi_chg > 0 (SL0.85 TP2.0%)", m1 & (sess["p_fut_oi_chg"] > 0)),
        ("M1 + b0_mh15 > 0 (SL0.85 TP2.0%)", m1 & (sess["b0_mh15"] > 0)),
    ]:
        dates = sess.loc[cond.fillna(False), "date"].tolist()
        show(lbl, simulate_trades(dates, p_days, smap, "LONG", 1, 0.85, 2.0, "15:15", 0.08, OOS_CUTOFF))

    print("\n=== 4. ALTERNATIVE STYLES ON GODREJPROP (GAP REVERSAL / MID-DAY / 5M PULLBACKS) ===")
    # A. Gap-Down / Gap-Up variants
    for lbl, d_dir, cond, tp_p in [
        ("MR1b: Gap<-0.5% & b0_pos>=0.50 -> 09:30 CE", "LONG", (sess["gap_pct"] < -0.5) & (sess["b0_pos"] >= 0.50), 2.0),
        ("MR1c: Gap<-0.5% & b0>vwap -> 09:30 CE", "LONG", (sess["gap_pct"] < -0.5) & (sess["b0_vwap_d"] > 0), 2.0),
        ("MR1d: Gap<-0.8% -> 09:15 Open CE (SL1.0ATR TP2%)", "LONG", (sess["gap_pct"] < -0.8), 2.0),
        ("Gap>+0.4% & b0_pos>=0.55 -> 09:30 CE", "LONG", (sess["gap_pct"] > 0.4) & (sess["b0_pos"] >= 0.55), 2.0),
        ("p_bbw<10.5 & gap>0.3 -> 09:30 CE (EOD)", "LONG", (sess["p_bbw"] < 10.5) & (sess["gap_pct"] > 0.3), None),
        ("Weak 09:15 (pos<=0.35 & vp>=125) -> 09:30 PE TP2%", "SHORT", (sess["b0_pos"] <= 0.35) & (sess["b0_vp"] >= 125), 2.0),
        ("Gap<-0.5% & b0_pos<=0.35 -> 09:30 PE TP2%", "SHORT", (sess["gap_pct"] < -0.5) & (sess["b0_pos"] <= 0.35), 2.0),
    ]:
        eb = 0 if "09:15 Open" in lbl else 1
        show(lbl, simulate_trades(sess.loc[cond.fillna(False), "date"].tolist(), p_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF))

    # B. 5m Pullback after M1 ORB vs Direct 5m ORB (2024-11-27 -> 2026-11-27)
    g5 = load_5m_clean(DATA_DIR / "GODREJPROP_5m.csv")
    tp5 = (g5["high"] + g5["low"] + g5["close"]) / 3.0
    g5["vwap"] = (tp5 * g5["volume"]).groupby(g5["date"]).cumsum() / g5.groupby("date")["volume"].cumsum().replace(0, np.nan)
    g5["ema9"] = g5["close"].ewm(span=9, adjust=False).mean()
    g5_days = {d: g.reset_index(drop=True) for d, g in g5.groupby("date")}

    print("\n--- 4B. 5m Microstructure Timing (2y data: 2024-11-27 -> 2026-11-27) ---")
    # Direct 09:30 M1 on 5m-era days vs waiting for 5m pullback near VWAP/EMA9 between 09:30-10:45!
    res_5m_direct, res_5m_pb, res_5m_orb_ce, res_5m_orb_pe = [], [], [], []
    for d in sorted(g5_days.keys()):
        if d not in smap:
            continue
        df5, sm = g5_days[d], smap[d]
        atr_pct = sm["p_atr_pct"]
        # 5m ORB bar 0
        b0 = df5.iloc[0]
        r0 = (b0["close"] - b0["open"]) / b0["open"] * 100.0
        p0 = (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6)
        for cond, d_dir, store in [(r0 > 0.35 and p0 >= 0.70, "LONG", res_5m_orb_ce), (r0 < -0.35 and p0 <= 0.30, "SHORT", res_5m_orb_pe)]:
            if cond:
                e = float(df5.iloc[1]["open"])
                sl = e * (1 - 0.75 * atr_pct / 100.0) if d_dir == "LONG" else e * (1 + 0.75 * atr_pct / 100.0)
                tp = e * 1.02 if d_dir == "LONG" else e * 0.98
                ex = float(df5.iloc[-1]["close"])
                for j in range(1, len(df5)):
                    hi, lo = float(df5.iloc[j]["high"]), float(df5.iloc[j]["low"])
                    if d_dir == "LONG":
                        if lo <= sl: ex = sl; break
                        if hi >= tp: ex = tp; break
                    else:
                        if hi >= sl: ex = sl; break
                        if lo <= tp: ex = tp; break
                raw = (ex - e) / e * 100.0 if d_dir == "LONG" else (e - ex) / e * 100.0
                store.append({"date": d, "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"), "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - 0.08})

        # M1 5m comparison
        if (sm["b0_pos"] >= 0.65) and (sm["b0_vp"] >= 125.0) and (sm["b0_ret"] > 0.3) and (sm["b0_vwap_d"] > 0.0):
            # 09:30 is bar index 3 in 5m (09:15,20,25,30)
            e = float(df5.iloc[3]["open"])
            sl = e * (1 - 0.85 * atr_pct / 100.0)
            tp = e * 1.02
            ex = float(df5.iloc[-1]["close"])
            for j in range(3, len(df5)):
                if float(df5.iloc[j]["low"]) <= sl: ex = sl; break
                if float(df5.iloc[j]["high"]) >= tp: ex = tp; break
            res_5m_direct.append({"date": d, "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"), "is_oos": d >= OOS_CUTOFF, "net_pnl": (ex - e) / e * 100.0 - 0.08})

            # Wait for 5m dip to touch/near VWAP or EMA9 then green close (09:30..11:00 -> bars 3..21)
            for k in range(3, min(21, len(df5) - 1)):
                bk = df5.iloc[k]
                if bk["low"] <= max(bk["vwap"] * 1.001, bk["ema9"] * 1.001) and bk["close"] > bk["open"] and bk["close"] > bk["vwap"]:
                    e2 = float(df5.iloc[k + 1]["open"])
                    sl2 = e2 * (1 - 0.85 * atr_pct / 100.0)
                    tp2 = e2 * 1.02
                    ex2 = float(df5.iloc[-1]["close"])
                    for j in range(k + 1, len(df5)):
                        if float(df5.iloc[j]["low"]) <= sl2: ex2 = sl2; break
                        if float(df5.iloc[j]["high"]) >= tp2: ex2 = tp2; break
                    res_5m_pb.append({"date": d, "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"), "is_oos": d >= OOS_CUTOFF, "net_pnl": (ex2 - e2) / e2 * 100.0 - 0.08})
                    break

    for lbl, arr in [
        ("5m ORB Strong Green -> 09:20 CE TP2%", res_5m_orb_ce),
        ("5m ORB Strong Red   -> 09:20 PE TP2%", res_5m_orb_pe),
        ("M1 5m-Era Direct 09:30 CE TP2%", res_5m_direct),
        ("M1 Wait 5m VWAP/EMA9 Pullback Green CE TP2%", res_5m_pb),
    ]:
        show(lbl, pd.DataFrame(arr) if arr else pd.DataFrame(columns=["date", "half", "is_oos", "net_pnl"]))

    print("\n=== 5. BROAD IS-ONLY 2-FEATURE MINER (min IS n=25, IS WR>=65% -> BLIND OOS CHECK) ===")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(1, "09:30"), (2, "09:45")]:
            for tp_p, clab in [(1.2, "TP1.2"), (1.5, "TP1.5"), (2.0, "TP2.0"), (None, "EOD")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")

    feats = {
        "p_bbw<11": sess["p_bbw"] < 11, "p_bbw>=14": sess["p_bbw"] >= 14,
        "p_z>0": sess["p_z_ema20"] > 0, "p_z<0": sess["p_z_ema20"] < 0,
        "p_vr>=105": sess["p_vr10"] >= 105, "p_vr<=80": sess["p_vr10"] <= 80,
        "p_rsi<45": sess["p_rsi14"] < 45, "p_rsi>58": sess["p_rsi14"] > 58,
        "p_mh>0": sess["p_macd_hist"] > 0, "p_mh<0": sess["p_macd_hist"] < 0,
        "p_adx>=25": sess["p_adx14"] >= 25, "p_di>0": sess["p_di_diff"] > 0, "p_di<0": sess["p_di_diff"] < 0,
        "p_fut_oi>0": sess["p_fut_oi_chg"] > 0, "p_fut_oi<0": sess["p_fut_oi_chg"] < 0,
        "p_n_rsi<45": sess["p_n_rsi14"] < 45, "p_n_rsi>55": sess["p_n_rsi14"] > 55,
        "gap>0.2": sess["gap_pct"] > 0.2, "gap<-0.3": sess["gap_pct"] < -0.3,
        "b0_pos>=0.60": sess["b0_pos"] >= 0.60, "b0_pos<=0.40": sess["b0_pos"] <= 0.40,
        "b0_vp>=115": sess["b0_vp"] >= 115, "b0>vwap": sess["b0_vwap_d"] > 0, "b0<vwap": sess["b0_vwap_d"] < 0,
        "n_b0>0": sess["n_b0_ret"] > 0, "n_b0<0": sess["n_b0_ret"] < 0,
        "peers0>0": sess["peer_b0_ret"] > 0, "peers0<0": sess["peer_b0_ret"] < 0,
        "b01_pos>=0.60": sess["b01_pos"] >= 0.60, "b01_pos<=0.40": sess["b01_pos"] <= 0.40,
    }
    keys = list(feats.keys())
    masks = {k: feats[k].fillna(False).values for k in keys}
    is_m, oos_m = (~sess["is_oos"]).values, sess["is_oos"].values
    dates_arr = sess["date"].values

    for d_dir in ["LONG", "SHORT"]:
        cands = []
        for elab in ["09:30", "09:45"]:
            for clab in ["TP1.2", "TP1.5", "TP2.0", "EOD"]:
                pnl = pre[(d_dir, elab, clab)].reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    if elab == "09:30" and keys[i].startswith("b01"): continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:30" and keys[j].startswith("b01"): continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 25 or len(vo) < 12: continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 65.0 and pfi >= 1.60:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules met IS WR>=65% & PF>=1.60.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["wr_oos", "pf_oos"], ascending=False)
        print(f"  {d_dir}: {len(cdf)} IS>=65% WR rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={(cdf['pf_oos']>=1.50).mean()*100:.1f}%")
        for _, r in cdf.head(10).iterrows():
            print(f"    {r['rule']:<48} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


if __name__ == "__main__":
    main()
