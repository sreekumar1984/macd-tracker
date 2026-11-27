#!/usr/bin/env python3
"""
Deep Retrospective & 70% Probability Hunt on NSE:LODHA.
Strict IS (< 2025-11-27) vs Blind OOS (>= 2025-11-27).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/sree/macd_momentum_tracker/research")
sys.path.insert(0, "/Users/sree/.agents/skills/fno-algo-decoder")

import probe_institutional_flows as pf
from lib.data_loader import load_5m_clean
from lib.simulator import calc_stats, fmt_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def main():
    sess, p15_days, p5_days = pf.build_institutional_table("LODHA", ["PRESTIGE", "GODREJPROP", "OBEROIRLTY"])
    smap = sess.set_index("date").to_dict(orient="index")
    sess["half"] = sess["date"].str.slice(0, 4) + np.where(sess["date"].str.slice(5, 7) <= "06", "-H1", "-H2")

    print("=== 1. LODHA HALF-YEAR REGIMES ===")
    for h, g in sess.groupby("half"):
        print(f"  {h} (n={len(g):3d}): Gap={g['gap_pct'].mean():+.2f}% O->C={g['ret_0915_eod'].mean():+.2f}% Up%={(g['ret_0915_eod']>0).mean()*100:4.1f}% ATR%={g['p_atr_pct'].median():.2f}%")

    print("\n=== 2. LODHA S1 TIGHT-BBW NEIGHBORHOOD + SL/TP + 0.15% STRESS ===")
    for bbw_th in [8.0, 9.0, 10.0, 11.0, 12.0]:
        dates = sess.loc[(sess["p_bbw"] < bbw_th).fillna(False), "date"].tolist()
        df = simulate_trades(dates, p15_days, smap, "SHORT", 0, 0.75, 1.5, "15:15", 0.08, OOS_CUTOFF)
        pf.show(f"S1 p_bbw < {bbw_th:4.1f}% -> 09:15 PE (SL0.75 TP1.5%)", df)
    s1_d = sess.loc[(sess["p_bbw"] < 9.0).fillna(False), "date"].tolist()
    df_s1_15 = simulate_trades(s1_d, p15_days, smap, "SHORT", 0, 0.75, 1.5, "15:15", 0.15, OOS_CUTOFF)
    pf.show("S1 p_bbw < 9.0% [0.15% cost]", df_s1_15)
    for h, g in df_s1_15.groupby("half"):
        st = calc_stats(g)
        print(f"      {h}: n={st['n']:2d} WR={st['wr']:5.1f}% PF={st['pf']:4.2f} Net={st['net']:+5.1f}%")

    print("\n=== 3. LODHA S4 (POS MACD vs WEAK NIFTY RSI) NEIGHBORHOOD + EXIT ===")
    for n_rsi in [42, 45, 48, 50]:
        dates = sess.loc[((sess["p_macd_hist"] > 0) & (sess["p_n_rsi14"] < n_rsi)).fillna(False), "date"].tolist()
        pf.show(f"S4 p_mh>0 & n_rsi<{n_rsi} -> 09:30 PE TP2%", simulate_trades(dates, p15_days, smap, "SHORT", 1, 0.75, 2.0, "15:15", 0.08, OOS_CUTOFF))
        pf.show(f"S4 p_mh>0 & n_rsi<{n_rsi} -> 09:30 PE EOD", simulate_trades(dates, p15_days, smap, "SHORT", 1, 0.75, None, "15:15", 0.08, OOS_CUTOFF))

    print("\n=== 4. LODHA MR1 GAP-DOWN BOUNCE NEIGHBORHOOD ===")
    for g_th in [-0.5, -0.7, -1.0]:
        dates = sess.loc[((sess["gap_pct"] < g_th) & (sess["b0_pos"] >= 0.50)).fillna(False), "date"].tolist()
        pf.show(f"MR1 gap<{g_th:.1f}% & b0_pos>=0.50 -> 09:30 CE TP2%", simulate_trades(dates, p15_days, smap, "LONG", 1, 0.85, 2.0, "15:15", 0.08, OOS_CUTOFF))

    print("\n=== 5. LODHA INSTITUTIONAL FLOWS & OI PROBES (CMF / WYCKOFF / 5D OI / BASIS) ===")
    for lbl, d_dir, eb, tp, cond in [
        ("CE: Wyckoff vr>=110 & rng<0.85ATR -> 09:30 CE", "LONG", 1, 2.0, (sess["p_vr10_d"] >= 110) & (sess["p_rng_atr"] < 0.85)),
        ("PE: Wyckoff Churn vr>=115 & rng<0.9 & clv<-0.2", "SHORT", 0, 2.0, (sess["p_vr10_d"] >= 115) & (sess["p_rng_atr"] < 0.9) & (sess["p_clv"] < -0.2)),
        ("PE: 5d OI>3% & ret1>0.5 -> 09:15 PE", "SHORT", 0, 2.0, (sess["p_oi_5d"] > 3.0) & (sess["p_ret1_d"] > 0.5)),
        ("PE: CMF20 < -0.10 & 0915<VWAP -> 09:30 PE", "SHORT", 1, 2.0, (sess["p_cmf20"] < -0.10) & (sess["b0_vwap_d"] < 0)),
        ("PE: p_bbw<10.5 & n_b0<0 -> 09:30 PE TP2%", "SHORT", 1, 2.0, (sess["p_bbw"] < 10.5) & (sess["n_b0_ret"] < 0)),
        ("PE: p_bbw<10.5 & b0_pos>=0.65 -> 09:30 PE TP1.5%", "SHORT", 1, 1.5, (sess["p_bbw"] < 10.5) & (sess["b0_pos"] >= 0.65)),
    ]:
        dates = sess.loc[cond.fillna(False), "date"].tolist()
        pf.show(lbl, simulate_trades(dates, p15_days, smap, d_dir, eb, 0.85, tp, "15:15", 0.08, OOS_CUTOFF))

    print("\n=== 6. LODHA 5M MICROSTRUCTURE (2y 5m data) ===")
    for label, d_dir, cond_fn, tp_mult in [
        ("5m ORB Green -> 09:20 CE TP2%", "LONG", lambda b0: (b0["close"] - b0["open"]) / b0["open"] * 100 > 0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) >= 0.7, 1.02),
        ("5m ORB Red   -> 09:20 PE TP2%", "SHORT", lambda b0: (b0["close"] - b0["open"]) / b0["open"] * 100 < -0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) <= 0.3, 0.98),
    ]:
        rows = []
        for d, d5 in sorted(p5_days.items()):
            if d not in smap or len(d5) < 10: continue
            b0 = d5.iloc[0]
            if not cond_fn(b0): continue
            e = float(d5.iloc[1]["open"])
            atr_pct = float(smap[d]["p_atr_pct"])
            sl = e * (1 - 0.75 * atr_pct / 100.0) if d_dir == "LONG" else e * (1 + 0.75 * atr_pct / 100.0)
            tp = e * tp_mult
            ex = float(d5.iloc[-1]["close"])
            for j in range(1, len(d5)):
                hi, lo = float(d5.iloc[j]["high"]), float(d5.iloc[j]["low"])
                if d_dir == "LONG":
                    if lo <= sl: ex = sl; break
                    if hi >= tp: ex = tp; break
                else:
                    if hi >= sl: ex = sl; break
                    if lo <= tp: ex = tp; break
            raw = (ex - e) / e * 100.0 if d_dir == "LONG" else (e - ex) / e * 100.0
            rows.append({"date": d, "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"), "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - 0.08})
        pf.show(label, pd.DataFrame(rows))

    print("\n=== 7. LODHA INSTITUTIONAL MINER (IS min n=25, WR>=65%) ===")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(0, "09:15"), (1, "09:30")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p15_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")
    feats = {
        "p_bbw<10": sess["p_bbw"] < 10, "p_bbw<11": sess["p_bbw"] < 11,
        "p_cmf20>0.1": sess["p_cmf20"] > 0.1, "p_cmf20<-0.1": sess["p_cmf20"] < -0.1,
        "p_cmf5>0.15": sess["p_cmf5"] > 0.15, "p_vr>=110": sess["p_vr10_d"] >= 110, "p_vr<=80": sess["p_vr10_d"] <= 80,
        "p_rng_atr<0.85": sess["p_rng_atr"] < 0.85, "p_mh>0": sess["p_macd_hist"] > 0,
        "p_n_rsi<45": sess["p_n_rsi14"] < 45, "p_n_rsi<48": sess["p_n_rsi14"] < 48,
        "p_rsi>58": sess["p_rsi14"] > 58, "p_rsi<45": sess["p_rsi14"] < 45,
        "gap>0.2": sess["gap_pct"] > 0.2, "gap<-0.3": sess["gap_pct"] < -0.3,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65, "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "n_b0<0": sess["n_b0_ret"] < 0, "n_b0>0": sess["n_b0_ret"] > 0,
        "peers0>0": sess["peer_b0_ret"] > 0, "peers0<0": sess["peer_b0_ret"] < 0,
    }
    keys = list(feats.keys())
    masks = {k: feats[k].fillna(False).values for k in keys}
    is_m, oos_m = (~sess["is_oos"]).values, sess["is_oos"].values
    dates_arr = sess["date"].values
    for d_dir in ["LONG", "SHORT"]:
        cands = []
        for elab in ["09:15", "09:30"]:
            for clab in ["TP1.5", "TP2.0"]:
                pnl = pre[(d_dir, elab, clab)].reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    if elab == "09:15" and (keys[i].startswith("b0") or keys[i].startswith("n_b0") or keys[i].startswith("peers")): continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:15" and (keys[j].startswith("b0") or keys[j].startswith("n_b0") or keys[j].startswith("peers")): continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 25 or len(vo) < 12: continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 65.0 and pfi >= 1.60:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules passed.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["pf_oos", "wr_oos"], ascending=False)
        print(f"  {d_dir}: {len(cdf)} IS>=65% rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={(cdf['pf_oos']>=1.50).mean()*100:.1f}%")
        for _, r in cdf.head(8).iterrows():
            print(f"    {r['rule']:<46} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


if __name__ == "__main__":
    main()
