#!/usr/bin/env python3
"""
Deep Institutional Forensics & 70% Probability Hunt on NSE:DLF and NSE:PHOENIXLTD.
Strict IS (< 2025-11-27) vs Blind OOS (>= 2025-11-27).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/sree/macd_momentum_tracker/research")
sys.path.insert(0, "/Users/sree/.agents/skills/fno-algo-decoder")

import probe_institutional_flows as pf
from lib.indicators import compute_adx
from lib.simulator import calc_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def build_ext_table(symbol: str, peers: List[str]) -> tuple:
    sess, p15_days, p5_days = pf.build_institutional_table(symbol, peers)
    sd = pd.read_csv(DATA_DIR / f"{symbol}_day.csv")
    sd["date"] = sd["timestamp"].str.slice(0, 10)
    sd = sd.sort_values("date").reset_index(drop=True)

    fd = pd.read_csv(DATA_DIR / f"{symbol}_FUT_day.csv")
    fd["date"] = fd["timestamp"].str.slice(0, 10)
    fd = fd.sort_values("date").reset_index(drop=True)
    sd = sd.merge(fd[["date", "volume"]].rename(columns={"volume": "fv"}), on="date", how="left")

    c, h, l, v = sd["close"], sd["high"], sd["low"], sd["volume"]
    ret1 = c.pct_change(1) * 100.0
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    obv_z20 = (obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, np.nan)
    fv_z = (sd["fv"] / sd["fv"].rolling(20).mean()) * 100.0

    nd = pd.read_csv(DATA_DIR / "NIFTY50_day.csv")
    nd["date"] = nd["timestamp"].str.slice(0, 10)
    nd = nd.sort_values("date").reset_index(drop=True)
    nd["n_ret5"] = nd["close"].pct_change(5) * 100.0
    sd = sd.merge(nd[["date", "n_ret5"]], on="date", how="left")

    ext = pd.DataFrame({
        "date": sd["date"],
        "p_dist_ema20": ((c - ema20) / ema20 * 100.0).shift(1),
        "p_dist_ema50": ((c - ema50) / ema50 * 100.0).shift(1),
        "p_obv_z20": obv_z20.shift(1),
        "p_fut_vr20": fv_z.shift(1),
        "p_n_ret5": sd["n_ret5"].shift(1),
    })
    sess = sess.merge(ext, on="date", how="left")
    sess["half"] = sess["date"].str.slice(0, 4) + np.where(sess["date"].str.slice(5, 7) <= "06", "-H1", "-H2")
    return sess, p15_days, p5_days


def analyze_stock(symbol: str, peers: List[str]):
    print(f"\n==========================================================================================")
    print(f"DEEP FORENSIC SCAN: {symbol} (Strict IS < {OOS_CUTOFF} vs Blind OOS)")
    print(f"==========================================================================================")
    sess, p15_days, p5_days = build_ext_table(symbol, peers)
    smap = sess.set_index("date").to_dict(orient="index")

    print("--- 1. HALF-YEAR REGIMES ---")
    for h, g in sess.groupby("half"):
        print(f"  {h} (n={len(g):3d}): Gap={g['gap_pct'].mean():+.2f}% O->C={g['ret_0915_eod'].mean():+.2f}% Up%={(g['ret_0915_eod']>0).mean()*100:4.1f}% ATR%={g['p_atr_pct'].median():.2f}%")

    print("\n--- 2. INSTITUTIONAL & 5M PROBES ---")
    probes = [
        ("CE: Vol Wakeup (p_vr<80 & b0_vp>=150 & pos>=0.6)->0930", "LONG", 1, 2.0, (sess["p_vr10_d"] < 80) & (sess["b0_vp"] >= 150) & (sess["b0_pos"] >= 0.6)),
        ("PE: Vol Wakeup Red(p_vr<80 & b0_vp>=150 & pos<=0.4)", "SHORT", 1, 2.0, (sess["p_vr10_d"] < 80) & (sess["b0_vp"] >= 150) & (sess["b0_pos"] <= 0.4)),
        ("CE: RSI<45 & 0915 Flush pos<=0.35 -> 09:45 CE EOD", "LONG", 2, None, (sess["p_rsi14"] < 45) & (sess["b0_pos"] <= 0.35)),
        ("PE: High EMA20 (>+3.5%) & Gap>0 -> 09:15 PE TP2%", "SHORT", 0, 2.0, (sess["p_dist_ema20"] > 3.5) & (sess["gap_pct"] > 0)),
        ("CE: Low EMA20 (<-3.5%) & 0915>VWAP -> 09:30 CE TP2%", "LONG", 1, 2.0, (sess["p_dist_ema20"] < -3.5) & (sess["b0_vwap_d"] > 0)),
        ("PE: RollSafe LongBuildup (Ret>0.5&OI>2)->0915 PE", "SHORT", 0, 2.0, (sess["p_ret1_d"] > 0.5) & (sess["p_clean_oi_chg"] > 2.0)),
        ("CE: RollSafe ShortBuildup(Ret<-0.5&OI>2)->0915 CE", "LONG", 0, 2.0, (sess["p_ret1_d"] < -0.5) & (sess["p_clean_oi_chg"] > 2.0)),
        ("PE: Basis Z > +1.0 -> 09:15 PE TP2%", "SHORT", 0, 2.0, sess["p_basis_z"] > 1.0),
    ]
    for lbl, d_dir, eb, tp, cond in probes:
        dates = sess.loc[cond.fillna(False), "date"].tolist()
        pf.show(lbl, simulate_trades(dates, p15_days, smap, d_dir, eb, 0.85, tp, "15:15", 0.08, OOS_CUTOFF))

    for label, d_dir, cond_fn, tp_mult in [
        ("5m ORB Green -> 09:20 CE TP2%", "LONG", lambda b0: (b0["close"] - b0["open"]) / b0["open"] * 100 > 0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) >= 0.7, 1.02),
        ("5m ORB Red   -> 09:20 PE TP2%", "SHORT", lambda b0: (b0["close"] - b0["open"]) / b0["open"] * 100 < -0.35 and (b0["close"] - b0["low"]) / max(b0["high"] - b0["low"], 1e-6) <= 0.3, 0.98),
    ]:
        rows, rows_pb = [], []
        for d, d5 in sorted(p5_days.items()):
            if d not in smap or len(d5) < 10: continue
            b0 = d5.iloc[0]
            if not cond_fn(b0): continue
            e = float(d5.iloc[1]["open"])
            atr_pct = float(smap[d]["p_atr_pct"])
            sl = e * (1 - 0.75 * atr_pct / 100.0) if d_dir == "LONG" else e * (1 + 0.75 * atr_pct / 100.0)
            tp = e * tp_mult
            ex, ex_pb, booked, sl_pb = float(d5.iloc[-1]["close"]), float(d5.iloc[-1]["close"]), False, sl
            for j in range(1, len(d5)):
                hi, lo = float(d5.iloc[j]["high"]), float(d5.iloc[j]["low"])
                if d_dir == "LONG":
                    if lo <= sl: ex = sl; break
                    if hi >= tp: ex = tp; break
                else:
                    if hi >= sl: ex = sl; break
                    if lo <= tp: ex = tp; break
            for j in range(1, len(d5)):
                hi, lo = float(d5.iloc[j]["high"]), float(d5.iloc[j]["low"])
                if d_dir == "LONG":
                    if lo <= sl_pb: ex_pb = sl_pb; break
                    if not booked and hi >= e * 1.01: booked = True; sl_pb = max(sl_pb, e * 1.0005)
                    if hi >= tp: ex_pb = tp; break
                else:
                    if hi >= sl_pb: ex_pb = sl_pb; break
                    if not booked and lo <= e * 0.99: booked = True; sl_pb = min(sl_pb, e * 0.9995)
                    if lo <= tp: ex_pb = tp; break
            raw = (ex - e) / e * 100.0 if d_dir == "LONG" else (e - ex) / e * 100.0
            raw_r = (ex_pb - e) / e * 100.0 if d_dir == "LONG" else (e - ex_pb) / e * 100.0
            raw_pb = (0.5 * 1.0 + 0.5 * raw_r) if booked else raw_r
            half = d[:4] + ("-H1" if d[5:7] <= "06" else "-H2")
            rows.append({"date": d, "half": half, "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - 0.08})
            rows_pb.append({"date": d, "half": half, "is_oos": d >= OOS_CUTOFF, "net_pnl": raw_pb - 0.08})
        pf.show(label + " [Base]", pd.DataFrame(rows))
        pf.show(label + " [Part+BE]", pd.DataFrame(rows_pb))

    print("\n--- 3. BROAD INSTITUTIONAL IS-ONLY MINER (IS min n=25, WR>=64%) ---")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(0, "09:15"), (1, "09:30")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0"), (None, "EOD")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p15_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")
    feats = {
        "p_bbw>=13": sess["p_bbw"] >= 13, "p_bbw<11": sess["p_bbw"] < 11,
        "p_cmf20>0.1": sess["p_cmf20"] > 0.1, "p_cmf20<-0.1": sess["p_cmf20"] < -0.1,
        "p_cmf5>0.15": sess["p_cmf5"] > 0.15, "p_cmf5<-0.15": sess["p_cmf5"] < -0.15,
        "p_vr>=110": sess["p_vr10_d"] >= 110, "p_vr<=80": sess["p_vr10_d"] <= 80,
        "p_rng_atr<0.85": sess["p_rng_atr"] < 0.85, "p_oi5d>3": sess["p_oi_5d"] > 3.0,
        "dist20>2": sess["p_dist_ema20"] > 2.0, "dist20<-2": sess["p_dist_ema20"] < -2.0,
        "p_mh>0": sess["p_macd_hist"] > 0, "p_n_rsi<45": sess["p_n_rsi14"] < 45,
        "p_rsi>58": sess["p_rsi14"] > 58, "p_rsi<45": sess["p_rsi14"] < 45,
        "gap>0.15": sess["gap_pct"] > 0.15, "gap<-0.2": sess["gap_pct"] < -0.2,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65, "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "b0_vp>=130": sess["b0_vp"] >= 130, "n_b0<0": sess["n_b0_ret"] < 0, "n_b0>0": sess["n_b0_ret"] > 0,
        "peers0>0": sess["peer_b0_ret"] > 0, "peers0<0": sess["peer_b0_ret"] < 0,
        "relP0>0.3": sess["rel_peers_0"] > 0.3, "relP0<-0.3": sess["rel_peers_0"] < -0.3,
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
                    if elab == "09:15" and (keys[i].startswith("b0") or keys[i].startswith("n_b0") or keys[i].startswith("peers") or keys[i].startswith("relP")): continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:15" and (keys[j].startswith("b0") or keys[j].startswith("n_b0") or keys[j].startswith("peers") or keys[j].startswith("relP")): continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 25 or len(vo) < 12: continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 64.0 and pfi >= 1.65:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules met IS>=64%.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["pf_oos", "wr_oos"], ascending=False)
        print(f"  {d_dir}: {len(cdf)} IS>=64% rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={(cdf['pf_oos']>=1.50).mean()*100:.1f}%")
        for _, r in cdf.head(8).iterrows():
            print(f"    {r['rule']:<46} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


def main():
    analyze_stock("DLF", ["PRESTIGE", "GODREJPROP", "LODHA", "OBEROIRLTY", "PHOENIXLTD"])
    analyze_stock("PHOENIXLTD", ["PRESTIGE", "GODREJPROP", "LODHA", "OBEROIRLTY", "DLF"])


if __name__ == "__main__":
    main()
