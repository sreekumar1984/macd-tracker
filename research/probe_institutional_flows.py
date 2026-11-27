#!/usr/bin/env python3
"""
Institutional Money-Inflow, Futures OI / Basis, Wyckoff Effort-vs-Result, and 5m Block Footprint Decoder.
Evaluated across BOTH PRESTIGE and GODREJPROP with strict IS (< 2025-11-27) vs Blind OOS (>= 2025-11-27),
focusing heavily on detecting institutional PE (Short) as well as CE (Long) moves.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SKILL_ROOT = Path("/Users/sree/.agents/skills/fno-algo-decoder")
sys.path.insert(0, str(SKILL_ROOT))

from lib.data_loader import build_session_table, load_5m_clean
from lib.simulator import calc_stats, fmt_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def build_institutional_table(symbol: str, peers: List[str]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    sess, p15_days = build_session_table(symbol, DATA_DIR, OOS_CUTOFF, peers=peers)

    # 1. Daily Institutional Spot + Futures Features (strictly shifted +1 day)
    sd = pd.read_csv(DATA_DIR / f"{symbol}_day.csv")
    sd["date"] = sd["timestamp"].str.slice(0, 10)
    sd = sd.sort_values("date").reset_index(drop=True)

    fd = pd.read_csv(DATA_DIR / f"{symbol}_FUT_day.csv")
    fd["date"] = fd["timestamp"].str.slice(0, 10)
    fd = fd.sort_values("date").reset_index(drop=True)
    fd = fd.rename(columns={"close": "fut_close", "volume": "fut_vol", "oi": "fut_oi"})

    df = sd.merge(fd[["date", "fut_close", "fut_vol", "fut_oi"]], on="date", how="left")
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) - (h - c)) / rng  # +1 close at high, -1 close at low
    mfv = clv.fillna(0.0) * v
    cmf20 = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    cmf5 = mfv.rolling(5).sum() / v.rolling(5).sum().replace(0, np.nan)

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    rng_atr = (h - l) / atr14.replace(0, np.nan)
    vr10 = (v / v.rolling(10).mean().replace(0, np.nan)) * 100.0

    # Futures derivatives metrics (roll-safe OI change)
    raw_oi_chg = df["fut_oi"].pct_change() * 100.0
    clean_oi_chg = raw_oi_chg.where(raw_oi_chg.abs() <= 35.0, np.nan)  # filter expiry rollover jumps
    oi_5d_chg = df["fut_oi"].pct_change(5) * 100.0
    oi_5d_clean = oi_5d_chg.where(oi_5d_chg.abs() <= 55.0, np.nan)

    fut_basis = (df["fut_close"] - c) / c * 100.0
    basis_z = (fut_basis - fut_basis.rolling(20).mean()) / fut_basis.rolling(20).std().replace(0, np.nan)
    fut_spot_rat = df["fut_vol"] / v.replace(0, np.nan)
    fut_spot_z = (fut_spot_rat - fut_spot_rat.rolling(20).mean()) / fut_spot_rat.rolling(20).std().replace(0, np.nan)

    inst_daily = pd.DataFrame({
        "date": df["date"],
        "p_clv": clv.shift(1),
        "p_cmf20": cmf20.shift(1),
        "p_cmf5": cmf5.shift(1),
        "p_rng_atr": rng_atr.shift(1),
        "p_clean_oi_chg": clean_oi_chg.shift(1),
        "p_oi_5d": oi_5d_clean.shift(1),
        "p_fut_basis": fut_basis.shift(1),
        "p_basis_z": basis_z.shift(1),
        "p_fut_spot_z": fut_spot_z.shift(1),
        "p_vr10_d": vr10.shift(1),
        "p_ret1_d": (c.pct_change(1) * 100.0).shift(1),
    })

    overlap = [col for col in inst_daily.columns if col != "date" and col in sess.columns]
    sess = sess.drop(columns=overlap).merge(inst_daily, on="date", how="left")

    # 2. 5m Institutional Opening Block & Delta Divergence (first 6 x 5m bars = 09:15..09:40)
    p5 = load_5m_clean(DATA_DIR / f"{symbol}_5m.csv")
    tp5 = (p5["high"] + p5["low"] + p5["close"]) / 3.0
    p5["vwap"] = (tp5 * p5["volume"]).groupby(p5["date"]).cumsum() / p5.groupby("date")["volume"].cumsum().replace(0, np.nan)
    p5["med_v20"] = p5["volume"].rolling(75 * 10, min_periods=75).median().shift(1)
    p5_days = {d: g.reset_index(drop=True) for d, g in p5.groupby("date")}

    delta_030, block_ratio, block_dir, block_pos = [], [], [], []
    for d in sess["date"]:
        d5 = p5_days.get(d)
        if d5 is None or len(d5) < 12:
            delta_030.append(np.nan); block_ratio.append(np.nan); block_dir.append(np.nan); block_pos.append(np.nan)
            continue
        sub = d5.iloc[:6]  # 09:15 .. 09:40 (fully closed before 09:45 entry!)
        rngs = (sub["high"] - sub["low"]).replace(0, np.nan)
        signed = ((sub["close"] - sub["open"]) / rngs).fillna(0.0)
        tot_v = float(sub["volume"].sum())
        dlt = float((signed * sub["volume"]).sum() / tot_v) if tot_v > 0 else np.nan
        idx_max = int(sub["volume"].idxmax())
        bmax = d5.loc[idx_max]
        medv = float(bmax["med_v20"]) if not pd.isna(bmax["med_v20"]) and bmax["med_v20"] > 0 else float(sub["volume"].median())
        brat = float(bmax["volume"]) / max(medv, 1.0)
        bdir = (float(bmax["close"]) - float(bmax["open"])) / float(bmax["open"]) * 100.0
        bpos = (float(bmax["close"]) - float(bmax["low"])) / max(float(bmax["high"]) - float(bmax["low"]), 1e-6)
        delta_030.append(dlt); block_ratio.append(brat); block_dir.append(bdir); block_pos.append(bpos)

    sess["m5_delta_030"] = delta_030
    sess["m5_block_rat"] = block_ratio
    sess["m5_block_dir"] = block_dir
    sess["m5_block_pos"] = block_pos
    return sess, p15_days, p5_days


def show(lbl: str, df: pd.DataFrame):
    if len(df) == 0:
        print(f"  {lbl:<56} | n=0")
        return
    sa = calc_stats(df)
    si = calc_stats(df[~df["is_oos"]])
    so = calc_stats(df[df["is_oos"]])
    hyp = sum(calc_stats(g)["net"] > 0 for _, g in df.groupby("half"))
    hyt = int(df["half"].nunique())
    print(f"  {lbl:<56} | ALL[{fmt_stats(sa)}] | IS[WR={si['wr']:4.1f}% PF={si['pf']:4.2f}({si['n']:2d})] | OOS[WR={so['wr']:4.1f}% PF={so['pf']:4.2f} Net={so['net']:+5.1f}%({so['n']:2d})] HY={hyp}/{hyt}")


def run_probe_for_symbol(symbol: str, peers: List[str]):
    print(f"\n==========================================================================================")
    print(f"INSTITUTIONAL FLOW & OI PROBE: {symbol} (PE & CE, Strict IS < {OOS_CUTOFF} vs Blind OOS)")
    print(f"==========================================================================================")
    sess, p15_days, p5_days = build_institutional_table(symbol, peers)
    smap = sess.set_index("date").to_dict(orient="index")

    print("\n--- 1. DAILY INSTITUTIONAL MONEY FLOW (CMF / CLV / EFFORT-RESULT / FUTURES BASIS / FUT-SPOT VOL) ---")
    tests = [
        ("CE: CMF20 > +0.15 & 0915>VWAP -> 09:30 CE TP2%", "LONG", 1, 2.0, (sess["p_cmf20"] > 0.15) & (sess["b0_vwap_d"] > 0)),
        ("PE: CMF20 < -0.15 & 0915<VWAP -> 09:30 PE TP2%", "SHORT", 1, 2.0, (sess["p_cmf20"] < -0.15) & (sess["b0_vwap_d"] < 0)),
        ("PE: High CMF20 > +0.15 & 0915<VWAP Trap -> 09:30 PE", "SHORT", 1, 2.0, (sess["p_cmf20"] > 0.15) & (sess["b0_vwap_d"] < 0)),
        ("CE: Wyckoff Absorpt (VR>=120 & Rng<0.9ATR & CLV>0.2)", "LONG", 0, 2.0, (sess["p_vr10_d"] >= 120) & (sess["p_rng_atr"] < 0.9) & (sess["p_clv"] > 0.2)),
        ("PE: Wyckoff Churn   (VR>=120 & Rng<0.9ATR & CLV<-0.2)", "SHORT", 0, 2.0, (sess["p_vr10_d"] >= 120) & (sess["p_rng_atr"] < 0.9) & (sess["p_clv"] < -0.2)),
        ("PE: HighVol Red Close (VR>=115 & CLV<-0.4)->09:15 PE", "SHORT", 0, 2.0, (sess["p_vr10_d"] >= 115) & (sess["p_clv"] < -0.4)),
        ("CE: HighVol Red Close Bounce (VR>=115 & CLV<-0.4)->CE", "LONG", 0, 2.0, (sess["p_vr10_d"] >= 115) & (sess["p_clv"] < -0.4)),
        ("PE: RollSafe LongBuildup (Ret>0.5 & cleanOI>2)->0915 PE", "SHORT", 0, 2.0, (sess["p_ret1_d"] > 0.5) & (sess["p_clean_oi_chg"] > 2.0)),
        ("CE: RollSafe ShortBuildup(Ret<-0.5& cleanOI>2)->0915 CE", "LONG", 0, 2.0, (sess["p_ret1_d"] < -0.5) & (sess["p_clean_oi_chg"] > 2.0)),
        ("PE: Crowded Basis Surge (basis_z > +1.0) -> 09:15 PE", "SHORT", 0, 2.0, sess["p_basis_z"] > 1.0),
        ("CE: Discount Basis Dip  (basis_z < -1.0) -> 09:15 CE", "LONG", 0, 2.0, sess["p_basis_z"] < -1.0),
        ("PE: Fut/Spot Vol Surge (z>1.0) & p_ret1>0 -> 09:15 PE", "SHORT", 0, 2.0, (sess["p_fut_spot_z"] > 1.0) & (sess["p_ret1_d"] > 0)),
        ("CE: Fut/Spot Vol Surge (z>1.0) & p_ret1<0 -> 09:15 CE", "LONG", 0, 2.0, (sess["p_fut_spot_z"] > 1.0) & (sess["p_ret1_d"] < 0)),
        ("PE: 5d OI Rising (>+5%) & Price Near20H -> 09:15 PE", "SHORT", 0, 2.0, (sess["p_oi_5d"] > 5.0) & (sess["p_h20_rat"] >= 0.95)),
    ]
    for lbl, d_dir, eb, tp, cond in tests:
        df = simulate_trades(sess.loc[cond.fillna(False), "date"].tolist(), p15_days, smap, d_dir, eb, 0.85, tp, "15:15", 0.08, OOS_CUTOFF)
        show(lbl, df)

    print("\n--- 2. 5-MINUTE INSTITUTIONAL BLOCK SPIKE & NET DELTA DIVERGENCE (2y 5m era: 2024-11 -> 2026-11) ---")
    s5 = sess[sess["m5_delta_030"].notna()].copy()
    m5_tests = [
        ("5m Delta Div PE: PriceUp (b01>0.2) & Delta<-0.15 ->0945", "SHORT", 2, 2.0, (s5["b01_ret"] > 0.2) & (s5["m5_delta_030"] < -0.15)),
        ("5m Delta Div CE: PriceDn (b01<-0.2) & Delta>0.15 ->0945", "LONG", 2, 2.0, (s5["b01_ret"] < -0.2) & (s5["m5_delta_030"] > 0.15)),
        ("5m Bull Block (>=3x med & pos>=0.7) -> 09:45 CE", "LONG", 2, 2.0, (s5["m5_block_rat"] >= 3.0) & (s5["m5_block_pos"] >= 0.7)),
        ("5m Bear Block (>=3x med & pos<=0.3) -> 09:45 PE", "SHORT", 2, 2.0, (s5["m5_block_rat"] >= 3.0) & (s5["m5_block_pos"] <= 0.3)),
        ("5m Bear Block Exhaustion (same) -> 09:45 CE fade?", "LONG", 2, 2.0, (s5["m5_block_rat"] >= 3.0) & (s5["m5_block_pos"] <= 0.3)),
    ]
    for lbl, d_dir, eb, tp, cond in m5_tests:
        df = simulate_trades(s5.loc[cond.fillna(False), "date"].tolist(), p15_days, smap, d_dir, eb, 0.85, tp, "15:15", 0.08, OOS_CUTOFF)
        show(lbl, df)

    # Intraday 5m 2x-Volume VWAP Break (09:45..13:00) for PE and CE!
    for d_dir in ["LONG", "SHORT"]:
        rows = []
        for d in sorted(p5_days.keys()):
            if d not in smap:
                continue
            d5, sm = p5_days[d], smap[d]
            atr_pct = float(sm["p_atr_pct"])
            # Scan 09:45..13:00 (indices 6..45)
            for k in range(6, min(46, len(d5) - 2)):
                prev, cur = d5.iloc[k - 1], d5.iloc[k]
                medv = float(cur["med_v20"]) if not pd.isna(cur["med_v20"]) else 1e9
                if cur["volume"] < 2.5 * medv:
                    continue
                if d_dir == "LONG" and prev["close"] <= prev["vwap"] and cur["close"] > cur["vwap"] and (cur["close"] > cur["open"]):
                    hit = True
                elif d_dir == "SHORT" and prev["close"] >= prev["vwap"] and cur["close"] < cur["vwap"] and (cur["close"] < cur["open"]):
                    hit = True
                else:
                    hit = False
                if hit:
                    e = float(d5.iloc[k + 1]["open"])
                    sl = e * (1 - 0.85 * atr_pct / 100.0) if d_dir == "LONG" else e * (1 + 0.85 * atr_pct / 100.0)
                    tp = e * 1.018 if d_dir == "LONG" else e * 0.982
                    ex = float(d5.iloc[-1]["close"])
                    for j in range(k + 1, len(d5)):
                        hi, lo = float(d5.iloc[j]["high"]), float(d5.iloc[j]["low"])
                        if d_dir == "LONG":
                            if lo <= sl: ex = sl; break
                            if hi >= tp: ex = tp; break
                        else:
                            if hi >= sl: ex = sl; break
                            if lo <= tp: ex = tp; break
                    raw = ((ex - e) / e * 100.0) if d_dir == "LONG" else ((e - ex) / e * 100.0)
                    rows.append({"date": d, "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"), "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - 0.08})
                    break
        show(f"5m 2.5x-Vol VWAP Cross (09:45..13:00) {d_dir} TP1.8%", pd.DataFrame(rows))

    print("\n--- 3. IS-ONLY INSTITUTIONAL FEATURE MINER (BOTH CE & PE, min IS n=22, min IS WR=64%) ---")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(0, "09:15"), (1, "09:30"), (2, "09:45")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p15_days, smap, d_dir, eb, 0.85, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")

    feats = {
        "p_cmf20>0.10": sess["p_cmf20"] > 0.10, "p_cmf20<-0.10": sess["p_cmf20"] < -0.10,
        "p_cmf5>0.15": sess["p_cmf5"] > 0.15, "p_cmf5<-0.15": sess["p_cmf5"] < -0.15,
        "p_clv>0.3": sess["p_clv"] > 0.3, "p_clv<-0.3": sess["p_clv"] < -0.3,
        "p_vr>=110": sess["p_vr10_d"] >= 110, "p_vr<=80": sess["p_vr10_d"] <= 80,
        "p_cleanOI>1.5": sess["p_clean_oi_chg"] > 1.5, "p_cleanOI<-1.5": sess["p_clean_oi_chg"] < -1.5,
        "p_oi5d>3": sess["p_oi_5d"] > 3.0, "p_oi5d<-3": sess["p_oi_5d"] < -3.0,
        "p_basis_z>0.5": sess["p_basis_z"] > 0.5, "p_basis_z<-0.5": sess["p_basis_z"] < -0.5,
        "p_futspot_z>0.5": sess["p_fut_spot_z"] > 0.5, "p_rng_atr<0.85": sess["p_rng_atr"] < 0.85,
        "p_ret1>0.5": sess["p_ret1_d"] > 0.5, "p_ret1<-0.5": sess["p_ret1_d"] < -0.5,
        "p_rsi>58": sess["p_rsi14"] > 58, "p_rsi<45": sess["p_rsi14"] < 45,
        "p_mh>0": sess["p_macd_hist"] > 0, "p_n_rsi<45": sess["p_n_rsi14"] < 45,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65, "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "b0_vp>=125": sess["b0_vp"] >= 125, "n_b0<0": sess["n_b0_ret"] < 0, "n_b0>0": sess["n_b0_ret"] > 0,
        "relP0>0.3": sess["rel_peers_0"] > 0.3, "relP0<-0.3": sess["rel_peers_0"] < -0.3,
        "peers0>0.2": sess["peer_b0_ret"] > 0.2, "peers0<-0.2": sess["peer_b0_ret"] < -0.2,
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
                    if elab == "09:15" and (keys[i].startswith("b0") or keys[i].startswith("n_b0") or keys[i].startswith("relP") or keys[i].startswith("peers")):
                        continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:15" and (keys[j].startswith("b0") or keys[j].startswith("n_b0") or keys[j].startswith("relP") or keys[j].startswith("peers")):
                            continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 22 or len(vo) < 12:
                            continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 64.0 and pfi >= 1.65:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules passed IS threshold.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["pf_oos", "wr_oos"], ascending=False)
        surv = (cdf["pf_oos"] >= 1.50).mean() * 100.0
        print(f"  {d_dir}: {len(cdf)} IS>=64% rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={surv:.1f}%")
        for _, r in cdf.head(8).iterrows():
            print(f"    {r['rule']:<48} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


def main():
    run_probe_for_symbol("GODREJPROP", ["PRESTIGE", "LODHA", "OBEROIRLTY"])
    run_probe_for_symbol("PRESTIGE", ["LODHA", "GODREJPROP", "OBEROIRLTY"])


if __name__ == "__main__":
    main()
