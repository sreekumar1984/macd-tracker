#!/usr/bin/env python3
"""
Ruthless stress-test of the top PRESTIGE CE and PE setups discovered in crack_prestige.py:
- Threshold neighborhood stability
- SL / TP / Time-stop stability matrix
- Rolling 6-month walk-forward & year-by-year consistency (2024, 2025, 2026)
- MFE / MAE / Win-Loss distribution / Max Drawdown / Costs stress (0.08% vs 0.15%)
- 5m intraday path inspection & Futures OI conditioning
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import crack_prestige as cp


def sim_detailed(
    dates: List[str],
    p_days: Dict[str, pd.DataFrame],
    smap: Dict[str, dict],
    direction: str,
    entry_bar_idx: int,
    sl_atr_mult: float = 0.75,
    tp_pct: Optional[float] = None,
    exit_hhmm: str = "15:15",
    cost_pct: float = 0.08,
) -> pd.DataFrame:
    rows = []
    for d in dates:
        df = p_days.get(d)
        sm = smap.get(d)
        if df is None or sm is None or entry_bar_idx >= len(df):
            continue
        entry = float(df.iloc[entry_bar_idx]["open"])
        atr_pct = float(sm["p_atr_pct"])
        if direction == "LONG":
            sl_px = entry * (1.0 - sl_atr_mult * atr_pct / 100.0)
            tp_px = entry * (1.0 + tp_pct / 100.0) if tp_pct else 1e9
        else:
            sl_px = entry * (1.0 + sl_atr_mult * atr_pct / 100.0)
            tp_px = entry * (1.0 - tp_pct / 100.0) if tp_pct else -1e9

        exit_px = None
        exit_reason = "EOD"
        exit_idx = len(df) - 1
        mfe = 0.0
        mae = 0.0

        for idx in range(entry_bar_idx, len(df)):
            bar = df.iloc[idx]
            hi, lo, cl, hhmm = float(bar["high"]), float(bar["low"]), float(bar["close"]), str(bar["hhmm"])
            if direction == "LONG":
                mfe = max(mfe, (hi - entry) / entry * 100.0)
                mae = min(mae, (lo - entry) / entry * 100.0)
                if lo <= sl_px:
                    exit_px, exit_reason, exit_idx = sl_px, "SL", idx
                    break
                if hi >= tp_px:
                    exit_px, exit_reason, exit_idx = tp_px, "TP", idx
                    break
            else:
                mfe = max(mfe, (entry - lo) / entry * 100.0)
                mae = min(mae, (entry - hi) / entry * 100.0)
                if hi >= sl_px:
                    exit_px, exit_reason, exit_idx = sl_px, "SL", idx
                    break
                if lo <= tp_px:
                    exit_px, exit_reason, exit_idx = tp_px, "TP", idx
                    break
            if hhmm >= exit_hhmm:
                exit_px = cl
                exit_reason = "TIME" if exit_hhmm != "15:15" else "EOD"
                exit_idx = idx
                break

        if exit_px is None:
            exit_px = float(df.iloc[-1]["close"])

        raw = ((exit_px - entry) / entry * 100.0) if direction == "LONG" else ((entry - exit_px) / entry * 100.0)
        net = raw - cost_pct
        rows.append({
            "date": d,
            "year": d[:4],
            "half": d[:4] + ("-H1" if d[5:7] <= "06" else "-H2"),
            "is_oos": d >= cp.OOS_CUTOFF,
            "raw_pnl": raw,
            "net_pnl": net,
            "mfe": mfe,
            "mae": mae,
            "bars_held": exit_idx - entry_bar_idx + 1,
            "reason": exit_reason,
        })
    return pd.DataFrame(rows)


def stats(df: pd.DataFrame, col: str = "net_pnl") -> dict:
    if len(df) == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "exp": 0.0, "mdd": 0.0, "pval": 1.0, "avg_w": 0.0, "avg_l": 0.0}
    vals = df[col].values
    n = len(vals)
    w = vals[vals > 0]
    l = vals[vals <= 0]
    gp = float(w.sum()) if len(w) else 0.0
    gl = float(np.abs(l.sum())) if len(l) else 0.0
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    eq = np.cumsum(vals)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float(np.max(peak - eq)) if len(eq) else 0.0
    k = len(w)
    pval = sum(math.comb(n, i) * (0.5 ** n) for i in range(k, n + 1))
    return {
        "n": n,
        "wr": len(w) / n * 100.0,
        "pf": pf,
        "net": float(vals.sum()),
        "exp": float(vals.mean()),
        "mdd": mdd,
        "pval": pval,
        "avg_w": float(w.mean()) if len(w) else 0.0,
        "avg_l": float(l.mean()) if len(l) else 0.0,
    }


def fmt(st: dict) -> str:
    return (
        f"n={st['n']:3d} WR={st['wr']:5.1f}% PF={st['pf']:4.2f} Net={st['net']:+6.1f}% "
        f"Exp={st['exp']:+5.2f}% AvgW={st['avg_w']:+4.2f}% AvgL={st['avg_l']:+5.2f}% MDD={st['mdd']:4.1f}% p={st['pval']:.3f}"
    )


def deep_report(title: str, dates: List[str], p_days, smap, direction: str, entry_bar: int, sl_mult: float, tp: Optional[float], exit_hhmm: str):
    df = sim_detailed(dates, p_days, smap, direction, entry_bar, sl_mult, tp, exit_hhmm, cost_pct=0.08)
    df15 = sim_detailed(dates, p_days, smap, direction, entry_bar, sl_mult, tp, exit_hhmm, cost_pct=0.15)
    print(f"\n==================== {title} ====================")
    print(f"  ALL (0.08% cost) : {fmt(stats(df))}")
    print(f"  IS  (<2025-11-27): {fmt(stats(df[~df['is_oos']]))}")
    print(f"  OOS (>=2025-11-27): {fmt(stats(df[df['is_oos']]))}")
    print(f"  ALL (0.15% cost) : {fmt(stats(df15))}")
    print(f"  Avg MFE={df['mfe'].mean():+.2f}% | Avg MAE={df['mae'].mean():+.2f}% | Median Hold={df['bars_held'].median()*15:.0f}m | Exits: {df['reason'].value_counts().to_dict()}")
    print("  By Half-Year:")
    for h, grp in df.groupby("half"):
        st = stats(grp)
        print(f"    {h}: n={st['n']:2d} WR={st['wr']:5.1f}% PF={st['pf']:4.2f} Net={st['net']:+5.1f}% Exp={st['exp']:+5.2f}%")


def main():
    sess, p_days = cp.build_session_table()
    smap = sess.set_index("date").to_dict(orient="index")
    p5 = cp.load_5m_clean("PRESTIGE")
    p5_days = {d: g.reset_index(drop=True) for d, g in p5.groupby("date")}

    # =========================================================================
    # 1. NEIGHBORHOOD & PARAMETER STRESS ON TOP LONG CONCEPTS
    # =========================================================================
    print("### 1. LONG CANDIDATES: 1-FEATURE BASELINE + NEIGHBORHOOD CHECK ###")
    for lbl, mask, eb, sl, tp, ex in [
        ("1-feat: p_vr >= 100 (09:30 CE SL0.75 TP2.0)", sess["p_vr10"] >= 100, 1, 0.75, 2.0, "15:15"),
        ("1-feat: p_vr >= 110 (09:30 CE SL0.75 TP2.0)", sess["p_vr10"] >= 110, 1, 0.75, 2.0, "15:15"),
        ("1-feat: p_vr >= 120 (09:30 CE SL0.75 TP2.0)", sess["p_vr10"] >= 120, 1, 0.75, 2.0, "15:15"),
        ("1-feat: p_lw > 0.35 (09:30 CE SL0.75 TP2.0)", sess["p_lw"] > 0.35, 1, 0.75, 2.0, "15:15"),
        ("1-feat: b01_pos<=0.35 (09:45 CE SL0.75 EOD)", sess["b01_pos"] <= 0.35, 2, 0.75, None, "15:15"),
        ("1-feat: b01_pos<=0.35 (09:45 CE SL0.75 1230)", sess["b01_pos"] <= 0.35, 2, 0.75, None, "12:30"),
    ]:
        dates = sess.loc[mask, "date"].tolist()
        df = sim_detailed(dates, p_days, smap, "LONG", eb, sl, tp, ex, 0.08)
        st_is = stats(df[~df["is_oos"]])
        st_oos = stats(df[df["is_oos"]])
        print(f"  {lbl:<46} | IS: PF={st_is['pf']:4.2f} Net={st_is['net']:+5.1f}% ({st_is['n']}) | OOS: PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}% ({st_oos['n']})")

    print("\n### 1B. NEIGHBORHOOD GRID: High-Vol Flush Rebound CE (p_vr + b01_pos at 09:45) ###")
    for vr_th in [95, 100, 105, 110, 115, 125]:
        for pos_th in [0.25, 0.35, 0.45]:
            m = (sess["p_vr10"] >= vr_th) & (sess["b01_pos"] <= pos_th)
            df = sim_detailed(sess.loc[m, "date"].tolist(), p_days, smap, "LONG", 2, 0.75, None, "15:15", 0.08)
            st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
            print(f"  p_vr>={vr_th:3d} & b01_pos<={pos_th:.2f} | IS: n={st_is['n']:2d} WR={st_is['wr']:4.1f}% PF={st_is['pf']:4.2f} | OOS: n={st_oos['n']:2d} WR={st_oos['wr']:4.1f}% PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    print("\n### 1C. NEIGHBORHOOD GRID: High-Vol Lower-Wick CE (p_vr + p_lw at 09:30) ###")
    for vr_th in [95, 105, 110, 120]:
        for lw_th in [0.25, 0.30, 0.35, 0.40]:
            m = (sess["p_vr10"] >= vr_th) & (sess["p_lw"] >= lw_th)
            df = sim_detailed(sess.loc[m, "date"].tolist(), p_days, smap, "LONG", 1, 0.75, 2.0, "15:15", 0.08)
            st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
            print(f"  p_vr>={vr_th:3d} & p_lw>={lw_th:.2f}    | IS: n={st_is['n']:2d} WR={st_is['wr']:4.1f}% PF={st_is['pf']:4.2f} | OOS: n={st_oos['n']:2d} WR={st_oos['wr']:4.1f}% PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    # Deep breakdowns for top LONG candidates
    deep_report(
        "L1: High-Vol Morning Flush Rebound CE (p_vr>=105 & b01_pos<=0.35 -> 09:45 Open, SL0.75ATR EOD)",
        sess.loc[(sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35), "date"].tolist(),
        p_days, smap, "LONG", 2, 0.75, None, "15:15"
    )
    deep_report(
        "L2: High-Vol Prev Lower-Wick Support CE (p_vr>=105 & p_lw>=0.35 -> 09:30 Open, SL0.75ATR TP2.0%)",
        sess.loc[(sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35), "date"].tolist(),
        p_days, smap, "LONG", 1, 0.75, 2.0, "15:15"
    )
    deep_report(
        "L3: 09:15 Panic Volume Flush Bounce CE (vp>=180 & b0_pos<=0.30 -> 09:30 Open, SL0.85ATR EOD)",
        sess.loc[(sess["b0_vp"] >= 180) & (sess["b0_pos"] <= 0.30), "date"].tolist(),
        p_days, smap, "LONG", 1, 0.85, None, "15:15"
    )

    # =========================================================================
    # 2. NEIGHBORHOOD & PARAMETER STRESS ON TOP SHORT CONCEPTS
    # =========================================================================
    print("\n\n### 2. SHORT CANDIDATES: NEIGHBORHOOD & REGIME CHECK ###")
    print("--- 2A. Tight BBW PE Threshold Sweep (09:15 Open PE, SL=0.75ATR, TP=1.5%) ---")
    for bbw_th in [7.5, 8.0, 8.5, 9.0, 9.5, 10.5, 11.5]:
        m = sess["p_bbw"] < bbw_th
        df = sim_detailed(sess.loc[m, "date"].tolist(), p_days, smap, "SHORT", 0, 0.75, 1.5, "15:15", 0.08)
        st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
        print(f"  p_bbw < {bbw_th:4.1f}% | IS: n={st_is['n']:2d} WR={st_is['wr']:4.1f}% PF={st_is['pf']:4.2f} Net={st_is['net']:+5.1f}% | OOS: n={st_oos['n']:2d} WR={st_oos['wr']:4.1f}% PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    print("\n--- 2B. Tight BBW<9.0% SL/TP Matrix ---")
    m_bbw = sess["p_bbw"] < 9.0
    for sl in [0.5, 0.75, 1.0]:
        for tp in [1.2, 1.5, 2.0, None]:
            df = sim_detailed(sess.loc[m_bbw, "date"].tolist(), p_days, smap, "SHORT", 0, sl, tp, "15:15", 0.08)
            st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
            tp_s = f"{tp:.1f}%" if tp else "EOD "
            print(f"  SL={sl:.2f} TP={tp_s} | IS: n={st_is['n']:2d} PF={st_is['pf']:4.2f} Net={st_is['net']:+5.1f}% | OOS: n={st_oos['n']:2d} PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    print("\n--- 2C. Opening Green Pop vs Red Nifty Trap PE (b0_pos + n_b0_ret at 09:30) ---")
    for pos_th in [0.55, 0.65, 0.75]:
        for n_th in [0.0, -0.1, -0.2]:
            m = (sess["b0_pos"] >= pos_th) & (sess["n_b0_ret"] < n_th)
            df = sim_detailed(sess.loc[m, "date"].tolist(), p_days, smap, "SHORT", 1, 0.75, 2.0, "15:15", 0.08)
            st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
            print(f"  b0_pos>={pos_th:.2f} & nifty<{n_th:+.1f}% | IS: n={st_is['n']:2d} WR={st_is['wr']:4.1f}% PF={st_is['pf']:4.2f} | OOS: n={st_oos['n']:2d} WR={st_oos['wr']:4.1f}% PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    print("\n--- 2D. Near 20D High Fade PE (p_h20_rat + b1>vwap at 09:45) ---")
    for h_th in [0.94, 0.96, 0.975]:
        m = (sess["p_h20_rat"] >= h_th) & (sess["b1_vwap_d"] > 0.0)
        df = sim_detailed(sess.loc[m, "date"].tolist(), p_days, smap, "SHORT", 2, 0.75, None, "15:15", 0.08)
        st_is, st_oos = stats(df[~df["is_oos"]]), stats(df[df["is_oos"]])
        print(f"  h20_rat>={h_th:.3f} & b1>vwap | IS: n={st_is['n']:3d} WR={st_is['wr']:4.1f}% PF={st_is['pf']:4.2f} | OOS: n={st_oos['n']:2d} WR={st_oos['wr']:4.1f}% PF={st_oos['pf']:4.2f} Net={st_oos['net']:+5.1f}%")

    deep_report(
        "S1: Tight BBW Coil Bleed PE (p_bbw < 9.0% -> 09:15 Open, SL0.75ATR TP1.5%)",
        sess.loc[sess["p_bbw"] < 9.0, "date"].tolist(),
        p_days, smap, "SHORT", 0, 0.75, 1.5, "15:15"
    )
    deep_report(
        "S2: Opening Pop vs Red Nifty Trap PE (b0_pos>=0.65 & n_b0<0 -> 09:30 Open, SL0.75ATR TP2.0%)",
        sess.loc[(sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0.0), "date"].tolist(),
        p_days, smap, "SHORT", 1, 0.75, 2.0, "15:15"
    )
    deep_report(
        "S3: Near 20D High Intraday Exhaustion PE (p_h20_rat>=0.96 & b1>vwap -> 09:45 Open, SL0.75ATR EOD)",
        sess.loc[(sess["p_h20_rat"] >= 0.96) & (sess["b1_vwap_d"] > 0.0), "date"].tolist(),
        p_days, smap, "SHORT", 2, 0.75, None, "15:15"
    )

    # =========================================================================
    # 3. INTRADAY 5M MICROSTRUCTURE TIMING ON L1 (p_vr>=105 & b01_pos<=0.35)
    # =========================================================================
    print("\n\n### 3. 5M REVERSAL TIMING CHECK ON L1 (2024-11-27 -> 2026-11-27) ###")
    l1_dates = [d for d in sess.loc[(sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35), "date"].tolist() if d in p5_days]
    print(f"L1 days with 5m data: {len(l1_dates)} (IS5m={sum(d < cp.OOS_CUTOFF for d in l1_dates)}, OOS={sum(d >= cp.OOS_CUTOFF for d in l1_dates)})")
    # Compare entering at 09:45 Open directly vs waiting for first 5m green close after 09:45!
    res_direct = []
    res_5m_confirm = []
    for d in l1_dates:
        df5 = p5_days[d]
        sm = smap[d]
        atr_pct = sm["p_atr_pct"]
        # 09:45 bar is index 6 in 5m (09:15,20,25,30,35,40,45)
        b0945 = df5[df5["hhmm"] == "09:45"]
        if not len(b0945):
            continue
        i0 = int(b0945.index[0])
        # Direct 09:45
        e = float(df5.iloc[i0]["open"])
        sl = e * (1 - 0.75 * atr_pct / 100.0)
        ex = float(df5.iloc[-1]["close"])
        for j in range(i0, len(df5)):
            if float(df5.iloc[j]["low"]) <= sl:
                ex = sl; break
        res_direct.append({"date": d, "is_oos": d >= cp.OOS_CUTOFF, "net_pnl": (ex - e) / e * 100.0 - 0.08})

        # Confirm: wait until first 5m green candle between 09:45 and 11:00 (bars i0..i0+15) with close > prior high
        entered = False
        for k in range(i0, min(i0 + 16, len(df5) - 1)):
            cur = df5.iloc[k]
            prv = df5.iloc[k - 1]
            if cur["close"] > cur["open"] and cur["close"] > prv["high"]:
                e2 = float(df5.iloc[k + 1]["open"])
                sl2 = e2 * (1 - 0.75 * atr_pct / 100.0)
                ex2 = float(df5.iloc[-1]["close"])
                for j in range(k + 1, len(df5)):
                    if float(df5.iloc[j]["low"]) <= sl2:
                        ex2 = sl2; break
                res_5m_confirm.append({"date": d, "is_oos": d >= cp.OOS_CUTOFF, "net_pnl": (ex2 - e2) / e2 * 100.0 - 0.08})
                entered = True
                break

    df_dir = pd.DataFrame(res_direct)
    df_cfm = pd.DataFrame(res_5m_confirm)
    print(f"  Direct 09:45 Open     : ALL[{fmt(stats(df_dir))}]")
    print(f"                          IS [{fmt(stats(df_dir[~df_dir['is_oos']]))}] | OOS[{fmt(stats(df_dir[df_dir['is_oos']]))}]")
    print(f"  Wait 5m Green>PrevHigh: ALL[{fmt(stats(df_cfm))}]")
    print(f"                          IS [{fmt(stats(df_cfm[~df_cfm['is_oos']]))}] | OOS[{fmt(stats(df_cfm[df_cfm['is_oos']]))}]")

    # =========================================================================
    # 4. CHECK PORTFOLIO COMBINATION (NON-OVERLAPPING CE + PE RULES)
    # =========================================================================
    print("\n\n### 4. COMBINED UNCORRELATED PORTFOLIO CHECK (CE + PE) ###")
    # Test combining L1, L2, S1, S2 (checking overlap & combined equity curve)
    trades_all = []
    # Priority or independent tracks (one trade per day max? check conflict rate!)
    l1_set = set(sess.loc[(sess["p_vr10"] >= 105) & (sess["b01_pos"] <= 0.35), "date"])
    l2_set = set(sess.loc[(sess["p_vr10"] >= 105) & (sess["p_lw"] >= 0.35), "date"])
    s1_set = set(sess.loc[sess["p_bbw"] < 9.0, "date"])
    s2_set = set(sess.loc[(sess["b0_pos"] >= 0.65) & (sess["n_b0_ret"] < 0.0), "date"])
    print(f"Overlap L1 & S1: {len(l1_set & s1_set)} | L1 & S2: {len(l1_set & s2_set)} | L2 & S1: {len(l2_set & s1_set)} | L1 & L2: {len(l1_set & l2_set)}")

    df_l1 = sim_detailed(sorted(l1_set), p_days, smap, "LONG", 2, 0.75, None, "15:15", 0.08).assign(tag="L1")
    df_l2 = sim_detailed(sorted(l2_set - l1_set), p_days, smap, "LONG", 1, 0.75, 2.0, "15:15", 0.08).assign(tag="L2_excl")
    df_s1 = sim_detailed(sorted(s1_set), p_days, smap, "SHORT", 0, 0.75, 1.5, "15:15", 0.08).assign(tag="S1")
    df_s2 = sim_detailed(sorted(s2_set - s1_set), p_days, smap, "SHORT", 1, 0.75, 2.0, "15:15", 0.08).assign(tag="S2_excl")

    comb = pd.concat([df_l1, df_l2, df_s1, df_s2], ignore_index=True).sort_values("date")
    print(f"  Combined Portfolio (4 tracks): ALL[{fmt(stats(comb))}]")
    print(f"                                 IS [{fmt(stats(comb[~comb['is_oos']]))}]")
    print(f"                                 OOS[{fmt(stats(comb[comb['is_oos']]))}]")
    for yr, grp in comb.groupby("year"):
        print(f"    Year {yr}: {fmt(stats(grp))}")


if __name__ == "__main__":
    main()
