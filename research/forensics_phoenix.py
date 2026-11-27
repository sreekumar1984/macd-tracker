#!/usr/bin/env python3
"""
Exhaustive Institutional Forensics on NSE:PHOENIXLTD.
Tests 50+ pre-move features, wider ATR stops (1.0/1.25 ATR), 10:00 & 12:30 afternoon
styles, PDH/PDL liquidity sweeps, yesterday sector catch-up, 5m VWAP pullbacks,
and expanded IS->OOS discovery to verify if ANY genuine institutional pattern exists.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/sree/macd_momentum_tracker/research")
sys.path.insert(0, "/Users/sree/.agents/skills/fno-algo-decoder")

import probe_institutional_flows as pf
from lib.indicators import compute_adx
from lib.simulator import calc_stats, simulate_trades

DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
OOS_CUTOFF = "2025-11-27"


def build_phoenix_forensic() -> tuple:
    peers = ["PRESTIGE", "GODREJPROP", "LODHA", "OBEROIRLTY", "DLF"]
    sess, p15_days, p5_days = pf.build_institutional_table("PHOENIXLTD", peers)

    sd = pd.read_csv(DATA_DIR / "PHOENIXLTD_day.csv")
    sd["date"] = sd["timestamp"].str.slice(0, 10)
    sd = sd.sort_values("date").reset_index(drop=True)

    fd = pd.read_csv(DATA_DIR / "PHOENIXLTD_FUT_day.csv")
    fd["date"] = fd["timestamp"].str.slice(0, 10)
    fd = fd.sort_values("date").reset_index(drop=True)
    sd = sd.merge(fd[["date", "volume", "oi"]].rename(columns={"volume": "fv", "oi": "foi"}), on="date", how="left")

    # Peer daily returns
    peer_dfs = []
    for sym in peers:
        d = pd.read_csv(DATA_DIR / f"{sym}_day.csv")
        d["date"] = d["timestamp"].str.slice(0, 10)
        d = d.sort_values("date").reset_index(drop=True)
        d[f"{sym}_r"] = d["close"].pct_change(1) * 100.0
        peer_dfs.append(d[["date", f"{sym}_r"]])
    pm = peer_dfs[0]
    for nxt in peer_dfs[1:]:
        pm = pm.merge(nxt, on="date", how="outer")
    pm["peer_r1"] = pm[[f"{sym}_r" for sym in peers]].mean(axis=1)
    sd = sd.merge(pm[["date", "peer_r1"]], on="date", how="left")

    nd = pd.read_csv(DATA_DIR / "NIFTY50_day.csv")
    nd["date"] = nd["timestamp"].str.slice(0, 10)
    nd = nd.sort_values("date").reset_index(drop=True)
    nd["n_r1"] = nd["close"].pct_change(1) * 100.0
    nd["n_r5"] = nd["close"].pct_change(5) * 100.0
    sd = sd.merge(nd[["date", "n_r1", "n_r5"]], on="date", how="left")

    c, h, l, o, v = sd["close"], sd["high"], sd["low"], sd["open"], sd["volume"]
    ret1 = c.pct_change(1) * 100.0
    ret5 = c.pct_change(5) * 100.0
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    obv_z20 = (obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, np.nan)
    adx14, pdi14, mdi14 = compute_adx(h, l, c, 14)
    vr3_20 = (v.rolling(3).mean() / v.rolling(20).mean()) * 100.0
    fv_z = (sd["fv"] / sd["fv"].rolling(20).mean()) * 100.0
    oi_2d = (sd["foi"].pct_change(2) * 100.0)
    oi_2d_clean = oi_2d.where(oi_2d.abs() <= 40.0, np.nan)

    dn_s = (ret1 < 0).astype(int)
    consec_dn = dn_s * (dn_s.groupby((dn_s != dn_s.shift()).cumsum()).cumcount() + 1)
    up_s = (ret1 > 0).astype(int)
    consec_up = up_s * (up_s.groupby((up_s != up_s.shift()).cumsum()).cumcount() + 1)

    ext = pd.DataFrame({
        "date": sd["date"],
        "p_ret5": ret5.shift(1),
        "p_dist_ema20": ((c - ema20) / ema20 * 100.0).shift(1),
        "p_dist_ema50": ((c - ema50) / ema50 * 100.0).shift(1),
        "p_vr3_20": vr3_20.shift(1),
        "p_obv_z20": obv_z20.shift(1),
        "p_adx14_d": adx14.shift(1),
        "p_di_diff_d": (pdi14 - mdi14).shift(1),
        "p_consec_dn": consec_dn.shift(1),
        "p_consec_up": consec_up.shift(1),
        "p_peer_r1": sd["peer_r1"].shift(1),
        "p_rel_peer1": (ret1 - sd["peer_r1"]).shift(1),
        "p_rel_n1": (ret1 - sd["n_r1"]).shift(1),
        "p_n_r5": sd["n_r5"].shift(1),
        "p_fut_vr20": fv_z.shift(1),
        "p_oi_2d": oi_2d_clean.shift(1),
    })
    sess = sess.merge(ext, on="date", how="left")
    sess["half"] = sess["date"].str.slice(0, 4) + np.where(sess["date"].str.slice(5, 7) <= "06", "-H1", "-H2")

    # PDH / PDL sweeps + morning 45m (bars 0..2 = 09:15..10:00) metrics
    sweep_pdh, sweep_pdl, b02_pos, b02_ret, b2_vwap_d = [], [], [], [], []
    aft_ret, morn_ret = [], []
    for _, row in sess.iterrows():
        df = p15_days.get(row["date"])
        if df is None or len(df) < 15:
            sweep_pdh.append(False); sweep_pdl.append(False)
            b02_pos.append(np.nan); b02_ret.append(np.nan); b2_vwap_d.append(np.nan)
            aft_ret.append(np.nan); morn_ret.append(np.nan)
            continue
        b0, b2 = df.iloc[0], df.iloc[2]
        ph, pl = float(row["prev_high"]), float(row["prev_low"])
        sweep_pdh.append((float(b0["high"]) > ph) and (float(b0["close"]) < ph))
        sweep_pdl.append((float(b0["low"]) < pl) and (float(b0["close"]) > pl))
        hi02, lo02 = float(df.iloc[:3]["high"].max()), float(df.iloc[:3]["low"].min())
        b02_pos.append((float(b2["close"]) - lo02) / max(hi02 - lo02, 1e-6))
        b02_ret.append((float(b2["close"]) - float(b0["open"])) / float(b0["open"]) * 100.0)
        b2_vwap_d.append((float(b2["close"]) - float(b2["vwap"])) / float(b2["vwap"]) * 100.0)
        # Morning (09:15->12:30 close, bar 12) & Afternoon (12:30 Open bar 13 -> EOD)
        morn_ret.append((float(df.iloc[12]["close"]) - float(b0["open"])) / float(b0["open"]) * 100.0)
        aft_ret.append((float(df.iloc[-1]["close"]) - float(df.iloc[13]["open"])) / float(df.iloc[13]["open"]) * 100.0)

    sess["sweep_pdh"] = sweep_pdh
    sess["sweep_pdl"] = sweep_pdl
    sess["b02_pos"] = b02_pos
    sess["b02_ret"] = b02_ret
    sess["b2_vwap_d"] = b2_vwap_d
    sess["morn_ret"] = morn_ret
    sess["aft_ret"] = aft_ret
    return sess, p15_days, p5_days


def main():
    sess, p15_days, p5_days = build_phoenix_forensic()
    smap = sess.set_index("date").to_dict(orient="index")

    print("=== 1. STRICT IN-SAMPLE FEATURE SEPARATION: PHOENIXLTD ===")
    is_s = sess[~sess["is_oos"]]
    up = is_s[is_s["ret_0915_eod"] >= 2.5]
    dn = is_s[is_s["ret_0915_eod"] <= -2.5]
    nm = is_s[is_s["ret_0915_eod"].abs() < 1.2]
    print(f"IS Counts: BIG UP (>=+2.5%) n={len(up)} | BIG DN (<=-2.5%) n={len(dn)} | FLAT n={len(nm)}\n")

    cols = [
        "gap_pct", "p_bbw", "p_atr_pct", "p_vr10_d", "p_vr3_20", "p_fut_vr20",
        "p_rng_atr", "p_clv", "p_cmf5", "p_cmf20", "p_lw", "p_uw", "p_rsi14", "p_macd_hist",
        "p_ret1_d", "p_ret3", "p_ret5", "p_dist_ema20", "p_dist_ema50", "p_obv_z20", "p_adx14_d",
        "p_di_diff_d", "p_consec_dn", "p_consec_up", "p_peer_r1", "p_rel_peer1", "p_n_rsi14",
        "p_rel_n1", "p_oi_2d", "p_oi_5d", "p_basis_z", "p_fut_spot_z", "b0_vp", "b0_pos", "b0_ret",
    ]
    rows = []
    for c in cols:
        mu_u, mu_d, mu_n = up[c].mean(), dn[c].mean(), nm[c].mean()
        sd = is_s[c].std()
        z = abs(mu_u - mu_d) / sd if (sd and not pd.isna(sd) and sd > 0) else 0.0
        rows.append((z, c, mu_u, mu_d, mu_n))
    rows.sort(reverse=True)
    print(f"  {'Feature':<16} | {'|U-D|/sd':>8} | {'BIG UP':>9} | {'BIG DN':>9} | {'FLAT':>9}")
    print("  " + "-" * 62)
    for z, c, u, d, n in rows[:20]:
        print(f"  {c:<16} | {z:8.2f} | {u:+9.2f} | {d:+9.2f} | {n:+9.2f}")

    print("\n=== 2. TIME-OF-DAY & AFTERNOON SESSION ANATOMY ===")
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

    print("\n=== 3. ALTERNATIVE INSTITUTIONAL STYLES ON PHOENIXLTD ===")
    tests = [
        ("PE: PDH Sweep & Close<PDH -> 09:30 PE TP2%", "SHORT", 1, 0.85, 2.0, "15:15", sess["sweep_pdh"]),
        ("CE: PDL Sweep & Close>PDL -> 09:30 CE TP2%", "LONG", 1, 0.85, 2.0, "15:15", sess["sweep_pdl"]),
        ("CE: 45m ORB Strong (10:00 Open) b02_pos>=0.7 & vp>=125", "LONG", 3, 0.85, 2.0, "15:15", (sess["b02_pos"] >= 0.7) & (sess["b0_vp"] >= 125) & (sess["b2_vwap_d"] > 0)),
        ("PE: 45m ORB Weak   (10:00 Open) b02_pos<=0.3 & vp>=125", "SHORT", 3, 0.85, 2.0, "15:15", (sess["b02_pos"] <= 0.3) & (sess["b0_vp"] >= 125) & (sess["b2_vwap_d"] < 0)),
        ("CE: Lagged Realty Yest (rel_peer1<-1.0 & peer>0.5)->0915 CE", "LONG", 0, 1.0, 2.0, "15:15", (sess["p_rel_peer1"] < -1.0) & (sess["p_peer_r1"] > 0.5)),
        ("PE: Led Realty Yest    (rel_peer1>+1.0 & peer<0)  ->0915 PE", "SHORT", 0, 1.0, 2.0, "15:15", (sess["p_rel_peer1"] > 1.0) & (sess["p_peer_r1"] < 0)),
        ("CE: Afternoon Reversal (morn_ret<-1.0 & VR>=100)->12:45 CE", "LONG", 14, 0.75, 1.8, "15:15", (sess["morn_ret"] < -1.0) & (sess["p_vr10_d"] >= 100)),
        ("PE: Afternoon Fade     (morn_ret>+1.0 & bbw<14) ->12:45 PE", "SHORT", 14, 0.75, 1.8, "15:15", (sess["morn_ret"] > 1.0) & (sess["p_bbw"] < 14)),
        ("CE: Afternoon Cont.    (morn_ret>+1.0 & b0>VWAP)->12:45 CE", "LONG", 14, 0.75, 1.8, "15:15", (sess["morn_ret"] > 1.0) & (sess["b0_vwap_d"] > 0)),
        ("CE: Wide SL (1.25 ATR) L1 Flush Rebound -> 09:45 CE", "LONG", 2, 1.25, None, "15:15", (sess["p_vr10_d"] >= 105) & (sess["b01_pos"] <= 0.35)),
        ("CE: Wide SL (1.25 ATR) Gap<-1.0% -> 09:15 Open CE TP2%", "LONG", 0, 1.25, 2.0, "15:15", sess["gap_pct"] < -1.0),
        ("CE: 3+ Down Streak -> 09:15 Open CE TP2% (SL 1.0 ATR)", "LONG", 0, 1.0, 2.0, "15:15", sess["p_consec_dn"] >= 3),
        ("PE: 3+ Up Streak   -> 09:15 Open PE TP2% (SL 1.0 ATR)", "SHORT", 0, 1.0, 2.0, "15:15", sess["p_consec_up"] >= 3),
    ]
    for lbl, d_dir, eb, sl, tp, ex, cond in tests:
        dates = sess.loc[cond.fillna(False), "date"].tolist()
        pf.show(lbl, simulate_trades(dates, p15_days, smap, d_dir, eb, sl, tp, ex, 0.08, OOS_CUTOFF))

    print("\n=== 4. 5M VWAP PULLBACK & SPIKE FADE (2y 5m era) ===")
    # 5m pullback after strong 09:15
    pb_ce, pb_pe, sp_fade_pe, fl_fade_ce = [], [], [], []
    for d in sorted(p5_days.keys()):
        if d not in smap: continue
        d5, sm = p5_days[d], smap[d]
        if len(d5) < 25: continue
        atr_pct = float(sm["p_atr_pct"])
        half = d[:4] + ("-H1" if d[5:7] <= "06" else "-H2")

        # 5m first-bar >=+1.0% spike fade / <=-1.0% flush bounce
        b0 = d5.iloc[0]
        r0 = (float(b0["close"]) - float(b0["open"])) / float(b0["open"]) * 100.0
        for cond, d_dir, store in [(r0 >= 1.0, "SHORT", sp_fade_pe), (r0 <= -1.0, "LONG", fl_fade_ce)]:
            if cond:
                e = float(d5.iloc[1]["open"])
                sl = e * (1 + 0.85 * atr_pct / 100.0) if d_dir == "SHORT" else e * (1 - 0.85 * atr_pct / 100.0)
                tp = e * 0.985 if d_dir == "SHORT" else e * 1.015
                ex = float(d5.iloc[-1]["close"])
                for j in range(1, len(d5)):
                    hi, lo = float(d5.iloc[j]["high"]), float(d5.iloc[j]["low"])
                    if d_dir == "SHORT":
                        if hi >= sl: ex = sl; break
                        if lo <= tp: ex = tp; break
                    else:
                        if lo <= sl: ex = sl; break
                        if hi >= tp: ex = tp; break
                raw = (e - ex) / e * 100.0 if d_dir == "SHORT" else (ex - e) / e * 100.0
                store.append({"date": d, "half": half, "is_oos": d >= OOS_CUTOFF, "net_pnl": raw - 0.08})

        # 5m VWAP pullback after M1 CE or M2 PE
        if sm["b0_pos"] >= 0.65 and sm["b0_vp"] >= 125 and sm["b0_vwap_d"] > 0:
            for k in range(3, min(21, len(d5) - 1)):
                bk = d5.iloc[k]
                if bk["low"] <= bk["vwap"] * 1.001 and bk["close"] > bk["open"] and bk["close"] > bk["vwap"]:
                    e = float(d5.iloc[k + 1]["open"])
                    sl, tp, ex = e * (1 - 0.85 * atr_pct / 100.0), e * 1.02, float(d5.iloc[-1]["close"])
                    for j in range(k + 1, len(d5)):
                        if float(d5.iloc[j]["low"]) <= sl: ex = sl; break
                        if float(d5.iloc[j]["high"]) >= tp: ex = tp; break
                    pb_ce.append({"date": d, "half": half, "is_oos": d >= OOS_CUTOFF, "net_pnl": (ex - e) / e * 100.0 - 0.08})
                    break

    for lbl, arr in [
        ("5m First-Bar >=+1.0% Spike Fade PE TP1.5%", sp_fade_pe),
        ("5m First-Bar <=-1.0% Flush Bounce CE TP1.5%", fl_fade_ce),
        ("5m M1 VWAP Pullback CE TP2%", pb_ce),
    ]:
        pf.show(lbl, pd.DataFrame(arr) if arr else pd.DataFrame())

    print("\n=== 5. EXPANDED MINER WITH WIDER SL (1.1 ATR) & 10:00 OPEN ENTRY (IS min n=25, WR>=64%) ===")
    all_dates = sess["date"].tolist()
    pre = {}
    for d_dir in ["LONG", "SHORT"]:
        for eb, elab in [(0, "09:15"), (1, "09:30"), (3, "10:00")]:
            for tp_p, clab in [(1.5, "TP1.5"), (2.0, "TP2.0"), (None, "EOD")]:
                pre[(d_dir, elab, clab)] = simulate_trades(all_dates, p15_days, smap, d_dir, eb, 1.10, tp_p, "15:15", 0.08, OOS_CUTOFF).set_index("date")
    feats = {
        "dist20>2.5": sess["p_dist_ema20"] > 2.5, "dist20<-2.5": sess["p_dist_ema20"] < -2.5,
        "dist50>4": sess["p_dist_ema50"] > 4.0, "dist50<-4": sess["p_dist_ema50"] < -4.0,
        "obv_z>0.5": sess["p_obv_z20"] > 0.5, "obv_z<-0.5": sess["p_obv_z20"] < -0.5,
        "vr3_20>110": sess["p_vr3_20"] > 110, "vr3_20<85": sess["p_vr3_20"] < 85,
        "futvr>=120": sess["p_fut_vr20"] >= 120, "p_vr>=110": sess["p_vr10_d"] >= 110, "p_vr<=80": sess["p_vr10_d"] <= 80,
        "p_bbw>=14": sess["p_bbw"] >= 14, "p_bbw<11": sess["p_bbw"] < 11,
        "p_rsi<45": sess["p_rsi14"] < 45, "p_rsi>58": sess["p_rsi14"] > 58,
        "p_mh>0": sess["p_macd_hist"] > 0, "p_n_rsi<45": sess["p_n_rsi14"] < 45,
        "relPeer1<-0.5": sess["p_rel_peer1"] < -0.5, "relPeer1>0.5": sess["p_rel_peer1"] > 0.5,
        "consecDn>=2": sess["p_consec_dn"] >= 2, "consecUp>=2": sess["p_consec_up"] >= 2,
        "gap>0.15": sess["gap_pct"] > 0.15, "gap<-0.2": sess["gap_pct"] < -0.2,
        "b0_pos>=0.65": sess["b0_pos"] >= 0.65, "b0_pos<=0.35": sess["b0_pos"] <= 0.35,
        "b02_pos>=0.65": sess["b02_pos"] >= 0.65, "b02_pos<=0.35": sess["b02_pos"] <= 0.35,
    }
    keys = list(feats.keys())
    masks = {k: feats[k].fillna(False).values for k in keys}
    is_m, oos_m = (~sess["is_oos"]).values, sess["is_oos"].values
    dates_arr = sess["date"].values

    for d_dir in ["LONG", "SHORT"]:
        cands = []
        for elab in ["09:15", "09:30", "10:00"]:
            for clab in ["TP1.5", "TP2.0", "EOD"]:
                pnl = pre[(d_dir, elab, clab)].reindex(dates_arr)["net_pnl"].values
                for i in range(len(keys)):
                    if elab == "09:15" and (keys[i].startswith("b0")): continue
                    if elab == "09:30" and keys[i].startswith("b02"): continue
                    for j in range(i + 1, len(keys)):
                        if elab == "09:15" and (keys[j].startswith("b0")): continue
                        if elab == "09:30" and keys[j].startswith("b02"): continue
                        m = masks[keys[i]] & masks[keys[j]]
                        vi, vo = pnl[m & is_m], pnl[m & oos_m]
                        if len(vi) < 25 or len(vo) < 12: continue
                        wri, wro = (vi > 0).mean() * 100.0, (vo > 0).mean() * 100.0
                        pfi = vi[vi > 0].sum() / max(np.abs(vi[vi <= 0].sum()), 1e-9)
                        pfo = vo[vo > 0].sum() / max(np.abs(vo[vo <= 0].sum()), 1e-9)
                        if wri >= 64.0 and pfi >= 1.65:
                            cands.append({"rule": f"{elab} [{clab}] {keys[i]} & {keys[j]}", "n_is": len(vi), "wr_is": wri, "pf_is": pfi, "n_oos": len(vo), "wr_oos": wro, "pf_oos": pfo, "net_oos": float(vo.sum())})
        if not cands:
            print(f"  {d_dir}: 0 rules passed IS>=64%.")
            continue
        cdf = pd.DataFrame(cands).sort_values(["pf_oos", "wr_oos"], ascending=False)
        print(f"  {d_dir}: {len(cdf)} IS>=64% rules | OOS Median WR={cdf['wr_oos'].median():.1f}% PF={cdf['pf_oos'].median():.2f} | % OOS PF>=1.50={(cdf['pf_oos']>=1.50).mean()*100:.1f}%")
        for _, r in cdf.head(8).iterrows():
            print(f"    {r['rule']:<48} | IS: n={r['n_is']:2d} WR={r['wr_is']:5.1f}% PF={r['pf_is']:4.2f} | OOS: n={r['n_oos']:2d} WR={r['wr_oos']:5.1f}% PF={r['pf_oos']:4.2f} Net={r['net_oos']:+5.1f}%")


if __name__ == "__main__":
    main()
