"""
Live Background Institutional Action Scanner powered by `fno-algo-decoder` skill.
Continuously scans all ~200 F&O futures using `fno-algo-decoder/lib/archetypes.py`
against 120d 1D + 60d 15m data + live macd_history.db telemetry.
Surfaces ONLY futures whose conditions are fulfilled AND proven >= 70% win rate
so you can look at the list and take action.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SKILL_ROOT = Path("/Users/sree/.agents/skills/fno-algo-decoder")
DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")

if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from lib.archetypes import ARCHETYPES
from lib.indicators import compute_macd, compute_rsi

_BASELINE_CACHE: Dict[str, Any] = {"mtime": None, "data": None}


def _arch_is_pure_premarket(rule_text: str) -> bool:
    """True when an archetype needs zero intraday opening bar confirmation."""
    intra_tokens = ("gap_pct", "b0_pos", "b0_vp", "b0_ret", "b0_vwap_d", "b01_pos", "b1_vwap_d", "n_b0_ret")
    return not any(tok in rule_text for tok in intra_tokens)


def _arch_intra_tokens(rule_text: str) -> bool:
    """True when an archetype uses ONLY intraday opening features (no prior daily gate)."""
    daily_tokens = (
        "p_vr10", "p_lw", "p_rng_atr", "p_consec_dn", "p_cmf", "p_obv", "p_oi_5d",
        "p_macd_hist", "p_n_rsi14", "p_h20_rat", "p_rsi14", "p_bbw", "p_inside", "p_z_ema20", "p_ret1",
    )
    return not any(tok in rule_text for tok in daily_tokens)


def _sim_60d_combo(
    feat_df: pd.DataFrame,
    day_groups: Dict[str, pd.DataFrame],
    mask_dates: List[str],
    direction: str,
    eb: int,
    sl_mult: float,
    tp_pct: Optional[float],
) -> Dict[str, Any]:
    """Fast 60d intraday backtest on cached 15m bars (SL-first, Base + 50% Partial@1%+BE)."""
    fmap = feat_df.set_index("date").to_dict(orient="index")
    pnls_base, pnls_part = [], []
    is_long = direction == "CE"
    for d in mask_dates:
        if d not in day_groups or d not in fmap:
            continue
        g = day_groups[d]
        if len(g) <= eb + 1:
            continue
        atr_pct = fmap[d]["p_atr_pct"]
        if pd.isna(atr_pct) or atr_pct <= 0:
            continue
        e = float(g.iloc[eb]["Open"])
        if e <= 0:
            continue
        sl = e * (1.0 - sl_mult * atr_pct / 100.0) if is_long else e * (1.0 + sl_mult * atr_pct / 100.0)
        tp = (e * (1.0 + tp_pct / 100.0) if is_long else e * (1.0 - tp_pct / 100.0)) if tp_pct else None

        ex = float(g.iloc[-1]["Close"])
        for j in range(eb, len(g)):
            hi, lo = float(g.iloc[j]["High"]), float(g.iloc[j]["Low"])
            if is_long:
                if lo <= sl: ex = sl; break
                if tp and hi >= tp: ex = tp; break
            else:
                if hi >= sl: ex = sl; break
                if tp and lo <= tp: ex = tp; break
        raw = (ex - e) / e * 100.0 if is_long else (e - ex) / e * 100.0
        pnls_base.append(raw - 0.08)

        booked, sl_p, ex_p = False, sl, float(g.iloc[-1]["Close"])
        p_tp = e * (1.01 if is_long else 0.99)
        for j in range(eb, len(g)):
            hi, lo = float(g.iloc[j]["High"]), float(g.iloc[j]["Low"])
            if is_long:
                if lo <= sl_p: ex_p = sl_p; break
                if not booked and hi >= p_tp: booked = True; sl_p = max(sl_p, e * 1.0005)
                if tp and hi >= tp: ex_p = tp; break
            else:
                if hi >= sl_p: ex_p = sl_p; break
                if not booked and lo <= p_tp: booked = True; sl_p = min(sl_p, e * 0.9995)
                if tp and lo <= tp: ex_p = tp; break
        raw_rem = (ex_p - e) / e * 100.0 if is_long else (e - ex_p) / e * 100.0
        raw_p = (0.5 * 1.0 + 0.5 * raw_rem) if booked else raw_rem
        pnls_part.append(raw_p - 0.08)

    n = len(pnls_base)
    if n == 0:
        return {"n": 0, "wr": 0.0, "pwr": 0.0, "pf": 0.0}
    arr = np.array(pnls_base)
    parr = np.array(pnls_part)
    pf = float(arr[arr > 0].sum() / max(abs(arr[arr <= 0].sum()), 1e-9))
    return {
        "n": n,
        "wr": round(float((arr > 0).mean() * 100.0), 1),
        "pwr": round(float((parr > 0).mean() * 100.0), 1),
        "pf": round(min(pf, 99.0), 2),
    }


def _load_3y_dossier_lookup() -> Dict[Tuple[str, str], dict]:
    """Load validated (symbol, archetype) tracks from fno-algo-decoder/store/dossiers."""
    out: Dict[Tuple[str, str], dict] = {}
    dossiers_dir = SKILL_ROOT / "store" / "dossiers"
    if not dossiers_dir.exists():
        return out
    for p in dossiers_dir.glob("*.json"):
        try:
            dos = json.loads(p.read_text())
            sym = dos.get("symbol", p.stem).upper()
            for arch_name in dos.get("passing_archetypes", []):
                a = dos.get("archetypes", {}).get(arch_name)
                if a:
                    out[(sym, arch_name)] = a
        except Exception:
            continue
    return out


def _build_baseline_cache(stock_syms: List[str], df15: pd.DataFrame, df1d: pd.DataFrame) -> Dict[str, Any]:
    """Build per-symbol causal session tables + next-open daily states (cached per cache_mtime)."""
    n_day_rsi_map: Dict[str, float] = {}
    n_b0_ret_map: Dict[str, float] = {}
    nifty_rsi_fallback = 50.0
    if (DATA_DIR / "NIFTY50_day.csv").exists():
        try:
            nd = pd.read_csv(DATA_DIR / "NIFTY50_day.csv")
            nd["date"] = nd["timestamp"].str.slice(0, 10)
            nd = nd.sort_values("date").reset_index(drop=True)
            nd["p_n_rsi14"] = compute_rsi(nd["close"], 14).shift(1)
            n_day_rsi_map = nd.set_index("date")["p_n_rsi14"].to_dict()
            nifty_rsi_fallback = float(compute_rsi(nd["close"], 14).iloc[-1])
        except Exception:
            pass
    if (DATA_DIR / "NIFTY50_15m.csv").exists():
        try:
            n15 = pd.read_csv(DATA_DIR / "NIFTY50_15m.csv")
            n15["dt"] = pd.to_datetime(n15["timestamp"])
            n15["date"] = n15["dt"].dt.strftime("%Y-%m-%d")
            n15["hhmm"] = n15["dt"].dt.strftime("%H:%M")
            for dt_s, g in n15.groupby("date"):
                b0 = g[g["hhmm"] == "09:15"]
                if not b0.empty and float(b0.iloc[0]["open"]) > 0:
                    n_b0_ret_map[dt_s] = (float(b0.iloc[0]["close"]) - float(b0.iloc[0]["open"])) / float(b0.iloc[0]["open"]) * 100.0
        except Exception:
            pass

    import edge_engine

    cross_b0_rets: Dict[str, List[float]] = {}
    raw_syms = []
    latest_1d_date = ""
    latest_15m_date = ""

    for s in stock_syms:
        csym = edge_engine._clean_sym(s)
        yf_t = edge_engine._tv_to_yf(s)
        d1 = edge_engine._extract_ticker_df(df1d, yf_t)
        d15 = edge_engine._extract_ticker_df(df15, yf_t)
        if d1 is None or len(d1) < 35 or d15 is None or len(d15) < 50:
            continue
        d1 = d1.copy()
        d1["date"] = pd.to_datetime(d1.index).strftime("%Y-%m-%d")
        d15_loc = d15.copy()
        idx_ist = d15_loc.index.tz_convert("Asia/Kolkata") if d15_loc.index.tz is not None else d15_loc.index
        d15_loc["date"] = idx_ist.strftime("%Y-%m-%d")
        day_groups = {dt_s: g.reset_index(drop=True) for dt_s, g in d15_loc.groupby("date")}
        if d1["date"].iloc[-1] > latest_1d_date:
            latest_1d_date = str(d1["date"].iloc[-1])
        if day_groups:
            max_dt = max(day_groups.keys())
            if max_dt > latest_15m_date:
                latest_15m_date = max_dt
            for dt_s, g in day_groups.items():
                if dt_s not in n_b0_ret_map and len(g) >= 1 and float(g.iloc[0]["Open"]) > 0:
                    cross_b0_rets.setdefault(dt_s, []).append(
                        (float(g.iloc[0]["Close"]) - float(g.iloc[0]["Open"])) / float(g.iloc[0]["Open"]) * 100.0
                    )
        raw_syms.append((csym, d1, day_groups))

    for dt_s, vals in cross_b0_rets.items():
        if vals:
            n_b0_ret_map[dt_s] = float(np.median(vals))

    per_sym: List[Dict[str, Any]] = []
    for csym, d1, day_groups in raw_syms:
        c, h, l, o, v = d1["Close"], d1["High"], d1["Low"], d1["Open"], d1["Volume"]
        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        bbw20 = (4.0 * std20 / sma20.replace(0, np.nan)) * 100.0
        ema20 = c.ewm(span=20, adjust=False).mean()
        rsi14 = compute_rsi(c, 14)
        _, _, macd_hist = compute_macd(c, 12, 26, 9)
        rng = h - l
        rng_safe = rng.replace(0, np.nan)
        clv = ((c - l) - (h - c)) / rng_safe
        mfv = clv.fillna(0.0) * v
        cmf20 = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
        cmf5 = mfv.rolling(5).sum() / v.rolling(5).sum().replace(0, np.nan)
        obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
        obv_z20 = (obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, np.nan)
        vr10 = (v / v.rolling(10).mean().replace(0, np.nan)) * 100.0
        z_ema20 = (c - ema20) / atr14.replace(0, np.nan)
        ret1 = c.pct_change(1) * 100.0
        dn_s = (ret1 < 0).astype(int)
        consec_dn = dn_s * (dn_s.groupby((dn_s != dn_s.shift()).cumsum()).cumcount() + 1)
        lw_s = (np.minimum(o, c) - l) / rng_safe
        h20_rat = c / h.rolling(20).max()
        inside_s = (h < h.shift(1)) & (l > l.shift(1))

        # Optional 5D FUT OI if Kite FUT CSV exists for this symbol
        oi_5d_map: Dict[str, float] = {}
        cur_oi5d = float("nan")
        fut_csv = DATA_DIR / f"{csym}_FUT_day.csv"
        if fut_csv.exists():
            try:
                fdf = pd.read_csv(fut_csv)
                fdf["date"] = fdf["timestamp"].str.slice(0, 10)
                fdf = fdf.sort_values("date").reset_index(drop=True)
                o5 = fdf["oi"].pct_change(5) * 100.0
                o5 = o5.where(o5.abs() <= 55.0, np.nan)
                cur_oi5d = float(o5.iloc[-1]) if not pd.isna(o5.iloc[-1]) else float("nan")
                fdf["p_oi_5d"] = o5.shift(1)
                oi_5d_map = fdf.set_index("date")["p_oi_5d"].to_dict()
            except Exception:
                pass

        feat = pd.DataFrame({
            "date": d1["date"].values,
            "prev_close": prev_c.values,
            "p_atr_pct": (atr14 / c * 100.0).shift(1).values,
            "p_rng_atr": (rng / atr14.replace(0, np.nan)).shift(1).values,
            "p_bbw": bbw20.shift(1).values,
            "p_z_ema20": z_ema20.shift(1).values,
            "p_vr10": vr10.shift(1).values,
            "p_cmf5": cmf5.shift(1).values,
            "p_cmf20": cmf20.shift(1).values,
            "p_obv_z20": obv_z20.shift(1).values,
            "p_lw": lw_s.shift(1).values,
            "p_rsi14": rsi14.shift(1).values,
            "p_macd_hist": (macd_hist / c * 100.0).shift(1).values,
            "p_consec_dn": consec_dn.shift(1).values,
            "p_ret1": ret1.shift(1).values,
            "p_h20_rat": h20_rat.shift(1).values,
            "p_inside": inside_s.shift(1).values,
        })
        feat["p_oi_5d"] = feat["date"].map(lambda x: oi_5d_map.get(x, np.nan))
        feat["p_n_rsi14"] = feat["date"].map(lambda x: n_day_rsi_map.get(x, nifty_rsi_fallback))
        feat["n_b0_ret"] = feat["date"].map(lambda x: n_b0_ret_map.get(x, np.nan))

        b0_rows = []
        b0_vols = []
        for dt_s in sorted(day_groups.keys()):
            g = day_groups[dt_s]
            if len(g) < 2:
                continue
            b0 = g.iloc[0]
            b1 = g.iloc[1]
            v0 = float(b0["Volume"])
            med_v = float(np.median(b0_vols[-20:])) if len(b0_vols) >= 10 else float("nan")
            b0_vols.append(v0)
            vp = (v0 / med_v * 100.0) if (not np.isnan(med_v) and med_v > 0) else float("nan")
            hi0, lo0, op0, cl0 = float(b0["High"]), float(b0["Low"]), float(b0["Open"]), float(b0["Close"])
            b0_pos = (cl0 - lo0) / max(hi0 - lo0, 1e-6)
            b0_ret = (cl0 - op0) / op0 * 100.0 if op0 > 0 else float("nan")
            tp0 = (hi0 + lo0 + cl0) / 3.0
            b0_vwap_d = (cl0 - tp0) / tp0 * 100.0 if tp0 > 0 else 0.0
            hi1, lo1, cl1 = float(b1["High"]), float(b1["Low"]), float(b1["Close"])
            b01_pos = (cl1 - min(lo0, lo1)) / max(max(hi0, hi1) - min(lo0, lo1), 1e-6)
            tp1 = (tp0 * v0 + ((hi1 + lo1 + cl1) / 3.0) * float(b1["Volume"])) / max(v0 + float(b1["Volume"]), 1e-6)
            b1_vwap_d = (cl1 - tp1) / tp1 * 100.0 if tp1 > 0 else 0.0
            b0_rows.append({
                "date": dt_s, "b0_open": op0, "b0_pos": b0_pos, "b0_ret": b0_ret,
                "b0_vp": vp, "b0_vwap_d": b0_vwap_d, "b01_pos": b01_pos, "b1_vwap_d": b1_vwap_d,
            })
        if not b0_rows:
            continue
        sess = feat.merge(pd.DataFrame(b0_rows), on="date", how="inner")
        if sess.empty:
            continue
        sess["gap_pct"] = (sess["b0_open"] - sess["prev_close"]) / sess["prev_close"] * 100.0

        cur_c = float(c.iloc[-1])
        cur_atr = float((atr14 / c * 100.0).iloc[-1]) if not pd.isna(atr14.iloc[-1]) and cur_c > 0 else float("nan")
        next_row = pd.DataFrame([{
            "p_atr_pct": cur_atr,
            "p_rng_atr": float((rng / atr14.replace(0, np.nan)).iloc[-1]) if not pd.isna(atr14.iloc[-1]) else np.nan,
            "p_bbw": float(bbw20.iloc[-1]) if not pd.isna(bbw20.iloc[-1]) else np.nan,
            "p_z_ema20": float(z_ema20.iloc[-1]) if not pd.isna(z_ema20.iloc[-1]) else np.nan,
            "p_vr10": float(vr10.iloc[-1]) if not pd.isna(vr10.iloc[-1]) else np.nan,
            "p_cmf5": float(cmf5.iloc[-1]) if not pd.isna(cmf5.iloc[-1]) else np.nan,
            "p_cmf20": float(cmf20.iloc[-1]) if not pd.isna(cmf20.iloc[-1]) else np.nan,
            "p_obv_z20": float(obv_z20.iloc[-1]) if not pd.isna(obv_z20.iloc[-1]) else np.nan,
            "p_lw": float(lw_s.iloc[-1]) if not pd.isna(lw_s.iloc[-1]) else 0.0,
            "p_rsi14": float(rsi14.iloc[-1]) if not pd.isna(rsi14.iloc[-1]) else np.nan,
            "p_macd_hist": float((macd_hist / c * 100.0).iloc[-1]) if not pd.isna(macd_hist.iloc[-1]) and cur_c > 0 else np.nan,
            "p_consec_dn": int(consec_dn.iloc[-1]),
            "p_ret1": float(ret1.iloc[-1]) if not pd.isna(ret1.iloc[-1]) else np.nan,
            "p_h20_rat": float(h20_rat.iloc[-1]) if not pd.isna(h20_rat.iloc[-1]) else np.nan,
            "p_inside": bool(inside_s.iloc[-1]),
            "p_oi_5d": cur_oi5d,
            "p_n_rsi14": nifty_rsi_fallback,
            "gap_pct": np.nan, "b0_pos": np.nan, "b0_vp": np.nan, "b0_ret": np.nan,
            "b0_vwap_d": np.nan, "b01_pos": np.nan, "b1_vwap_d": np.nan, "n_b0_ret": np.nan,
        }])

        # Precompute 60d stats for every archetype that triggered in sess (super fast)
        stats60_map: Dict[str, Dict[str, Any]] = {}
        active_today_map: Dict[str, bool] = {}
        next_armed_map: Dict[str, bool] = {}
        for arch in ARCHETYPES:
            d_dir = "CE" if arch.direction == "LONG" else "PE"
            try:
                m = arch.mask_fn(sess).fillna(False)
            except Exception:
                continue
            dates = sess.loc[m, "date"].tolist()
            if not dates:
                continue
            active_today_map[arch.name] = bool(m.iloc[-1])
            stats60_map[arch.name] = _sim_60d_combo(sess, day_groups, dates, d_dir, arch.entry_bar, arch.sl_atr_mult, arch.tp_pct)

        per_sym.append({
            "symbol": csym,
            "sess": sess,
            "day_groups": day_groups,
            "next_row": next_row,
            "cur_close": cur_c,
            "cur_atr": cur_atr,
            "active_today_map": active_today_map,
            "stats60_map": stats60_map,
            "last_1d": str(d1["date"].iloc[-1]),
            "last_15m": max(day_groups.keys()) if day_groups else "",
            "b0_med20": float(np.median(b0_vols[-20:])) if len(b0_vols) >= 10 else np.nan,
        })

    return {
        "per_sym": per_sym,
        "latest_1d": latest_1d_date,
        "latest_15m": latest_15m_date,
        "nifty_rsi_fallback": nifty_rsi_fallback,
    }


def _scan_all_futures_live(symbols: Optional[List[str]], conn: Any, dossier_lookup: Dict[Tuple[str, str], dict]) -> Dict[str, Any]:
    """Run live background scan across all ~200 F&O futures using skill ARCHETYPES + live DB."""
    try:
        import edge_engine
    except Exception as e:
        return {"error": str(e), "items": [], "scanned": 0, "asof": "—"}

    if symbols is None:
        wl_path = Path("/Users/sree/macd_momentum_tracker/watchlist.json")
        symbols = json.loads(wl_path.read_text()) if wl_path.exists() else []
    stock_syms = [s for s in symbols if edge_engine._clean_sym(s) not in edge_engine.EXCLUDED_INDICES]

    cache_mtime = round(os.path.getmtime(edge_engine.CACHE_PATH), 1) if os.path.exists(edge_engine.CACHE_PATH) else 0.0
    if _BASELINE_CACHE["mtime"] != cache_mtime or _BASELINE_CACHE["data"] is None:
        df15, df1d = edge_engine.load_or_refresh_yf_cache(symbols)
        if df15 is None or df1d is None:
            return {"error": "Cache not ready", "items": [], "scanned": 0, "asof": "—"}
        _BASELINE_CACHE["data"] = _build_baseline_cache(stock_syms, df15, df1d)
        _BASELINE_CACHE["mtime"] = cache_mtime

    base = _BASELINE_CACHE["data"]
    per_sym = base["per_sym"]
    nifty_rsi = base["nifty_rsi_fallback"]
    live_date = ""
    live_hhmm = ""
    nifty_live_ret = np.nan
    live_map: Dict[str, Dict[str, Any]] = {}

    if conn is not None:
        try:
            cur = conn.cursor()
            cur.execute("SELECT timestamp, rsi_day, day_change FROM macd_records WHERE symbol='NSE:NIFTY' ORDER BY timestamp DESC LIMIT 1")
            nr = cur.fetchone()
            if nr:
                live_date = str(nr[0])[:10]
                live_hhmm = str(nr[0])[11:16]
                if nr[1] is not None:
                    nifty_rsi = float(nr[1])
                if nr[2] is not None:
                    nifty_live_ret = float(nr[2])
            if live_date:
                cur.execute("""
                    SELECT symbol, price, day_change, futures_oi_change_pct, volume, average_volume
                    FROM macd_records
                    WHERE id IN (SELECT MAX(id) FROM macd_records GROUP BY symbol)
                """)
                for s_db, px, chg, oi_p, vol, avgv in cur.fetchall():
                    cs = edge_engine._clean_sym(s_db)
                    live_map[cs] = {
                        "price": float(px) if px is not None else None,
                        "chg": float(chg) if chg is not None else None,
                        "oi_pct": float(oi_p) if oi_p is not None else None,
                        "vol": float(vol) if vol is not None else None,
                        "avgv": float(avgv) if avgv is not None else None,
                    }
        except Exception:
            pass

    items: List[Dict[str, Any]] = []
    for entry in per_sym:
        csym = entry["symbol"]
        sess = entry["sess"]
        day_groups = entry["day_groups"]
        next_row = entry["next_row"].copy()
        next_row["p_n_rsi14"] = nifty_rsi
        live_inf = live_map.get(csym, {})
        live_px = live_inf.get("price") or entry["cur_close"]
        live_oi = live_inf.get("oi_pct")
        cur_atr = entry["cur_atr"]
        today_dt = str(sess.iloc[-1]["date"])

        for arch in ARCHETYPES:
            d_dir = "CE" if arch.direction == "LONG" else "PE"
            is_pure_pre = _arch_is_pure_premarket(arch.rule_text)
            today_active = entry["active_today_map"].get(arch.name, False)

            # Check next-open armed (pure pre-market archetypes evaluated on latest daily state)
            next_armed = False
            if is_pure_pre:
                try:
                    next_armed = bool(arch.mask_fn(next_row).fillna(False).iloc[0])
                except Exception:
                    next_armed = False

            if not (today_active or next_armed):
                continue

            st60 = entry["stats60_map"].get(arch.name)
            if not st60:
                st60 = _sim_60d_combo(sess, day_groups, sess.loc[arch.mask_fn(sess).fillna(False), "date"].tolist(), d_dir, arch.entry_bar, arch.sl_atr_mult, arch.tp_pct)

            dos = dossier_lookup.get((csym, arch.name))
            is_3y = dos is not None
            dos_pwr = float(dos["partial_all"]["wr"]) if dos else None
            proven70 = (is_3y and dos_pwr >= 70.0) or (st60["n"] >= 4 and st60["pwr"] >= 70.0 and st60["pf"] >= 1.50)
            proven60 = (is_3y) or (st60["n"] >= 4 and st60["pwr"] >= 60.0 and st60["pf"] >= 1.30)

            if not proven60:
                continue

            # Exact Entry, SL ₹, Target ₹, Live P&L%
            win_str = ["09:15", "09:30", "09:45", "10:00"][arch.entry_bar]
            ref_px = live_px
            today_pnl_pct = None
            if today_active:
                g_t = day_groups.get(today_dt)
                if g_t is not None and len(g_t) > arch.entry_bar:
                    ref_px = float(g_t.iloc[arch.entry_bar]["Open"])
                    exit_px = live_px if (live_date == today_dt and live_inf.get("price")) else float(g_t.iloc[-1]["Close"])
                    today_pnl_pct = ((exit_px - ref_px) / ref_px * 100.0) if d_dir == "CE" else ((ref_px - exit_px) / ref_px * 100.0)

            sl_px = None
            tp_px = None
            p1_px = None
            if ref_px and not np.isnan(cur_atr) and cur_atr > 0:
                sl_pct = cur_atr * arch.sl_atr_mult
                if d_dir == "CE":
                    sl_px = ref_px * (1.0 - sl_pct / 100.0)
                    p1_px = ref_px * 1.01
                    tp_px = ref_px * (1.0 + arch.tp_pct / 100.0) if arch.tp_pct else None
                else:
                    sl_px = ref_px * (1.0 + sl_pct / 100.0)
                    p1_px = ref_px * 0.99
                    tp_px = ref_px * (1.0 - arch.tp_pct / 100.0) if arch.tp_pct else None

            action_mode = "ACTIVE_TODAY" if today_active else "ARMED_NEXT"
            items.append({
                "symbol": csym,
                "archetype": arch.name,
                "direction": d_dir,
                "window": win_str,
                "rule": arch.rule_text,
                "sl_tp": f"SL {arch.sl_atr_mult:.2f} ATR" + (f" | TP {arch.tp_pct:.1f}%" if arch.tp_pct else " | EOD Trail"),
                "action_mode": action_mode,
                "today_dt": today_dt,
                "ref_px": round(ref_px, 2) if ref_px else None,
                "live_px": round(live_px, 2) if live_px else None,
                "sl_px": round(sl_px, 2) if sl_px else None,
                "p1_px": round(p1_px, 2) if p1_px else None,
                "tp_px": round(tp_px, 2) if tp_px else None,
                "today_pnl": round(today_pnl_pct, 2) if today_pnl_pct is not None else None,
                "atr_pct": round(cur_atr, 2) if not np.isnan(cur_atr) else None,
                "oi_pct": round(live_oi, 1) if live_oi is not None else None,
                "st60_n": st60["n"],
                "st60_wr": st60["wr"],
                "st60_pwr": st60["pwr"],
                "st60_pf": st60["pf"],
                "proven70": proven70,
                "is_3y": is_3y,
                "dos_pwr": dos_pwr,
                "dos_oos_pf": dos["oos"]["pf"] if dos else None,
                "dos_hy": f"{dos['hy_pos']}/{dos['hy_tot']}" if dos else None,
            })

    items.sort(key=lambda x: (
        0 if x["proven70"] else 1,
        0 if x["action_mode"] == "ACTIVE_TODAY" else 1,
        0 if x["is_3y"] else 1,
        -float(x["st60_pwr"]),
        -float(x["st60_pf"]),
    ))

    asof_str = f"{live_date or base['latest_1d'] or base['latest_15m']} {live_hhmm}".strip()
    return {
        "error": None,
        "items": items,
        "scanned": len(per_sym),
        "asof": asof_str,
        "nifty_rsi": nifty_rsi,
    }


def _fmt(val: Any, suffix: str = "", prec: int = 2, signed: bool = False) -> str:
    try:
        f = float(val)
        if np.isnan(f):
            return "—"
        fmt = f"{{:{'+' if signed else ''}.{prec}f}}"
        return fmt.format(f) + suffix
    except (TypeError, ValueError):
        return "—"


def render_decoder_and_payload(symbols: Optional[List[str]] = None, conn: Any = None) -> Tuple[str, str]:
    """Render clean Action-Only Background Scanner UI + 70%+ JSON payload."""
    dossier_lookup = _load_3y_dossier_lookup()
    scan = _scan_all_futures_live(symbols, conn, dossier_lookup)
    items = scan.get("items", [])

    items_70 = [x for x in items if x["proven70"]]
    act_70 = sum(1 for x in items_70 if x["action_mode"] == "ACTIVE_TODAY")
    arm_70 = sum(1 for x in items_70 if x["action_mode"] == "ARMED_NEXT")

    rows_html = ""
    for x in items:
        is_ce = x["direction"] == "CE"
        dir_badge = (
            '<span class="badge" style="background:rgba(16,185,129,0.22); color:#34d399; border:1px solid #10b981; font-size:11px; padding:4px 8px;">BUY CE</span>'
            if is_ce else
            '<span class="badge" style="background:rgba(239,68,68,0.22); color:#f87171; border:1px solid #ef4444; font-size:11px; padding:4px 8px;">BUY PE</span>'
        )
        if x["action_mode"] == "ACTIVE_TODAY":
            st_badge = f'<span class="badge" style="background:rgba(239,68,68,0.25); color:#fca5a5; border:1px solid #f87171;">🔥 IN ACTION</span><br><span style="font-size:10px; color:#9ca3af;">Enter {html.escape(x["window"])}</span>'
        else:
            st_badge = f'<span class="badge" style="background:rgba(16,185,129,0.25); color:#34d399; border:1px solid #10b981;">🟢 ARMED OPEN</span><br><span style="font-size:10px; color:#9ca3af;">Next {html.escape(x["window"])}</span>'

        pnl_html = "—"
        if x["today_pnl"] is not None:
            pc = "#34d399" if x["today_pnl"] >= 0 else "#f87171"
            pnl_html = f'<strong style="color:{pc};">{x["today_pnl"]:+.2f}%</strong>'

        proof_badge = ""
        if x["is_3y"]:
            proof_badge = f'<span class="badge" style="background:rgba(245,158,11,0.25); color:#fbbf24; border:1px solid #f59e0b;">★ 3Y {x["dos_pwr"]}% (OOS {x["dos_oos_pf"]})</span><br>'
        wr_col = "#34d399" if x["st60_pwr"] >= 70 else "#fbbf24"

        tp_str = f"₹{x['tp_px']}" if x["tp_px"] else "EOD Trail"
        oi_txt = f" | OI {x['oi_pct']:+.1f}%" if x["oi_pct"] is not None else ""

        init_style = "" if x["proven70"] else ' style="display:none;"'
        rows_html += f"""
        <tr class="action-scan-row" data-sym="{html.escape(x['symbol'])}" data-dir="{html.escape(x['direction'])}" data-mode="{html.escape(x['action_mode'])}" data-p70="{1 if x['proven70'] else 0}"{init_style}>
            <td style="font-weight:800; color:#fff; font-size:14px;">{html.escape(x['symbol'])}<br><span style="font-size:10px; color:#9ca3af;">ATR {_fmt(x['atr_pct'], '%', 2)}{oi_txt}</span></td>
            <td>{st_badge}</td>
            <td>{dir_badge}</td>
            <td style="font-size:12px;">Entry: <strong style="color:#fff;">₹{_fmt(x['ref_px'], '', 2)}</strong><br><span style="font-size:10px; color:#93c5fd;">Live: ₹{_fmt(x['live_px'], '', 2)} ({pnl_html})</span></td>
            <td style="font-size:12px;"><span style="color:#f87171;">SL: ₹{_fmt(x['sl_px'], '', 2)}</span><br><span style="color:#34d399;">50%@+1%: ₹{_fmt(x['p1_px'], '', 2)} | TP: {tp_str}</span></td>
            <td style="font-size:11px; white-space:normal; min-width:220px;"><strong style="color:#fff;">{html.escape(x['archetype'])}</strong><br><code>{html.escape(x['rule'])}</code></td>
            <td style="font-size:12px; white-space:normal;">{proof_badge}60d: <strong style="color:{wr_col};">{x['st60_wr']}% &rarr; {x['st60_pwr']}%</strong><br><span style="font-size:10px; color:#9ca3af;">n={x['st60_n']} | PF={x['st60_pf']}</span></td>
        </tr>
        """

    html_out = f"""
    <div id="decoder-tab-root" class="container" style="max-width: 1450px; margin: 0 auto;">
        <!-- Action Indicator Header -->
        <div class="card" style="margin-bottom: 16px; border-left: 5px solid #10b981; background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(15,23,42,0.92));">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:#34d399; font-weight:700; margin-bottom:4px;">⚡ Background Institutional Scanner &mdash; Powered by fno-algo-decoder (31 Archetypes)</div>
                    <h2 style="margin-bottom:4px; font-size:20px;">70%+ Proven Action List (All {scan.get('scanned', 0)} F&amp;O Futures)</h2>
                    <div id="action-scan-summary" style="font-size:12px; color:#cbd5e1;">
                        As Of: <strong>{html.escape(str(scan.get('asof', '—')))}</strong> &bull;
                        NIFTY RSI14: <strong style="color:#fbbf24;">{_fmt(scan.get('nifty_rsi'), '', 1)}</strong> &bull;
                        Showing <strong style="color:#34d399;">{len(items_70)}</strong> high-probability futures ({act_70} In Action Now, {arm_70} Armed Next Open).
                    </div>
                </div>
                <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
                    <input type="text" id="act-filter-sym" oninput="filterActionScanner()" placeholder="Symbol..." style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px; width:115px;">
                    <select id="act-filter-mode" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL" selected>All ({len(items_70)})</option>
                        <option value="ACTIVE_TODAY">🔥 In Action Now ({act_70})</option>
                        <option value="ARMED_NEXT">🟢 Armed Next Open ({arm_70})</option>
                    </select>
                    <select id="act-filter-dir" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL">CE + PE</option>
                        <option value="CE">🟢 BUY CE</option>
                        <option value="PE">🔴 BUY PE</option>
                    </select>
                    <select id="act-filter-gate" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #10b981; color:#34d399; padding:6px 10px; border-radius:6px; font-size:12px; font-weight:700;">
                        <option value="P70" selected>🏆 70%+ Proven Only</option>
                        <option value="P60">✅ Include 60%+ Proven</option>
                    </select>
                    <button type="button" onclick="toggleAlgoHelp()" class="btn-reset-filters" style="background:#1e293b; border:1px solid #475569;">📖 Help</button>
                </div>
            </div>
        </div>

        <!-- Clean Concise Help Drawer (Collapsed by default) -->
        <div id="algo-help-drawer" class="card" style="display:none; margin-bottom:16px; border-left:4px solid #3b82f6; background:#0f172a;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <h3 style="font-size:14px; color:#60a5fa; margin:0;">📖 Quick Action &amp; Execution Guide</h3>
                <button type="button" onclick="toggleAlgoHelp()" class="btn-reset-filters" style="padding:3px 8px;">✕ Close</button>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap:12px; font-size:12px; color:#cbd5e1; line-height:1.55;">
                <div>
                    <strong style="color:#fff;">1. How Futures Enter This List:</strong><br>
                    Background loop tests every F&amp;O future against all <strong>31 pre-registered archetypes</strong> from <code>fno-algo-decoder</code> and shows it ONLY if its condition is met AND that future won <strong>&ge;70%</strong> (<code>n&ge;4, PF&ge;1.5</code>) over the last 60 days or 3-Year Kite test.
                </div>
                <div>
                    <strong style="color:#fff;">2. Exact Option Execution Rule:</strong><br>
                    Enter at the listed window (<code>09:15 / 09:30 / 10:00</code>) using <strong>0.60–0.70 Delta ITM</strong> strikes (ATM ok if 3Y PF &ge; 2.0). Book <strong>50% at +1.0% spot move</strong> (<code>50%@+1%</code> price shown) and move SL to breakeven.
                </div>
                <div>
                    <strong style="color:#fff;">3. Badge Key:</strong><br>
                    <strong>🔥 IN ACTION</strong> = Triggered today (shows live P&amp;L). <strong>🟢 ARMED OPEN</strong> = Daily pre-market filter ready for next open. <strong>★ 3Y</strong> = Cleared 740-day blind OOS + 0.15% cost stress.
                </div>
            </div>
        </div>

        <!-- Single Clean Action Table -->
        <div class="card" style="padding:14px;">
            <div class="table-wrap" style="max-height: 680px;">
                <table>
                    <thead>
                        <tr>
                            <th>Future &amp; ATR</th>
                            <th>Action Signal</th>
                            <th>Option</th>
                            <th>Entry &amp; Live ₹</th>
                            <th>SL &amp; Targets (Part+BE)</th>
                            <th>Fulfilled Condition (fno-algo-decoder)</th>
                            <th>Proven Win Rate</th>
                        </tr>
                    </thead>
                    <tbody id="action-scan-tbody">
                        {rows_html}
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        function toggleAlgoHelp() {{
            const el = document.getElementById('algo-help-drawer');
            if (el) el.style.display = (el.style.display === 'none') ? 'block' : 'none';
        }}
        function filterActionScanner() {{
            const q = (document.getElementById('act-filter-sym')?.value || '').trim().toUpperCase();
            const mode = document.getElementById('act-filter-mode')?.value || 'ALL';
            const dir = document.getElementById('act-filter-dir')?.value || 'ALL';
            const gate = document.getElementById('act-filter-gate')?.value || 'P70';
            const rows = document.querySelectorAll('#action-scan-tbody tr.action-scan-row');
            let shown = 0, actCnt = 0, armCnt = 0;
            rows.forEach(tr => {{
                const okSym = !q || (tr.dataset.sym || '').includes(q);
                const okMode = mode === 'ALL' || tr.dataset.mode === mode;
                const okDir = dir === 'ALL' || tr.dataset.dir === dir;
                const okGate = gate === 'P60' || tr.dataset.p70 === '1';
                const show = okSym && okMode && okDir && okGate;
                tr.style.display = show ? '' : 'none';
                if (show) {{
                    shown++;
                    if (tr.dataset.mode === 'ACTIVE_TODAY') actCnt++;
                    else armCnt++;
                }}
            }});
            const sumEl = document.getElementById('action-scan-summary');
            if (sumEl) {{
                const baseTxt = sumEl.innerHTML.split('&bull; Showing')[0].split('Showing ')[0];
                sumEl.innerHTML = baseTxt + ' &bull; Showing <strong style="color:#34d399;">' + shown + '</strong> futures (' + actCnt + ' In Action Now, ' + armCnt + ' Armed Next Open).';
            }}
        }}
    </script>
    """

    algo70_payload = {
        "asof": str(scan.get("asof", "—")),
        "scanned": scan.get("scanned", 0),
        "items": [
            {
                "symbol": x["symbol"],
                "direction": x["direction"],
                "archetype": x["archetype"],
                "action_mode": x["action_mode"],
                "window": x["window"],
                "sl_tp": x["sl_tp"],
                "rule": x["rule"],
                "today_pnl": f"{x['today_pnl']:+.2f}%" if x["today_pnl"] is not None else "—",
                "today_dt": x["today_dt"],
                "close": x["live_px"],
                "atr_pct": x["atr_pct"],
                "st60_n": x["st60_n"],
                "st60_wr": x["st60_wr"],
                "st60_pwr": x["st60_pwr"],
                "st60_pf": x["st60_pf"],
                "is_3y": x["is_3y"],
                "dos_pwr": x["dos_pwr"],
                "dos_oos_pf": x["dos_oos_pf"],
            }
            for x in items_70
        ],
    }
    return html_out, json.dumps(algo70_payload)


def render_decoder_tab_html(symbols: Optional[List[str]] = None, conn: Any = None) -> str:
    """Backward-compatible single-string wrapper."""
    return render_decoder_and_payload(symbols=symbols, conn=conn)[0]
