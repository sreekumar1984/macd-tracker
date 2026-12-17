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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

SKILL_ROOT = Path("/Users/sree/.agents/skills/fno-algo-decoder")
DATA_DIR = Path("/Users/sree/macd_momentum_tracker/research/data")
VOL_RATIOS_PATH = Path("/Users/sree/macd_momentum_tracker/vol_ratios.json")

if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from lib.archetypes import ARCHETYPES
from lib.indicators import compute_macd, compute_rsi

_BASELINE_CACHE: Dict[str, Any] = {"mtime": None, "data": None}

_BUCKET_STYLES: Dict[str, Tuple[str, str]] = {
    "BUCKET_A_SHAKEOUT_ACCUMULATION": ("A · Shakeout CE", "#10b981"),
    "BUCKET_B_DISTRIBUTION_TRAP": ("B · Dist Trap PE", "#f87171"),
    "BUCKET_C_COIL_BLEED": ("C · Coil Bleed PE", "#fb923c"),
    "BUCKET_D_MOMENTUM_BREAKOUT": ("D · ORB / Trend", "#60a5fa"),
    "BUCKET_E_MEAN_REVERSION": ("E · Mean Rev", "#c084fc"),
}


def _load_bucket_meta() -> Dict[str, Dict[str, str]]:
    """Load psychology metadata from fno-algo-decoder/config/buckets.json."""
    out: Dict[str, Dict[str, str]] = {}
    cfg_path = SKILL_ROOT / "config" / "buckets.json"
    try:
        data = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        for k, v in data.get("buckets", {}).items():
            short, col = _BUCKET_STYLES.get(k, (k, "#9ca3af"))
            out[k] = {"short": short, "color": col, "title": v.get("title", k), "psychology": v.get("psychology", "")}
    except Exception:
        pass
    for k, (short, col) in _BUCKET_STYLES.items():
        out.setdefault(k, {"short": short, "color": col, "title": short, "psychology": ""})
    return out


_RULE_TOKENS_ORDER = (
    "p_uw", "p_body", "p_ret3", "p_ret1", "p_cmf5", "p_cmf20", "p_obv_z20", "p_vr10",
    "p_bbw", "p_z_ema20", "p_rng_atr", "p_lw", "p_rsi14", "p_n_rsi14", "p_macd_hist",
    "p_consec_dn", "p_oi_5d", "p_h20_rat", "p_inside", "gap_pct",
    "b0_pos", "b0_uw", "b0_vp", "b0_ret", "b0_vwap_d", "b0_vol",
    "b1_pos", "b1_vp", "b1_ret", "b1_vwap_d", "b1_vol", "b1_lo", "b0_close",
    "b2_pos", "b2_vwap_d", "b2_vol", "b2_vwap_res_touch",
    "vwap_slope_01", "vwap_slope_02", "b01_pos", "n_b0_ret",
)


def _format_triggered_vals(rule_text: str, row_map: Dict[str, Any]) -> str:
    """Render actual feature values that satisfied an archetype condition."""
    parts: List[str] = []
    for tok in _RULE_TOKENS_ORDER:
        if tok not in rule_text or tok not in row_map:
            continue
        val = row_map[tok]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        if isinstance(val, (bool, np.bool_)):
            parts.append(f"{tok}={bool(val)}")
        elif tok in ("p_vr10", "b0_vp", "b1_vp"):
            parts.append(f"{tok}={float(val):.0f}%")
        elif tok == "p_consec_dn":
            parts.append(f"{tok}={int(val)}")
        else:
            signed_toks = (
                "p_body", "p_cmf5", "p_cmf20", "p_obv_z20", "p_z_ema20", "p_ret1", "p_ret3",
                "p_oi_5d", "gap_pct", "b0_ret", "b1_ret", "b0_vwap_d", "b1_vwap_d", "b2_vwap_d",
                "vwap_slope_01", "vwap_slope_02", "n_b0_ret",
            )
            parts.append(f"{tok}={float(val):+.2f}" if tok in signed_toks else f"{tok}={float(val):.2f}")
    return " | ".join(parts[:4]) if parts else "Condition Met"


def _assess_multi_skill_action(
    arch: Any,
    d_dir: str,
    win_str: str,
    action_mode: str,
    vol_ratio: Optional[float],
    rng_pct: Optional[float],
    live_chg: Optional[float],
    live_oi: Optional[float],
    oos_pf: Optional[float],
    st60_pf: float,
    vol_is_tod: bool = False,
) -> Dict[str, Any]:
    """Synthesize concrete trading action from fno-algo-decoder + oi-intraday-monitor + volume-dryup-scanner."""
    # 1. OI Intraday Monitor thresholds (exact rules from oi-intraday-monitor/SKILL.md)
    oi_tag, oi_confirms, oi_conflicts = "OI: Wait Live", False, False
    if live_oi is not None and live_chg is not None:
        if live_oi > 3.0 and live_chg > 0.5:
            oi_tag, oi_confirms, oi_conflicts = f"🔥 Strong Long Buildup ({live_oi:+.1f}%)", d_dir == "CE", d_dir == "PE"
        elif live_oi > 3.0 and live_chg < -0.5:
            oi_tag, oi_confirms, oi_conflicts = f"🔥 Strong Short Buildup ({live_oi:+.1f}%)", d_dir == "PE", d_dir == "CE"
        elif live_oi > 1.5 and live_chg > 0.3:
            oi_tag, oi_confirms, oi_conflicts = f"🟢 Long Buildup ({live_oi:+.1f}%)", d_dir == "CE", d_dir == "PE"
        elif live_oi > 1.5 and live_chg < -0.3:
            oi_tag, oi_confirms, oi_conflicts = f"🔴 Short Buildup ({live_oi:+.1f}%)", d_dir == "PE", d_dir == "CE"
        elif live_oi < -2.0 and live_chg > 0.5:
            oi_tag, oi_confirms, oi_conflicts = f"🔵 Short Covering ({live_oi:+.1f}%)", d_dir == "CE", False
        elif live_oi < -2.0 and live_chg < -0.3:
            oi_tag, oi_confirms, oi_conflicts = f"🟡 Long Unwinding ({live_oi:+.1f}%)", d_dir == "PE", False
        else:
            oi_tag = f"⚪ OI Flat ({live_oi:+.1f}%)"

    # 2. Volume Dry-up Scanner / 20D Same-Time-of-Day (TOD) Volume (< 50% + tight coil vs Surge >= 110%)
    vol_tag, vol_confirms = "Vol: Normal", False
    if vol_ratio is not None and not np.isnan(vol_ratio):
        v_pfx = "TOD " if vol_is_tod else ""
        if vol_ratio < 50.0:
            coil_note = " + Tight Coil" if (rng_pct is not None and rng_pct < 1.5) else ""
            vol_tag = f"🟡 {v_pfx}Dry-up {vol_ratio:.0f}%{coil_note}"
            vol_confirms = arch.bucket in ("BUCKET_C_COIL_BLEED", "BUCKET_D_MOMENTUM_BREAKOUT")
        elif vol_ratio >= 110.0:
            vol_tag = f"⚡ {v_pfx}Vol Surge {vol_ratio:.0f}%"
            vol_confirms = arch.bucket in ("BUCKET_A_SHAKEOUT_ACCUMULATION", "BUCKET_D_MOMENTUM_BREAKOUT", "BUCKET_B_DISTRIBUTION_TRAP")
        else:
            vol_tag = f"{v_pfx}Vol {vol_ratio:.0f}%" if vol_is_tod else f"Vol {vol_ratio:.0f}% 10D"

    eff_pf = oos_pf if oos_pf is not None else st60_pf
    strike = "ATM or 0.60Δ ITM" if eff_pf >= 2.0 else "0.65–0.70Δ ITM"
    tp_txt = f"TP {arch.tp_pct:.1f}%" if arch.tp_pct else "Trail 15:15 EOD"
    verb = f"BUY {d_dir} @ {win_str}"

    if oi_conflicts:
        conf_badge, conf_col, conf_flag = "⚠️ COUNTER-OI (Half Size)", "#fbbf24", 0
    elif oi_confirms or vol_confirms:
        conf_badge, conf_col, conf_flag = "✅ SKILL CONFIRMED", "#34d399", 1
    elif action_mode == "ACTIVE_TODAY":
        conf_badge, conf_col, conf_flag = "🎯 ALGO ACTIVE", "#60a5fa", 0
    else:
        conf_badge, conf_col, conf_flag = "⏳ ARMED NEXT OPEN", "#a7f3d0", 0

    return {
        "action_call": f"{verb} ({strike})",
        "exec_plan": f"SL {arch.sl_atr_mult:.2f}×ATR | 50%@+1%→Cost | {tp_txt}",
        "oi_tag": oi_tag,
        "vol_tag": vol_tag,
        "conf_badge": conf_badge,
        "conf_col": conf_col,
        "skill_confirmed": conf_flag,
    }


def _arch_is_pure_premarket(rule_text: str) -> bool:
    """True when an archetype needs zero intraday opening bar confirmation."""
    intra_tokens = (
        "gap_pct", "b0_pos", "b0_uw", "b0_vp", "b0_ret", "b0_vwap_d", "b0_vol", "b0_close",
        "b1_pos", "b1_vp", "b1_ret", "b1_vwap_d", "b1_vol", "b1_lo", "b01_pos",
        "b2_pos", "b2_vwap_d", "b2_vol", "b2_vwap_res_touch", "vwap_slope_01", "vwap_slope_02", "n_b0_ret",
    )
    return not any(tok in rule_text for tok in intra_tokens)


def _floor_15m_slot(hhmm: str) -> str:
    """Map an HH:MM timestamp to its regular NSE 15m slot ('09:15'..'15:15')."""
    try:
        hh, mm = int(hhmm[:2]), int(hhmm[3:5])
        mins = hh * 60 + mm
        # Outside market hours (e.g. 00:26 post-midnight or >15:30 EOD), TradingView reports full-day volume.
        if mins < 9 * 60 + 15 or mins > 15 * 60 + 30:
            return "15:15"
        mins = min(mins, 15 * 60 + 15)
        slot_m = ((mins - 15) // 15) * 15 + 15
        return f"{slot_m // 60:02d}:{slot_m % 60:02d}"
    except Exception:
        return "15:15"


def _arch_intra_tokens(rule_text: str) -> bool:
    """True when an archetype uses ONLY intraday opening features (no prior daily gate)."""
    daily_tokens = (
        "p_vr10", "p_lw", "p_uw", "p_body", "p_ret3", "p_rng_atr", "p_consec_dn", "p_cmf", "p_obv", "p_oi_5d",
        "p_macd_hist", "p_n_rsi14", "p_h20_rat", "p_rsi14", "p_bbw", "p_inside", "p_z_ema20", "p_ret1",
    )
    return not any(tok in rule_text for tok in daily_tokens)


def _simulate_trade_day(
    g: Optional[pd.DataFrame],
    eb: int,
    is_long: bool,
    atr_pct: float,
    sl_mult: float,
    tp_pct: Optional[float],
    live_px: Optional[float] = None,
    live_hhmm: str = "",
    include_live_tick: bool = False,
) -> Optional[Dict[str, Any]]:
    """Simulate a single day's 15m session (SL-first, Base + 50% Partial@+1%+BE)."""
    if g is None or len(g) <= eb or atr_pct is None or np.isnan(atr_pct) or atr_pct <= 0:
        return None
    opens = g["Open"].to_numpy()
    highs = g["High"].to_numpy()
    lows = g["Low"].to_numpy()
    closes = g["Close"].to_numpy()
    hhmms = g["hhmm"].to_numpy()

    e = float(opens[eb])
    if e <= 0:
        return None

    sl = e * (1.0 - sl_mult * atr_pct / 100.0) if is_long else e * (1.0 + sl_mult * atr_pct / 100.0)
    tp = (e * (1.0 + tp_pct / 100.0) if is_long else e * (1.0 - tp_pct / 100.0)) if tp_pct else None
    p_tp = e * (1.01 if is_long else 0.99)
    n_bars = len(opens)
    last_close = float(closes[-1])
    last_bar_hhmm = str(hhmms[-1])

    ex = last_close
    for j in range(eb, n_bars):
        hi, lo = float(highs[j]), float(lows[j])
        if is_long:
            if lo <= sl:
                ex = sl
                break
            if tp and hi >= tp:
                ex = tp
                break
        else:
            if hi >= sl:
                ex = sl
                break
            if tp and lo <= tp:
                ex = tp
                break
    raw_base = (ex - e) / e * 100.0 if is_long else (e - ex) / e * 100.0
    base_net = raw_base - 0.08

    booked, sl_p, ex_p = False, sl, last_close
    outcome_code, outcome_time = "EOD", last_bar_hhmm
    mfe_pct, mae_pct = 0.0, 0.0
    for j in range(eb, n_bars):
        hi, lo = float(highs[j]), float(lows[j])
        if is_long:
            up_r = (hi - e) / e * 100.0
            dn_r = (lo - e) / e * 100.0
            if up_r > mfe_pct:
                mfe_pct = up_r
            if dn_r < mae_pct:
                mae_pct = dn_r
            if lo <= sl_p:
                ex_p = sl_p
                outcome_code = "BE_STOP" if booked else "SL_HIT"
                outcome_time = str(hhmms[j])
                break
            if not booked and hi >= p_tp:
                booked = True
                sl_p = max(sl_p, e * 1.0005)
            if tp and hi >= tp:
                ex_p = tp
                outcome_code = "TP_HIT"
                outcome_time = str(hhmms[j])
                break
        else:
            up_r = (e - lo) / e * 100.0
            dn_r = (e - hi) / e * 100.0
            if up_r > mfe_pct:
                mfe_pct = up_r
            if dn_r < mae_pct:
                mae_pct = dn_r
            if hi >= sl_p:
                ex_p = sl_p
                outcome_code = "BE_STOP" if booked else "SL_HIT"
                outcome_time = str(hhmms[j])
                break
            if not booked and lo <= p_tp:
                booked = True
                sl_p = min(sl_p, e * 0.9995)
            if tp and lo <= tp:
                ex_p = tp
                outcome_code = "TP_HIT"
                outcome_time = str(hhmms[j])
                break

    if include_live_tick and outcome_code == "EOD" and live_px is not None and live_px > 0 and live_hhmm > last_bar_hhmm:
        live_ret = (live_px - e) / e * 100.0 if is_long else (e - live_px) / e * 100.0
        mfe_pct = max(mfe_pct, live_ret)
        mae_pct = min(mae_pct, live_ret)
        if is_long:
            if live_px <= sl_p:
                ex_p, outcome_code, outcome_time = sl_p, ("BE_STOP" if booked else "SL_HIT"), live_hhmm
            else:
                if not booked and live_px >= p_tp:
                    booked = True
                    sl_p = max(sl_p, e * 1.0005)
                if tp and live_px >= tp:
                    ex_p, outcome_code, outcome_time = tp, "TP_HIT", live_hhmm
                else:
                    ex_p, outcome_time = live_px, live_hhmm
        else:
            if live_px >= sl_p:
                ex_p, outcome_code, outcome_time = sl_p, ("BE_STOP" if booked else "SL_HIT"), live_hhmm
            else:
                if not booked and live_px <= p_tp:
                    booked = True
                    sl_p = min(sl_p, e * 0.9995)
                if tp and live_px <= tp:
                    ex_p, outcome_code, outcome_time = tp, "TP_HIT", live_hhmm
                else:
                    ex_p, outcome_time = live_px, live_hhmm

    raw_rem = (ex_p - e) / e * 100.0 if is_long else (e - ex_p) / e * 100.0
    raw_p = (0.5 * 1.0 + 0.5 * raw_rem) if booked else raw_rem
    part_net = raw_p - 0.08
    return {
        "entry_px": e,
        "sl_px": sl,
        "p1_px": p_tp,
        "tp_px": tp,
        "exit_px": ex_p,
        "base_net": base_net,
        "part_net": part_net,
        "raw_net": raw_p,
        "booked_p1": booked,
        "outcome_code": outcome_code,
        "outcome_time": outcome_time,
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
        "last_bar_hhmm": last_bar_hhmm,
    }


def _evaluate_eod_status(
    action_mode: str,
    win_str: str,
    sim: Optional[Dict[str, Any]],
    today_dt: str,
    now_ist: datetime,
) -> Dict[str, Any]:
    """Classify prediction into succeeded (✅), failed (❌), or pending/live (⏳)."""
    if action_mode != "ACTIVE_TODAY":
        return {
            "eod_status": "PENDING_OPEN",
            "eod_succeeded": None,
            "eod_mark": "⏳",
            "eod_label": "⏳ Next Open",
            "eod_detail": f"Armed for next open @ {win_str}",
            "eod_net_ret": None,
            "eod_exit_px": None,
            "eod_exit_time": None,
            "eod_mfe": None,
            "eod_mae": None,
        }
    if sim is None:
        return {
            "eod_status": "WAITING_ENTRY",
            "eod_succeeded": None,
            "eod_mark": "⏳",
            "eod_label": f"⏳ Wait {win_str}",
            "eod_detail": f"Waiting for {win_str} entry bar",
            "eod_net_ret": None,
            "eod_exit_px": None,
            "eod_exit_time": None,
            "eod_mfe": None,
            "eod_mae": None,
        }

    cur_dt = now_ist.strftime("%Y-%m-%d")
    cur_hhmm = now_ist.strftime("%H:%M")
    session_closed = (
        sim["last_bar_hhmm"] >= "15:15"
        or today_dt < cur_dt
        or (today_dt == cur_dt and cur_hhmm >= "15:30")
    )
    oc = sim["outcome_code"]
    pnet = round(float(sim["part_net"]), 2)
    mfe = round(float(sim["mfe_pct"]), 2)
    mae = round(float(sim["mae_pct"]), 2)
    ex_t = sim["outcome_time"]

    if oc == "TP_HIT":
        st, ok, mk, lbl = "WIN_TP", True, "✅", f"✅ TP Hit ({pnet:+.2f}%)"
        det = f"Target hit @ {ex_t} | Peak {mfe:+.2f}%"
    elif oc == "BE_STOP":
        st, ok, mk, lbl = "WIN_PARTIAL_BE", True, "✅", f"✅ 50%@+1%+BE ({pnet:+.2f}%)"
        det = f"Booked 50% @ +1%, BE stop @ {ex_t}"
    elif oc == "SL_HIT":
        st, ok, mk, lbl = "LOSS_SL", False, "❌", f"❌ SL Hit ({pnet:+.2f}%)"
        det = f"Stopped out @ {ex_t} | DD {mae:+.2f}%"
    elif session_closed:
        if sim["part_net"] > 0:
            st, ok, mk, lbl = "WIN_EOD", True, "✅", f"✅ EOD Win ({pnet:+.2f}%)"
        else:
            st, ok, mk, lbl = "LOSS_EOD", False, "❌", f"❌ EOD Fail ({pnet:+.2f}%)"
        pfx = "50%@+1% + " if sim["booked_p1"] else ""
        det = f"{pfx}EOD @ {ex_t} | Peak {mfe:+.2f}% / DD {mae:+.2f}%"
    elif sim["booked_p1"]:
        st, ok, mk, lbl = "LIVE_LOCKED", True, "✅", f"✅ +1% Locked ({pnet:+.2f}%)"
        det = f"50% @ +1% booked, SL at cost | Peak {mfe:+.2f}%"
    else:
        st, ok, mk, lbl = "LIVE", None, "⏳", f"⏳ Live ({pnet:+.2f}%)"
        det = f"Open @ {win_str} | Peak {mfe:+.2f}% / DD {mae:+.2f}%"

    return {
        "eod_status": st,
        "eod_succeeded": ok,
        "eod_mark": mk,
        "eod_label": lbl,
        "eod_detail": det,
        "eod_net_ret": pnet,
        "eod_exit_px": round(float(sim["exit_px"]), 2),
        "eod_exit_time": ex_t,
        "eod_mfe": mfe,
        "eod_mae": mae,
    }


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
        sim = _simulate_trade_day(g, eb, is_long, fmap[d]["p_atr_pct"], sl_mult, tp_pct)
        if sim is None:
            continue
        pnls_base.append(sim["base_net"])
        pnls_part.append(sim["part_net"])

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
        d15_loc["hhmm"] = idx_ist.strftime("%H:%M")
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

        o = d1["Open"]
        rng_safe = rng.replace(0, np.nan)
        uw_s = (h - np.maximum(o, c)) / rng_safe
        body_s = (c - o) / rng_safe
        ret3 = c.pct_change(3) * 100.0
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
            "p_uw": uw_s.shift(1).values,
            "p_body": body_s.shift(1).values,
            "p_rsi14": rsi14.shift(1).values,
            "p_macd_hist": (macd_hist / c * 100.0).shift(1).values,
            "p_consec_dn": consec_dn.shift(1).values,
            "p_ret1": ret1.shift(1).values,
            "p_ret3": ret3.shift(1).values,
            "p_h20_rat": h20_rat.shift(1).values,
            "p_inside": inside_s.shift(1).values,
        })
        feat["p_oi_5d"] = feat["date"].map(lambda x: oi_5d_map.get(x, np.nan))
        feat["p_n_rsi14"] = feat["date"].map(lambda x: n_day_rsi_map.get(x, nifty_rsi_fallback))
        feat["n_b0_ret"] = feat["date"].map(lambda x: n_b0_ret_map.get(x, np.nan))

        b0_rows = []
        b0_vols = []
        b1_vols = []
        tod_cumvol_hist: Dict[str, List[float]] = {}
        tod_cumvol_med20_prev: Dict[str, float] = {}
        sorted_dts = sorted(day_groups.keys())
        for idx_dt, dt_s in enumerate(sorted_dts):
            g = day_groups[dt_s]
            if len(g) < 3:
                continue
            if idx_dt == len(sorted_dts) - 1:
                tod_cumvol_med20_prev = {
                    slot: float(np.median(vals[-20:])) for slot, vals in tod_cumvol_hist.items() if len(vals) >= 5
                }
            cum_v = g["Volume"].cumsum()
            for r_i in range(len(g)):
                slot = str(g.iloc[r_i]["hhmm"])
                tod_cumvol_hist.setdefault(slot, []).append(float(cum_v.iloc[r_i]))

            b0, b1, b2 = g.iloc[0], g.iloc[1], g.iloc[2]
            v0 = float(b0["Volume"])
            v1 = float(b1["Volume"])
            v2 = float(b2["Volume"])
            med_v = float(np.median(b0_vols[-20:])) if len(b0_vols) >= 10 else float("nan")
            med_v1 = float(np.median(b1_vols[-20:])) if len(b1_vols) >= 10 else float("nan")
            b0_vols.append(v0)
            b1_vols.append(v1)
            vp = (v0 / med_v * 100.0) if (not np.isnan(med_v) and med_v > 0) else float("nan")
            vp1 = (v1 / med_v1 * 100.0) if (not np.isnan(med_v1) and med_v1 > 0) else float("nan")
            hi0, lo0, op0, cl0 = float(b0["High"]), float(b0["Low"]), float(b0["Open"]), float(b0["Close"])
            rng0 = max(hi0 - lo0, 1e-6)
            b0_pos = (cl0 - lo0) / rng0
            b0_uw = (hi0 - max(op0, cl0)) / rng0
            b0_ret = (cl0 - op0) / op0 * 100.0 if op0 > 0 else float("nan")
            tp0 = (hi0 + lo0 + cl0) / 3.0
            b0_vwap_d = (cl0 - tp0) / tp0 * 100.0 if tp0 > 0 else 0.0

            hi1, lo1, op1, cl1 = float(b1["High"]), float(b1["Low"]), float(b1["Open"]), float(b1["Close"])
            b1_pos = (cl1 - lo1) / max(hi1 - lo1, 1e-6)
            b1_ret = (cl1 - op1) / op1 * 100.0 if op1 > 0 else float("nan")
            b01_pos = (cl1 - min(lo0, lo1)) / max(max(hi0, hi1) - min(lo0, lo1), 1e-6)
            tp1 = (tp0 * v0 + ((hi1 + lo1 + cl1) / 3.0) * v1) / max(v0 + v1, 1e-6)
            b1_vwap_d = (cl1 - tp1) / tp1 * 100.0 if tp1 > 0 else 0.0

            hi2, lo2, cl2 = float(b2["High"]), float(b2["Low"]), float(b2["Close"])
            b2_pos = (cl2 - lo2) / max(hi2 - lo2, 1e-6)
            tp2 = (tp1 * (v0 + v1) + ((hi2 + lo2 + cl2) / 3.0) * v2) / max(v0 + v1 + v2, 1e-6)
            b2_vwap_d = (cl2 - tp2) / tp2 * 100.0 if tp2 > 0 else 0.0
            vwap_slope_01 = (tp1 - tp0) / tp0 * 100.0 if tp0 > 0 else 0.0
            vwap_slope_02 = (tp2 - tp0) / tp0 * 100.0 if tp0 > 0 else 0.0
            b2_vwap_res_touch = bool(hi2 >= tp2 * 0.998)

            b0_rows.append({
                "date": dt_s, "b0_open": op0, "b0_close": cl0, "b0_pos": b0_pos, "b0_uw": b0_uw,
                "b0_ret": b0_ret, "b0_vp": vp, "b0_vol": v0, "b0_vwap_d": b0_vwap_d,
                "b1_pos": b1_pos, "b1_ret": b1_ret, "b1_vp": vp1, "b1_vol": v1, "b1_lo": lo1,
                "b01_pos": b01_pos, "b1_vwap_d": b1_vwap_d,
                "b2_pos": b2_pos, "b2_vol": v2, "b2_vwap_d": b2_vwap_d, "b2_vwap_res_touch": b2_vwap_res_touch,
                "vwap_slope_01": vwap_slope_01, "vwap_slope_02": vwap_slope_02,
            })
        tod_cumvol_med20_latest = {
            slot: float(np.median(vals[-20:])) for slot, vals in tod_cumvol_hist.items() if len(vals) >= 5
        }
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
            "p_uw": float(uw_s.iloc[-1]) if not pd.isna(uw_s.iloc[-1]) else np.nan,
            "p_body": float(body_s.iloc[-1]) if not pd.isna(body_s.iloc[-1]) else np.nan,
            "p_rsi14": float(rsi14.iloc[-1]) if not pd.isna(rsi14.iloc[-1]) else np.nan,
            "p_macd_hist": float((macd_hist / c * 100.0).iloc[-1]) if not pd.isna(macd_hist.iloc[-1]) and cur_c > 0 else np.nan,
            "p_consec_dn": int(consec_dn.iloc[-1]),
            "p_ret1": float(ret1.iloc[-1]) if not pd.isna(ret1.iloc[-1]) else np.nan,
            "p_ret3": float(ret3.iloc[-1]) if not pd.isna(ret3.iloc[-1]) else np.nan,
            "p_h20_rat": float(h20_rat.iloc[-1]) if not pd.isna(h20_rat.iloc[-1]) else np.nan,
            "p_inside": bool(inside_s.iloc[-1]),
            "p_oi_5d": cur_oi5d,
            "p_n_rsi14": nifty_rsi_fallback,
            "gap_pct": np.nan, "b0_close": np.nan, "b0_pos": np.nan, "b0_uw": np.nan, "b0_vp": np.nan,
            "b0_ret": np.nan, "b0_vol": np.nan, "b0_vwap_d": np.nan,
            "b1_pos": np.nan, "b1_ret": np.nan, "b1_vp": np.nan, "b1_vol": np.nan, "b1_lo": np.nan,
            "b01_pos": np.nan, "b1_vwap_d": np.nan,
            "b2_pos": np.nan, "b2_vol": np.nan, "b2_vwap_d": np.nan, "b2_vwap_res_touch": False,
            "vwap_slope_01": np.nan, "vwap_slope_02": np.nan, "n_b0_ret": np.nan,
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
            "cur_vr10": float(vr10.iloc[-1]) if not pd.isna(vr10.iloc[-1]) else np.nan,
            "cur_rng_pct": float(((h - l) / c.replace(0, np.nan) * 100.0).iloc[-1]) if cur_c > 0 else np.nan,
            "active_today_map": active_today_map,
            "stats60_map": stats60_map,
            "last_1d": str(d1["date"].iloc[-1]),
            "last_15m": max(day_groups.keys()) if day_groups else "",
            "b0_med20": float(np.median(b0_vols[-20:])) if len(b0_vols) >= 10 else np.nan,
            "tod_cumvol_med20_prev": tod_cumvol_med20_prev,
            "tod_cumvol_med20_latest": tod_cumvol_med20_latest,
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

    vol_ratios_cache: Dict[str, Any] = {}
    if VOL_RATIOS_PATH.exists():
        try:
            vol_ratios_cache = json.loads(VOL_RATIOS_PATH.read_text())
        except Exception:
            pass
    bucket_meta = _load_bucket_meta()
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    win_slots = ("09:15", "09:30", "09:45", "10:00", "10:15", "10:30")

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
        live_chg = live_inf.get("chg")
        cur_atr = entry["cur_atr"]
        today_dt = str(sess.iloc[-1]["date"])
        today_row_map = sess.iloc[-1].to_dict()
        next_row_map = next_row.iloc[0].to_dict()

        live_vol, live_avgv = live_inf.get("vol"), live_inf.get("avgv")
        vol_is_tod = False
        cur_vr = None
        if live_vol and live_hhmm and live_date >= entry.get("last_15m", "") and "09:15" <= live_hhmm <= "15:30":
            slot = _floor_15m_slot(live_hhmm)
            tod_map = entry["tod_cumvol_med20_prev"] if live_date == entry.get("last_15m", "") else entry["tod_cumvol_med20_latest"]
            tod_med = tod_map.get(slot)
            if tod_med and tod_med > 0:
                cur_vr = float(live_vol) / float(tod_med) * 100.0
                vol_is_tod = True
        if cur_vr is None:
            if live_vol and live_avgv and live_avgv > 0:
                cur_vr = float(live_vol) / float(live_avgv) * 100.0
            else:
                vr_obj = vol_ratios_cache.get(f"NSE:{csym}", {})
                cur_vr = entry.get("cur_vr10")
                if (cur_vr is None or np.isnan(cur_vr)) and isinstance(vr_obj, dict) and vr_obj.get("ratio_15m") is not None:
                    cur_vr = float(vr_obj["ratio_15m"])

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
            dos_oos_pf = float(dos["oos"]["pf"]) if dos else None
            proven70 = (is_3y and dos_pwr >= 70.0) or (st60["n"] >= 4 and st60["pwr"] >= 70.0 and st60["pf"] >= 1.50)
            proven60 = (is_3y) or (st60["n"] >= 4 and st60["pwr"] >= 60.0 and st60["pf"] >= 1.30)

            if not proven60:
                continue

            # Exact Entry, SL ₹, Target ₹, Live P&L% + EOD Bar-by-Bar Validation
            win_str = win_slots[arch.entry_bar] if arch.entry_bar < len(win_slots) else f"Bar{arch.entry_bar}"
            ref_px = live_px
            today_pnl_pct = None
            sim_today = None
            eval_atr = cur_atr
            if today_active:
                g_t = day_groups.get(today_dt)
                sess_atr = today_row_map.get("p_atr_pct")
                if sess_atr is not None and not pd.isna(sess_atr) and float(sess_atr) > 0:
                    eval_atr = float(sess_atr)
                if g_t is not None and len(g_t) > arch.entry_bar:
                    ref_px = float(g_t.iloc[arch.entry_bar]["Open"])
                    exit_px = live_px if (live_date == today_dt and live_inf.get("price")) else float(g_t.iloc[-1]["Close"])
                    today_pnl_pct = ((exit_px - ref_px) / ref_px * 100.0) if d_dir == "CE" else ((ref_px - exit_px) / ref_px * 100.0)
                    sim_today = _simulate_trade_day(
                        g_t,
                        arch.entry_bar,
                        d_dir == "CE",
                        eval_atr,
                        arch.sl_atr_mult,
                        arch.tp_pct,
                        live_px=live_px if (live_date == today_dt and live_inf.get("price")) else None,
                        live_hhmm=live_hhmm if live_date == today_dt else "",
                        include_live_tick=(live_date == today_dt),
                    )

            sl_px = None
            tp_px = None
            p1_px = None
            if ref_px and not np.isnan(eval_atr) and eval_atr > 0:
                sl_pct = eval_atr * arch.sl_atr_mult
                if d_dir == "CE":
                    sl_px = ref_px * (1.0 - sl_pct / 100.0)
                    p1_px = ref_px * 1.01
                    tp_px = ref_px * (1.0 + arch.tp_pct / 100.0) if arch.tp_pct else None
                else:
                    sl_px = ref_px * (1.0 + sl_pct / 100.0)
                    p1_px = ref_px * 0.99
                    tp_px = ref_px * (1.0 - arch.tp_pct / 100.0) if arch.tp_pct else None

            action_mode = "ACTIVE_TODAY" if today_active else "ARMED_NEXT"
            eod_eval = _evaluate_eod_status(action_mode, win_str, sim_today, today_dt, now_ist)
            bkt_info = bucket_meta.get(arch.bucket, {"short": arch.bucket, "color": "#9ca3af"})
            cond_vals = _format_triggered_vals(arch.rule_text, today_row_map if today_active else next_row_map)
            act_meta = _assess_multi_skill_action(
                arch, d_dir, win_str, action_mode, cur_vr, entry.get("cur_rng_pct"),
                live_chg if live_date == today_dt else None,
                live_oi if live_date == today_dt else None,
                dos_oos_pf, float(st60["pf"]),
                vol_is_tod=vol_is_tod,
            )
            items.append({
                "symbol": csym,
                "archetype": arch.name,
                "bucket": arch.bucket,
                "bucket_short": bkt_info["short"],
                "bucket_color": bkt_info["color"],
                "direction": d_dir,
                "window": win_str,
                "entry_bar": arch.entry_bar,
                "sl_atr_mult": arch.sl_atr_mult,
                "tp_pct": arch.tp_pct,
                "rule": arch.rule_text,
                "cond_vals": cond_vals,
                "sl_tp": act_meta["exec_plan"],
                "action_call": act_meta["action_call"],
                "oi_tag": act_meta["oi_tag"],
                "vol_tag": act_meta["vol_tag"],
                "conf_badge": act_meta["conf_badge"],
                "conf_col": act_meta["conf_col"],
                "skill_confirmed": act_meta["skill_confirmed"],
                "action_mode": action_mode,
                "today_dt": today_dt,
                "signal_date": today_dt if today_active else (entry.get("last_1d") or today_dt),
                "ref_px": round(ref_px, 2) if ref_px else None,
                "live_px": round(live_px, 2) if live_px else None,
                "sl_px": round(sl_px, 2) if sl_px else None,
                "p1_px": round(p1_px, 2) if p1_px else None,
                "tp_px": round(tp_px, 2) if tp_px else None,
                "today_pnl": round(today_pnl_pct, 2) if today_pnl_pct is not None else None,
                "atr_pct": round(eval_atr, 2) if not np.isnan(eval_atr) else None,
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
                "eod_status": eod_eval["eod_status"],
                "eod_succeeded": eod_eval["eod_succeeded"],
                "eod_mark": eod_eval["eod_mark"],
                "eod_label": eod_eval["eod_label"],
                "eod_detail": eod_eval["eod_detail"],
                "eod_net_ret": eod_eval["eod_net_ret"],
                "eod_raw_ret": round(float(sim_today["raw_net"]), 2) if sim_today else None,
                "eod_exit_px": eod_eval["eod_exit_px"],
                "eod_exit_time": eod_eval["eod_exit_time"],
                "eod_mfe": eod_eval["eod_mfe"],
                "eod_mae": eod_eval["eod_mae"],
                "from_prior_armed": False,
            })

    _persist_and_reconcile_algo70(
        items, per_sym, bucket_meta, dossier_lookup, live_map,
        live_date, live_hhmm, base.get("latest_15m", ""), conn, now_ist,
    )

    items.sort(key=lambda x: (
        0 if x["proven70"] else 1,
        -float(x["st60_pwr"]),
        0 if x["action_mode"] == "ACTIVE_TODAY" else 1,
        0 if x["is_3y"] else 1,
        -float(x["dos_pwr"] if x["dos_pwr"] is not None else x["st60_pwr"]),
        -float(x["dos_oos_pf"] if x["dos_oos_pf"] is not None else x["st60_pf"]),
    ))

    asof_date = live_date or base['latest_1d'] or base['latest_15m'] or now_ist.strftime("%Y-%m-%d")
    asof_time = live_hhmm or now_ist.strftime("%H:%M")
    asof_str = f"{asof_date} {asof_time} IST".strip()
    return {
        "error": None,
        "items": items,
        "scanned": len(per_sym),
        "asof": asof_str,
        "nifty_rsi": nifty_rsi,
        "dossier_tracks": len(dossier_lookup),
        "archetype_count": len(ARCHETYPES),
    }


def _persist_and_reconcile_algo70(
    items: List[Dict[str, Any]],
    per_sym: List[Dict[str, Any]],
    bucket_meta: Dict[str, Dict[str, str]],
    dossier_lookup: Dict[Tuple[str, str], dict],
    live_map: Dict[str, Dict[str, Any]],
    live_date: str,
    live_hhmm: str,
    latest_15m: str,
    conn: Any,
    now_ist: datetime,
) -> None:
    """Persist 70%+ predictions in SQLite and EOD-validate prior ARMED_NEXT predictions."""
    if conn is None:
        return
    try:
        import db_manager
    except Exception:
        return

    now_ts = now_ist.strftime("%Y-%m-%d %H:%M:%S")
    records = []
    active_keys = set()
    for x in items:
        if x["action_mode"] == "ACTIVE_TODAY":
            active_keys.add((x["symbol"], x["archetype"]))
        if not x["proven70"]:
            continue
        sig_dt = x.get("signal_date") or x["today_dt"]
        td = x["today_dt"] if x["action_mode"] == "ACTIVE_TODAY" else ""
        pred_key = f"{sig_dt}|{x['action_mode']}|{x['symbol']}|{x['archetype']}"
        ok_int = None if x["eod_succeeded"] is None else (1 if x["eod_succeeded"] else 0)
        records.append((
            pred_key, sig_dt, td, x["action_mode"], x["symbol"], x["archetype"],
            x["direction"], x["window"], int(x["entry_bar"]), float(x["sl_atr_mult"]),
            x["tp_pct"], x["atr_pct"], x["ref_px"], x["sl_px"], x["p1_px"], x["tp_px"],
            x["eod_exit_px"], x["eod_net_ret"], x["eod_raw_ret"], x["eod_mfe"], x["eod_mae"],
            x["eod_status"], ok_int, x["eod_detail"], x["st60_pwr"], x["dos_pwr"], now_ts,
        ))
    try:
        db_manager.upsert_algo70_outcomes(records, conn=conn)
    except Exception:
        return

    if not latest_15m:
        return

    entry_by_sym = {e["symbol"]: e for e in per_sym}
    arch_by_name = {a.name: a for a in ARCHETYPES}
    try:
        pending_rows = db_manager.fetch_unresolved_armed_algo70(latest_15m, conn=conn)
    except Exception:
        return

    upd_records = []
    for pred_key, sig_dt, _existing_td, sym, arch_name, d_dir, win_str, eb, sl_mult, tp_pct_val, st60_pwr, dos_pwr in pending_rows:
        entry = entry_by_sym.get(sym)
        arch = arch_by_name.get(arch_name)
        if not entry or not arch:
            continue
        future_dts = [d for d in sorted(entry["day_groups"].keys()) if d > sig_dt]
        if not future_dts:
            continue
        next_dt = future_dts[0]
        g_next = entry["day_groups"][next_dt]
        if len(g_next) <= int(eb):
            continue

        sess = entry["sess"]
        s_match = sess.loc[sess["date"] == next_dt]
        eval_atr = float(s_match.iloc[0]["p_atr_pct"]) if (not s_match.empty and pd.notna(s_match.iloc[0]["p_atr_pct"])) else entry["cur_atr"]
        if eval_atr is None or np.isnan(eval_atr) or eval_atr <= 0:
            continue

        live_inf = live_map.get(sym, {})
        live_px = live_inf.get("price")
        sim = _simulate_trade_day(
            g_next,
            int(eb),
            d_dir == "CE",
            eval_atr,
            float(sl_mult),
            tp_pct_val,
            live_px=live_px if (live_date == next_dt and live_px) else None,
            live_hhmm=live_hhmm if live_date == next_dt else "",
            include_live_tick=(live_date == next_dt),
        )
        if sim is None:
            continue

        eod_eval = _evaluate_eod_status("ACTIVE_TODAY", win_str, sim, next_dt, now_ist)
        ok_int = None if eod_eval["eod_succeeded"] is None else (1 if eod_eval["eod_succeeded"] else 0)
        upd_records.append((
            pred_key, sig_dt, next_dt, "ARMED_NEXT", sym, arch_name,
            d_dir, win_str, int(eb), float(sl_mult), tp_pct_val, round(eval_atr, 2),
            round(sim["entry_px"], 2), round(sim["sl_px"], 2), round(sim["p1_px"], 2),
            round(sim["tp_px"], 2) if sim["tp_px"] else None,
            eod_eval["eod_exit_px"], eod_eval["eod_net_ret"], round(float(sim["raw_net"]), 2),
            eod_eval["eod_mfe"], eod_eval["eod_mae"],
            eod_eval["eod_status"], ok_int, eod_eval["eod_detail"],
            st60_pwr, dos_pwr, now_ts,
        ))

        if next_dt == latest_15m and (sym, arch_name) not in active_keys:
            active_keys.add((sym, arch_name))
            ref_px = sim["entry_px"]
            cur_px = live_px if (live_date == next_dt and live_px) else float(g_next.iloc[-1]["Close"])
            raw_move = ((cur_px - ref_px) / ref_px * 100.0) if d_dir == "CE" else ((ref_px - cur_px) / ref_px * 100.0)
            st60 = entry["stats60_map"].get(arch_name, {"n": 0, "wr": 0.0, "pwr": float(st60_pwr or 0.0), "pf": 0.0})
            dos = dossier_lookup.get((sym, arch_name))
            bkt_info = bucket_meta.get(arch.bucket, {"short": arch.bucket, "color": "#9ca3af"})
            act_meta = _assess_multi_skill_action(
                arch, d_dir, win_str, "ACTIVE_TODAY", None, entry.get("cur_rng_pct"),
                live_inf.get("chg") if live_date == next_dt else None,
                live_inf.get("oi_pct") if live_date == next_dt else None,
                float(dos["oos"]["pf"]) if dos else None, float(st60["pf"]),
            )
            items.append({
                "symbol": sym,
                "archetype": arch_name,
                "bucket": arch.bucket,
                "bucket_short": bkt_info["short"],
                "bucket_color": bkt_info["color"],
                "direction": d_dir,
                "window": win_str,
                "entry_bar": int(eb),
                "sl_atr_mult": float(sl_mult),
                "tp_pct": tp_pct_val,
                "rule": arch.rule_text,
                "cond_vals": f"Armed on {sig_dt}",
                "sl_tp": act_meta["exec_plan"],
                "action_call": act_meta["action_call"],
                "oi_tag": act_meta["oi_tag"],
                "vol_tag": act_meta["vol_tag"],
                "conf_badge": act_meta["conf_badge"],
                "conf_col": act_meta["conf_col"],
                "skill_confirmed": act_meta["skill_confirmed"],
                "action_mode": "ACTIVE_TODAY",
                "today_dt": next_dt,
                "signal_date": sig_dt,
                "ref_px": round(ref_px, 2),
                "live_px": round(cur_px, 2),
                "sl_px": round(sim["sl_px"], 2),
                "p1_px": round(sim["p1_px"], 2),
                "tp_px": round(sim["tp_px"], 2) if sim["tp_px"] else None,
                "today_pnl": round(raw_move, 2),
                "atr_pct": round(eval_atr, 2),
                "oi_pct": round(live_inf["oi_pct"], 1) if live_inf.get("oi_pct") is not None else None,
                "st60_n": st60["n"],
                "st60_wr": st60["wr"],
                "st60_pwr": st60["pwr"],
                "st60_pf": st60["pf"],
                "proven70": True,
                "is_3y": dos is not None,
                "dos_pwr": float(dos["partial_all"]["wr"]) if dos else dos_pwr,
                "dos_oos_pf": dos["oos"]["pf"] if dos else None,
                "dos_hy": f"{dos['hy_pos']}/{dos['hy_tot']}" if dos else None,
                "eod_status": eod_eval["eod_status"],
                "eod_succeeded": eod_eval["eod_succeeded"],
                "eod_mark": eod_eval["eod_mark"],
                "eod_label": eod_eval["eod_label"],
                "eod_detail": eod_eval["eod_detail"],
                "eod_net_ret": eod_eval["eod_net_ret"],
                "eod_raw_ret": round(float(sim["raw_net"]), 2),
                "eod_exit_px": eod_eval["eod_exit_px"],
                "eod_exit_time": eod_eval["eod_exit_time"],
                "eod_mfe": eod_eval["eod_mfe"],
                "eod_mae": eod_eval["eod_mae"],
                "from_prior_armed": True,
            })

    if upd_records:
        try:
            db_manager.upsert_algo70_outcomes(upd_records, conn=conn)
        except Exception:
            pass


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
    conf_70 = sum(1 for x in items_70 if x["skill_confirmed"] == 1)
    win_70 = sum(1 for x in items_70 if x.get("eod_succeeded") is True)
    loss_70 = sum(1 for x in items_70 if x.get("eod_succeeded") is False)
    pend_70 = sum(1 for x in items_70 if x.get("eod_succeeded") is None)
    val_70 = win_70 + loss_70
    wr_70 = round(win_70 / val_70 * 100.0, 1) if val_70 > 0 else None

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
        bkt_badge = f'<span class="badge" style="background:rgba(59,130,246,0.16); color:{x["bucket_color"]}; border:1px solid {x["bucket_color"]}; font-size:10px;">{html.escape(x["bucket_short"])}</span>'
        conf_html = f'<span style="font-size:10px; font-weight:700; color:{x["conf_col"]};">{html.escape(x["conf_badge"])}</span>'

        eod_ok = x.get("eod_succeeded")
        if eod_ok is True:
            eod_tag = "WIN"
            eod_badge = f'<span class="badge" style="background:rgba(16,185,129,0.22); color:#34d399; border:1px solid #10b981; font-size:11px;">{html.escape(x["eod_label"])}</span>'
        elif eod_ok is False:
            eod_tag = "LOSS"
            eod_badge = f'<span class="badge" style="background:rgba(239,68,68,0.22); color:#fca5a5; border:1px solid #ef4444; font-size:11px;">{html.escape(x["eod_label"])}</span>'
        else:
            eod_tag = "PENDING"
            eod_badge = f'<span class="badge" style="background:rgba(100,116,139,0.22); color:#cbd5e1; border:1px solid #64748b; font-size:11px;">{html.escape(x["eod_label"])}</span>'

        if x.get("tp_pct") is not None:
            pred_sign = "+" if x["direction"] == "CE" else "-"
            pred_col = "#34d399" if x["direction"] == "CE" else "#f87171"
            pred_val = f"{pred_sign}{float(x['tp_pct']):.2f}%"
            pred_sub = f"Target ₹{_fmt(x.get('tp_px'), '', 2)}"
        else:
            pred_sign = "+" if x["direction"] == "CE" else "-"
            pred_col = "#34d399" if x["direction"] == "CE" else "#f87171"
            pred_val = f"{pred_sign}1.00%+"
            pred_sub = "Trail 15:15 EOD"

        ach_val = x.get("today_pnl")
        if ach_val is not None:
            ach_col = "#34d399" if ach_val >= 0 else "#f87171"
            if x.get("tp_pct") and float(x["tp_pct"]) > 0:
                prog_pct = max(0.0, min(100.0, (ach_val / float(x["tp_pct"])) * 100.0))
                ach_html = f'<span style="font-size:10px; color:{ach_col}; font-weight:600;">Achieved: {ach_val:+.2f}% ({prog_pct:.0f}%)</span>'
            else:
                ach_html = f'<span style="font-size:10px; color:{ach_col}; font-weight:600;">Achieved: {ach_val:+.2f}%</span>'
        else:
            ach_html = '<span style="font-size:10px; color:#64748b;">Achieved: &mdash;</span>'

        init_style = "" if x["proven70"] else ' style="display:none;"'
        rows_html += f"""
        <tr class="action-scan-row" data-sym="{html.escape(x['symbol'])}" data-dir="{html.escape(x['direction'])}" data-mode="{html.escape(x['action_mode'])}" data-bucket="{html.escape(x['bucket'])}" data-conf="{x['skill_confirmed']}" data-p70="{1 if x['proven70'] else 0}" data-eod="{eod_tag}"{init_style}>
            <td style="font-weight:800; color:#fff; font-size:14px;">{html.escape(x['symbol'])}<br>{bkt_badge}<br><span style="font-size:10px; color:#9ca3af;">ATR {_fmt(x['atr_pct'], '%', 2)}{oi_txt}</span></td>
            <td>{st_badge}<br>{conf_html}</td>
            <td style="font-size:11px; white-space:normal; min-width:170px;">{dir_badge}<br><strong style="color:#fff;">{html.escape(x['action_call'])}</strong><br><span style="font-size:10px; color:#93c5fd;">{html.escape(x['oi_tag'])} &bull; {html.escape(x['vol_tag'])}</span></td>
            <td style="font-size:12px;">Entry: <strong style="color:#fff;">₹{_fmt(x['ref_px'], '', 2)}</strong><br><span style="font-size:10px; color:#93c5fd;">Live: ₹{_fmt(x['live_px'], '', 2)} ({pnl_html})</span></td>
            <td style="font-size:12px;"><strong style="color:{pred_col}; font-size:13px;">{pred_val}</strong><br><span style="font-size:10px; color:#9ca3af;">{pred_sub}</span><br>{ach_html}</td>
            <td style="font-size:12px;"><span style="color:#f87171;">SL: ₹{_fmt(x['sl_px'], '', 2)}</span><br><span style="color:#34d399;">50%@+1%: ₹{_fmt(x['p1_px'], '', 2)} | TP: {tp_str}</span></td>
            <td style="font-size:11px; white-space:normal; min-width:225px;"><strong style="color:#fff;">{html.escape(x['archetype'])}</strong><br><code>{html.escape(x['rule'])}</code><br><span style="color:#fcd34d;">Match: {html.escape(x['cond_vals'])}</span></td>
            <td style="font-size:12px; white-space:normal;">{proof_badge}60d: <strong style="color:{wr_col};">{x['st60_wr']}% &rarr; {x['st60_pwr']}%</strong><br><span style="font-size:10px; color:#9ca3af;">n={x['st60_n']} | PF={x['st60_pf']}</span></td>
            <td style="font-size:11px; white-space:normal; min-width:155px;">{eod_badge}<br><span style="font-size:10px; color:#9ca3af;">{html.escape(x['eod_detail'])}</span></td>
        </tr>
        """

    eod_banner_txt = (
        f' &bull; EOD Validated: <strong style="color:#34d399;">{win_70} ✅</strong> / <strong style="color:#f87171;">{loss_70} ❌</strong> (<strong>{wr_70}%</strong>)'
        if val_70 > 0 else ""
    )
    arch_cnt = scan.get("archetype_count", len(ARCHETYPES))
    track_cnt = scan.get("dossier_tracks", len(dossier_lookup))
    html_out = f"""
    <div id="decoder-tab-root" class="container" style="max-width: 1480px; margin: 0 auto;">
        <!-- Action Indicator Header -->
        <div class="card" style="margin-bottom: 16px; border-left: 5px solid #10b981; background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(15,23,42,0.92));">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:#34d399; font-weight:700; margin-bottom:4px;">⚡ Multi-Skill Background Scanner &mdash; fno-algo-decoder ({arch_cnt} Archetypes / {track_cnt} 3Y Tracks) + oi-intraday-monitor + volume-dryup-scanner</div>
                    <h2 style="margin-bottom:4px; font-size:20px;">70%+ Proven Skill Action List (All {scan.get('scanned', 0)} F&amp;O Futures)</h2>
                    <div id="action-scan-summary" style="font-size:12px; color:#cbd5e1;">
                        As Of: <strong>{html.escape(str(scan.get('asof', '—')))}</strong> &bull;
                        NIFTY RSI14: <strong style="color:#fbbf24;">{_fmt(scan.get('nifty_rsi'), '', 1)}</strong>{eod_banner_txt} &bull;
                        Showing <strong style="color:#34d399;">{len(items_70)}</strong> high-probability actions ({act_70} In Action Now, {arm_70} Armed Next Open, {conf_70} Skill-Confirmed).
                    </div>
                </div>
                <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
                    <input type="text" id="act-filter-sym" oninput="filterActionScanner()" placeholder="Symbol..." style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px; width:105px;">
                    <select id="act-filter-mode" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL" selected>All ({len(items_70)})</option>
                        <option value="ACTIVE_TODAY">🔥 In Action ({act_70})</option>
                        <option value="ARMED_NEXT">🟢 Armed Open ({arm_70})</option>
                    </select>
                    <select id="act-filter-dir" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL">CE + PE</option>
                        <option value="CE">🟢 BUY CE</option>
                        <option value="PE">🔴 BUY PE</option>
                    </select>
                    <select id="act-filter-bucket" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL">All Buckets</option>
                        <option value="BUCKET_A_SHAKEOUT_ACCUMULATION">A · Shakeout CE</option>
                        <option value="BUCKET_B_DISTRIBUTION_TRAP">B · Dist Trap PE</option>
                        <option value="BUCKET_C_COIL_BLEED">C · Coil Bleed PE</option>
                        <option value="BUCKET_D_MOMENTUM_BREAKOUT">D · ORB / Trend</option>
                        <option value="BUCKET_E_MEAN_REVERSION">E · Mean Rev</option>
                    </select>
                    <select id="act-filter-conf" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL">All Confluence</option>
                        <option value="CONF">✅ Skill Confirmed ({conf_70})</option>
                    </select>
                    <select id="act-filter-eod" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #374151; color:#fff; padding:6px 10px; border-radius:6px; font-size:12px;">
                        <option value="ALL">All EOD Status</option>
                        <option value="WIN">✅ Succeeded ({win_70})</option>
                        <option value="LOSS">❌ Failed ({loss_70})</option>
                        <option value="PENDING">⏳ Live / Next ({pend_70})</option>
                    </select>
                    <select id="act-filter-gate" onchange="filterActionScanner()" style="background:#0f172a; border:1px solid #10b981; color:#34d399; padding:6px 10px; border-radius:6px; font-size:12px; font-weight:700;">
                        <option value="P70" selected>🏆 70%+ Proven Only</option>
                        <option value="P60">✅ Include 60%+ Proven</option>
                    </select>
                    <button type="button" onclick="toggleAlgoHelp()" class="btn-reset-filters" style="background:#1e293b; border:1px solid #475569;">📖 Skills Guide</button>
                </div>
            </div>
        </div>

        <!-- Multi-Skill Help Drawer (Collapsed by default) -->
        <div id="algo-help-drawer" class="card" style="display:none; margin-bottom:16px; border-left:4px solid #3b82f6; background:#0f172a;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <h3 style="font-size:14px; color:#60a5fa; margin:0;">📖 Multi-Skill Action &amp; Condition Rules ({arch_cnt} Archetypes)</h3>
                <button type="button" onclick="toggleAlgoHelp()" class="btn-reset-filters" style="padding:3px 8px;">✕ Close</button>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:12px; font-size:12px; color:#cbd5e1; line-height:1.55;">
                <div>
                    <strong style="color:#34d399;">1. fno-algo-decoder ({arch_cnt} Archetypes / Buckets A–E):</strong><br>
                    Tests every F&amp;O stock continuously against all <strong>{arch_cnt} archetypes</strong> (`S1–S19`, `L1–L9`, `M1–M4`, `MR1–MR6`, `A3/A5`, `C6/C9`) validated on 740d IS vs Blind OOS + `0.15%` stress cost (`{track_cnt}` 3Y tracks). Shows live feature values (`Match:`) that fulfilled the rule.
                </div>
                <div>
                    <strong style="color:#60a5fa;">2. oi-intraday-monitor &amp; volume-dryup-scanner:</strong><br>
                    Pairs each signal with live <strong>OI Buildup/Covering</strong> (`OI &gt; +1.5%` confirms CE/PE direction; counter-OI warns half size) and <strong>20D Time-of-Day Relative Volume / 10D Dry-up (&lt;50%)</strong> / <strong>High-Vol Surge (&ge;110%)</strong> to tag `✅ SKILL CONFIRMED` setups.
                </div>
                <div>
                    <strong style="color:#fbbf24;">3. Exact Execution &amp; EOD Validation:</strong><br>
                    Act at listed window (`09:15 / 09:30 / 09:45 / 10:00`) using indicated strike (`ATM or 0.60Δ ITM` when PF &ge; 2.0, else `0.65–0.70Δ ITM`). Book <strong>50% at `50%@+1%`</strong> and trail SL to cost. EOD Validation checks 15m bars SL-first and marks `✅` (TP Hit, 50%@+1%+BE, or positive EOD close) vs `❌` (SL Hit or negative EOD close).
                </div>
            </div>
        </div>

        <!-- Single Clean Multi-Skill Action Table -->
        <div class="card" style="padding:14px;">
            <div class="table-wrap" style="max-height: 680px;">
                <table>
                    <thead>
                        <tr>
                            <th>Future &amp; Bucket</th>
                            <th>Signal &amp; Confluence</th>
                            <th>Recommended Skill Action</th>
                            <th>Entry &amp; Live ₹</th>
                            <th>Predicted %</th>
                            <th>SL &amp; Targets (Part+BE)</th>
                            <th>Fulfilled Condition &amp; Live Match</th>
                            <th>Proven Win Rate</th>
                            <th>EOD Result</th>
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
            const bkt = document.getElementById('act-filter-bucket')?.value || 'ALL';
            const conf = document.getElementById('act-filter-conf')?.value || 'ALL';
            const eod = document.getElementById('act-filter-eod')?.value || 'ALL';
            const gate = document.getElementById('act-filter-gate')?.value || 'P70';
            const rows = document.querySelectorAll('#action-scan-tbody tr.action-scan-row');
            let shown = 0, actCnt = 0, armCnt = 0, confCnt = 0;
            rows.forEach(tr => {{
                const okSym = !q || (tr.dataset.sym || '').includes(q);
                const okMode = mode === 'ALL' || tr.dataset.mode === mode;
                const okDir = dir === 'ALL' || tr.dataset.dir === dir;
                const okBkt = bkt === 'ALL' || tr.dataset.bucket === bkt;
                const okConf = conf === 'ALL' || tr.dataset.conf === '1';
                const okEod = eod === 'ALL' || tr.dataset.eod === eod;
                const okGate = gate === 'P60' || tr.dataset.p70 === '1';
                const show = okSym && okMode && okDir && okBkt && okConf && okEod && okGate;
                tr.style.display = show ? '' : 'none';
                if (show) {{
                    shown++;
                    if (tr.dataset.mode === 'ACTIVE_TODAY') actCnt++;
                    else armCnt++;
                    if (tr.dataset.conf === '1') confCnt++;
                }}
            }});
            const sumEl = document.getElementById('action-scan-summary');
            if (sumEl) {{
                const baseTxt = sumEl.innerHTML.split('&bull; Showing')[0].split('Showing ')[0];
                sumEl.innerHTML = baseTxt + ' &bull; Showing <strong style="color:#34d399;">' + shown + '</strong> actions (' + actCnt + ' In Action Now, ' + armCnt + ' Armed Next Open, ' + confCnt + ' Skill-Confirmed).';
            }}
        }}
    </script>
    """

    algo70_payload = {
        "asof": str(scan.get("asof", "—")),
        "scanned": scan.get("scanned", 0),
        "eod_summary": {
            "succeeded": win_70,
            "failed": loss_70,
            "pending": pend_70,
            "validated": val_70,
            "win_rate": wr_70,
        },
        "items": [
            {
                "symbol": x["symbol"],
                "bucket_short": x["bucket_short"],
                "bucket_color": x["bucket_color"],
                "direction": x["direction"],
                "archetype": x["archetype"],
                "action_mode": x["action_mode"],
                "window": x["window"],
                "action_call": x["action_call"],
                "cond_vals": x["cond_vals"],
                "oi_tag": x["oi_tag"],
                "vol_tag": x["vol_tag"],
                "conf_badge": x["conf_badge"],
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
                "eod_status": x.get("eod_status"),
                "eod_succeeded": x.get("eod_succeeded"),
                "eod_mark": x.get("eod_mark"),
                "eod_label": x.get("eod_label"),
                "eod_detail": x.get("eod_detail"),
                "eod_net_ret": x.get("eod_net_ret"),
                "eod_exit_px": x.get("eod_exit_px"),
                "eod_exit_time": x.get("eod_exit_time"),
                "eod_mfe": x.get("eod_mfe"),
                "eod_mae": x.get("eod_mae"),
                "from_prior_armed": x.get("from_prior_armed", False),
            }
            for x in items_70
        ],
    }
    return html_out, json.dumps(algo70_payload)


def render_decoder_tab_html(symbols: Optional[List[str]] = None, conn: Any = None) -> str:
    """Backward-compatible single-string wrapper."""
    return render_decoder_and_payload(symbols=symbols, conn=conn)[0]
