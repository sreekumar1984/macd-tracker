"""
Dual-Clock Quantitative Edge Engine (219-Stock 60d Validated):
1. Pre-Market Coiled Radar (computed from prior completed EOD bar, ready by 08:45 AM):
   - Tier 1 (ABSORB): Quiet high-vol absorption (>=180% vol, |ret|<=2.2%) near 20d High + EMA20/50
   - Tier 2 (COIL): Tight 3d coil + NR4/vol dry-up near 20d High + ATR>=2.75%
   - Tier 3 (READY): Near 20d High (>=96.5%) + ATR>=2.75% + above EMA20/50
2. 09:30 Opening Sniper (fires right after 09:15 bar closes -> enters 09:30 Open):
   - Near 20d High (>=96.5%) + ATR>=2.75% + 09:15 Close > Prev Day High
   - 09:15 ClosePos >= 0.75 + Cum Vol Pace >= 200% + Gap [-1.0%, +1.5%] + Breadth >= 55%
   - 60d Validated (ALL 219 F&O): 31 trades | 64.5% WR | PF 3.61 | +34.2% net
3. HighBeta_ORB15 (09:30-10:30 window -> enters t+1 Open):
   - ATR>=2.75% + Prior 3d Chg<=+4.0% + Close > 09:15 High & VWAP + ClosePos >= 0.60 + 15m/45m Momentum + VolPace>=135% + Breadth>=58%
   - 60d Validated (ALL 219 F&O): 313 trades | 55.0% WR | PF 2.01 | +156.3% net
"""

import os
import time
import pickle
import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import db_manager

CACHE_PATH = "/Users/sree/macd_momentum_tracker/db/edge_yf_cache.pkl"
COST_PCT = 0.06
SL_PCT = 1.5
MIN_ATR_SL_PCT = 1.0
MAX_ATR_SL_PCT = 2.2
ATR_SL_MULT = 0.45
TRAIL_ARM_1_PCT = 2.5
TRAIL_LOCK_1_PCT = 0.5
TRAIL_ARM_2_PCT = 4.0
TRAIL_LOCK_2_PCT = 1.5

# HighBeta_ORB15 constants
MIN_ATR_PCT = 2.75
MAX_PRIOR_RET_3D = 4.0
MIN_BREADTH_PCT = 58.0
MIN_VOL_PACE = 135.0
MIN_H15_PCT = 0.03
MIN_CLOSE_POS = 0.60
MAX_SIGNAL_BAR = 4  # 09:30 to 10:30 IST
GAP_MIN_PCT = -1.2
GAP_MAX_PCT = 2.0
PCR_REJECT_FLOOR = 0.55

# 09:30 Sniper constants
SNIPER_MIN_NEAR_H20 = 96.5
SNIPER_MIN_CLOSE_POS = 0.75
SNIPER_MIN_VOL_PACE = 200.0
SNIPER_MIN_BREADTH = 55.0
SNIPER_GAP_MIN = -1.0
SNIPER_GAP_MAX = 1.5

# Bear / PUT (PE) constants
BEAR_MIN_PRIOR_RET_3D = -4.0
BEAR_MAX_BREADTH_PCT = 45.0
BEAR_MAX_CLOSE_POS = 0.40
BEAR_GAP_MIN_PCT = -2.0
BEAR_GAP_MAX_PCT = 1.2
PCR_BEAR_REJECT_CEIL = 1.35
BEAR_SNIPER_MAX_NEAR_L20 = 103.5
BEAR_SNIPER_MAX_CLOSE_POS = 0.25
BEAR_SNIPER_MAX_BREADTH = 45.0
BEAR_SNIPER_GAP_MIN = -1.5
BEAR_SNIPER_GAP_MAX = 1.0

EXCLUDED_INDICES = {"FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
}


def _tv_to_yf(sym: str) -> str:
    clean = sym[4:] if sym.startswith("NSE:") else sym
    if clean in INDEX_YF_MAP:
        return INDEX_YF_MAP[clean]
    return f"{clean.replace('_', '-')}.NS"


def _clean_sym(sym: str) -> str:
    return sym[4:] if sym.startswith("NSE:") else sym


def _classify_daily_tier(atr_pct, near_h20, abs_cnt_5d, tight_coil, nr4, vol_dry, above_ema20_50):
    """Unified Pre-Market Coiled Radar tier classifier shared by radar & intraday fusion."""
    if abs_cnt_5d >= 1 and near_h20 >= 96.5 and above_ema20_50 == 1 and atr_pct >= 2.5:
        return "ABSORB"
    if tight_coil == 1 and near_h20 >= 96.0 and above_ema20_50 == 1 and atr_pct >= 2.75 and (nr4 == 1 or vol_dry == 1):
        return "COIL"
    if near_h20 >= SNIPER_MIN_NEAR_H20 and atr_pct >= MIN_ATR_PCT and above_ema20_50 == 1:
        return "READY"
    return None


def _classify_bear_daily_tier(atr_pct, near_l20, dist_cnt_5d, tight_coil, nr4, vol_dry, below_ema20_50):
    """Pre-Market Bear Radar tier classifier for breakdown / PUT setups."""
    if dist_cnt_5d >= 1 and near_l20 <= 103.5 and below_ema20_50 == 1 and atr_pct >= 2.5:
        return "DIST"
    if tight_coil == 1 and near_l20 <= 104.0 and below_ema20_50 == 1 and atr_pct >= 2.75 and (nr4 == 1 or vol_dry == 1):
        return "COIL_BEAR"
    if near_l20 <= BEAR_SNIPER_MAX_NEAR_L20 and atr_pct >= MIN_ATR_PCT and below_ema20_50 == 1:
        return "READY_BEAR"
    return None


def _classify_regime(breadth_pct: float, breadth_chg: float, gap_med: float, pos_h45: float) -> str:
    """Causal intraday market regime classification from cross-sectional F&O metrics."""
    if breadth_pct >= 65.0 and breadth_chg >= 0.0 and pos_h45 >= 55.0:
        return "TREND_BULL"
    if gap_med >= 0.8 and breadth_chg <= -5.0:
        return "GAP_FADE"
    if breadth_pct < 55.0 or breadth_chg <= -8.0:
        return "CHOPPY"
    return "BULL_SUPPORT"


ML_FEATURES = [
    ("atr_pct", "ATR%"),
    ("ret_3d", "3dChg"),
    ("gap_pct", "Gap%"),
    ("breadth_pct", "Breadth"),
    ("breadth_chg", "BrdMom"),
    ("log_vol_pace", "VolPace"),
    ("bar_pos", "BarPos"),
    ("h15", "MACD15"),
    ("h45_slope", "45mSlope"),
    ("is_coiled", "Coiled"),
    ("is_sniper", "Sniper"),
    ("near_h20", "Near20dH"),
]


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2_reg: float = 3.0):
    """Fits standardized L2-regularized logistic regression via L-BFGS-B."""
    mean = np.nanmean(X, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    X_imp = np.where(np.isnan(X), mean, X)
    std = np.std(X_imp, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Z = np.clip((X_imp - mean) / std, -4.0, 4.0)

    n, d = Z.shape

    def loss_and_grad(params):
        w = params[:d]
        b = params[d]
        logits = np.clip(Z @ w + b, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-12
        nll = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        loss = nll + 0.5 * (l2_reg / n) * float(np.dot(w, w))
        diff = (probs - y) / n
        grad_w = Z.T @ diff + (l2_reg / n) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    init_b = float(np.log(np.clip(np.mean(y), 0.05, 0.95) / (1.0 - np.clip(np.mean(y), 0.05, 0.95))))
    init_params = np.zeros(d + 1)
    init_params[d] = init_b
    res = minimize(loss_and_grad, init_params, jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d]), mean, std


def _score_prior(feat: dict) -> tuple[float, str]:
    """Transparent fallback score for early dates before 25 historical trades accrue."""
    score = 52.0
    drivers = []
    if feat["vol_pace"] >= 180.0:
        score += 7.0
        drivers.append("+VolPace")
    if feat["breadth_pct"] >= 65.0:
        score += 7.0
        drivers.append("+Breadth")
    elif feat["breadth_chg"] <= -5.0:
        score -= 6.0
        drivers.append("-BrdMom")
    if feat["is_coiled"] > 0.5:
        score += 6.0
        drivers.append("+Coiled")
    if feat["ret_3d"] > 2.5:
        score -= 4.0
        drivers.append("-3dChg")
    if feat["gap_pct"] > 1.3:
        score -= 4.0
        drivers.append("-Gap%")
    return round(float(np.clip(score, 15.0, 88.0)), 1), (", ".join(drivers[:3]) or "Prior")


def _score_tickets_walkforward(ticket_items: list):
    """
    Walk-forward out-of-sample ML scoring:
    For each trade date dt, trains strictly on completed tickets with date < dt.
    Mutates each ticket list in-place to append [ml_score, ml_reasons, radar_tier, regime, cluster_cnt]
    and returns summary model_meta for dashboard transparency.
    """
    if not ticket_items:
        return {
            "trained_samples": 0,
            "high_count": 0, "high_wr": None, "high_pf": None,
            "low_count": 0, "low_wr": None, "low_pf": None,
            "top_drivers": [],
        }

    # Build raw feature matrix aligned with ticket_items
    feat_keys = [k for k, _ in ML_FEATURES]
    feat_labels = [lbl for _, lbl in ML_FEATURES]
    X_all = np.array([[item["feat"][k] for k in feat_keys] for item in ticket_items], dtype=float)
    y_all = np.array([1.0 if (item["ticket"][8] or 0.0) > 0 else 0.0 for item in ticket_items], dtype=float)
    dates_all = [item["date"] for item in ticket_items]
    completed_all = [item["completed"] for item in ticket_items]

    unique_dates = sorted(set(dates_all))
    latest_model = None
    latest_train_count = 0

    for dt in unique_dates:
        train_idx = [i for i, d in enumerate(dates_all) if d < dt and completed_all[i]]
        test_idx = [i for i, d in enumerate(dates_all) if d == dt]

        use_ml = False
        if len(train_idx) >= 25:
            y_tr = y_all[train_idx]
            pos = int(np.sum(y_tr == 1.0))
            neg = int(np.sum(y_tr == 0.0))
            if pos >= 5 and neg >= 5:
                use_ml = True
                w, b, mean, std = _fit_logistic_l2(X_all[train_idx], y_tr, l2_reg=3.0)
                latest_model = (w, b)
                latest_train_count = len(train_idx)

        for idx in test_idx:
            item = ticket_items[idx]
            if use_ml:
                x_row = np.where(np.isnan(X_all[idx]), mean, X_all[idx])
                z = np.clip((x_row - mean) / std, -4.0, 4.0)
                logit = float(np.clip(np.dot(w, z) + b, -20.0, 20.0))
                prob = 1.0 / (1.0 + np.exp(-logit))
                ml_score = round(float(np.clip(prob * 100.0, 5.0, 95.0)), 1)

                contribs = sorted(
                    [
                        (w[k] * z[k], feat_labels[k])
                        for k in range(len(feat_labels))
                        if not (feat_keys[k] in ("is_coiled", "is_sniper") and X_all[idx][k] < 0.5)
                    ],
                    key=lambda t: abs(t[0]),
                    reverse=True,
                )
                top_tags = [
                    f"{'+' if c >= 0 else '-'}{lbl}"
                    for c, lbl in contribs[:3]
                    if abs(c) >= 0.05
                ]
                ml_reasons = ", ".join(top_tags) if top_tags else "Balanced"
            else:
                ml_score, ml_reasons = _score_prior(item["feat"])

            item["ml_score"] = ml_score
            item["ml_reasons"] = ml_reasons
            item["ticket"].extend([
                ml_score,
                ml_reasons,
                item["radar_tier"],
                item["regime"],
                item["cluster_cnt"],
            ])

    # Compute out-of-sample bucket stats on completed tickets scored by walk-forward ML
    oos_high = [it["ticket"][8] for it in ticket_items if it["completed"] and it["ml_score"] >= 60.0]
    oos_low = [it["ticket"][8] for it in ticket_items if it["completed"] and it["ml_score"] < 50.0]

    def _bucket_stats(rets):
        if not rets:
            return 0, None, None
        wins = [r for r in rets if r > 0]
        losses = [abs(r) for r in rets if r <= 0]
        wr = round(len(wins) / len(rets) * 100.0, 1)
        gw = sum(wins)
        gl = sum(losses)
        pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
        return len(rets), wr, pf

    h_cnt, h_wr, h_pf = _bucket_stats(oos_high)
    l_cnt, l_wr, l_pf = _bucket_stats(oos_low)

    top_drivers = []
    if latest_model is not None:
        w_lat, _ = latest_model
        ranked = sorted(zip(feat_labels, w_lat), key=lambda t: abs(t[1]), reverse=True)
        top_drivers = [{"name": lbl, "weight": round(float(wt), 3)} for lbl, wt in ranked[:5]]

    return {
        "trained_samples": latest_train_count,
        "high_count": h_cnt, "high_wr": h_wr, "high_pf": h_pf,
        "low_count": l_cnt, "low_wr": l_wr, "low_pf": l_pf,
        "top_drivers": top_drivers,
    }


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _macd_hist_pct(series: pd.Series) -> pd.Series:
    fast = _ema(series, 12)
    slow = _ema(series, 26)
    macd = fast - slow
    sig = _ema(macd, 9)
    return ((macd - sig) / series.replace(0, np.nan)) * 100.0


def _compute_45m_causal_hist_pct(df15: pd.DataFrame) -> pd.Series:
    """Exact causal 45m MACD histogram % anchored at 09:15 IST with zero lookahead."""
    idx = df15.index
    dates = idx.date
    times_min = idx.hour * 60 + idx.minute
    bucket_id = (times_min - (9 * 60 + 15)) // 45
    bucket_keys = list(zip(dates, bucket_id))

    closes = df15["Close"].values
    if len(closes) == 0:
        return pd.Series(dtype=float, index=idx)

    bucket_series = pd.Series(closes, index=pd.MultiIndex.from_tuples(bucket_keys, names=["d", "b"]))
    completed = bucket_series.groupby(level=[0, 1], sort=False).last()

    alpha12 = 2.0 / 13.0
    alpha26 = 2.0 / 27.0
    alpha9 = 2.0 / 10.0

    comp_vals = completed.values
    comp_keys = list(completed.index)
    state_before = {}
    e12 = comp_vals[0]
    e26 = comp_vals[0]
    esig = 0.0
    for k, val in zip(comp_keys, comp_vals):
        state_before[k] = (e12, e26, esig)
        e12 = alpha12 * val + (1.0 - alpha12) * e12
        e26 = alpha26 * val + (1.0 - alpha26) * e26
        m = e12 - e26
        esig = alpha9 * m + (1.0 - alpha9) * esig

    h45_out = np.zeros(len(closes))
    for i, (k, c) in enumerate(zip(bucket_keys, closes)):
        pe12, pe26, psig = state_before[k]
        ce12 = alpha12 * c + (1.0 - alpha12) * pe12
        ce26 = alpha26 * c + (1.0 - alpha26) * pe26
        cm = ce12 - ce26
        csig = alpha9 * cm + (1.0 - alpha9) * psig
        ch = cm - csig
        h45_out[i] = (ch / c * 100.0) if c > 0 else 0.0
    return pd.Series(h45_out, index=idx)


def _is_market_hours_now() -> bool:
    now = datetime.datetime.now()
    if now.weekday() >= 5:
        return False
    hhmm = now.hour * 60 + now.minute
    return (9 * 60 + 15) <= hhmm <= (15 * 60 + 35)


def load_or_refresh_yf_cache(watchlist, force_refresh: bool = False):
    """Loads cached 60d-15m and 120d-1d OHLCV, refreshing via yfinance when stale."""
    cached = None
    cache_age_sec = float("inf")
    if os.path.exists(CACHE_PATH):
        try:
            cache_age_sec = time.time() - os.path.getmtime(CACHE_PATH)
            with open(CACHE_PATH, "rb") as f:
                cached = pickle.load(f)
        except Exception as e:
            print(f"Warning loading edge cache: {e}")
            cached = None

    ttl = 600 if _is_market_hours_now() else 6 * 3600
    eod_stale = False
    if cached is not None and cached.get("updated_at"):
        now_dt = datetime.datetime.now()
        upd_dt = datetime.datetime.fromtimestamp(float(cached["updated_at"]))
        if (
            now_dt.weekday() < 5
            and (now_dt.hour > 15 or (now_dt.hour == 15 and now_dt.minute >= 32))
            and upd_dt.date() == now_dt.date()
            and (upd_dt.hour < 15 or (upd_dt.hour == 15 and upd_dt.minute < 31))
        ):
            eod_stale = True
    if not force_refresh and not eod_stale and cached is not None and cache_age_sec < ttl:
        return cached.get("df15"), cached.get("df1d")

    stock_syms = [s for s in watchlist if _clean_sym(s) not in EXCLUDED_INDICES]
    yf_tickers = [_tv_to_yf(s) for s in stock_syms]
    if not yf_tickers:
        return (cached.get("df15"), cached.get("df1d")) if cached else (None, None)

    try:
        import yfinance as yf
        df15_parts = []
        df1d_parts = []
        chunk_size = 55
        for i in range(0, len(yf_tickers), chunk_size):
            chunk = yf_tickers[i:i + chunk_size]
            d15 = yf.download(chunk, period="60d", interval="15m", group_by="ticker", threads=8, progress=False, timeout=45)
            d1d = yf.download(chunk, period="120d", interval="1d", group_by="ticker", threads=8, progress=False, timeout=45)
            if d15 is not None and not d15.empty:
                df15_parts.append(d15)
            if d1d is not None and not d1d.empty:
                df1d_parts.append(d1d)

        if df15_parts and df1d_parts:
            df15_all = pd.concat(df15_parts, axis=1)
            df1d_all = pd.concat(df1d_parts, axis=1)
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "wb") as f:
                pickle.dump({"df15": df15_all, "df1d": df1d_all, "updated_at": time.time()}, f)
            return df15_all, df1d_all
    except Exception as e:
        print(f"Edge yf refresh fallback to cache: {e}")

    if cached is not None:
        return cached.get("df15"), cached.get("df1d")
    return None, None


def _extract_ticker_df(multi_df: pd.DataFrame, ticker: str):
    if multi_df is None or multi_df.empty:
        return None
    if isinstance(multi_df.columns, pd.MultiIndex):
        lvl0 = multi_df.columns.get_level_values(0)
        lvl1 = multi_df.columns.get_level_values(1)
        if ticker in lvl0:
            return multi_df.xs(ticker, axis=1, level=0).dropna(subset=["Close"]).copy()
        if ticker in lvl1:
            return multi_df.xs(ticker, axis=1, level=1).dropna(subset=["Close"]).copy()
        return None
    return multi_df.dropna(subset=["Close"]).copy()


def _load_db_oi_pcr_and_live(conn):
    """Loads per-(date, sym) OI%/PCR timeline plus latest live snapshot per stock."""
    oi_pcr_map = {}
    latest_live = {}
    latest_oi_any = {}
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT timestamp, symbol, price, futures_oi_change_pct, pcr
            FROM macd_records
            WHERE price > 0
            ORDER BY symbol, timestamp
        """)
        for ts, sym, px, oi_pct, pcr in cur.fetchall():
            dt = ts[:10]
            hhmm = ts[11:16]
            csym = _clean_sym(sym)
            latest_oi_any[csym] = (oi_pct, pcr, dt)
            if "09:15" <= hhmm <= "15:35":
                key = (dt, csym)
                if key not in oi_pcr_map:
                    oi_pcr_map[key] = []
                oi_pcr_map[key].append((hhmm, oi_pct, pcr, px))
                latest_live[key] = (hhmm, px)
    except Exception as e:
        print(f"Warning reading DB OI/PCR for edge scanner: {e}")
    return oi_pcr_map, latest_live, latest_oi_any


def _load_latest_live_snapshots(conn):
    """Loads newest intraday snapshot per clean symbol for the Gold summary."""
    snaps = {}
    if conn is None:
        return snaps
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT timestamp, symbol, price, day_change, rsi, volume, average_volume,
                   futures_oi_change_pct, pcr, macd_hist_45, macd_hist_day
            FROM macd_records
            WHERE price > 0 AND timestamp >= date('now', '-3 days')
            ORDER BY timestamp ASC
        """)
        for ts, sym, px, chg, rsi, vol, avg_v, oi_pct, pcr, h45, hday in cur.fetchall():
            csym = _clean_sym(sym)
            vr = (vol / avg_v * 100.0) if (vol is not None and avg_v and avg_v > 0) else None
            snaps[csym] = {
                "ts": ts,
                "date": ts[:10],
                "hhmm": ts[11:16],
                "price": float(px) if px is not None else None,
                "day_change": float(chg) if chg is not None else None,
                "rsi": float(rsi) if rsi is not None else None,
                "vol_ratio": float(vr) if vr is not None else None,
                "oi_pct": float(oi_pct) if oi_pct is not None else None,
                "pcr": float(pcr) if pcr is not None else None,
                "h45": float(h45) if h45 is not None else None,
                "hday": float(hday) if hday is not None else None,
            }
    except Exception as e:
        print(f"Warning loading latest live snapshots for Gold tab: {e}")
    return snaps


def _build_gold_brief(today_str, now_hhmm, orb15_tickets, sniper_tickets, bear_orb15_tickets, bear_sniper_tickets, radar_rows, bear_radar_rows, bars_all, latest_snaps, regime_info):
    """Builds the time-aware, anti-extension 'Today's Gold' summary payload for both Calls (CE) and Puts (PE)."""
    confirmed = [t for t in (sniper_tickets + orb15_tickets + bear_sniper_tickets + bear_orb15_tickets) if str(t[0]).startswith(today_str)]
    confirmed.sort(key=lambda t: (1 if t[9] == "ACTIVE" else 0, t[21] if len(t) > 21 and t[21] is not None else 0.0), reverse=True)
    confirmed_syms = {t[1] for t in confirmed}

    reg = regime_info.get("regime", "CHOPPY")
    brd = regime_info.get("breadth_pct", 0.0)
    is_live = bool(regime_info.get("is_live_session"))
    is_post_window = is_live and ("10:35" < now_hhmm < "15:25")
    is_eod_prep = (now_hhmm >= "15:25")

    active_tickets = [t for t in confirmed if t[9] == "ACTIVE"]
    active_cnt = len(active_tickets)
    active_ce = sum(1 for t in active_tickets if t[3] == "BUY CE")
    active_pe = sum(1 for t in active_tickets if t[3] == "BUY PE")
    near_entry_syms = [t[1] for t in active_tickets if (t[8] or 0.0) <= 0.5]
    running_syms = [t[1] for t in active_tickets if (t[8] or 0.0) > 0.5]

    if is_eod_prep:
        stance_code = "EOD_PREP"
        headline = f"🌅 Close Prep — {len(radar_rows)} Call & {len(bear_radar_rows)} Put Coiled Setups"
        detail = "Review today's closed CE/PE trades above and tomorrow's top Call & Put radar triggers below."
    elif not is_live and now_hhmm < "09:15":
        stance_code = "PREMARKET"
        headline = f"🌅 Pre-Market Staged — {len(radar_rows)} Call & {len(bear_radar_rows)} Put Triggers"
        detail = "Market opens 09:15. Call & Put Snipers evaluate at 09:30:05 IST."
    elif is_post_window:
        stance_code = "MANAGE" if active_cnt > 0 else "STANDBY"
        if active_cnt > 0:
            headline = f"🛡️ Morning Window Closed (10:30) — Manage {active_cnt} Active ({active_ce} CE | {active_pe} PE)"
            near_txt = f"Near entry (<=+0.5%): {', '.join(near_entry_syms[:4])}." if near_entry_syms else "All active trades extended (>+0.5%) — do NOT chase."
            run_txt = f" Trail/hold: {', '.join(running_syms[:4])}." if running_syms else ""
            detail = f"Regime {reg} ({brd}% breadth). {near_txt}{run_txt} On-Deck restricted strictly to VWAP pullbacks/rejections."
        else:
            headline = "⏸️ Morning ORB15 Window Closed (10:30) — Standing By"
            detail = f"Regime {reg} ({brd}% breadth). No morning trades active; showing strict VWAP pullbacks (CE) & rejections (PE) only."
    elif confirmed:
        stance_code = "ACT"
        headline = f"🟢 {len(confirmed)} Confirmed Gold Trade(s) ({active_ce} CE | {active_pe} PE Active)"
        detail = f"Regime {reg} ({brd}% above VWAP). Manage active stops via ATR SL / Profit Trail; do not chase >+0.5%."
    elif brd <= BEAR_MAX_BREADTH_PCT:
        stance_code = "PUT_BIAS"
        headline = f"🔴 Weak Breadth ({brd}%) — Bear/PUT Bias Active"
        detail = "Broad market below 45% VWAP breadth favors PUT (PE) breakdowns over Calls."
    elif brd < 55.0 or reg == "CHOPPY":
        stance_code = "WAIT"
        headline = f"🟡 Neutral/Choppy Zone ({brd}% Breadth) — Selective Only"
        detail = "Calls need Breadth >= 55–58%; Puts need Breadth <= 45%. Watching top non-extended CE & PE setups."
    else:
        stance_code = "WATCH"
        headline = f"🔵 Supportive Breadth ({brd}%) — Call/CE Bias Active"
        detail = "Strict anti-extension active (excludes >+2% movers or >+1.2% past trigger)."

    ondeck_mode = (
        "RADAR_PREP" if (is_eod_prep or (not is_live and now_hhmm < "09:15"))
        else "PULLBACK" if is_post_window
        else "MORNING_ORB"
    )

    radar_map = {r[1]: r for r in radar_rows}
    bear_radar_map = {r[1]: r for r in bear_radar_rows}
    today_bars = bars_all[bars_all["date"] == today_str] if bars_all is not None and not bars_all.empty else pd.DataFrame()
    today_bar_map = {}
    if not today_bars.empty:
        for sym, grp in today_bars.groupby("sym", sort=False):
            g = grp.sort_values("bar_idx")
            last_b = g.iloc[-1]
            today_bar_map[sym] = {
                "orb_hi": float(last_b["open_bar_high"]) if pd.notna(last_b["open_bar_high"]) else None,
                "orb_lo": float(last_b["open_bar_low"]) if pd.notna(last_b["open_bar_low"]) else None,
                "prev_hi": float(last_b["prev_High_15m"]) if pd.notna(last_b["prev_High_15m"]) else None,
                "prev_lo": float(last_b["prev_Low_15m"]) if pd.notna(last_b["prev_Low_15m"]) else None,
                "vwap": float(last_b["vwap"]) if pd.notna(last_b["vwap"]) else None,
                "vol_pace": float(last_b["cum_vol_pace"]) if pd.notna(last_b["cum_vol_pace"]) else None,
                "atr_pct": float(last_b["prev_atr_pct"]) if pd.notna(last_b["prev_atr_pct"]) else None,
                "ret_3d": float(last_b["prev_ret_3d"]) if pd.notna(last_b["prev_ret_3d"]) else None,
                "near_h20": float(last_b["prev_near_h20"]) if pd.notna(last_b["prev_near_h20"]) else None,
                "h15": float(last_b["h15"]) if pd.notna(last_b["h15"]) else None,
                "h45_slope": float(last_b["h45_slope"]) if pd.notna(last_b["h45_slope"]) else None,
            }

    all_syms = sorted(set(radar_map.keys()) | set(bear_radar_map.keys()) | set(today_bar_map.keys()) | set(latest_snaps.keys()))
    on_deck = []
    put_on_deck = []
    avoid = []
    seen_avoid = set()

    for sym in all_syms:
        if sym in EXCLUDED_INDICES or sym in confirmed_syms:
            continue
        rad = radar_map.get(sym)
        brad = bear_radar_map.get(sym)
        tb = today_bar_map.get(sym)
        sn = latest_snaps.get(sym)

        atr_pct = tb["atr_pct"] if tb and tb["atr_pct"] is not None else (rad[9] if rad else (brad[9] if brad else None))
        ret_3d = tb["ret_3d"] if tb and tb["ret_3d"] is not None else (rad[12] if rad else (brad[12] if brad else None))
        near_h20 = tb["near_h20"] if tb and tb["near_h20"] is not None else (rad[5] if rad else None)

        if ret_3d is not None and abs(ret_3d) > 25.0:
            continue
        if near_h20 is not None and near_h20 < 75.0 and atr_pct is not None and atr_pct > 5.0:
            continue

        px = sn["price"] if sn and sn["price"] is not None else (rad[3] if rad else (brad[3] if brad else None))
        day_chg = sn["day_change"] if (sn and sn.get("date") == today_str and sn["day_change"] is not None) else None
        rsi = sn["rsi"] if sn and sn["rsi"] is not None else None
        oi_pct = sn["oi_pct"] if sn and sn["oi_pct"] is not None else (rad[13] if rad else (brad[13] if brad else None))
        pcr = sn["pcr"] if sn and sn["pcr"] is not None else (rad[14] if rad else (brad[14] if brad else None))
        h45 = sn["h45"] if sn and sn["h45"] is not None else None
        vol_pace = tb["vol_pace"] if tb and tb["vol_pace"] is not None else None
        prev_hi = tb["prev_hi"] if tb and tb["prev_hi"] is not None else (rad[4] if rad else None)
        prev_lo = tb["prev_lo"] if tb and tb["prev_lo"] is not None else (brad[4] if brad else None)
        orb_hi = tb["orb_hi"] if tb and tb["orb_hi"] is not None else None
        orb_lo = tb["orb_lo"] if tb and tb["orb_lo"] is not None else None
        vwap = tb["vwap"] if tb and tb["vwap"] is not None else None
        tier = rad[2] if rad else "LIVE"
        btier = brad[2] if brad else "LIVE"

        if px is None:
            continue

        # Traps / Avoid (both CE & PE traps)
        if rad and orb_hi and prev_hi and orb_hi > prev_hi and px < prev_hi:
            if sym not in seen_avoid:
                seen_avoid.add(sym)
                avoid.append({
                    "sym": sym, "tag": "OPEN FADE (CE)", "px": round(px, 2),
                    "day_chg": round(day_chg, 2) if day_chg is not None else None,
                    "reason": f"Popped above ₹{prev_hi:.1f} at open, faded back below trigger (OI {oi_pct:+.1f}%)" if oi_pct is not None else f"Popped above ₹{prev_hi:.1f}, faded below trigger",
                })
            continue

        if brad and orb_lo and prev_lo and orb_lo < prev_lo and px > prev_lo:
            if sym not in seen_avoid:
                seen_avoid.add(sym)
                avoid.append({
                    "sym": sym, "tag": "OPEN BOUNCE (PE)", "px": round(px, 2),
                    "day_chg": round(day_chg, 2) if day_chg is not None else None,
                    "reason": f"Broke below ₹{prev_lo:.1f} at open, snapped back above trigger (bear trap)",
                })
            continue

        if day_chg is not None and day_chg >= 1.0 and pcr is not None and pcr < PCR_REJECT_FLOOR and (vol_pace is None or vol_pace >= 135):
            if sym not in seen_avoid:
                seen_avoid.add(sym)
                avoid.append({
                    "sym": sym, "tag": "LOW PCR (CE)", "px": round(px, 2),
                    "day_chg": round(day_chg, 2),
                    "reason": f"PCR {pcr:.2f} < {PCR_REJECT_FLOOR} safety floor (weak put support)",
                })
            continue

        if day_chg is not None and day_chg >= 1.0 and ret_3d is not None and ret_3d > 6.0:
            if sym not in seen_avoid:
                seen_avoid.add(sym)
                avoid.append({
                    "sym": sym, "tag": "EXTENDED (CE)", "px": round(px, 2),
                    "day_chg": round(day_chg, 2),
                    "reason": f"3d Chg {ret_3d:+.1f}% (>4% anti-chase cap) — high pullback risk",
                })
            continue

        if day_chg is not None and day_chg <= -1.0 and ret_3d is not None and ret_3d < -6.0:
            if sym not in seen_avoid:
                seen_avoid.add(sym)
                avoid.append({
                    "sym": sym, "tag": "OVERSOLD (PE)", "px": round(px, 2),
                    "day_chg": round(day_chg, 2),
                    "reason": f"3d Chg {ret_3d:+.1f}% (<-4% anti-chase cap) — bounce risk",
                })
            continue

        atr_sl_pct = round(min(MAX_ATR_SL_PCT, max(MIN_ATR_SL_PCT, ATR_SL_MULT * (atr_pct or 3.0))), 2)

        # ── 1) CALL (CE) On-Deck Candidate ──
        ce_ok = True
        if pcr is not None and pcr < PCR_REJECT_FLOOR:
            ce_ok = False
        if ret_3d is not None and ret_3d > 4.5:
            ce_ok = False
        trig_ce = orb_hi if (orb_hi and px < orb_hi) else (prev_hi or px)
        if ondeck_mode == "RADAR_PREP":
            if rad is None:
                ce_ok = False
        elif ondeck_mode == "PULLBACK":
            if vwap is None or vwap <= 0 or not (vwap * 0.997 <= px <= vwap * 1.010):
                ce_ok = False
            elif day_chg is None or not (0.2 <= day_chg <= 1.8) or oi_pct is None or oi_pct < 1.5 or pcr is None or pcr < 0.65 or h45 is None or h45 <= 0 or (rsi is not None and rsi > 70.0):
                ce_ok = False
            trig_ce = vwap or px
        else:
            if is_live and (day_chg is None or not (0.1 < day_chg <= 2.0)):
                ce_ok = False
            elif (prev_hi and px < prev_hi * 0.992) or (px > trig_ce * 1.012) or (rsi is not None and rsi > 78.0):
                ce_ok = False

        if ce_ok:
            score = 25.0
            why_parts, caution_parts = [], []
            if tier in ("ABSORB", "COIL", "READY"):
                score += {"ABSORB": 18.0, "COIL": 15.0, "READY": 10.0}[tier]
                why_parts.append(tier)
            if ondeck_mode == "PULLBACK":
                score += 16.0
                why_parts.append(f"VWAP {(px - vwap) / vwap * 100.0:+.2f}%")
            elif prev_hi and px > prev_hi:
                score += 14.0
                why_parts.append(">PrevHi")
            if vwap and px > vwap:
                score += 8.0
            if vol_pace is not None and vol_pace >= 135:
                score += 16.0 if vol_pace >= 250 else 10.0
                why_parts.append(f"Vol {vol_pace:.0f}%")
            if h45 is not None and h45 > 0 and (tb is None or (tb["h45_slope"] or 0) > 0):
                score += 10.0
                why_parts.append("45m+")
            if oi_pct is not None and oi_pct >= 1.0:
                score += 10.0
                why_parts.append(f"OI {oi_pct:+.1f}%")
            if pcr is not None and pcr >= 0.70:
                score += 6.0
            if rsi is not None and 52 <= rsi <= 72:
                score += 8.0
            if ondeck_mode == "PULLBACK":
                caution_parts.append(f"Hold VWAP >₹{vwap:.1f} | Risk <= {atr_sl_pct}%")
            elif ondeck_mode == "RADAR_PREP":
                caution_parts.append(f"Watch 09:30 Open >₹{trig_ce:.1f}")
            else:
                if brd < 58.0 and is_live:
                    caution_parts.append(f"Wait Brd {brd:.0f}%→58%")
                if orb_hi and px < orb_hi:
                    caution_parts.append(f"Break ORB >₹{orb_hi:.1f}")
            if score >= 55.0:
                on_deck.append({
                    "sym": sym, "side": "CE", "tier": tier, "px": round(px, 2),
                    "day_chg": round(day_chg, 2) if day_chg is not None else None,
                    "trig": round(trig_ce, 2), "above_trig": bool(px > trig_ce),
                    "score": round(min(98.0, score), 0), "sl_pct": atr_sl_pct,
                    "vol_pace": round(vol_pace, 0) if vol_pace is not None else None,
                    "oi_pct": round(oi_pct, 2) if oi_pct is not None else None,
                    "pcr": round(pcr, 2) if pcr is not None else None,
                    "rsi": round(rsi, 1) if rsi is not None else None,
                    "ret_3d": round(ret_3d, 2) if ret_3d is not None else None,
                    "why": ", ".join(why_parts[:4]) or "Aligned",
                    "caution": " | ".join(caution_parts) if caution_parts else "Ready on 15m close",
                })

        # ── 2) PUT (PE) On-Deck Candidate ──
        pe_ok = True
        if pcr is not None and pcr > PCR_BEAR_REJECT_CEIL:
            pe_ok = False
        if ret_3d is not None and ret_3d < -4.5:
            pe_ok = False
        trig_pe = orb_lo if (orb_lo and px > orb_lo) else (prev_lo or px)
        if ondeck_mode == "RADAR_PREP":
            if brad is None:
                pe_ok = False
        elif ondeck_mode == "PULLBACK":
            if vwap is None or vwap <= 0 or not (vwap * 0.990 <= px <= vwap * 1.003):
                pe_ok = False
            elif day_chg is None or not (-1.8 <= day_chg <= -0.2) or oi_pct is None or oi_pct < 1.5 or h45 is None or h45 >= 0 or (rsi is not None and rsi < 30.0):
                pe_ok = False
            trig_pe = vwap or px
        else:
            if is_live and (day_chg is None or not (-2.0 <= day_chg < -0.1)):
                pe_ok = False
            elif (prev_lo and px > prev_lo * 1.008) or (px < trig_pe * 0.988) or (rsi is not None and rsi < 22.0):
                pe_ok = False

        if pe_ok:
            pscore = 25.0
            pwhy, pcaution = [], []
            if btier in ("DIST", "COIL_BEAR", "READY_BEAR"):
                pscore += {"DIST": 18.0, "COIL_BEAR": 15.0, "READY_BEAR": 10.0}[btier]
                pwhy.append(btier)
            if ondeck_mode == "PULLBACK":
                pscore += 16.0
                pwhy.append(f"VWAP {(px - vwap) / vwap * 100.0:+.2f}%")
            elif prev_lo and px < prev_lo:
                pscore += 14.0
                pwhy.append("<PrevLo")
            if vwap and px < vwap:
                pscore += 8.0
            if vol_pace is not None and vol_pace >= 135:
                pscore += 16.0 if vol_pace >= 250 else 10.0
                pwhy.append(f"Vol {vol_pace:.0f}%")
            if h45 is not None and h45 < 0 and (tb is None or (tb["h45_slope"] or 0) < 0):
                pscore += 10.0
                pwhy.append("45m-")
            if oi_pct is not None and oi_pct >= 1.0:
                pscore += 10.0
                pwhy.append(f"ShortOI {oi_pct:+.1f}%")
            if pcr is not None and pcr <= 0.75:
                pscore += 6.0
            if rsi is not None and 28 <= rsi <= 48:
                pscore += 8.0
            if ondeck_mode == "PULLBACK":
                pcaution.append(f"Reject VWAP <₹{vwap:.1f} | Risk <= {atr_sl_pct}%")
            elif ondeck_mode == "RADAR_PREP":
                pcaution.append(f"Watch 09:30 Open <₹{trig_pe:.1f}")
            else:
                if brd > BEAR_MAX_BREADTH_PCT and is_live:
                    pcaution.append(f"Wait Brd {brd:.0f}%→<=45%")
                if orb_lo and px > orb_lo:
                    pcaution.append(f"Break ORB <₹{orb_lo:.1f}")
            if pscore >= 55.0:
                put_on_deck.append({
                    "sym": sym, "side": "PE", "tier": btier, "px": round(px, 2),
                    "day_chg": round(day_chg, 2) if day_chg is not None else None,
                    "trig": round(trig_pe, 2), "above_trig": bool(px < trig_pe),
                    "score": round(min(98.0, pscore), 0), "sl_pct": atr_sl_pct,
                    "vol_pace": round(vol_pace, 0) if vol_pace is not None else None,
                    "oi_pct": round(oi_pct, 2) if oi_pct is not None else None,
                    "pcr": round(pcr, 2) if pcr is not None else None,
                    "rsi": round(rsi, 1) if rsi is not None else None,
                    "ret_3d": round(ret_3d, 2) if ret_3d is not None else None,
                    "why": ", ".join(pwhy[:4]) or "Aligned",
                    "caution": " | ".join(pcaution) if pcaution else "Ready on 15m close",
                })

    on_deck.sort(key=lambda d: (d["score"], -(abs(d["day_chg"] or 0.0) if ondeck_mode == "PULLBACK" else -(d["day_chg"] or 0.0))), reverse=True)
    put_on_deck.sort(key=lambda d: (d["score"], -(abs(d["day_chg"] or 0.0) if ondeck_mode == "PULLBACK" else (d["day_chg"] or 0.0))), reverse=True)
    avoid.sort(key=lambda d: (0 if "FADE" in d["tag"] or "BOUNCE" in d["tag"] else 1, abs(d["day_chg"] or 0.0)), reverse=False)

    return {
        "asof": f"{today_str} {now_hhmm}",
        "stance_code": stance_code,
        "ondeck_mode": ondeck_mode,
        "headline": headline,
        "detail": detail,
        "confirmed": confirmed[:12],
        "on_deck": on_deck[:6],
        "put_on_deck": put_on_deck[:6],
        "avoid": avoid[:6],
    }


def _lookup_oi_pcr(records_list, target_hhmm: str):
    """Finds nearest snapshot at or before target_hhmm (or within +5m)."""
    if not records_list:
        return None, None
    best = None
    t_min = int(target_hhmm[:2]) * 60 + int(target_hhmm[3:5])
    best_diff = 999
    for hhmm, oi_pct, pcr, _ in records_list:
        m = int(hhmm[:2]) * 60 + int(hhmm[3:5])
        diff = abs(t_min - m)
        if m <= t_min + 5 and diff <= 15 and diff < best_diff:
            best_diff = diff
            best = (oi_pct, pcr)
    return best if best else (None, None)


def _simulate_ticket(row, setup_code, conviction, d, day_slices, oi_pcr_map, latest_live, today_str, now_hhmm, now_min, direction="LONG"):
    """Shared causal bar-by-bar intraday simulator for both Calls (LONG/CE) and Puts (SHORT/PE)."""
    dt = row.date
    sym = row.sym
    b_idx = int(row.bar_idx)
    sig_hhmm = row.hhmm
    is_short = (direction == "SHORT")

    ent_idx = b_idx + 1
    if ent_idx < len(d["Open"]):
        entry_px = float(d["Open"][ent_idx])
        entry_hhmm = str(d["hhmm"][ent_idx])
    elif dt == today_str:
        bar_close_min = 9 * 60 + 15 + (b_idx + 1) * 15
        if now_min < bar_close_min:
            return None
        entry_hhmm = f"{bar_close_min // 60:02d}:{bar_close_min % 60:02d}"
        live_tick = latest_live.get((dt, sym))
        entry_px = float(live_tick[1]) if (live_tick and live_tick[1] and live_tick[1] > 0) else float(d["Close"][b_idx])
    else:
        return None

    if entry_px <= 0 or np.isnan(entry_px):
        return None

    db_recs = oi_pcr_map.get((dt, sym))
    oi_pct, pcr = _lookup_oi_pcr(db_recs, entry_hhmm)
    if pcr is not None:
        if not is_short and pcr < PCR_REJECT_FLOOR:
            return None
        if is_short and pcr > PCR_BEAR_REJECT_CEIL:
            return None

    atr_val = float(row.prev_atr_pct) if pd.notna(row.prev_atr_pct) else 3.0
    dyn_sl_pct = round(min(MAX_ATR_SL_PCT, max(MIN_ATR_SL_PCT, ATR_SL_MULT * atr_val)), 2)
    active_sl_px = entry_px * (1.0 + dyn_sl_pct / 100.0) if is_short else entry_px * (1.0 - dyn_sl_pct / 100.0)
    trail_armed = False

    mfe = 0.0
    mae = 0.0
    status = None
    exit_px = float(d["Close"][-1])
    status_time = str(d["hhmm"][-1])

    for j in range(ent_idx, len(d["Open"])):
        hi = float(d["High"][j])
        lo = float(d["Low"][j])
        op = float(d["Open"][j])
        if is_short:
            if hi >= active_sl_px:
                exit_px = op if op > active_sl_px else active_sl_px
                status = "TRAIL_SL" if trail_armed else "SL_HIT"
                status_time = str(d["hhmm"][j])
                mae = min(mae, (entry_px - exit_px) / entry_px * 100.0)
                break
            mfe = max(mfe, (entry_px - lo) / entry_px * 100.0)
            mae = min(mae, (entry_px - hi) / entry_px * 100.0)
            if mfe >= TRAIL_ARM_2_PCT:
                new_sl = entry_px * (1.0 - TRAIL_LOCK_2_PCT / 100.0)
                if new_sl < active_sl_px:
                    active_sl_px = new_sl
                    trail_armed = True
            elif mfe >= TRAIL_ARM_1_PCT:
                new_sl = entry_px * (1.0 - TRAIL_LOCK_1_PCT / 100.0)
                if new_sl < active_sl_px:
                    active_sl_px = new_sl
                    trail_armed = True
        else:
            if lo <= active_sl_px:
                exit_px = op if op < active_sl_px else active_sl_px
                status = "TRAIL_SL" if trail_armed else "SL_HIT"
                status_time = str(d["hhmm"][j])
                mae = min(mae, (exit_px - entry_px) / entry_px * 100.0)
                break
            mfe = max(mfe, (hi - entry_px) / entry_px * 100.0)
            mae = min(mae, (lo - entry_px) / entry_px * 100.0)
            if mfe >= TRAIL_ARM_2_PCT:
                new_sl = entry_px * (1.0 + TRAIL_LOCK_2_PCT / 100.0)
                if new_sl > active_sl_px:
                    active_sl_px = new_sl
                    trail_armed = True
            elif mfe >= TRAIL_ARM_1_PCT:
                new_sl = entry_px * (1.0 + TRAIL_LOCK_1_PCT / 100.0)
                if new_sl > active_sl_px:
                    active_sl_px = new_sl
                    trail_armed = True

    if status is None:
        is_session_open = (dt == today_str and now_hhmm < "15:20" and str(d["hhmm"][-1]) < "15:15")
        live_tick = latest_live.get((dt, sym))
        if live_tick and live_tick[1] and live_tick[1] > 0 and live_tick[0] >= str(d["hhmm"][-1]):
            live_px = float(live_tick[1])
            live_ret = ((entry_px - live_px) / entry_px * 100.0) if is_short else ((live_px - entry_px) / entry_px * 100.0)
            mfe = max(mfe, live_ret)
            mae = min(mae, live_ret)
            hit = (live_px >= active_sl_px) if is_short else (live_px <= active_sl_px)
            if hit:
                exit_px = active_sl_px
                status = "TRAIL_SL" if trail_armed else "SL_HIT"
                status_time = live_tick[0]
            else:
                exit_px = live_px
                status = "ACTIVE" if is_session_open else "EOD"
                status_time = live_tick[0]
        else:
            status = "ACTIVE" if is_session_open else "EOD"

    raw_ret = ((entry_px - exit_px) / entry_px * 100.0) if is_short else ((exit_px - entry_px) / entry_px * 100.0)
    net_ret = raw_ret - COST_PCT

    return [
        f"{dt} {entry_hhmm}:00",
        sym,
        setup_code,
        "BUY PE" if is_short else "BUY CE",
        round(entry_px, 2),
        conviction,
        dyn_sl_pct,
        round(exit_px, 2),
        round(net_ret, 2),
        status,
        status_time,
        round(mfe, 2),
        round(mae, 2),
        round(float(row.prev_atr_pct), 2),
        round(float(row.mkt_vwap_pct), 1),
        round(float(row.cum_vol_pace), 1),
        round(float(oi_pct), 2) if oi_pct is not None else None,
        round(float(pcr), 2) if pcr is not None else None,
        round(float(row.gap_pct), 2),
        sig_hhmm,
        round(float(row.prev_ret_3d), 2) if pd.notna(row.prev_ret_3d) else None,
    ]


def compute_dashboard_edge_payload(watchlist, conn, force_refresh: bool = False):
    """
    Single-pass computation returning:
    {
        "orb15_tickets": [...],
        "sniper_tickets": [...],
        "radar_rows": [...],
        "radar_asof": "YYYY-MM-DD",
        "regime_info": {...},
        "model_meta": {...},
    }
    """
    empty_payload = {
        "orb15_tickets": [],
        "sniper_tickets": [],
        "bear_orb15_tickets": [],
        "bear_sniper_tickets": [],
        "radar_rows": [],
        "bear_radar_rows": [],
        "radar_asof": "",
        "regime_info": {},
        "model_meta": {},
        "bear_model_meta": {},
        "gold_payload": {},
    }
    df15_all, df1d_all = load_or_refresh_yf_cache(watchlist, force_refresh=force_refresh)
    if df15_all is None or df1d_all is None:
        return empty_payload

    oi_pcr_map, latest_live, latest_oi_any = _load_db_oi_pcr_and_live(conn)
    latest_snaps = _load_latest_live_snapshots(conn)

    if isinstance(df15_all.columns, pd.MultiIndex):
        avail_tickers = sorted(set(df15_all.columns.get_level_values(0)))
        if "Close" in avail_tickers:
            avail_tickers = sorted(set(df15_all.columns.get_level_values(1)))
    else:
        avail_tickers = [_tv_to_yf(s) for s in watchlist[:1]]

    yf_to_clean = {_tv_to_yf(s): _clean_sym(s) for s in watchlist if _clean_sym(s) not in EXCLUDED_INDICES}
    tickers = [t for t in avail_tickers if t in yf_to_clean]

    now_ist = datetime.datetime.now()
    today_str = now_ist.strftime("%Y-%m-%d")
    now_hhmm = now_ist.strftime("%H:%M")
    now_min = now_ist.hour * 60 + now_ist.minute

    per_sym_bars = []
    day_slices = {}
    radar_rows = []
    bear_radar_rows = []
    radar_asof = ""

    for tk in tickers:
        sym = yf_to_clean[tk]
        d15 = _extract_ticker_df(df15_all, tk)
        d1d = _extract_ticker_df(df1d_all, tk)
        if d15 is None or d1d is None or len(d15) < 200 or len(d1d) < 30:
            continue

        if d15.index.tz is not None:
            d15.index = d15.index.tz_convert("Asia/Kolkata")
        d15 = d15[~d15.index.duplicated(keep="last")].sort_index()
        d15["date"] = d15.index.strftime("%Y-%m-%d")
        d15["hhmm"] = d15.index.strftime("%H:%M")

        # Causal daily features
        d1d = d1d[~d1d.index.duplicated(keep="last")].sort_index()
        d1d["d_str"] = d1d.index.strftime("%Y-%m-%d")
        rng = d1d["High"] - d1d["Low"]
        d1d["ret_d"] = d1d["Close"].pct_change() * 100.0
        d1d["atr_pct"] = (rng.rolling(14, min_periods=10).mean() / d1d["Close"].replace(0, np.nan)) * 100.0
        d1d["vavg20"] = d1d["Volume"].rolling(20, min_periods=10).mean()
        d1d["vr"] = (d1d["Volume"] / d1d["vavg20"].replace(0, np.nan)) * 100.0
        d1d["ema20"] = _ema(d1d["Close"], 20)
        d1d["ema50"] = _ema(d1d["Close"], 50)
        d1d["high20"] = d1d["High"].rolling(20, min_periods=10).max()
        d1d["low20"] = d1d["Low"].rolling(20, min_periods=10).min()
        d1d["near_h20"] = (d1d["Close"] / d1d["high20"].replace(0, np.nan)) * 100.0
        d1d["near_l20"] = (d1d["Close"] / d1d["low20"].replace(0, np.nan)) * 100.0
        d1d["max_vr_5d"] = d1d["vr"].rolling(5).max()
        d1d["abs_day"] = (d1d["vr"] >= 180.0) & (d1d["ret_d"].abs() <= 2.2) & (d1d["ret_d"] >= -0.5)
        d1d["dist_day"] = (d1d["vr"] >= 180.0) & (d1d["ret_d"].abs() <= 2.2) & (d1d["ret_d"] <= 0.5)
        d1d["abs_cnt_5d"] = d1d["abs_day"].rolling(5).sum()
        d1d["dist_cnt_5d"] = d1d["dist_day"].rolling(5).sum()
        d1d["vol_dry"] = (d1d["vr"] <= 95.0).astype(int)
        d1d["nr4"] = (rng == rng.rolling(4).min()).astype(int)
        d1d["rng_3d_pct"] = (d1d["High"].rolling(3).max() - d1d["Low"].rolling(3).min()) / d1d["Close"].replace(0, np.nan) * 100.0
        d1d["tight_coil"] = (d1d["rng_3d_pct"] < d1d["atr_pct"] * 1.6).astype(int)
        d1d["above_ema20_50"] = ((d1d["Close"] > d1d["ema20"]) & (d1d["Close"] > d1d["ema50"])).astype(int)
        d1d["below_ema20_50"] = ((d1d["Close"] < d1d["ema20"]) & (d1d["Close"] < d1d["ema50"])).astype(int)
        d1d["ret_3d"] = d1d["Close"].pct_change(3) * 100.0

        # Build Pre-Market Coiled Watchlist from the latest COMPLETED daily bar:
        # Before 15:25 on today's live session, latest completed bar is yesterday (< today_str).
        # After 15:25 or on weekends, today's completed EOD bar prepares next session's watchlist!
        if now_hhmm < "15:25":
            comp_1d = d1d[d1d["d_str"] < today_str]
        else:
            comp_1d = d1d

        if not comp_1d.empty:
            lr = comp_1d.iloc[-1]
            asof_dt = str(lr["d_str"])
            if asof_dt > radar_asof:
                radar_asof = asof_dt
            l_atr = float(lr["atr_pct"]) if pd.notna(lr["atr_pct"]) else 0.0
            l_near = float(lr["near_h20"]) if pd.notna(lr["near_h20"]) else 0.0
            l_near_l = float(lr["near_l20"]) if pd.notna(lr["near_l20"]) else 999.0
            l_abs = float(lr["abs_cnt_5d"]) if pd.notna(lr["abs_cnt_5d"]) else 0.0
            l_dist = float(lr["dist_cnt_5d"]) if pd.notna(lr["dist_cnt_5d"]) else 0.0
            l_maxvr = float(lr["max_vr_5d"]) if pd.notna(lr["max_vr_5d"]) else 0.0
            l_vr = float(lr["vr"]) if pd.notna(lr["vr"]) else 0.0
            l_nr4 = int(lr["nr4"]) if pd.notna(lr["nr4"]) else 0
            l_coil = int(lr["tight_coil"]) if pd.notna(lr["tight_coil"]) else 0
            l_dry = int(lr["vol_dry"]) if pd.notna(lr["vol_dry"]) else 0
            l_abv = int(lr["above_ema20_50"]) if pd.notna(lr["above_ema20_50"]) else 0
            l_blw = int(lr["below_ema20_50"]) if pd.notna(lr["below_ema20_50"]) else 0
            l_ret3 = float(lr["ret_3d"]) if pd.notna(lr["ret_3d"]) else 0.0

            # Unadjusted last completed high/low from d15 for exact price trigger parity
            comp_15 = d15[d15["date"] <= asof_dt]
            trig_high = float(comp_15[comp_15["date"] == asof_dt]["High"].max()) if not comp_15.empty and asof_dt in set(comp_15["date"]) else float(lr["High"])
            trig_low = float(comp_15[comp_15["date"] == asof_dt]["Low"].min()) if not comp_15.empty and asof_dt in set(comp_15["date"]) else float(lr["Low"])
            close_px = float(comp_15[comp_15["date"] == asof_dt]["Close"].iloc[-1]) if not comp_15.empty and asof_dt in set(comp_15["date"]) else float(lr["Close"])

            tier = _classify_daily_tier(l_atr, l_near, l_abs, l_coil, l_nr4, l_dry, l_abv)
            btier = _classify_bear_daily_tier(l_atr, l_near_l, l_dist, l_coil, l_nr4, l_dry, l_blw)

            if tier is not None or btier is not None:
                db_oi, db_pcr, _ = latest_oi_any.get(sym, (None, None, None))
                if tier is not None:
                    radar_rows.append([
                        asof_dt, sym, tier, round(close_px, 2), round(trig_high, 2),
                        round(l_near, 2), int(l_abs), round(l_maxvr, 0), round(l_vr, 0),
                        round(l_atr, 2), l_nr4, l_coil, round(l_ret3, 2),
                        round(float(db_oi), 2) if db_oi is not None else None,
                        round(float(db_pcr), 2) if db_pcr is not None else None,
                    ])
                if btier is not None:
                    bear_radar_rows.append([
                        asof_dt, sym, btier, round(close_px, 2), round(trig_low, 2),
                        round(l_near_l, 2), int(l_dist), round(l_maxvr, 0), round(l_vr, 0),
                        round(l_atr, 2), l_nr4, l_coil, round(l_ret3, 2),
                        round(float(db_oi), 2) if db_oi is not None else None,
                        round(float(db_pcr), 2) if db_pcr is not None else None,
                    ])

        # Shift daily context strictly by 1 day for bar-level causal backtest/live evaluation
        prev_df = pd.DataFrame({"d_str": d1d["d_str"]})
        for col in ["atr_pct", "near_h20", "near_l20", "abs_cnt_5d", "dist_cnt_5d", "vol_dry", "nr4", "tight_coil", "above_ema20_50", "below_ema20_50", "ret_3d"]:
            prev_df[f"prev_{col}"] = d1d[col].shift(1)
        prev_df = prev_df.set_index("d_str")
        d15 = d15.join(prev_df, on="date")

        eod15 = d15.groupby("date")["Close"].last()
        hi15_d = d15.groupby("date")["High"].max()
        lo15_d = d15.groupby("date")["Low"].min()
        d15["prev_Close"] = d15["date"].map(eod15.shift(1).to_dict())
        d15["prev_High_15m"] = d15["date"].map(hi15_d.shift(1).to_dict())
        d15["prev_Low_15m"] = d15["date"].map(lo15_d.shift(1).to_dict())

        # Intraday causal indicators
        d15["h15"] = _macd_hist_pct(d15["Close"])
        d15["h45"] = _compute_45m_causal_hist_pct(d15)
        d15["h45_slope"] = d15["h45"] - d15["h45"].shift(1)

        tp = (d15["High"] + d15["Low"] + d15["Close"]) / 3.0
        d15["cum_pv"] = (tp * d15["Volume"]).groupby(d15["date"]).cumsum()
        d15["cum_vol"] = d15["Volume"].groupby(d15["date"]).cumsum()
        d15["vwap"] = d15["cum_pv"] / d15["cum_vol"].replace(0, np.nan)
        _tp = (d15["High"] + d15["Low"] + d15["Close"]) / 3.0
        tp_vwap = _tp.groupby(d15["date"]).expanding().mean().reset_index(level=0, drop=True)
        d15["vwap"] = d15["vwap"].fillna(tp_vwap)
        d15["vwap_dist"] = ((d15["Close"] - d15["vwap"]) / d15["vwap"].replace(0, np.nan)) * 100.0

        d15["tod_cumvol_med15"] = d15.groupby("hhmm")["cum_vol"].transform(
            lambda s: s.shift(1).rolling(15, min_periods=5).median()
        )
        d15["cum_vol_pace"] = (d15["cum_vol"] / d15["tod_cumvol_med15"].replace(0, np.nan)) * 100.0

        d15["day_open"] = d15.groupby("date")["Open"].transform("first")
        d15["open_bar_high"] = d15.groupby("date")["High"].transform("first")
        d15["open_bar_low"] = d15.groupby("date")["Low"].transform("first")
        d15["bar_idx"] = d15.groupby("date").cumcount()
        d15["close_prev1"] = d15.groupby("date")["Close"].shift(1)
        d15["gap_pct"] = ((d15["day_open"] - d15["prev_Close"]) / d15["prev_Close"].replace(0, np.nan)) * 100.0
        d15["bar_pos"] = (d15["Close"] - d15["Low"]) / (d15["High"] - d15["Low"]).replace(0, np.nan)
        d15["sym"] = sym

        for dt, df_day in d15.groupby("date", sort=False):
            if len(df_day) < 1:
                continue
            day_slices[(dt, sym)] = {
                "Open": df_day["Open"].values,
                "High": df_day["High"].values,
                "Low": df_day["Low"].values,
                "Close": df_day["Close"].values,
                "hhmm": df_day["hhmm"].values,
            }

        per_sym_bars.append(d15[[
            "sym", "date", "hhmm", "bar_idx", "Close", "close_prev1",
            "open_bar_high", "open_bar_low", "prev_High_15m", "prev_Low_15m",
            "vwap", "vwap_dist", "h15", "h45_slope",
            "cum_vol_pace", "prev_atr_pct", "gap_pct", "bar_pos",
            "prev_near_h20", "prev_near_l20", "prev_abs_cnt_5d", "prev_dist_cnt_5d",
            "prev_vol_dry", "prev_nr4", "prev_tight_coil",
            "prev_above_ema20_50", "prev_below_ema20_50", "prev_ret_3d"
        ]])

    if not per_sym_bars:
        return empty_payload

    bars_all = pd.concat(per_sym_bars, ignore_index=True)

    mkt = bars_all.groupby(["date", "hhmm"]).agg(
        mkt_vwap_pct=("vwap_dist", lambda s: (s > 0).mean() * 100.0),
        mkt_pos_h45=("h45_slope", lambda s: (s > 0).mean() * 100.0),
        mkt_gap_med=("gap_pct", "median"),
    ).reset_index()
    open_brd = mkt.sort_values(["date", "hhmm"]).groupby("date")["mkt_vwap_pct"].first().rename("mkt_open_brd").reset_index()
    mkt = mkt.merge(open_brd, on="date", how="left")
    mkt["mkt_breadth_chg"] = mkt["mkt_vwap_pct"] - mkt["mkt_open_brd"]
    bars_all = bars_all.merge(mkt, on=["date", "hhmm"], how="left")

    # Latest session regime summary for UI header
    mkt_sorted = mkt.sort_values(["date", "hhmm"])
    last_mkt = mkt_sorted.iloc[-1]
    cur_regime = _classify_regime(
        float(last_mkt["mkt_vwap_pct"]),
        float(last_mkt["mkt_breadth_chg"]),
        float(last_mkt["mkt_gap_med"]) if pd.notna(last_mkt["mkt_gap_med"]) else 0.0,
        float(last_mkt["mkt_pos_h45"]),
    )
    regime_info = {
        "date": str(last_mkt["date"]),
        "hhmm": str(last_mkt["hhmm"]),
        "regime": cur_regime,
        "breadth_pct": round(float(last_mkt["mkt_vwap_pct"]), 1),
        "breadth_chg": round(float(last_mkt["mkt_breadth_chg"]), 1),
        "pos_h45": round(float(last_mkt["mkt_pos_h45"]), 1),
        "gap_med": round(float(last_mkt["mkt_gap_med"]), 2) if pd.notna(last_mkt["mkt_gap_med"]) else 0.0,
        "is_live_session": bool(str(last_mkt["date"]) == today_str),
    }

    def _row_radar_tier(row):
        return _classify_daily_tier(
            float(row.prev_atr_pct) if pd.notna(row.prev_atr_pct) else 0.0,
            float(row.prev_near_h20) if pd.notna(row.prev_near_h20) else 0.0,
            float(row.prev_abs_cnt_5d) if pd.notna(row.prev_abs_cnt_5d) else 0.0,
            int(row.prev_tight_coil) if pd.notna(row.prev_tight_coil) else 0,
            int(row.prev_nr4) if pd.notna(row.prev_nr4) else 0,
            int(row.prev_vol_dry) if pd.notna(row.prev_vol_dry) else 0,
            int(row.prev_above_ema20_50) if pd.notna(row.prev_above_ema20_50) else 0,
        )

    def _build_feature_dict(row, radar_tier, is_sniper_flag: float):
        vp = float(row.cum_vol_pace) if pd.notna(row.cum_vol_pace) else 100.0
        return {
            "atr_pct": float(row.prev_atr_pct) if pd.notna(row.prev_atr_pct) else 3.0,
            "ret_3d": float(row.prev_ret_3d) if pd.notna(row.prev_ret_3d) else 0.0,
            "gap_pct": float(row.gap_pct) if pd.notna(row.gap_pct) else 0.0,
            "breadth_pct": float(row.mkt_vwap_pct) if pd.notna(row.mkt_vwap_pct) else 50.0,
            "breadth_chg": float(row.mkt_breadth_chg) if pd.notna(row.mkt_breadth_chg) else 0.0,
            "vol_pace": vp,
            "log_vol_pace": float(np.log1p(max(0.0, vp))),
            "bar_pos": float(row.bar_pos) if pd.notna(row.bar_pos) else 0.5,
            "h15": float(row.h15) if pd.notna(row.h15) else 0.0,
            "h45_slope": float(row.h45_slope) if pd.notna(row.h45_slope) else 0.0,
            "is_coiled": 1.0 if radar_tier in ("ABSORB", "COIL") else 0.0,
            "is_sniper": is_sniper_flag,
            "near_h20": float(row.prev_near_h20) if pd.notna(row.prev_near_h20) else 95.0,
        }

    def _row_bear_radar_tier(row):
        return _classify_bear_daily_tier(
            float(row.prev_atr_pct) if pd.notna(row.prev_atr_pct) else 0.0,
            float(row.prev_near_l20) if pd.notna(row.prev_near_l20) else 999.0,
            float(row.prev_dist_cnt_5d) if pd.notna(row.prev_dist_cnt_5d) else 0.0,
            int(row.prev_tight_coil) if pd.notna(row.prev_tight_coil) else 0,
            int(row.prev_nr4) if pd.notna(row.prev_nr4) else 0,
            int(row.prev_vol_dry) if pd.notna(row.prev_vol_dry) else 0,
            int(row.prev_below_ema20_50) if pd.notna(row.prev_below_ema20_50) else 0,
        )

    def _collect_items(cands_df, cluster_map, cluster_key_fn, setup_code, direction, conv_fn, tier_fn, is_sniper_flag: float):
        items = []
        for row in cands_df.itertuples(index=False):
            d = day_slices.get((row.date, row.sym))
            if d is None:
                continue
            r_tier = tier_fn(row)
            conv = conv_fn(row, r_tier)
            t = _simulate_ticket(row, setup_code, conv, d, day_slices, oi_pcr_map, latest_live, today_str, now_hhmm, now_min, direction=direction)
            if t is not None:
                reg = _classify_regime(
                    float(row.mkt_vwap_pct),
                    float(row.mkt_breadth_chg) if pd.notna(row.mkt_breadth_chg) else 0.0,
                    float(row.mkt_gap_med) if pd.notna(row.mkt_gap_med) else 0.0,
                    float(row.mkt_pos_h45) if pd.notna(row.mkt_pos_h45) else 50.0,
                )
                items.append({
                    "ticket": t,
                    "date": str(row.date),
                    "completed": bool(t[9] != "ACTIVE"),
                    "feat": _build_feature_dict(row, r_tier, is_sniper_flag),
                    "radar_tier": r_tier,
                    "regime": reg,
                    "cluster_cnt": int(cluster_map.get(cluster_key_fn(row), 1)),
                })
        return items

    # 1. Call (CE): HighBeta_ORB15 & 09:30 Sniper
    orb_mask = (
        (bars_all["prev_atr_pct"] >= MIN_ATR_PCT) &
        (bars_all["prev_ret_3d"] <= MAX_PRIOR_RET_3D) &
        (bars_all["bar_idx"].between(1, MAX_SIGNAL_BAR)) &
        (bars_all["Close"] > bars_all["open_bar_high"]) &
        (bars_all["close_prev1"] <= bars_all["open_bar_high"]) &
        (bars_all["Close"] > bars_all["vwap"]) &
        (bars_all["h15"] > MIN_H15_PCT) &
        (bars_all["h45_slope"] > 0) &
        (bars_all["cum_vol_pace"] >= MIN_VOL_PACE) &
        (bars_all["bar_pos"] >= MIN_CLOSE_POS) &
        (bars_all["gap_pct"].between(GAP_MIN_PCT, GAP_MAX_PCT)) &
        (bars_all["mkt_vwap_pct"] >= MIN_BREADTH_PCT)
    )
    orb_cands = bars_all.loc[orb_mask].sort_values(["date", "sym", "bar_idx"]).drop_duplicates(["date", "sym"], keep="first")
    orb15_items = _collect_items(
        orb_cands, orb_cands.groupby(["date", "bar_idx"]).size().to_dict(), lambda r: (r.date, r.bar_idx),
        "HIGHBETA_ORB15", "LONG",
        lambda r, rt: "HIGH CONVICTION" if ((float(r.mkt_vwap_pct) >= 65.0 and float(r.cum_vol_pace) >= 180.0) or rt in ("ABSORB", "COIL")) else "STANDARD",
        _row_radar_tier, 0.0,
    )

    sniper_mask = (
        (bars_all["bar_idx"] == 0) &
        (bars_all["prev_near_h20"] >= SNIPER_MIN_NEAR_H20) &
        (bars_all["prev_atr_pct"] >= MIN_ATR_PCT) &
        (bars_all["Close"] > bars_all["prev_High_15m"]) &
        (bars_all["bar_pos"] >= SNIPER_MIN_CLOSE_POS) &
        (bars_all["cum_vol_pace"] >= SNIPER_MIN_VOL_PACE) &
        (bars_all["gap_pct"].between(SNIPER_GAP_MIN, SNIPER_GAP_MAX)) &
        (bars_all["mkt_vwap_pct"] >= SNIPER_MIN_BREADTH)
    )
    sniper_cands = bars_all.loc[sniper_mask].sort_values(["date", "sym"])
    def _sniper_conv(r, _rt):
        if pd.notna(r.prev_abs_cnt_5d) and r.prev_abs_cnt_5d >= 1 and r.prev_above_ema20_50 == 1:
            return "ABSORB + SNIPER"
        if r.prev_tight_coil == 1 and (r.prev_nr4 == 1 or r.prev_vol_dry == 1) and r.prev_above_ema20_50 == 1:
            return "COIL + SNIPER"
        return "READY SNIPER"

    sniper_items = _collect_items(
        sniper_cands, sniper_cands.groupby("date").size().to_dict(), lambda r: r.date,
        "SNIPER_0930", "LONG", _sniper_conv, _row_radar_tier, 1.0,
    )

    # 2. Put (PE): Bear_ORB15 & 09:30 Bear Sniper
    bear_orb_mask = (
        (bars_all["prev_atr_pct"] >= MIN_ATR_PCT) &
        (bars_all["prev_ret_3d"] >= BEAR_MIN_PRIOR_RET_3D) &
        (bars_all["bar_idx"].between(1, MAX_SIGNAL_BAR)) &
        (bars_all["Close"] < bars_all["open_bar_low"]) &
        (bars_all["close_prev1"] >= bars_all["open_bar_low"]) &
        (bars_all["Close"] < bars_all["vwap"]) &
        (bars_all["h15"] < -MIN_H15_PCT) &
        (bars_all["h45_slope"] < 0) &
        (bars_all["cum_vol_pace"] >= MIN_VOL_PACE) &
        (bars_all["bar_pos"] <= BEAR_MAX_CLOSE_POS) &
        (bars_all["gap_pct"].between(BEAR_GAP_MIN_PCT, BEAR_GAP_MAX_PCT)) &
        (bars_all["mkt_vwap_pct"] <= BEAR_MAX_BREADTH_PCT)
    )
    bear_orb_cands = bars_all.loc[bear_orb_mask].sort_values(["date", "sym", "bar_idx"]).drop_duplicates(["date", "sym"], keep="first")
    bear_orb15_items = _collect_items(
        bear_orb_cands, bear_orb_cands.groupby(["date", "bar_idx"]).size().to_dict(), lambda r: (r.date, r.bar_idx),
        "BEAR_ORB15", "SHORT",
        lambda r, rt: "HIGH CONVICTION" if ((float(r.mkt_vwap_pct) <= 35.0 and float(r.cum_vol_pace) >= 180.0) or rt in ("DIST", "COIL_BEAR")) else "STANDARD",
        _row_bear_radar_tier, 0.0,
    )

    bear_sniper_mask = (
        (bars_all["bar_idx"] == 0) &
        (bars_all["prev_near_l20"] <= BEAR_SNIPER_MAX_NEAR_L20) &
        (bars_all["prev_atr_pct"] >= MIN_ATR_PCT) &
        (bars_all["Close"] < bars_all["prev_Low_15m"]) &
        (bars_all["bar_pos"] <= BEAR_SNIPER_MAX_CLOSE_POS) &
        (bars_all["cum_vol_pace"] >= SNIPER_MIN_VOL_PACE) &
        (bars_all["gap_pct"].between(BEAR_SNIPER_GAP_MIN, BEAR_SNIPER_GAP_MAX)) &
        (bars_all["mkt_vwap_pct"] <= BEAR_SNIPER_MAX_BREADTH)
    )
    bear_sniper_cands = bars_all.loc[bear_sniper_mask].sort_values(["date", "sym"])
    def _bear_sniper_conv(r, _rt):
        if pd.notna(r.prev_dist_cnt_5d) and r.prev_dist_cnt_5d >= 1 and r.prev_below_ema20_50 == 1:
            return "DIST + SNIPER"
        if r.prev_tight_coil == 1 and (r.prev_nr4 == 1 or r.prev_vol_dry == 1) and r.prev_below_ema20_50 == 1:
            return "COIL + SNIPER"
        return "READY SNIPER"

    bear_sniper_items = _collect_items(
        bear_sniper_cands, bear_sniper_cands.groupby("date").size().to_dict(), lambda r: r.date,
        "BEAR_SNIPER_0930", "SHORT", _bear_sniper_conv, _row_bear_radar_tier, 1.0,
    )

    # Walk-forward ML scoring separately for Calls vs Puts (opposite directional feature signs)
    call_items = orb15_items + sniper_items
    put_items = bear_orb15_items + bear_sniper_items
    model_meta = _score_tickets_walkforward(call_items)
    bear_model_meta = _score_tickets_walkforward(put_items)
    all_items = call_items + put_items

    # Persist scored outcomes & features into SQLite for closed-loop tracking
    if conn is not None and all_items:
        try:
            now_ts_str = now_ist.strftime("%Y-%m-%d %H:%M:%S")
            db_rows = []
            for it in all_items:
                t = it["ticket"]
                f = it["feat"]
                db_rows.append((
                    f"{t[0]}|{t[1]}|{t[2]}",
                    t[0], t[0][:10], t[1], t[2], t[5],
                    t[4], t[6], t[7], t[8], t[9], t[10],
                    t[11], t[12], t[13], t[14], t[15], t[16], t[17], t[18],
                    t[19], t[20], f["near_h20"], f["bar_pos"], f["h15"], f["h45_slope"],
                    it["radar_tier"], it["regime"], it["ml_score"], it["ml_reasons"], now_ts_str,
                ))
            db_manager.upsert_edge_outcomes(db_rows, conn=conn)
        except Exception as db_err:
            print(f"Warning persisting edge_outcomes: {db_err}")

    orb15_tickets = [it["ticket"] for it in orb15_items]
    sniper_tickets = [it["ticket"] for it in sniper_items]
    bear_orb15_tickets = [it["ticket"] for it in bear_orb15_items]
    bear_sniper_tickets = [it["ticket"] for it in bear_sniper_items]

    tier_rank = {"ABSORB": 0, "COIL": 1, "READY": 2}
    bear_tier_rank = {"DIST": 0, "COIL_BEAR": 1, "READY_BEAR": 2}
    radar_rows.sort(key=lambda r: (tier_rank.get(r[2], 9), -r[6], -r[7], -r[5]))
    bear_radar_rows.sort(key=lambda r: (bear_tier_rank.get(r[2], 9), -r[6], -r[7], r[5]))
    orb15_tickets.sort(key=lambda r: r[0], reverse=True)
    sniper_tickets.sort(key=lambda r: r[0], reverse=True)
    bear_orb15_tickets.sort(key=lambda r: r[0], reverse=True)
    bear_sniper_tickets.sort(key=lambda r: r[0], reverse=True)

    gold_payload = _build_gold_brief(
        today_str, now_hhmm,
        orb15_tickets, sniper_tickets, bear_orb15_tickets, bear_sniper_tickets,
        radar_rows, bear_radar_rows, bars_all, latest_snaps, regime_info
    )

    return {
        "orb15_tickets": orb15_tickets,
        "sniper_tickets": sniper_tickets,
        "bear_orb15_tickets": bear_orb15_tickets,
        "bear_sniper_tickets": bear_sniper_tickets,
        "radar_rows": radar_rows,
        "bear_radar_rows": bear_radar_rows,
        "radar_asof": radar_asof,
        "regime_info": regime_info,
        "model_meta": model_meta,
        "bear_model_meta": bear_model_meta,
        "gold_payload": gold_payload,
    }


def compute_final_edge_tickets(watchlist, conn, force_refresh: bool = False):
    return compute_dashboard_edge_payload(watchlist, conn, force_refresh=force_refresh)["orb15_tickets"]
