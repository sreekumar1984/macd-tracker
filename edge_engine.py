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

CACHE_PATH = "/Users/sree/macd_momentum_tracker/db/edge_yf_cache.pkl"
COST_PCT = 0.06
SL_PCT = 1.5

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

EXCLUDED_INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}


def _tv_to_yf(sym: str) -> str:
    clean = sym[4:] if sym.startswith("NSE:") else sym
    return f"{clean.replace('_', '-')}.NS"


def _clean_sym(sym: str) -> str:
    return sym[4:] if sym.startswith("NSE:") else sym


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
    if not force_refresh and cached is not None and cache_age_sec < ttl:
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


def _simulate_ticket(row, setup_code, conviction, d, day_slices, oi_pcr_map, latest_live, today_str, now_hhmm, now_min):
    """Shared bar-by-bar intraday simulator for both HighBeta_ORB15 and 09:30 Sniper."""
    dt = row.date
    sym = row.sym
    b_idx = int(row.bar_idx)
    sig_hhmm = row.hhmm

    ent_idx = b_idx + 1
    if ent_idx < len(d["Open"]):
        entry_px = float(d["Open"][ent_idx])
        entry_hhmm = str(d["hhmm"][ent_idx])
    elif dt == today_str:
        # Live market right after candle close before Yahoo spawns next partial bar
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
    if pcr is not None and pcr < PCR_REJECT_FLOOR:
        return None

    sl_px = entry_px * (1.0 - SL_PCT / 100.0)
    mfe = 0.0
    mae = 0.0
    status = None
    exit_px = float(d["Close"][-1])
    status_time = str(d["hhmm"][-1])

    for j in range(ent_idx, len(d["Open"])):
        hi = float(d["High"][j])
        lo = float(d["Low"][j])
        op = float(d["Open"][j])
        mfe = max(mfe, (hi - entry_px) / entry_px * 100.0)
        mae = min(mae, (lo - entry_px) / entry_px * 100.0)
        if lo <= sl_px:
            exit_px = op if op < sl_px else sl_px
            status = "SL_HIT"
            status_time = str(d["hhmm"][j])
            break

    if status is None:
        is_session_open = (dt == today_str and now_hhmm < "15:20" and str(d["hhmm"][-1]) < "15:15")
        live_tick = latest_live.get((dt, sym))
        if live_tick and live_tick[1] and live_tick[1] > 0 and live_tick[0] >= str(d["hhmm"][-1]):
            live_px = float(live_tick[1])
            live_ret = (live_px - entry_px) / entry_px * 100.0
            mfe = max(mfe, live_ret)
            mae = min(mae, live_ret)
            if live_px <= sl_px:
                exit_px = sl_px
                status = "SL_HIT"
                status_time = live_tick[0]
            else:
                exit_px = live_px
                status = "ACTIVE" if is_session_open else "EOD"
                status_time = live_tick[0]
        else:
            status = "ACTIVE" if is_session_open else "EOD"

    raw_ret = (exit_px - entry_px) / entry_px * 100.0
    net_ret = raw_ret - COST_PCT

    return [
        f"{dt} {entry_hhmm}:00",
        sym,
        setup_code,
        "BUY",
        round(entry_px, 2),
        conviction,
        SL_PCT,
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
    }
    """
    empty_payload = {"orb15_tickets": [], "sniper_tickets": [], "radar_rows": [], "radar_asof": ""}
    df15_all, df1d_all = load_or_refresh_yf_cache(watchlist, force_refresh=force_refresh)
    if df15_all is None or df1d_all is None:
        return empty_payload

    oi_pcr_map, latest_live, latest_oi_any = _load_db_oi_pcr_and_live(conn)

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
        d1d["near_h20"] = (d1d["Close"] / d1d["high20"].replace(0, np.nan)) * 100.0
        d1d["max_vr_5d"] = d1d["vr"].rolling(5).max()
        d1d["abs_day"] = (d1d["vr"] >= 180.0) & (d1d["ret_d"].abs() <= 2.2) & (d1d["ret_d"] >= -0.5)
        d1d["abs_cnt_5d"] = d1d["abs_day"].rolling(5).sum()
        d1d["vol_dry"] = (d1d["vr"] <= 95.0).astype(int)
        d1d["nr4"] = (rng == rng.rolling(4).min()).astype(int)
        d1d["rng_3d_pct"] = (d1d["High"].rolling(3).max() - d1d["Low"].rolling(3).min()) / d1d["Close"].replace(0, np.nan) * 100.0
        d1d["tight_coil"] = (d1d["rng_3d_pct"] < d1d["atr_pct"] * 1.6).astype(int)
        d1d["above_ema20_50"] = ((d1d["Close"] > d1d["ema20"]) & (d1d["Close"] > d1d["ema50"])).astype(int)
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
            l_abs = float(lr["abs_cnt_5d"]) if pd.notna(lr["abs_cnt_5d"]) else 0.0
            l_maxvr = float(lr["max_vr_5d"]) if pd.notna(lr["max_vr_5d"]) else 0.0
            l_vr = float(lr["vr"]) if pd.notna(lr["vr"]) else 0.0
            l_nr4 = int(lr["nr4"]) if pd.notna(lr["nr4"]) else 0
            l_coil = int(lr["tight_coil"]) if pd.notna(lr["tight_coil"]) else 0
            l_dry = int(lr["vol_dry"]) if pd.notna(lr["vol_dry"]) else 0
            l_abv = int(lr["above_ema20_50"]) if pd.notna(lr["above_ema20_50"]) else 0
            l_ret3 = float(lr["ret_3d"]) if pd.notna(lr["ret_3d"]) else 0.0

            # Unadjusted last completed high from d15 for exact price trigger parity
            comp_15 = d15[d15["date"] <= asof_dt]
            trig_high = float(comp_15[comp_15["date"] == asof_dt]["High"].max()) if not comp_15.empty and asof_dt in set(comp_15["date"]) else float(lr["High"])
            close_px = float(comp_15[comp_15["date"] == asof_dt]["Close"].iloc[-1]) if not comp_15.empty and asof_dt in set(comp_15["date"]) else float(lr["Close"])

            tier = None
            if l_abs >= 1 and l_near >= 96.5 and l_abv == 1 and l_atr >= 2.5:
                tier = "ABSORB"
            elif l_coil == 1 and l_near >= 96.0 and l_abv == 1 and l_atr >= 2.75 and (l_nr4 == 1 or l_dry == 1):
                tier = "COIL"
            elif l_near >= SNIPER_MIN_NEAR_H20 and l_atr >= MIN_ATR_PCT and l_abv == 1:
                tier = "READY"

            if tier is not None:
                db_oi, db_pcr, _ = latest_oi_any.get(sym, (None, None, None))
                radar_rows.append([
                    asof_dt,
                    sym,
                    tier,
                    round(close_px, 2),
                    round(trig_high, 2),
                    round(l_near, 2),
                    int(l_abs),
                    round(l_maxvr, 0),
                    round(l_vr, 0),
                    round(l_atr, 2),
                    l_nr4,
                    l_coil,
                    round(l_ret3, 2),
                    round(float(db_oi), 2) if db_oi is not None else None,
                    round(float(db_pcr), 2) if db_pcr is not None else None,
                ])

        # Shift daily context strictly by 1 day for bar-level causal backtest/live evaluation
        prev_df = pd.DataFrame({"d_str": d1d["d_str"]})
        for col in ["atr_pct", "near_h20", "abs_cnt_5d", "vol_dry", "nr4", "tight_coil", "above_ema20_50", "ret_3d"]:
            prev_df[f"prev_{col}"] = d1d[col].shift(1)
        prev_df = prev_df.set_index("d_str")
        d15 = d15.join(prev_df, on="date")

        eod15 = d15.groupby("date")["Close"].last()
        hi15_d = d15.groupby("date")["High"].max()
        d15["prev_Close"] = d15["date"].map(eod15.shift(1).to_dict())
        d15["prev_High_15m"] = d15["date"].map(hi15_d.shift(1).to_dict())

        # Intraday causal indicators
        d15["h15"] = _macd_hist_pct(d15["Close"])
        d15["h45"] = _compute_45m_causal_hist_pct(d15)
        d15["h45_slope"] = d15["h45"] - d15["h45"].shift(1)

        tp = (d15["High"] + d15["Low"] + d15["Close"]) / 3.0
        d15["cum_pv"] = (tp * d15["Volume"]).groupby(d15["date"]).cumsum()
        d15["cum_vol"] = d15["Volume"].groupby(d15["date"]).cumsum()
        d15["vwap"] = d15["cum_pv"] / d15["cum_vol"].replace(0, np.nan)
        d15["vwap_dist"] = ((d15["Close"] - d15["vwap"]) / d15["vwap"].replace(0, np.nan)) * 100.0

        d15["tod_cumvol_med15"] = d15.groupby("hhmm")["cum_vol"].transform(
            lambda s: s.shift(1).rolling(15, min_periods=5).median()
        )
        d15["cum_vol_pace"] = (d15["cum_vol"] / d15["tod_cumvol_med15"].replace(0, np.nan)) * 100.0

        d15["day_open"] = d15.groupby("date")["Open"].transform("first")
        d15["open_bar_high"] = d15.groupby("date")["High"].transform("first")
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
            "open_bar_high", "prev_High_15m", "vwap", "vwap_dist", "h15", "h45_slope",
            "cum_vol_pace", "prev_atr_pct", "gap_pct", "bar_pos",
            "prev_near_h20", "prev_abs_cnt_5d", "prev_vol_dry", "prev_nr4",
            "prev_tight_coil", "prev_above_ema20_50", "prev_ret_3d"
        ]])

    if not per_sym_bars:
        return empty_payload

    bars_all = pd.concat(per_sym_bars, ignore_index=True)

    mkt = bars_all.groupby(["date", "hhmm"])["vwap_dist"].agg(
        lambda s: (s > 0).mean() * 100.0
    ).rename("mkt_vwap_pct").reset_index()
    bars_all = bars_all.merge(mkt, on=["date", "hhmm"], how="left")

    # 1. HighBeta_ORB15 signals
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

    orb15_tickets = []
    for row in orb_cands.itertuples(index=False):
        d = day_slices.get((row.date, row.sym))
        if d is None:
            continue
        conv = "HIGH CONVICTION" if (float(row.mkt_vwap_pct) >= 65.0 and float(row.cum_vol_pace) >= 180.0) else "STANDARD"
        t = _simulate_ticket(row, "HIGHBETA_ORB15", conv, d, day_slices, oi_pcr_map, latest_live, today_str, now_hhmm, now_min)
        if t is not None:
            orb15_tickets.append(t)

    # 2. 09:30 Opening Sniper signals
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

    sniper_tickets = []
    for row in sniper_cands.itertuples(index=False):
        d = day_slices.get((row.date, row.sym))
        if d is None:
            continue
        is_abs = pd.notna(row.prev_abs_cnt_5d) and row.prev_abs_cnt_5d >= 1 and row.prev_above_ema20_50 == 1
        is_coil = row.prev_tight_coil == 1 and (row.prev_nr4 == 1 or row.prev_vol_dry == 1) and row.prev_above_ema20_50 == 1
        conv = "ABSORB + SNIPER" if is_abs else ("COIL + SNIPER" if is_coil else "READY SNIPER")
        t = _simulate_ticket(row, "SNIPER_0930", conv, d, day_slices, oi_pcr_map, latest_live, today_str, now_hhmm, now_min)
        if t is not None:
            sniper_tickets.append(t)

    tier_rank = {"ABSORB": 0, "COIL": 1, "READY": 2}
    radar_rows.sort(key=lambda r: (tier_rank.get(r[2], 9), -r[6], -r[7], -r[5]))
    orb15_tickets.sort(key=lambda r: r[0], reverse=True)
    sniper_tickets.sort(key=lambda r: r[0], reverse=True)

    return {
        "orb15_tickets": orb15_tickets,
        "sniper_tickets": sniper_tickets,
        "radar_rows": radar_rows,
        "radar_asof": radar_asof,
    }


def compute_final_edge_tickets(watchlist, conn, force_refresh: bool = False):
    return compute_dashboard_edge_payload(watchlist, conn, force_refresh=force_refresh)["orb15_tickets"]
