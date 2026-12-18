import asyncio
import json
import os
import sys
import time
import threading
import logging
import socket
import subprocess
from datetime import datetime, time as datetime_time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import requests
import yfinance as yf
import pandas as pd

# Set global default socket timeout to prevent any HTTP/API connection from hanging indefinitely
socket.setdefaulttimeout(30)


# Import local modules
import db_manager
import watchlist_manager
import analyzer
import bhavcopy_scraper
import edge_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
LAST_EOD_RUN_DATE = None
LAST_PREMARKET_RADAR_DATE = None
LAST_CANDLE_REFRESH_SLOT = None
SENT_SNIPER_KEYS = set()
WATCHLIST = []
DB_WRITE_LOCK = threading.Lock()
DATA_UPDATED_EVENT = threading.Event()

# Setup logging to both file and stdout
LOG_FILE_PATH = os.path.join(BASE_DIR, "tracker.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE_PATH),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("tracker")

def update_logging_level():
    config = load_config()
    if config.get("logging_enabled", True):
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARNING)

def log_memory_usage():
    try:
        import resource
        import platform
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On macOS, ru_maxrss is in bytes. On Linux, it is in kilobytes.
        if platform.system() == 'Darwin':
            usage_mb = usage / (1024 * 1024)
        else:
            usage_mb = usage / 1024
        logger.info(f"💾 Current process RAM usage: {usage_mb:.2f} MB")
    except Exception as e:
        pass

# Global status for tracking force fetch progress
FETCH_STATUS = {
    "running": False,
    "progress": 0,
    "total": 0,
    "current_symbol": "",
    "message": "Idle",
    "error": None
}

# Global cache for latest OI data
LATEST_OI_CACHE = {}
LAST_OI_FETCH_DATE = None

def refresh_oi_cache():
    global LATEST_OI_CACHE, LAST_OI_FETCH_DATE
    print("  📡 Fetching latest F&O Bhavcopy for OI details...")
    try:
        date_str, metrics = bhavcopy_scraper.get_latest_oi_data()
        if date_str and metrics:
            LATEST_OI_CACHE = metrics
            LAST_OI_FETCH_DATE = date_str
            print(f"  ✅ OI Cache refreshed successfully for trading date: {date_str}. Loaded {len(metrics)} symbols.")
            return True
        else:
            print("  ⚠️ Could not fetch latest OI details. Retrying on next poll.")
            return False
    except Exception as e:
        print(f"  ⚠️ Error refreshing OI cache: {e}")
        return False

def is_market_hours():
    now = datetime.now()
    # 5 = Saturday, 6 = Sunday
    if now.weekday() >= 5:
        return False
    
    current_time = now.time()
    # Market open at 9:15 AM and close at 3:30 PM (15:30)
    return datetime_time(9, 15) <= current_time <= datetime_time(15, 30)

def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading config.json: {e}")
    return {"poll_interval_minutes": 2.0, "database_path": "db/macd_history.db", "momentum_threshold": 5.0, "min_macd_increase_alert": 0.2}

class TrackerWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ('/', '/dashboard', '/alerts_dashboard.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.send_cors_headers()
            self.end_headers()
            dashboard_file = os.path.join(BASE_DIR, "alerts_dashboard.html")
            if os.path.exists(dashboard_file):
                with open(dashboard_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.wfile.write(b"<h1>Dashboard is generating. Please refresh in 5 seconds...</h1>")
        elif parsed.path == '/config':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_cors_headers()
            self.end_headers()
            with open(CONFIG_PATH, "rb") as f:
                self.wfile.write(f.read())
        elif parsed.path == '/api/notifications':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            self.send_cors_headers()
            self.end_headers()
            notif_file = os.path.join(BASE_DIR, "notifications_log.json")
            if os.path.exists(notif_file):
                with open(notif_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.wfile.write(b"[]")
        elif parsed.path == '/api/index-range':
            try:
                import yfinance as yf
                import pandas as pd
                results = {}
                for sym, ticker in [("NIFTY", "^NSEI"), ("BANKNIFTY", "^NSEBANK")]:
                    df1d = yf.download(ticker, period="30d", interval="1d", progress=False)
                    df15 = yf.download(ticker, period="5d", interval="15m", progress=False)
                    if isinstance(df1d.columns, pd.MultiIndex):
                        df1d.columns = df1d.columns.get_level_values(0)
                    if isinstance(df15.columns, pd.MultiIndex):
                        df15.columns = df15.columns.get_level_values(0)
                    tr = pd.concat([
                        df1d["High"] - df1d["Low"],
                        (df1d["High"] - df1d["Close"].shift(1)).abs(),
                        (df1d["Low"] - df1d["Close"].shift(1)).abs(),
                    ], axis=1).max(axis=1)
                    atr14 = float(tr.rolling(14).mean().iloc[-1])
                    last = df1d.iloc[-1]
                    spot = float(df15["Close"].iloc[-1]) if not df15.empty else float(last["Close"])
                    day_low = float(last["Low"])
                    day_high = float(last["High"])

                    # Simple live strategy & recommendation
                    ema12 = df15["Close"].ewm(span=12, adjust=False).mean()
                    ema26 = df15["Close"].ewm(span=26, adjust=False).mean()
                    macd_h = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
                    h_now = float(macd_h.iloc[-1]) if len(macd_h) else 0.0
                    h_prev = float(macd_h.iloc[-2]) if len(macd_h) > 1 else 0.0

                    # Check S5_INSIDEDAY_BLEED_PE (NIFTY) and MR3_0915_PANIC_BOUNCE_CE (both)
                    prev_inside = False
                    if len(df1d) >= 3:
                        p1, p2 = df1d.iloc[-2], df1d.iloc[-3]
                        prev_inside = (float(p1["High"]) < float(p2["High"])) and (float(p1["Low"]) > float(p2["Low"]))
                    prev_close = float(df1d["Close"].iloc[-2]) if len(df1d) >= 2 else spot
                    day_open = float(last["Open"])
                    gap_pct = (day_open / prev_close - 1.0) * 100.0 if prev_close else 0.0
                    bar_ret = ((spot / float(df15["Open"].iloc[-1])) - 1.0) * 100.0 if not df15.empty else 0.0

                    if gap_pct <= -0.5 and bar_ret > 0.1:
                        strat = "MR3_0915_PANIC_BOUNCE_CE"
                        rec = "BUY CE (LONG)"
                        sl = round(spot * 0.995, 2)
                        t1 = round(spot * 1.0075, 2)
                        t2 = round(spot * 1.010, 2)
                    elif sym == "NIFTY" and prev_inside:
                        strat = "S5_INSIDEDAY_BLEED_PE"
                        rec = "BUY PE (SHORT)"
                        sl = round(spot * 1.005, 2)
                        t1 = round(spot * 0.9925, 2)
                        t2 = round(spot * 0.990, 2)
                    elif h_now > 0 and h_now > h_prev:
                        strat = "ORB15_LONG" if sym == "NIFTY" else "ORB15_LONG / GOLDEN_RSI"
                        rec = "BUY CE (LONG)"
                        sl = round(spot * 0.995, 2)
                        t1 = round(spot * 1.0075, 2)
                        t2 = round(spot * 1.010, 2)
                    elif h_now < 0 and h_now < h_prev:
                        strat = "ORB15_SHORT"
                        rec = "BUY PE (SHORT)"
                        sl = round(spot * 1.005, 2)
                        t1 = round(spot * 0.9925, 2)
                        t2 = round(spot * 0.990, 2)
                    else:
                        strat = "RANGE_WATCH"
                        rec = "WAIT / NEUTRAL"
                        sl = round(spot - 0.5 * atr14, 2)
                        t1 = round(spot + 0.5 * atr14, 2)
                        t2 = round(spot + 0.7 * atr14, 2)

                    results[sym] = {
                        "spot": round(spot, 2),
                        "atr14": round(atr14, 2),
                        "start": round(spot - 0.7 * atr14, 2),
                        "end": round(spot + 0.7 * atr14, 2),
                        "intraday_low": round(day_low, 2),
                        "intraday_high": round(day_high, 2),
                        "strategy": strat,
                        "recommendation": rec,
                        "entry": round(spot, 2),
                        "sl": sl,
                        "t1": t1,
                        "t2": t2,
                        "as_of": str(df1d.index[-1].strftime("%Y-%m-%d")),
                    }
                payload = json.dumps({"ok": True, "data": results}).encode()
            except Exception as e:
                payload = json.dumps({"ok": False, "error": str(e)}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == '/force_fetch_status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps(FETCH_STATUS).encode('utf-8'))
        elif parsed.path == '/api/dashboard_components':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_cors_headers()
            self.end_headers()
            components_file = os.path.join(BASE_DIR, "dashboard_components.json")
            if os.path.exists(components_file):
                with open(components_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.wfile.write(json.dumps({}).encode('utf-8'))
        elif parsed.path == '/api/options-oi':
            try:
                resp = requests.get('http://localhost:8000/api/options-oi', timeout=5)
                self.send_response(resp.status_code)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(resp.content)
            except Exception as e:
                self.send_response(502)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(b"Page not found")

    def do_POST(self):
        global WATCHLIST
        parsed = urlparse(self.path)
        if parsed.path == '/api/regenerate':
            def run_regen():
                try:
                    poll_and_save(WATCHLIST, force=True)
                    analyzer.generate_dashboard(WATCHLIST)
                except Exception as err:
                    print(f"  ❌ Regenerate & Scan error: {err}")
            threading.Thread(target=run_regen, daemon=True).start()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"status": "started"}).encode('utf-8'))
            return
        if parsed.path == '/config':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            try:
                new_config = json.loads(post_data.decode('utf-8'))
                old_config = {}
                if os.path.exists(CONFIG_PATH):
                    with open(CONFIG_PATH, "r") as f:
                        old_config = json.load(f)
                was_active = old_config.get("tracking_active", True)
                is_active = new_config.get("tracking_active", True)
                
                old_config.update(new_config)
                with open(CONFIG_PATH, "w") as f:
                    json.dump(old_config, f, indent=2)
                
                update_logging_level()
                    
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "saved"}).encode('utf-8'))
                print("  ⚙️ Config dynamically updated from dashboard Web UI.")
                
                # If tracking was off and is now turned on, trigger an immediate background poll
                if is_active and not was_active:
                    print("⚡ Tracking activated. Triggering immediate poll in the background...")
                    def run_immediate_poll():
                        try:
                            poll_and_save(WATCHLIST)
                        except Exception as poll_err:
                            print(f"Error in immediate background poll: {poll_err}")
                    threading.Thread(target=run_immediate_poll, daemon=True).start()
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        elif parsed.path == '/force_fetch':
            if FETCH_STATUS["running"]:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Force fetch already in progress"}).encode('utf-8'))
                return
                
            try:
                if not WATCHLIST:
                    from watchlist_manager import WATCHLIST_PATH
                    if os.path.exists(WATCHLIST_PATH):
                        with open(WATCHLIST_PATH, "r") as f:
                            WATCHLIST = filter_watchlist(json.load(f))
                    else:
                        WATCHLIST = filter_watchlist(watchlist_manager.fetch_and_initialize_fo_list())
                
                print("⚡ [Web Request] Force fetch triggered via Web Dashboard. Starting background thread...")
                
                def run_force_fetch_async():
                    global FETCH_STATUS
                    try:
                        poll_and_save(WATCHLIST, force=True)
                    except Exception as e:
                        FETCH_STATUS["running"] = False
                        FETCH_STATUS["error"] = str(e)
                        FETCH_STATUS["message"] = f"Error during force fetch: {e}"
                        print(f"❌ Error during force fetch background thread: {e}")
                
                threading.Thread(target=run_force_fetch_async, daemon=True).start()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "started", "message": "Force fetch started in background"}).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        elif parsed.path == '/force_retro':
            try:
                if not WATCHLIST:
                    from watchlist_manager import WATCHLIST_PATH
                    if os.path.exists(WATCHLIST_PATH):
                        with open(WATCHLIST_PATH, "r") as f:
                            WATCHLIST = filter_watchlist(json.load(f))
                    else:
                        WATCHLIST = filter_watchlist(watchlist_manager.fetch_and_initialize_fo_list())
                
                logger.info("⚡ [Web Request] Force EOD Retrospective triggered via Web Dashboard. Starting background thread...")
                
                def run_force_retro_async():
                    try:
                        with DB_WRITE_LOCK:
                            analyzer.run_eod_retrospective(force=True)
                        DATA_UPDATED_EVENT.set()
                        logger.info("  ✅ Manual EOD Retrospective completed.")
                    except Exception as e:
                        logger.error(f"❌ Error during manual retrospective background thread: {e}")
                
                threading.Thread(target=run_force_retro_async, daemon=True).start()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "started", "message": "Manual retrospective run started in background"}).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        elif parsed.path == '/clear_logs':
            try:
                if os.path.exists(LOG_FILE_PATH):
                    with open(LOG_FILE_PATH, "w") as f:
                        f.write("")
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"status": "cleared"}).encode('utf-8'))
                print("  📝 System log file cleared via dashboard UI request.")
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.send_cors_headers()
            self.end_headers()

def run_web_server():
    server_address = ('', 8080)
    try:
        httpd = ThreadingHTTPServer(server_address, TrackerWebHandler)
        print("🚀 Dashboard Web Server running on http://localhost:8080/")
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping F&O MACD Momentum Tracker...")
        sys.exit(0)
    except Exception as e:
        print(f"  ⚠️ Error starting web server: {e}")

def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def query_tradingview_batch(symbols):
    url = "https://scanner.tradingview.com/india/scan"
    payload = {
        "symbols": {
            "tickers": symbols
        },
        "columns": [
            "close",
            "change",
            "MACD.macd|15",
            "MACD.signal|15",
            "RSI|15",
            "volume",
            "average_volume",
            "RSI|30",
            "RSI|60",
            "MACD.macd",
            "MACD.signal",
            "RSI"
        ]
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=15)
        if response.status_code == 200:
            return response.json().get("data", [])
        else:
            print(f"  ⚠️ TradingView API returned status code {response.status_code}: {response.text[:200]}")
            return []
    except Exception as e:
        print(f"  ⚠️ Exception querying TradingView batch: {e}")
        return []

def filter_watchlist(watchlist):
    excluded_keywords = ["FINNIFTY", "NIFTYNXT50", "FIN-SERVICE", "FIN_SERVICE"]
    return [sym for sym in watchlist if not any(ex in sym for ex in excluded_keywords)]

def tv_to_yf_symbol(symbol):
    if symbol.startswith("NSE:"):
        clean = symbol[4:]
    else:
        clean = symbol
    if clean == "NIFTY":
        return "^NSEI"
    elif clean == "BANKNIFTY":
        return "^NSEBANK"
    elif clean == "MIDCPNIFTY":
        return "^NSEMDCP50"
    
    clean_yf = clean.replace("_", "-")
    return f"{clean_yf}.NS"

def calculate_45m_macd_batch(watchlist):
    logger.info("Fetching 45-minute MACD from yfinance...")
    watchlist = filter_watchlist(watchlist)
    yf_symbols = [tv_to_yf_symbol(sym) for sym in watchlist]
    yf_to_tv = {tv_to_yf_symbol(sym): sym for sym in watchlist}
    
    results = {}
    ratios_results = {}
    import gc
    
    # Chunk the download into batches of 40 to avoid massive RAM spikes and OOM killer on 1GB instances
    chunk_size = 40
    for i in range(0, len(yf_symbols), chunk_size):
        chunk_yf_symbols = yf_symbols[i:i + chunk_size]
        logger.info(f"Downloading yfinance batch {i // chunk_size + 1}/{(len(yf_symbols) - 1) // chunk_size + 1} ({len(chunk_yf_symbols)} symbols)...")
        try:
            # Using 10 threads instead of 30 to limit CPU credit exhaustion and setting timeout to prevent hanging
            df = yf.download(chunk_yf_symbols, period="10d", interval="15m", group_by="ticker", threads=10, progress=False, timeout=30)
            
            for yf_sym in chunk_yf_symbols:
                try:
                    # Check if symbol has data in df
                    if isinstance(df.columns, pd.MultiIndex):
                        if yf_sym not in df.columns.levels[0]:
                            continue
                        sym_df = df[yf_sym]
                    else:
                        if len(chunk_yf_symbols) == 1:
                            sym_df = df
                        else:
                            if yf_sym not in df.columns:
                                continue
                            sym_df = df[yf_sym]
                            
                    if sym_df.empty or 'Close' not in sym_df.columns:
                        continue
                        
                    # Extract only the Close price series to minimize memory during resample
                    close_series = sym_df['Close'].dropna()
                    if len(close_series) < 26:
                        continue
                        
                    # Resample Close only to 45m
                    resampled_close = close_series.resample('45min', origin='start_day').last().dropna()
                    
                    if len(resampled_close) < 26:
                        continue
                        
                    exp1 = resampled_close.ewm(span=12, adjust=False).mean()
                    exp2 = resampled_close.ewm(span=26, adjust=False).mean()
                    macd = exp1 - exp2
                    sig = macd.ewm(span=9, adjust=False).mean()
                    hist = macd - sig
                    
                    # Calculate 15m volume ratio
                    ratio_15m = None
                    if 'Volume' in sym_df.columns:
                        vol_15m_series = sym_df['Volume'].dropna()
                        if len(vol_15m_series) > 0:
                            latest_15m_vol = float(vol_15m_series.iloc[-1])
                            avg_15m_vol = float(vol_15m_series.mean())
                            if avg_15m_vol > 0:
                                ratio_15m = (latest_15m_vol / avg_15m_vol) * 100

                    # Calculate 45m volume ratio
                    ratio_45m = None
                    if 'Volume' in sym_df.columns:
                        vol_series = sym_df['Volume'].dropna()
                        if len(vol_series) > 0:
                            resampled_vol = vol_series.resample('45min', origin='start_day').sum().dropna()
                            if len(resampled_vol) > 0:
                                latest_45m_vol = float(resampled_vol.iloc[-1])
                                avg_45m_vol = float(resampled_vol.mean())
                                if avg_45m_vol > 0:
                                    ratio_45m = (latest_45m_vol / avg_45m_vol) * 100
                                    
                    results[yf_to_tv[yf_sym]] = (float(macd.iloc[-1]), float(sig.iloc[-1]), float(hist.iloc[-1]))
                    ratios_results[yf_to_tv[yf_sym]] = (ratio_15m, ratio_45m)
                except Exception as e:
                    # Ignore individual stock errors
                    pass
            
            # Explicitly free memory for this chunk
            del df
            gc.collect()
            log_memory_usage()
        except Exception as e:
            logger.error(f"Error in yfinance batch: {e}")
            
    # Write to vol_ratios.json
    vol_ratios_path = os.path.join(BASE_DIR, "vol_ratios.json")
    try:
        existing_ratios = {}
        if os.path.exists(vol_ratios_path):
            with open(vol_ratios_path, "r") as f_r:
                existing_ratios = json.load(f_r)
        
        for tv_sym, (r15, r45) in ratios_results.items():
            existing_ratios[tv_sym] = {
                "ratio_15m": r15,
                "ratio_45m": r45,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        with open(vol_ratios_path, "w") as f_w:
            json.dump(existing_ratios, f_w, indent=2)
    except Exception as e_json:
        logger.error(f"Error saving vol_ratios.json: {e_json}")
            
    return results

def _fetch_quantsapp_live_map() -> dict:
    """Fetch live F&O price/change snapshot from local Quantsapp service (port 8000)."""
    try:
        resp = requests.get("http://localhost:8000/api/futures-prices", timeout=2)
        if resp.status_code == 200:
            payload = resp.json()
            rows = payload.get("data", [])
            if rows:
                return {
                    f"NSE:{row['symbol']}": row
                    for row in rows
                    if row.get("symbol") and row.get("price") is not None
                }
    except Exception:
        pass
    return {}


def poll_and_save(watchlist, force=False):
    with DB_WRITE_LOCK:
        return _poll_and_save_impl(watchlist, force)

def _poll_and_save_impl(watchlist, force=False):
    global LAST_EOD_RUN_DATE, LATEST_OI_CACHE, LAST_OI_FETCH_DATE, FETCH_STATUS
    watchlist = filter_watchlist(watchlist)
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Initialize status
    FETCH_STATUS = {
        "running": True,
        "progress": 0,
        "total": len(watchlist),
        "current_symbol": "Initializing",
        "message": "Starting fetch...",
        "error": None
    }
    
    # Check if EOD Bhavcopy is ready (usually uploaded by 6:00 PM IST)
    now = datetime.now()
    current_date_str = now.strftime("%Y-%m-%d")
    if now.hour >= 18 and now.weekday() < 5 and LAST_OI_FETCH_DATE != current_date_str:
        FETCH_STATUS["message"] = "Refreshing EOD OI Cache from Bhavcopy..."
        refresh_oi_cache()
    
    # Check if we should run today's EOD retrospective (in case it hasn't run yet after 3:30 PM)
    now = datetime.now()
    current_date_str = now.strftime("%Y-%m-%d")
    if now.hour > 15 or (now.hour == 15 and now.minute >= 30):
        if LAST_EOD_RUN_DATE != current_date_str:
            config = load_config()
            if config.get("enable_eod_retrospective", True):
                print(f"  🔍 EOD Market Closed. Running EOD Retrospective for {current_date_str}...")
                FETCH_STATUS["message"] = "Running EOD Retrospective..."
                try:
                    analyzer.run_eod_retrospective(current_date_str)
                    LAST_EOD_RUN_DATE = current_date_str
                    # Re-generate the dashboard so EOD stats show up
                    analyzer.generate_dashboard(watchlist)
                except Exception as e:
                    print(f"  ⚠️ Error running EOD Retrospective: {e}")
            else:
                print("  💤 EOD Market Closed, but EOD Retrospective is disabled in config. Skipping retrospective run.")
        
    if force:
        print(f"\n⚡ [Force Fetch Started] {timestamp_str} - Querying {len(watchlist)} F&O symbols (Bypassing market hours)...")
    else:
        print(f"\n⚡ [Poll Started] {timestamp_str} - Querying {len(watchlist)} F&O symbols...")
    
    batches = list(chunk_list(watchlist, 50))
    all_data = []
    
    for idx, batch in enumerate(batches):
        print(f"  📡 Querying batch {idx+1}/{len(batches)} ({len(batch)} symbols)...")
        FETCH_STATUS["message"] = f"Querying TradingView data (Batch {idx+1}/{len(batches)})..."
        FETCH_STATUS["current_symbol"] = batch[0] if batch else ""
        
        batch_results = query_tradingview_batch(batch)
        all_data.extend(batch_results)
        
        FETCH_STATUS["progress"] = len(all_data)
        time.sleep(0.5)
        
    print(f"  ✅ Retrieved data for {len(all_data)} symbols.")
    
    # Calculate 45m MACD values via yfinance
    FETCH_STATUS["message"] = "Calculating 45-minute MACD from yfinance (takes a moment)..."
    FETCH_STATUS["current_symbol"] = "yfinance download"
    macd_45_data = calculate_45m_macd_batch(watchlist)
    
    quantsapp_map = _fetch_quantsapp_live_map()
    records_to_insert = []
    FETCH_STATUS["message"] = "Processing retrieved data..."
    for item in all_data:
        symbol = item.get("s")
        d_vals = item.get("d", [])
        if len(d_vals) >= 12:
            q_row = quantsapp_map.get(symbol)
            close_price = q_row["price"] if q_row and q_row.get("price") is not None else d_vals[0]
            day_change = q_row["change_pct"] if q_row and q_row.get("change_pct") is not None else d_vals[1]
            macd_line = d_vals[2]
            signal_line = d_vals[3]
            rsi = d_vals[4]
            volume = d_vals[5]
            average_volume = d_vals[6]
            rsi_30 = d_vals[7]
            rsi_60 = d_vals[8]
            macd_day = d_vals[9]
            macd_signal_day = d_vals[10]
            rsi_day = d_vals[11]
            
            histogram = None
            if macd_line is not None and signal_line is not None:
                histogram = macd_line - signal_line
                
            macd_hist_day = None
            if macd_day is not None and macd_signal_day is not None:
                macd_hist_day = macd_day - macd_signal_day
                
            # Get 45m MACD values
            macd_45, signal_45, hist_45 = macd_45_data.get(symbol, (None, None, None))
                
            clean_symbol = symbol
            if clean_symbol.startswith("NSE:"):
                clean_symbol = clean_symbol[4:]
                
            oi_data = LATEST_OI_CACHE.get(clean_symbol, {})
            total_ce_oi = oi_data.get("total_ce_oi")
            total_pe_oi = oi_data.get("total_pe_oi")
            pcr = oi_data.get("pcr")
            futures_oi = oi_data.get("futures_oi")
            futures_oi_change_pct = oi_data.get("futures_oi_change_pct")

            records_to_insert.append((
                timestamp_str,
                symbol,
                close_price,
                day_change,
                macd_line,
                signal_line,
                histogram,
                rsi,
                volume,
                average_volume,
                total_ce_oi,
                total_pe_oi,
                pcr,
                futures_oi,
                futures_oi_change_pct,
                rsi_30,
                rsi_60,
                macd_day,
                macd_signal_day,
                macd_hist_day,
                rsi_day,
                macd_45,
                signal_45,
                hist_45
            ))
            
    if records_to_insert:
        FETCH_STATUS["message"] = "Saving records to SQLite database..."
        db_manager.insert_records(records_to_insert)
        print(f"  💾 Saved {len(records_to_insert)} records to SQLite database.")
        
        # Housekeeping: delete records older than 30 days
        db_manager.cleanup_old_records(days=30)
        
        # Check if we should run EOD retrospective (after 3:30 PM)
        now = datetime.now()
        current_date_str = now.strftime("%Y-%m-%d")
        if now.hour > 15 or (now.hour == 15 and now.minute >= 30):
            if LAST_EOD_RUN_DATE != current_date_str:
                config = load_config()
                if config.get("enable_eod_retrospective", True):
                    print(f"  🔍 EOD Market Closed. Running EOD Retrospective for {current_date_str}...")
                    FETCH_STATUS["message"] = "Running EOD Retrospective..."
                    try:
                        analyzer.run_eod_retrospective(current_date_str)
                        LAST_EOD_RUN_DATE = current_date_str
                    except Exception as e_retro:
                        print(f"  ⚠️ Error running EOD Retrospective: {e_retro}")
                else:
                    print("  💤 EOD Market Closed, but EOD Retrospective is disabled in config. Skipping retrospective run.")
        
        # Trigger UI update
        print("  📡 Notifying Dashboard Generator thread of new records...")
        DATA_UPDATED_EVENT.set()
        FETCH_STATUS["message"] = "Completed successfully"
    else:
        print("  ⚠️ No valid records to save.")
        FETCH_STATUS["message"] = "No valid records retrieved."
        
    FETCH_STATUS["running"] = False
    FETCH_STATUS["progress"] = len(watchlist)

def run_dashboard_generator_loop():
    global WATCHLIST
    print("🖥️ Dashboard Generator thread started.")
    
    # Run once at startup to populate initial HTML from current DB
    try:
        print("🖥️ Initializing dashboard pre-render...")
        with DB_WRITE_LOCK:
            analyzer.analyze_all_symbols(WATCHLIST)
        print("🖥️ Dashboard pre-render complete.")
    except Exception as e:
        print(f"Error in initial dashboard generation: {e}")
        
    while True:
        try:
            # Wait for data update notification
            DATA_UPDATED_EVENT.wait()
            DATA_UPDATED_EVENT.clear()
            
            print("🖥️ New data detected. Regenerating dashboard UI...")
            with DB_WRITE_LOCK:
                analyzer.analyze_all_symbols(WATCHLIST)
            print("🖥️ Dashboard UI updated successfully.")
        except Exception as e:
            print(f"Error in dashboard generator loop: {e}")
            time.sleep(5)

def _log_notification(title: str, body: str):
    """Persist notification to notifications_log.json (newest first, max 200)."""
    try:
        notif_file = os.path.join(BASE_DIR, "notifications_log.json")
        entries = []
        if os.path.exists(notif_file):
            with open(notif_file, "r", encoding="utf-8") as f:
                entries = json.load(f)
                if not isinstance(entries, list):
                    entries = []
        entries.insert(0, {
            "ts": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "title": title,
            "body": body,
        })
        entries = entries[:200]
        with open(notif_file, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _notify_telegram(title: str, body: str):
    """Best-effort Telegram notification using config.json or env vars."""
    try:
        cfg = load_config()
        token = cfg.get("telegram_bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = cfg.get("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            return
        import urllib.request
        payload = json.dumps({"chat_id": chat_id, "text": f"{title}\n{body}"}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def _notify_macos(title: str, body: str):
    """Non-blocking best-effort desktop notification on macOS (plus log + Telegram)."""
    _log_notification(title, body)
    _notify_telegram(title, body)
    try:
        t_clean = title.replace('"', "'")
        b_clean = body.replace('"', "'")
        subprocess.run(
            ["osascript", "-e", f'display notification "{b_clean}" with title "{t_clean}" sound name "Glass"'],
            timeout=3,
            capture_output=True,
        )
    except Exception:
        pass


def _run_morning_sniper_cycle(watchlist):
    """
    Runs:
    1) Pre-Market Coiled Radar refresh once between 08:45-09:14 IST on weekdays.
    2) Exact 15m candle-close Sniper + HighBeta_ORB15 cache refresh & alert check during 09:30-10:35 IST.
    """
    global LAST_PREMARKET_RADAR_DATE, LAST_CANDLE_REFRESH_SLOT, SENT_SNIPER_KEYS
    now = datetime.now()
    if now.weekday() >= 5:
        return

    today_str = now.strftime("%Y-%m-%d")
    hhmm = now.hour * 60 + now.minute

    # Stage 1: Pre-Market Coiled Radar (08:45 - 09:14 IST)
    if (8 * 60 + 45) <= hhmm <= (9 * 60 + 14) and LAST_PREMARKET_RADAR_DATE != today_str:
        print(f"🌅 Running 08:45 Pre-Market Coiled Radar refresh for {today_str}...")
        try:
            with DB_WRITE_LOCK:
                conn = db_manager.sqlite3.connect(db_manager.DB_PATH)
                payload = edge_engine.compute_dashboard_edge_payload(watchlist, conn, force_refresh=True)
                conn.close()
            LAST_PREMARKET_RADAR_DATE = today_str
            top_watch = [f"{r[1]}({r[2]})" for r in payload.get("radar_rows", [])[:6]]
            if top_watch:
                msg = ", ".join(top_watch)
                print(f"🔭 Pre-Market Coiled Watchlist: {msg}")
                _notify_macos("🌅 Pre-Market Coiled Radar", msg)
            DATA_UPDATED_EVENT.set()
        except Exception as e:
            print(f"  ⚠️ Error in Pre-Market Radar cycle: {e}")
        return

    # Stage 2: Exact 15m candle close Sniper check (09:30 - 10:35 IST)
    if (9 * 60 + 30) <= hhmm <= (10 * 60 + 35):
        slot_id = f"{today_str}_{(hhmm - (9 * 60 + 15)) // 15}"
        if LAST_CANDLE_REFRESH_SLOT != slot_id and now.second >= 4:
            print(f"🎯 Morning Candle-Close Edge Scan ({now.strftime('%H:%M:%S')} IST)...")
            try:
                with DB_WRITE_LOCK:
                    conn = db_manager.sqlite3.connect(db_manager.DB_PATH)
                    payload = edge_engine.compute_dashboard_edge_payload(watchlist, conn, force_refresh=True)
                    conn.close()
                LAST_CANDLE_REFRESH_SLOT = slot_id
                today_hits = [
                    r for r in (
                        payload.get("sniper_tickets", [])
                        + payload.get("orb15_tickets", [])
                        + payload.get("bear_sniper_tickets", [])
                        + payload.get("bear_orb15_tickets", [])
                    )
                    if r[0].startswith(today_str)
                ]
                for r in today_hits:
                    k = f"{r[0]}|{r[1]}|{r[2]}"
                    if k not in SENT_SNIPER_KEYS:
                        SENT_SNIPER_KEYS.add(k)
                        is_pe = (r[3] == "BUY PE")
                        sl_px = round(r[4] * (1 + r[6] / 100), 2) if is_pe else round(r[4] * (1 - r[6] / 100), 2)
                        msg = f"{r[1]} {r[3]} @ ₹{r[4]} (SL ₹{sl_px} | {r[5]})"
                        print(f"🚀 NEW {r[2]} ALERT: {msg}")
                        _notify_macos(f"🔭 {r[2]} {r[3]}", msg)
                DATA_UPDATED_EVENT.set()
            except Exception as e:
                print(f"  ⚠️ Error in morning sniper cycle: {e}")


def _compute_smart_sleep_seconds(default_interval: float) -> float:
    """Aligns wakeups right onto 08:50 pre-market & 09:30:05..10:30:05 candle closes."""
    now = datetime.now()
    if now.weekday() >= 5:
        return default_interval

    sec_of_day = now.hour * 3600 + now.minute * 60 + now.second
    targets = [
        8 * 3600 + 50 * 60 + 5,
        9 * 3600 + 30 * 60 + 5,
        9 * 3600 + 45 * 60 + 5,
        10 * 3600 + 0 * 60 + 5,
        10 * 3600 + 15 * 60 + 5,
        10 * 3600 + 30 * 60 + 5,
    ]
    for t in targets:
        diff = t - sec_of_day
        if 2 <= diff <= default_interval:
            return float(diff)
    return default_interval


def run_scheduler_loop():
    global WATCHLIST
    watchlist = WATCHLIST
    
    # Initialize OI cache on startup
    refresh_oi_cache()
        
    config = load_config()
    interval_seconds = config.get("poll_interval_minutes", 2.0) * 60
    
    print(f"Configured poll interval: {config.get('poll_interval_minutes')} minutes ({interval_seconds} seconds)")
    
    # Run EOD retrospective recovery on startup
    if config.get("enable_eod_retrospective", True):
        print("  🔍 Checking for missing EOD retrospectives on startup...")
        try:
            with DB_WRITE_LOCK:
                analyzer.run_eod_retrospective()  # Scans last 30 days and catches up on missing evaluations
            DATA_UPDATED_EVENT.set()
        except Exception as e:
            print(f"  ⚠️ Error running startup retrospectives: {e}")
    else:
        print("💤 EOD Retrospective is disabled in config. Skipping startup retrospective checks.")
        DATA_UPDATED_EVENT.set()
        
    if config.get("tracking_active", True):
        poll_and_save(watchlist)
        _run_morning_sniper_cycle(watchlist)
    else:
        print("💤 Tracking is currently stopped (inactive in config). Skipping startup poll.")
    
    while True:
        try:
            sleep_sec = _compute_smart_sleep_seconds(interval_seconds)
            print(f"\nSleeping for {sleep_sec:.0f}s...")
            time.sleep(sleep_sec)
            config = load_config()
            update_logging_level()
            interval_seconds = config.get("poll_interval_minutes", 2.0) * 60
            _run_morning_sniper_cycle(watchlist)
            if config.get("tracking_active", True):
                poll_and_save(watchlist)
                _run_morning_sniper_cycle(watchlist)
            else:
                print("💤 Tracking is currently stopped (inactive in config). Skipping scheduled poll.")
        except Exception as e:
            print(f"Error in tracking loop: {e}")
            time.sleep(10)

LAST_ACTION_SCANNER_STATE = {}


def run_action_scanner_loop():
    """Scan Action Scanner every 1 minute during market hours and notify on skill updates or direction changes."""
    global LAST_ACTION_SCANNER_STATE
    import decoder_panel

    while True:
        try:
            config = load_config()
            if config.get("tracking_active", True) and is_market_hours():
                with DB_WRITE_LOCK:
                    conn = db_manager.sqlite3.connect(db_manager.DB_PATH)
                    _, algo70_json_str = decoder_panel.render_decoder_and_payload(symbols=WATCHLIST, conn=conn)
                    conn.close()

                items = json.loads(algo70_json_str or "[]")
                new_state = {}
                for item in items:
                    sym = item.get("symbol")
                    if not sym:
                        continue
                    new_state[sym] = {
                        "direction": item.get("direction"),
                        "archetype": item.get("archetype"),
                        "action_mode": item.get("action_mode"),
                        "skill_confirmed": item.get("skill_confirmed"),
                    }

                if LAST_ACTION_SCANNER_STATE:
                    changed = False
                    for sym, cur in new_state.items():
                        prev = LAST_ACTION_SCANNER_STATE.get(sym)
                        if prev is None:
                            changed = True
                            _notify_macos(
                                f"⚡ {sym} Skill Updated",
                                f"New {cur['direction']} | {cur['archetype']} ({cur['action_mode']})",
                            )
                        elif prev["direction"] != cur["direction"]:
                            changed = True
                            _notify_macos(
                                f"🔄 {sym} Direction Changed",
                                f"{prev['direction']} → {cur['direction']} | {cur['archetype']} ({cur['action_mode']})",
                            )
                        elif (
                            prev["archetype"] != cur["archetype"]
                            or prev["action_mode"] != cur["action_mode"]
                            or prev["skill_confirmed"] != cur["skill_confirmed"]
                        ):
                            changed = True
                            _notify_macos(
                                f"⚡ {sym} Skill Updated",
                                f"{cur['direction']} | {cur['archetype']} ({cur['action_mode']})",
                            )
                    if changed:
                        DATA_UPDATED_EVENT.set()

                LAST_ACTION_SCANNER_STATE = new_state
                print(f"⚡ 1m Action Scanner tick ({datetime.now(IST).strftime('%H:%M:%S')} IST): {len(new_state)} 70%+ signals")
        except Exception as e:
            print(f"⚠️ Error in 1m Action Scanner loop: {e}")
        time.sleep(60)


def main():
    print("==========================================================")
    print("🚀 F&O MACD MOMENTUM TRACKER DAEMON")
    print("==========================================================")
    
    db_manager.init_db()
    update_logging_level()
    
    global WATCHLIST
    WATCHLIST = filter_watchlist(watchlist_manager.fetch_and_initialize_fo_list())
    watchlist = WATCHLIST
    if not watchlist:
        print("Fatal: Could not initialize F&O symbols watchlist.")
        sys.exit(1)
        
    # Start dashboard generator loop in a background thread
    generator_thread = threading.Thread(target=run_dashboard_generator_loop, daemon=True)
    generator_thread.start()
    print("🖥️ Dashboard Generator running in background thread.")
        
    # Start scheduler loop in a background thread
    scheduler_thread = threading.Thread(target=run_scheduler_loop, daemon=True)
    scheduler_thread.start()
    print("⏰ Periodic Scheduler running in background thread.")

    # Start 1-minute Action Scanner loop in a background thread
    action_scanner_thread = threading.Thread(target=run_action_scanner_loop, daemon=True)
    action_scanner_thread.start()
    print("⚡ 1-Minute Action Scanner running in background thread.")
    
    print("Press Ctrl+C to stop the daemon.\n")
    
    # Run the web server on the main thread (blocks here)
    run_web_server()

if __name__ == "__main__":
    main()
