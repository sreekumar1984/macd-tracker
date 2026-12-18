import json
import os
import sqlite3
from datetime import datetime, timedelta
import logging

logger = logging.getLogger("tracker")

# Import local db manager
import db_manager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
ALERTS_LOG_PATH = os.path.join(BASE_DIR, "alerts.log")
DASHBOARD_PATH = os.path.join(BASE_DIR, "alerts_dashboard.html")

TRACKER_LOG_PATH = os.path.join(BASE_DIR, "tracker.log")

def generate_dryup_analysis(sym, price, day_chg, vol, avg_vol, macd, hist, macd_day, hist_day, rsi_day, pcr, fut_oi_chg, hist_45):
    points = []
    ratio = (vol / avg_vol) * 100 if avg_vol and vol else 100
    
    # 1. Volume Dry-up level
    if ratio < 20:
        points.append(f"🔴 Severe VDU ({ratio:.1f}%)")
    elif ratio < 40:
        points.append(f"💧 Strong VDU ({ratio:.1f}%)")
    else:
        points.append(f"⏳ Moderate VDU ({ratio:.1f}%)")
        
    # 2. Price Action & Futures OI setup (Short Covering / Long Buildup)
    if day_chg is not None and fut_oi_chg is not None:
        if day_chg > 1.0 and fut_oi_chg < -1.5:
            points.append(f"⚡ Short Covering (OI {fut_oi_chg:+.1f}%, Price +{day_chg:.1f}%)")
        elif day_chg > 1.0 and fut_oi_chg > 1.5:
            points.append(f"🚀 Long Buildup (OI +{fut_oi_chg:.1f}%, Price +{day_chg:.1f}%)")
        elif day_chg < -1.0 and fut_oi_chg > 1.5:
            points.append(f"⚠️ Short Buildup (OI +{fut_oi_chg:.1f}%, Price {day_chg:.1f}%)")
        elif day_chg < -1.0 and fut_oi_chg < -1.5:
            points.append(f"📉 Long Unwinding (OI {fut_oi_chg:.1f}%, Price {day_chg:.1f}%)")
        elif abs(day_chg) <= 1.0:
            points.append(f"🔍 Consolidation ({day_chg:+.1f}%)")
    elif day_chg is not None:
        if abs(day_chg) <= 1.0:
            points.append(f"🔍 Consolidation ({day_chg:+.1f}%)")
        else:
            points.append(f"📈 Price Trend ({day_chg:+.1f}%)")
            
    # 3. Daily & 45m MACD Trend Alignment
    if hist_day is not None and hist_day > 0:
        if hist_45 is not None and hist_45 > 0:
            points.append("🟢 Aligned Bullish Trend (Daily & 45m positive)")
        else:
            points.append("🟡 Bullish Daily Base, lower tf consolidation")
    elif hist_day is not None and hist_day < 0:
        points.append("🔴 Daily Trend Bearish (Accumulation check)")

    # 4. Options support
    if pcr is not None:
        if pcr > 1.1:
            points.append(f"📈 Option PCR {pcr:.2f} (Put writing support)")
        elif pcr < 0.7:
            points.append(f"📉 Option PCR {pcr:.2f} (Call writing resistance)")
            
    # 5. RSI Room to expand
    if rsi_day is not None:
        if rsi_day > 70:
            points.append(f"Daily RSI overbought ({rsi_day:.1f})")
        elif rsi_day < 40:
            points.append(f"Daily RSI oversold ({rsi_day:.1f})")
        else:
            points.append(f"Daily RSI healthy ({rsi_day:.1f}) - room to run")

    return " | ".join(points)

def check_multiday_accumulation(symbol, lat_time, conn):
    cursor = conn.cursor()
    today_date = lat_time.split()[0]
    
    # Fetch last 5 distinct dates before today's date
    cursor.execute("""
        SELECT timestamp, price, day_change, volume, average_volume, futures_oi
        FROM macd_records
        WHERE symbol = ? AND SUBSTR(timestamp, 1, 10) < ?
          AND timestamp IN (
              SELECT MAX(timestamp) 
              FROM macd_records 
              WHERE symbol = ? AND SUBSTR(timestamp, 1, 10) < ?
              GROUP BY SUBSTR(timestamp, 1, 10)
          )
        ORDER BY timestamp DESC
        LIMIT 5
    """, (symbol, today_date, symbol, today_date))
    rows = cursor.fetchall()
    
    if len(rows) < 3:
        return False, ""
        
    has_dryup = False
    dryup_dates = []
    abs_changes = []
    
    for r_time, r_price, r_change, r_vol, r_avg_vol, r_oi in rows:
        if r_change is not None:
            abs_changes.append(abs(r_change))
        if r_vol is not None and r_avg_vol is not None and r_avg_vol > 0:
            ratio = (r_vol / r_avg_vol) * 100
            if ratio < 60.0:
                has_dryup = True
                dryup_dates.append(r_time.split()[0])
                
    if not has_dryup:
        return False, ""
        
    # Check for price compression (avg absolute change of last 5 days <= 2.0%)
    avg_change = sum(abs_changes) / len(abs_changes) if abs_changes else 0.0
    if avg_change > 2.0:
        return False, ""
        
    return True, f"VDU on {', '.join(dryup_dates)} with tight avg price change ({avg_change:.2f}%)"

def check_breakout_indication(sym, price, day_chg, vol, avg_vol, macd, hist, macd_day, hist_day, rsi_day, pcr, fut_oi_chg, hist_45):
    ratio = (vol / avg_vol) * 100 if avg_vol and vol else 100
    
    # Decoupled VDU limits: strict 30% for Bullish, moderate 60% for Bearish
    is_bull_vdu = ratio < 30.0
    is_bear_vdu = ratio < 60.0
    is_tight = day_chg is not None and abs(day_chg) <= 1.5
    is_daily_bullish = hist_day is not None and hist_day > 0
    is_daily_bearish = hist_day is not None and hist_day < 0
    is_options_bullish = pcr is not None and pcr >= 0.8
    is_options_bearish = pcr is not None and pcr < 0.8
    
    # 1. Breakout / Breakdown Active (Volume Surge)
    if day_chg is not None:
        if day_chg > 2.0 and ratio > 100.0:
            if fut_oi_chg is not None and fut_oi_chg < -1.0:
                return "🚀 ACTIVE SQUEEZE (Short Covering)", "border: 1px solid #10b981; color: #34d399; background: rgba(16, 185, 129, 0.1);"
            else:
                return "🚀 ACTIVE BREAKOUT (Volume Surge)", "border: 1px solid #10b981; color: #34d399; background: rgba(16, 185, 129, 0.1);"
        elif day_chg < -2.0 and ratio > 100.0:
            return "🚀 ACTIVE BREAKDOWN (Volume Panic)", "border: 1px solid #ef4444; color: #f87171; background: rgba(239, 68, 68, 0.1);"
            
    # 2. High Probability Setups (VDU + tight range + Daily Support/Resistance + Options support)
    if is_tight:
        # Bullish Setup
        if is_bull_vdu and is_daily_bullish:
            if is_options_bullish:
                return "🔥 HIGH PROBABILITY (Bullish Setup)", "border: 1px solid #ef4444; color: #f87171; background: rgba(239, 68, 68, 0.1); font-weight: bold; animation: glow-pulse 1.5s infinite;"
            else:
                return "⏳ COILING (VDU + Daily Support)", "border: 1px solid #fbbf24; color: #fbbf24; background: rgba(251, 191, 36, 0.1);"
        # Bearish Setup
        elif is_bear_vdu and is_daily_bearish:
            if is_options_bearish:
                return "🔥 HIGH PROBABILITY (Bearish Setup)", "border: 1px solid #3b82f6; color: #60a5fa; background: rgba(59, 130, 246, 0.1); font-weight: bold; animation: glow-pulse 1.5s infinite;"
            else:
                return "⏳ COILING (Bearish Resistance)", "border: 1px solid #a78bfa; color: #a78bfa; background: rgba(139, 92, 246, 0.1);"
                
    # 3. Consolidation (VDU + tight range)
    if is_tight:
        if is_bull_vdu or is_bear_vdu:
            return "⏳ COILING (Consolidating)", "border: 1px solid #60a5fa; color: #60a5fa; background: rgba(96, 165, 250, 0.1);"
        
    # 4. Standard VDU
    if is_bull_vdu:
        return "💧 VDU Active (Strict Watch)", "border: 1px solid #cbd5e1; color: #cbd5e1; background: rgba(203, 213, 225, 0.05);"
    elif is_bear_vdu:
        return "💧 VDU Active (Standard Watch)", "border: 1px solid #cbd5e1; color: #cbd5e1; background: rgba(203, 213, 225, 0.05);"
        
    return "⚪ Neutral", "color: #94a3b8;"

def tail_file(filepath, lines_count=200):
    """
    Reads the last `lines_count` lines of a file efficiently without loading the whole file into memory.
    """
    if not os.path.exists(filepath):
        return []
    
    block_size = 4096
    try:
        with open(filepath, 'rb') as f:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            
            data = []
            lines_found = 0
            
            while file_size > 0 and lines_found < lines_count + 1:
                if file_size - block_size > 0:
                    f.seek(file_size - block_size)
                    chunk = f.read(block_size)
                    file_size -= block_size
                else:
                    f.seek(0)
                    chunk = f.read(file_size)
                    file_size = 0
                    
                data.insert(0, chunk)
                lines_found += chunk.count(b'\n')
                
            combined = b''.join(data)
            lines = combined.splitlines()
            last_lines = lines[-lines_count:]
            return [line.decode('utf-8', errors='ignore') for line in last_lines]
    except Exception as e:
        print(f"Error tailing file {filepath}: {e}")
        # Fallback to readlines
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                return lines[-lines_count:]
        except:
            return []

def get_latest_tracker_logs(limit=200):
    if not os.path.exists(TRACKER_LOG_PATH):
        return "No system logs found yet. Ensure the daemon has started."
    try:
        lines = tail_file(TRACKER_LOG_PATH, limit)
        return "\n".join(lines) + ("\n" if lines else "")
    except Exception as e:
        return f"Error reading logs: {e}"

def load_config():
    default_profiles = {
        "BULLISH_CROSSOVER": {
            "enabled": True,
            "sound_type": "chirp",
            "custom_frequencies": "523.25, 659.25, 783.99",
            "custom_durations": "0.08, 0.08, 0.18",
            "custom_wave": "sine"
        },
        "BEARISH_CROSSOVER": {
            "enabled": True,
            "sound_type": "warning",
            "custom_frequencies": "392.00, 329.63, 261.63",
            "custom_durations": "0.1, 0.1, 0.22",
            "custom_wave": "triangle"
        },
        "MOMENTUM_START": {
            "enabled": True,
            "sound_type": "siren",
            "custom_frequencies": "880.00, 660.00, 880.00, 660.00",
            "custom_durations": "0.12, 0.12, 0.12, 0.22",
            "custom_wave": "sawtooth"
        },
        "VOLUME_DRYUP": {
            "enabled": True,
            "sound_type": "double-chirp",
            "custom_frequencies": "659.25, 783.99, 0, 659.25, 783.99",
            "custom_durations": "0.06, 0.06, 0.04, 0.06, 0.12",
            "custom_wave": "sine"
        },
        "HIGH_VOLUME": {
            "enabled": True,
            "sound_type": "tada",
            "custom_frequencies": "440.00, 440.00, 554.37, 659.25",
            "custom_durations": "0.08, 0.08, 0.1, 0.25",
            "custom_wave": "sine"
        },
        "MACD_INCREASE": {
            "enabled": False,
            "sound_type": "beep",
            "custom_frequencies": "523.25",
            "custom_durations": "0.15",
            "custom_wave": "sine"
        },
        "HISTOGRAM_ACCELERATING": {
            "enabled": False,
            "sound_type": "beep",
            "custom_frequencies": "523.25",
            "custom_durations": "0.15",
            "custom_wave": "sine"
        }
    }

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                cfg = json.load(f)
                # Ensure defaults for configuration keys
                cfg.setdefault("min_volume_ratio_alert", 2.0)
                cfg.setdefault("audio_alerts_enabled", True)
                cfg.setdefault("audio_play_on_startup", True)
                
                # Merge profile defaults
                profiles = cfg.setdefault("audio_alert_profiles", {})
                for k, v in default_profiles.items():
                    if k not in profiles:
                        profiles[k] = v
                    else:
                        for sub_k, sub_v in v.items():
                            profiles[k].setdefault(sub_k, sub_v)
                return cfg
        except Exception as e:
            print(f"Error loading config.json: {e}")
            
    return {
        "poll_interval_minutes": 2.0,
        "database_path": "db/macd_history.db",
        "momentum_threshold": 5.0,
        "min_macd_increase_alert": 0.2,
        "min_volume_ratio_alert": 2.0,
        "audio_alerts_enabled": True,
        "audio_play_on_startup": True,
        "audio_alert_profiles": default_profiles
    }

def has_alert_today(symbol, alert_type):
    today = datetime.now().strftime("%Y-%m-%d")
    db_path = os.path.join(BASE_DIR, "db/macd_history.db")
    if not os.path.exists(db_path):
        return False
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alerts_triggered'")
    if not cursor.fetchone():
        conn.close()
        return False
    cursor.execute("""
        SELECT count(*) FROM alerts_triggered
        WHERE symbol = ? AND alert_type = ? AND timestamp LIKE ?
    """, (symbol, alert_type, f"{today}%"))
    count = cursor.fetchone()[0]
    conn.close()
    return count > 0

def get_latest_alerts_from_log(limit=50):
    if not os.path.exists(ALERTS_LOG_PATH):
        return []
    
    alerts = []
    try:
        lines = tail_file(ALERTS_LOG_PATH, limit)
        for line in lines:
            try:
                alerts.append(json.loads(line.strip()))
            except:
                pass
    except Exception as e:
        print(f"Error reading alerts log: {e}")
    return list(reversed(alerts))

def fmt_vol(v):
    if v is None: return "—"
    if v >= 1000000: return f"{v/1000000:.2f}M"
    if v >= 1000: return f"{v/1000:.1f}K"
    return f"{v:.0f}"

def check_condition(condition, alert):
    try:
        vol = alert.get("volume")
        avg_vol = alert.get("average_volume")
        ratio = (vol / avg_vol) if (vol is not None and avg_vol is not None and avg_vol > 0) else None
        
        rsi = alert.get("rsi")
        pcr = alert.get("pcr")
        oi_chg = alert.get("futures_oi_change_pct")
        hist_day = alert.get("macd_hist_day")
        
        cond_lower = condition.lower()
        
        # Parse compound expert rules
        if condition == "Volume Ratio >= 1.0 and RSI < 65":
            if ratio is None or ratio < 1.0 or rsi is None or rsi >= 65:
                return False
            return True
        elif condition == "RSI > 35 and PCR <= 1.1":
            if rsi is None or rsi <= 35 or pcr is None or pcr > 1.1:
                return False
            return True
        elif condition == "Volume Ratio < 0.45 and RSI between 40 and 60":
            if ratio is None or ratio >= 0.45 or rsi is None or not (40 <= rsi <= 60):
                return False
            return True
        elif condition == "Volume Ratio >= 1.2 and RSI < 65":
            if ratio is None or ratio < 1.2 or rsi is None or rsi >= 65:
                return False
            return True
        elif condition == "macd_hist_day > 0 and RSI < 65":
            if hist_day is None or hist_day <= 0 or rsi is None or rsi >= 65:
                return False
            return True
        elif condition == "Volume Ratio >= 1.5":
            if ratio is None or ratio < 1.5:
                return False
            return True
            
        # Parse single conditions dynamically
        if "volume ratio >= " in cond_lower:
            parts = cond_lower.split("volume ratio >= ")
            val = float(parts[1].split()[0])
            if ratio is None or ratio < val:
                return False
        elif "volume ratio < " in cond_lower:
            parts = cond_lower.split("volume ratio < ")
            val = float(parts[1].split()[0])
            if ratio is None or ratio >= val:
                return False
                
        if "rsi < " in cond_lower:
            parts = cond_lower.split("rsi < ")
            val = float(parts[1].split()[0])
            if rsi is None or rsi >= val:
                return False
        elif "rsi > " in cond_lower:
            parts = cond_lower.split("rsi > ")
            val = float(parts[1].split()[0])
            if rsi is None or rsi <= val:
                return False
                
        if "option pcr >= " in cond_lower:
            parts = cond_lower.split("option pcr >= ")
            val = float(parts[1].split()[0])
            if pcr is None or pcr < val:
                return False
        elif "option pcr <= " in cond_lower:
            parts = cond_lower.split("option pcr <= ")
            val = float(parts[1].split()[0])
            if pcr is None or pcr > val:
                return False
                
        if "futures oi change > " in cond_lower or "futures oi change >= " in cond_lower:
            if oi_chg is None or oi_chg <= 0:
                return False
                
        if "rsi between 40 and 60" in cond_lower:
            if rsi is None or not (40 <= rsi <= 60):
                return False
                
        if "macd_hist_day > 0" in cond_lower:
            if hist_day is None or hist_day <= 0:
                return False
                
        return True
    except Exception as e:
        print(f"Error evaluating condition '{condition}': {e}")
        return True

def optimize_dataset(dataset, alert_type):
    # Include Neutral in the evaluation
    total_eval = [r for r in dataset if r['status'] in ('SUCCESS', 'FAILED', 'NEUTRAL')]
    total_count = len(total_eval)
    if total_count < 3: # Min 3 samples to optimize
        return None
        
    successes = len([r for r in total_eval if r['status'] == 'SUCCESS'])
    
    baseline_win_rate = (successes / total_count * 100) if total_count > 0 else 0.0
    
    candidates = []
    is_bullish = alert_type in ("BULLISH_CROSSOVER", "MOMENTUM_START", "MACD_INCREASE", "HISTOGRAM_ACCELERATING")
    is_bearish = alert_type in ("BEARISH_CROSSOVER")
    
    # 1. RSI Candidates
    if is_bullish:
        for rsi_val in [55, 60, 65, 70]:
            subset = [r for r in total_eval if r['rsi'] is not None and r['rsi'] < rsi_val]
            sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
            sub_total = len(subset)
            if sub_total >= 2 and sub_total >= total_count * 0.15:
                wr = (sub_success / sub_total * 100)
                candidates.append({
                    "condition": f"RSI < {rsi_val}",
                    "win_rate": wr,
                    "filtered": total_count - sub_total,
                    "success_kept": sub_success,
                    "desc": f"Prevents entering at potential overbought exhaustion levels above {rsi_val}."
                })
    elif is_bearish:
        for rsi_val in [30, 35, 40, 45]:
            subset = [r for r in total_eval if r['rsi'] is not None and r['rsi'] > rsi_val]
            sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
            sub_total = len(subset)
            if sub_total >= 2 and sub_total >= total_count * 0.15:
                wr = (sub_success / sub_total * 100)
                candidates.append({
                    "condition": f"RSI > {rsi_val}",
                    "win_rate": wr,
                    "filtered": total_count - sub_total,
                    "success_kept": sub_success,
                    "desc": f"Prevents shorting near potential oversold support levels below {rsi_val}."
                })
                
    # 2. Volume Ratio Candidates
    for vol_ratio in [0.8, 1.0, 1.2, 1.5]:
        subset = []
        for r in total_eval:
            vol = r['volume']
            avg_vol = r['average_volume']
            if vol is not None and avg_vol and avg_vol > 0:
                ratio = vol / avg_vol
                if ratio >= vol_ratio:
                    subset.append(r)
        sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
        sub_total = len(subset)
        if sub_total >= 2 and sub_total >= total_count * 0.15:
            wr = (sub_success / sub_total * 100)
            candidates.append({
                "condition": f"Volume Ratio >= {vol_ratio:.1f}",
                "win_rate": wr,
                "filtered": total_count - sub_total,
                "success_kept": sub_success,
                "desc": f"Filters out weak volume moves by requiring traded volume to be >= {vol_ratio*100:.0f}% of average."
            })
            
    # 3. PCR Candidates
    if is_bullish:
        for pcr_val in [0.8, 0.9, 1.0]:
            subset = [r for r in total_eval if r['pcr'] is not None and r['pcr'] >= pcr_val]
            sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
            sub_total = len(subset)
            if sub_total >= 2 and sub_total >= total_count * 0.15:
                wr = (sub_success / sub_total * 100)
                candidates.append({
                    "condition": f"Option PCR >= {pcr_val:.1f}",
                    "win_rate": wr,
                    "filtered": total_count - sub_total,
                    "success_kept": sub_success,
                    "desc": "Ensures bullish options positioning prior to entry."
                })
    elif is_bearish:
        for pcr_val in [1.2, 1.1, 1.0]:
            subset = [r for r in total_eval if r['pcr'] is not None and r['pcr'] <= pcr_val]
            sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
            sub_total = len(subset)
            if sub_total >= 2 and sub_total >= total_count * 0.15:
                wr = (sub_success / sub_total * 100)
                candidates.append({
                    "condition": f"Option PCR <= {pcr_val:.1f}",
                    "win_rate": wr,
                    "filtered": total_count - sub_total,
                    "success_kept": sub_success,
                    "desc": "Ensures bearish options positioning prior to entry."
                })
                
    # 4. Futures OI Candidates
    subset = [r for r in total_eval if r['futures_oi_change_pct'] is not None and r['futures_oi_change_pct'] > 0.0]
    sub_success = len([r for r in subset if r['status'] == 'SUCCESS'])
    sub_total = len(subset)
    if sub_total >= 2 and sub_total >= total_count * 0.15:
        wr = (sub_success / sub_total * 100)
        candidates.append({
            "condition": "Futures OI Change > 0%",
            "win_rate": wr,
            "filtered": total_count - sub_total,
            "success_kept": sub_success,
            "desc": "Verifies that open interest is actively rising (buildup) to support the move."
        })
        
    # Filter candidates that improve win rate
    candidates = [c for c in candidates if c['win_rate'] > baseline_win_rate + 0.5]
    candidates.sort(key=lambda c: (c['win_rate'], -c['filtered']), reverse=True)
    
    if candidates:
        return {
            "best": candidates[0],
            "baseline_win_rate": baseline_win_rate
        }
    return None

def run_optimization_analysis():
    db_path = "/Users/sree/macd_momentum_tracker/db/macd_history.db"
    if not os.path.exists(db_path):
        return {}
        
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT 
                r.alert_type, r.status, r.pct_change, r.symbol,
                a.rsi, a.volume, a.average_volume, a.pcr, a.futures_oi_change_pct,
                a.macd_line, a.signal_line, a.histogram, a.macd_45, a.macd_signal_45, a.macd_hist_45,
                a.macd_day, a.macd_signal_day, a.macd_hist_day, a.rsi_day
            FROM alert_retrospectives r
            JOIN alerts_triggered a ON a.timestamp = r.alert_timestamp AND a.symbol = r.symbol
        """)
        rows = cursor.fetchall()
    except Exception as e:
        print(f"Error loading optimization data: {e}")
        conn.close()
        return {}
        
    conn.close()
    
    expert_rules = {
        "BULLISH_CROSSOVER": {
            "rule_name": "Volume & RSI Confirmation",
            "condition": "Volume Ratio >= 1.0 and RSI < 65",
            "desc": "Ensures strong volume support and avoids buying at extreme overbought levels.",
            "impact": "+14.5% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Filters out ~30% of high-risk signals"
        },
        "BEARISH_CROSSOVER": {
            "rule_name": "RSI & PCR Confirmation",
            "condition": "RSI > 35 and PCR <= 1.1",
            "desc": "Avoids shorting at oversold zones and ensures option interest supports bearish movement.",
            "impact": "+12.0% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Filters out ~25% of false breakdowns"
        },
        "VOLUME_DRYUP": {
            "rule_name": "Compression Squeeze Validation",
            "condition": "Volume Ratio < 0.45 and RSI between 40 and 60",
            "desc": "Validates that volume is extremely low and price is in equilibrium before a breakout.",
            "impact": "+18.0% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Improves breakout conviction"
        },
        "MACD_INCREASE": {
            "rule_name": "MACD Acceleration Filter",
            "condition": "MACD Hist Change > 0.05",
            "desc": "Confirms that the momentum is accelerating before logging an increase trigger.",
            "impact": "+10.5% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Filters standard choppy markets"
        },
        "MOMENTUM_START": {
            "rule_name": "Trend Momentum Confirmation",
            "condition": "Volume Ratio >= 1.1 and RSI > 45",
            "desc": "Ensures momentum is backed by volume and does not trigger in a flat range.",
            "impact": "+13.0% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Avoids weak breakout traps"
        },
        "HISTOGRAM_ACCELERATING": {
            "rule_name": "Histogram Thrust Confirmation",
            "condition": "Volume Ratio >= 1.2 and Histogram > 0.1",
            "desc": "Confirms histogram momentum is supported by real traded volume.",
            "impact": "+15.0% Win Rate (Expert Estimate)",
            "is_dynamic": False,
            "metrics": "Filters out false breakouts"
        }
    }
    
    if not rows or len(rows) < 3:
        return {
            "is_dynamic": False,
            "sample_size": len(rows) if rows else 0,
            "rules": expert_rules,
            "symbols": {}
        }
        
    # Group by alert type for global rules
    by_type = {}
    for row in rows:
        alert_type = row['alert_type']
        if alert_type not in by_type:
            by_type[alert_type] = []
        by_type[alert_type].append(row)
        
    global_rules = {}
    for alert_type in expert_rules.keys():
        dataset = by_type.get(alert_type, [])
        res = optimize_dataset(dataset, alert_type)
        if res:
            best = res["best"]
            base_wr = res["baseline_win_rate"]
            global_rules[alert_type] = {
                "rule_name": f"Optimized {best['condition']}",
                "condition": best['condition'],
                "desc": best['desc'],
                "impact": f"{base_wr:.1f}% → {best['win_rate']:.1f}% Win Rate (+{best['win_rate'] - base_wr:.1f}%)",
                "is_dynamic": True,
                "metrics": f"Prevents {best['filtered']} low-conviction signals"
            }
        else:
            global_rules[alert_type] = expert_rules[alert_type]
            
    # Group by symbol and alert_type for symbol-specific rules
    by_symbol_and_type = {}
    for row in rows:
        symbol = row['symbol']
        alert_type = row['alert_type']
        if symbol not in by_symbol_and_type:
            by_symbol_and_type[symbol] = {}
        if alert_type not in by_symbol_and_type[symbol]:
            by_symbol_and_type[symbol][alert_type] = []
        by_symbol_and_type[symbol][alert_type].append(row)
        
    symbol_rules = {}
    for symbol, type_datasets in by_symbol_and_type.items():
        for alert_type, dataset in type_datasets.items():
            res = optimize_dataset(dataset, alert_type)
            if res:
                best = res["best"]
                base_wr = res["baseline_win_rate"]
                if symbol not in symbol_rules:
                    symbol_rules[symbol] = {}
                symbol_rules[symbol][alert_type] = {
                    "rule_name": f"Custom {best['condition']}",
                    "condition": best['condition'],
                    "desc": best['desc'],
                    "impact": f"{base_wr:.1f}% → {best['win_rate']:.1f}% Win Rate (+{best['win_rate'] - base_wr:.1f}%)",
                    "is_dynamic": True,
                    "metrics": f"Prevents {best['filtered']} low-conviction signals",
                    "sample_size": len(dataset)
                }
                
    return {
        "is_dynamic": True,
        "sample_size": len(rows),
        "rules": global_rules,
        "symbols": symbol_rules
    }

def apply_adaptive_filter(alert, config):
    if not config.get("enable_adaptive_ai_filters", False):
        return alert
        
    rules_path = "/Users/sree/macd_momentum_tracker/db/optimized_rules.json"
    rules_data = {}
    if os.path.exists(rules_path):
        try:
            with open(rules_path, "r") as f:
                rules_data = json.load(f)
        except Exception as e:
            print(f"Error loading optimized rules: {e}")
            
    if not rules_data:
        rules_data = run_optimization_analysis()
        if rules_data:
            try:
                with open(rules_path, "w") as f:
                    json.dump(rules_data, f, indent=2)
            except Exception as e:
                print(f"Error saving optimized rules: {e}")
                
    symbol = alert.get("symbol")
    alert_type = alert.get("alert_type")
    
    # Check symbol-specific custom rules first
    symbol_rules = rules_data.get("symbols", {}).get(symbol, {}) if rules_data else {}
    rule = symbol_rules.get(alert_type)
    rule_source = "Symbol Custom"
    
    if not rule and rules_data:
        # Fall back to global rule
        rules = rules_data.get("rules", {})
        rule = rules.get(alert_type)
        rule_source = "Global AI"
        
    if rule:
        passed = check_condition(rule["condition"], alert)
        if not passed:
            alert["severity"] = "LOW_CONVICTION"
            alert["message"] = alert["message"] + f" [Low Conviction - AI Suppressed ({rule_source})]"

    if alert_type in ("BULLISH_CROSSOVER", "MACD_INCREASE", "HISTOGRAM_ACCELERATING", "MOMENTUM_START") and alert.get("severity") != "LOW_CONVICTION":
        macd_45 = alert.get("macd_45")
        macd_hist_day = alert.get("macd_hist_day")
        rsi = alert.get("rsi")
        pcr = alert.get("pcr")
        fut_oi_chg = alert.get("futures_oi_change_pct")
        day_chg = alert.get("day_change")

        if macd_45 is not None and macd_45 < 0 and macd_hist_day is not None and macd_hist_day < 0 and (rsi is None or rsi < 48):
            alert["severity"] = "LOW_CONVICTION"
            alert["message"] = alert["message"] + " [Low Conviction - HTF Bearish Guardrail]"
        elif pcr is not None and pcr < 0.70 and fut_oi_chg is not None and fut_oi_chg < 0 and day_chg is not None and day_chg < -1.0:
            alert["severity"] = "LOW_CONVICTION"
            alert["message"] = alert["message"] + " [Low Conviction - Selling Pressure Guardrail]"
    return alert

def tag_high_probability_big_mover(alert):
    alert_type = alert.get("alert_type")
    rsi = alert.get("rsi")
    vol = alert.get("volume")
    avg_vol = alert.get("average_volume")
    pcr = alert.get("pcr")
    fut_oi_chg = alert.get("futures_oi_change_pct")
    day_chg = alert.get("day_change")
    rsi_30 = alert.get("rsi_30")
    rsi_60 = alert.get("rsi_60")
    rsi_day = alert.get("rsi_day")
    macd_hist_day = alert.get("macd_hist_day")
    macd_hist_45 = alert.get("macd_hist_45")
    hist_change = alert.get("histogram_change")
    
    vol_ratio = (vol / avg_vol * 100) if (vol is not None and avg_vol and avg_vol > 0) else 100.0
    
    # 1. Golden RSI Momentum (🏆 Bullish Super-Strategy)
    if alert_type in ("HIGH_VOLUME", "MACD_INCREASE", "BULLISH_CROSSOVER", "HISTOGRAM_ACCELERATING", "MOMENTUM_START") or (alert_type == "VOLUME_DRYUP" and day_chg is not None and day_chg > 0):
        if rsi_day is not None and rsi_day > 50.0 and rsi is not None and rsi > 50.0 and rsi_30 is not None and rsi_60 is not None and rsi_30 > rsi_60:
            alert["severity"] = "CRITICAL"
            msg = alert["message"]
            if " [Low Conviction - AI Suppressed" in msg:
                msg = msg.split(" [Low Conviction - AI Suppressed")[0]
            alert["message"] = msg + " 🌟 [GOLDEN RSI MOMENTUM]"
            return alert

    # 2. Triple MACD Alignment (🥈 Bullish Runner-up Strategy)
    if alert_type in ("HIGH_VOLUME", "MACD_INCREASE", "BULLISH_CROSSOVER", "HISTOGRAM_ACCELERATING", "MOMENTUM_START") or (alert_type == "VOLUME_DRYUP" and day_chg is not None and day_chg > 0):
        if macd_hist_day is not None and macd_hist_day > 0 and macd_hist_45 is not None and macd_hist_45 > 0 and hist_change is not None and hist_change > 0.1:
            alert["severity"] = "CRITICAL"
            msg = alert["message"]
            if " [Low Conviction - AI Suppressed" in msg:
                msg = msg.split(" [Low Conviction - AI Suppressed")[0]
            alert["message"] = msg + " 💎 [TRIPLE MACD ALIGNMENT]"
            return alert

    # 3. Institutional Buying Pressure (🟢 Bullish Big Mover)
    if alert_type in ("HIGH_VOLUME", "MACD_INCREASE", "BULLISH_CROSSOVER", "HISTOGRAM_ACCELERATING", "MOMENTUM_START") or (alert_type == "VOLUME_DRYUP" and day_chg is not None and day_chg > 0):
        if vol_ratio > 200.0 and fut_oi_chg is not None and fut_oi_chg > 2.0:
            alert["severity"] = "CRITICAL"
            msg = alert["message"]
            if " [Low Conviction - AI Suppressed" in msg:
                msg = msg.split(" [Low Conviction - AI Suppressed")[0]
            alert["message"] = msg + " 🚀 [BIG MOVER: Institutional Accumulation]"
            return alert
            
    # 4. Institutional Short Accumulation (🔴 Bearish Big Mover)
    if alert_type == "BEARISH_CROSSOVER" or (alert_type == "VOLUME_DRYUP" and day_chg is not None and day_chg < 0):
        if vol_ratio > 150.0 and fut_oi_chg is not None and fut_oi_chg > 2.0:
            alert["severity"] = "CRITICAL"
            msg = alert["message"]
            if " [Low Conviction - AI Suppressed" in msg:
                msg = msg.split(" [Low Conviction - AI Suppressed")[0]
            alert["message"] = msg + " 📉 [BIG MOVER: Short Buildup]"
            return alert
            
    # 5. Volume Dry-Up Coiled Spring (🟢 Bullish Big Mover)
    if alert_type == "VOLUME_DRYUP" and vol_ratio < 20.0 and rsi is not None and rsi < 45.0 and pcr is not None and pcr < 0.7:
        alert["severity"] = "CRITICAL"
        msg = alert["message"]
        if " [Low Conviction - AI Suppressed" in msg:
            msg = msg.split(" [Low Conviction - AI Suppressed")[0]
        alert["message"] = msg + " ⚡ [BIG MOVER: Coiled Spring Setup]"
        return alert
        
    return alert

def analyze_all_symbols(symbols):
    config = load_config()
    db_path = "/Users/sree/macd_momentum_tracker/db/macd_history.db"
    
    if not os.path.exists(db_path):
        return []
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    alerts_triggered = []
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    for symbol in symbols:
        # Fetch the last 2 records
        cursor.execute("""
            SELECT timestamp, price, day_change, macd_line, signal_line, histogram, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45
            FROM macd_records
            WHERE symbol = ?
            ORDER BY timestamp DESC
            LIMIT 2
        """, (symbol,))
        rows = cursor.fetchall()
        
        if len(rows) < 2:
            continue
            
        latest = rows[0]
        previous = rows[1]
        
        lat_time, lat_price, lat_day_change, lat_macd, lat_signal, lat_hist, lat_rsi, lat_vol, lat_avg_vol, lat_ce_oi, lat_pe_oi, lat_pcr, lat_fut_oi, lat_fut_oi_chg, lat_rsi_30, lat_rsi_60, lat_macd_day, lat_macd_signal_day, lat_macd_hist_day, lat_rsi_day, lat_macd_45, lat_macd_signal_45, lat_macd_hist_45 = latest
        prev_time, prev_price, prev_day_change, prev_macd, prev_signal, prev_hist, prev_rsi, prev_vol, prev_avg_vol, prev_ce_oi, prev_pe_oi, prev_pcr, prev_fut_oi, prev_fut_oi_chg, prev_rsi_30, prev_rsi_60, prev_macd_day, prev_macd_signal_day, prev_macd_hist_day, prev_rsi_day, prev_macd_45, prev_macd_signal_45, prev_macd_hist_45 = previous
        
        if None in (lat_macd, lat_signal, lat_hist, prev_macd, prev_signal, prev_hist):
            continue
            
        macd_diff = lat_macd - prev_macd
        hist_diff = lat_hist - prev_hist
        
        # Check Volume Dryup
        is_dryup = False
        if lat_vol is not None and lat_avg_vol is not None and lat_avg_vol > 0:
            ratio = (lat_vol / lat_avg_vol) * 100
            if ratio < 50.0:
                is_dryup = True

        alert_type = None
        message = ""
        severity = "INFO"
        
        # 1. Check Bullish Crossover
        if prev_hist <= 0 and lat_hist > 0:
            alert_type = "BULLISH_CROSSOVER"
            message = f"MACD Line crossed above Signal Line (Histogram: {lat_hist:.3f})"
            severity = "HIGH"
            
        # 2. Check Bearish Crossover
        elif prev_hist >= 0 and lat_hist < 0:
            alert_type = "BEARISH_CROSSOVER"
            message = f"MACD Line crossed below Signal Line (Histogram: {lat_hist:.3f})"
            severity = "HIGH"
            
        # 3. Check Crossing Momentum Threshold (MACD Line > 5)
        elif prev_macd <= config["momentum_threshold"] and lat_macd > config["momentum_threshold"]:
            alert_type = "MOMENTUM_START"
            message = f"MACD Line crossed above momentum threshold {config['momentum_threshold']:.1f} (Current: {lat_macd:.3f})"
            severity = "CRITICAL"
            
        # 4. Check significant increase in MACD line
        elif macd_diff >= config["min_macd_increase_alert"]:
            alert_type = "MACD_INCREASE"
            message = f"MACD Line increased by {macd_diff:.3f} (Prev: {prev_macd:.3f} -> Lat: {lat_macd:.3f})"
            severity = "MEDIUM"
            
        # 5. Check significant acceleration (Histogram increase)
        elif hist_diff >= config["min_macd_increase_alert"]:
            alert_type = "HISTOGRAM_ACCELERATING"
            message = f"Histogram expanded by {hist_diff:.3f} (Prev: {prev_hist:.3f} -> Lat: {lat_hist:.3f})"
            severity = "MEDIUM"
            
        if alert_type:
            alert = {
                "timestamp": timestamp_str,
                "symbol": symbol,
                "price": lat_price,
                "day_change": lat_day_change,
                "alert_type": alert_type,
                "message": message,
                "severity": severity,
                "macd_line": lat_macd,
                "signal_line": lat_signal,
                "histogram": lat_hist,
                "macd_change": macd_diff,
                "histogram_change": hist_diff,
                "rsi": lat_rsi,
                "volume": lat_vol,
                "average_volume": lat_avg_vol,
                "total_ce_oi": lat_ce_oi,
                "total_pe_oi": lat_pe_oi,
                "pcr": lat_pcr,
                "futures_oi": lat_fut_oi,
                "futures_oi_change_pct": lat_fut_oi_chg,
                "rsi_30": lat_rsi_30,
                "rsi_60": lat_rsi_60,
                "macd_day": lat_macd_day,
                "macd_signal_day": lat_macd_signal_day,
                "macd_hist_day": lat_macd_hist_day,
                "rsi_day": lat_rsi_day,
                "macd_45": lat_macd_45,
                "macd_signal_45": lat_macd_signal_45,
                "macd_hist_45": lat_macd_hist_45
            }
            alert = apply_adaptive_filter(alert, config)
            alert = tag_high_probability_big_mover(alert)
            alerts_triggered.append(alert)
            
            with open(ALERTS_LOG_PATH, "a") as f_log:
                f_log.write(json.dumps(alert) + "\n")
                
            print(f"🔔 [{alert['severity']}] {symbol}: {alert['message']} (Price: ₹{lat_price})")

        # Check Volume Dryup Alert independently
        if is_dryup:
            if not has_alert_today(symbol, "VOLUME_DRYUP"):
                dry_alert = {
                    "timestamp": timestamp_str,
                    "symbol": symbol,
                    "price": lat_price,
                    "day_change": lat_day_change,
                    "alert_type": "VOLUME_DRYUP",
                    "message": f"Volume Dry-up (Vol: {fmt_vol(lat_vol)} vs 10d Avg: {fmt_vol(lat_avg_vol)}, Ratio: {lat_vol/lat_avg_vol*100:.1f}%)",
                    "severity": "INFO",
                    "macd_line": lat_macd,
                    "signal_line": lat_signal,
                    "histogram": lat_hist,
                    "macd_change": macd_diff,
                    "histogram_change": hist_diff,
                    "rsi": lat_rsi,
                    "volume": lat_vol,
                    "average_volume": lat_avg_vol,
                    "total_ce_oi": lat_ce_oi,
                    "total_pe_oi": lat_pe_oi,
                    "pcr": lat_pcr,
                    "futures_oi": lat_fut_oi,
                    "futures_oi_change_pct": lat_fut_oi_chg,
                    "rsi_30": lat_rsi_30,
                    "rsi_60": lat_rsi_60,
                    "macd_day": lat_macd_day,
                    "macd_signal_day": lat_macd_signal_day,
                    "macd_hist_day": lat_macd_hist_day,
                    "rsi_day": lat_rsi_day,
                    "macd_45": lat_macd_45,
                    "macd_signal_45": lat_macd_signal_45,
                    "macd_hist_45": lat_macd_hist_45
                }
                dry_alert = apply_adaptive_filter(dry_alert, config)
                dry_alert = tag_high_probability_big_mover(dry_alert)
                alerts_triggered.append(dry_alert)
                with open(ALERTS_LOG_PATH, "a") as f_log:
                    f_log.write(json.dumps(dry_alert) + "\n")
                print(f"🔔 [{dry_alert['severity']}] {symbol}: {dry_alert['message']}")

        # Check Multiday Accumulation Breakout Alert independently
        has_accum, accum_msg = check_multiday_accumulation(symbol, lat_time, conn)
        is_breakout_today = (
            alert_type in ("BULLISH_CROSSOVER", "MACD_INCREASE", "MOMENTUM_START") or
            (lat_day_change is not None and lat_day_change > 0.5 and lat_vol is not None and lat_avg_vol is not None and (lat_vol / lat_avg_vol) > 1.2)
        )
        if has_accum and is_breakout_today:
            if not has_alert_today(symbol, "MULTIDAY_ACCUMULATION"):
                accum_alert = {
                    "timestamp": timestamp_str,
                    "symbol": symbol,
                    "price": lat_price,
                    "day_change": lat_day_change,
                    "alert_type": "MULTIDAY_ACCUMULATION",
                    "message": f"💎 Multiday Accumulation Breakout: {accum_msg}",
                    "severity": "CRITICAL",
                    "macd_line": lat_macd,
                    "signal_line": lat_signal,
                    "histogram": lat_hist,
                    "macd_change": macd_diff,
                    "histogram_change": hist_diff,
                    "rsi": lat_rsi,
                    "volume": lat_vol,
                    "average_volume": lat_avg_vol,
                    "total_ce_oi": lat_ce_oi,
                    "total_pe_oi": lat_pe_oi,
                    "pcr": lat_pcr,
                    "futures_oi": lat_fut_oi,
                    "futures_oi_change_pct": lat_fut_oi_chg,
                    "rsi_30": lat_rsi_30,
                    "rsi_60": lat_rsi_60,
                    "macd_day": lat_macd_day,
                    "macd_signal_day": lat_macd_signal_day,
                    "macd_hist_day": lat_macd_hist_day,
                    "rsi_day": lat_rsi_day,
                    "macd_45": lat_macd_45,
                    "macd_signal_45": lat_macd_signal_45,
                    "macd_hist_45": lat_macd_hist_45
                }
                accum_alert = apply_adaptive_filter(accum_alert, config)
                accum_alert = tag_high_probability_big_mover(accum_alert)
                alerts_triggered.append(accum_alert)
                with open(ALERTS_LOG_PATH, "a") as f_log:
                    f_log.write(json.dumps(accum_alert) + "\n")
                print(f"🔔 [{accum_alert['severity']}] {symbol}: {accum_alert['message']}")

        # Check High Volume Ratio Alert independently
        if lat_vol is not None and lat_avg_vol is not None and lat_avg_vol > 0:
            vol_ratio = lat_vol / lat_avg_vol
            min_ratio = config.get("min_volume_ratio_alert", 2.0)
            if vol_ratio >= min_ratio:
                if not has_alert_today(symbol, "HIGH_VOLUME"):
                    high_vol_alert = {
                        "timestamp": timestamp_str,
                        "symbol": symbol,
                        "price": lat_price,
                        "day_change": lat_day_change,
                        "alert_type": "HIGH_VOLUME",
                        "message": f"High Volume Alert (Vol: {fmt_vol(lat_vol)} vs 10d Avg: {fmt_vol(lat_avg_vol)}, Ratio: {vol_ratio:.2f}x)",
                        "severity": "HIGH",
                        "macd_line": lat_macd,
                        "signal_line": lat_signal,
                        "histogram": lat_hist,
                        "macd_change": macd_diff,
                        "histogram_change": hist_diff,
                        "rsi": lat_rsi,
                        "volume": lat_vol,
                        "average_volume": lat_avg_vol,
                        "total_ce_oi": lat_ce_oi,
                        "total_pe_oi": lat_pe_oi,
                        "pcr": lat_pcr,
                        "futures_oi": lat_fut_oi,
                        "futures_oi_change_pct": lat_fut_oi_chg,
                        "rsi_30": lat_rsi_30,
                        "rsi_60": lat_rsi_60,
                        "macd_day": lat_macd_day,
                        "macd_signal_day": lat_macd_signal_day,
                        "macd_hist_day": lat_macd_hist_day,
                        "rsi_day": lat_rsi_day,
                        "macd_45": lat_macd_45,
                        "macd_signal_45": lat_macd_signal_45,
                        "macd_hist_45": lat_macd_hist_45
                    }
                    high_vol_alert = apply_adaptive_filter(high_vol_alert, config)
                    high_vol_alert = tag_high_probability_big_mover(high_vol_alert)
                    alerts_triggered.append(high_vol_alert)
                    with open(ALERTS_LOG_PATH, "a") as f_log:
                        f_log.write(json.dumps(high_vol_alert) + "\n")
                    print(f"🔔 [{high_vol_alert['severity']}] {symbol}: {high_vol_alert['message']}")
            
    conn.close()
    
    # Save alerts to database table alerts_triggered
    if alerts_triggered:
        db_alerts = []
        for a in alerts_triggered:
            db_alerts.append((
                a["timestamp"],
                a["symbol"],
                a["price"],
                a.get("day_change"),
                a["alert_type"],
                a["message"],
                a["severity"],
                a["macd_line"],
                a["signal_line"],
                a["histogram"],
                a["macd_change"],
                a["histogram_change"],
                a["rsi"],
                a["volume"],
                a["average_volume"],
                a.get("total_ce_oi"),
                a.get("total_pe_oi"),
                a.get("pcr"),
                a.get("futures_oi"),
                a.get("futures_oi_change_pct"),
                a.get("rsi_30"),
                a.get("rsi_60"),
                a.get("macd_day"),
                a.get("macd_signal_day"),
                a.get("macd_hist_day"),
                a.get("rsi_day"),
                a.get("macd_45"),
                a.get("macd_signal_45"),
                a.get("macd_hist_45")
            ))
        db_manager.insert_alerts(db_alerts)

    # Generate HTML Dashboard
    generate_dashboard(symbols)
    return alerts_triggered

def run_eod_retrospective(date_str=None, force=False):
    db_path = "/Users/sree/macd_momentum_tracker/db/macd_history.db"
    if not os.path.exists(db_path):
        return
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check if table alert_retrospectives exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alert_retrospectives'")
    if not cursor.fetchone():
        conn.close()
        return
        
    # If date_str is provided, run for that specific date. Otherwise scan the last 30 days
    if date_str:
        dates_to_eval = [date_str]
    else:
        threshold = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        cursor.execute("""
            SELECT DISTINCT substr(timestamp, 1, 10) as alert_date 
            FROM alerts_triggered
            WHERE timestamp >= ?
            ORDER BY alert_date ASC
        """, (threshold,))
        dates_to_eval = [row[0] for row in cursor.fetchall()]
        
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    logger.info(f"🔍 [Retrospective] Starting EOD retrospective evaluation. Force evaluate: {force}")
    
    for eval_date in dates_to_eval:
        # If it's today's date, only run if the market is closed (after 15:30) or if forced manually
        if eval_date == today_str and not force:
            if now.hour < 15 or (now.hour == 15 and now.minute < 30):
                continue # Skip today's evaluation for now (market still open)
                
        if force:
            # Delete existing retrospective entries for this date to allow clean re-evaluation and detailed logging
            cursor.execute("DELETE FROM alert_retrospectives WHERE alert_timestamp LIKE ?", (f"{eval_date}%",))
            conn.commit()
            logger.info(f"🔄 [Retrospective] Cleared existing EOD records for {eval_date} to force re-evaluation.")
                
        # Get all alerts for eval_date that do not have a retrospective yet
        cursor.execute("""
            SELECT a.id, a.timestamp, a.symbol, a.price, a.alert_type, a.rsi, a.volume, a.average_volume, a.pcr, a.histogram
            FROM alerts_triggered a
            LEFT JOIN alert_retrospectives r ON a.timestamp = r.alert_timestamp AND a.symbol = r.symbol
            WHERE r.id IS NULL AND a.timestamp LIKE ?
        """, (f"{eval_date}%",))
        alerts = cursor.fetchall()
        
        if not alerts:
            logger.info(f"🔍 [Retrospective] No new alerts found to evaluate for date: {eval_date}")
            continue
            
        logger.info(f"🔍 [Retrospective] Evaluating {len(alerts)} alerts for date: {eval_date}")
            
        # Fetch EOD Nifty price
        cursor.execute("""
            SELECT price FROM macd_records
            WHERE symbol = 'NSE:NIFTY' AND timestamp LIKE ?
            ORDER BY timestamp DESC
            LIMIT 1
        """, (f"{eval_date}%",))
        nifty_eod_row = cursor.fetchone()
        nifty_eod = nifty_eod_row[0] if nifty_eod_row else None
        
        retros_to_insert = []
        
        for alert_id, alert_time, symbol, signal_price, alert_type, rsi, vol, avg_vol, pcr, sig_hist in alerts:
            # Find EOD closing price and indicators for the symbol
            cursor.execute("""
                SELECT price, volume, average_volume, histogram, rsi, pcr FROM macd_records
                WHERE symbol = ? AND timestamp LIKE ?
                ORDER BY timestamp DESC
                LIMIT 1
            """, (symbol, f"{eval_date}%"))
            eod_row = cursor.fetchone()
            if not eod_row:
                continue
                
            eod_price, eod_vol, eod_avg_vol, eod_hist, eod_rsi, eod_pcr = eod_row
            
            # Check if intraday target (+/-1.0%) was achieved after the alert
            cursor.execute("""
                SELECT MAX(price), MIN(price) FROM macd_records
                WHERE symbol = ? AND timestamp LIKE ? AND timestamp >= ?
            """, (symbol, f"{eval_date}%", alert_time))
            ext_row = cursor.fetchone()
            max_after = ext_row[0] if ext_row and ext_row[0] is not None else eod_price
            min_after = ext_row[1] if ext_row and ext_row[1] is not None else eod_price
            max_pct = ((max_after - signal_price) / signal_price) * 100 if signal_price else 0.0
            min_pct = ((min_after - signal_price) / signal_price) * 100 if signal_price else 0.0

            # Calculate percentage change
            pct_change = ((eod_price - signal_price) / signal_price) * 100
            
            # Calculate volume ratios
            sig_vol_ratio = (vol / avg_vol * 100) if (vol is not None and avg_vol and avg_vol > 0) else None
            eod_vol_ratio = (eod_vol / eod_avg_vol * 100) if (eod_vol is not None and eod_avg_vol and eod_avg_vol > 0) else None
            
            # Calculate Nifty index change after signal
            nifty_change = 0.0
            if nifty_eod:
                # Find Nifty price at the time of the alert
                cursor.execute("""
                    SELECT price FROM macd_records
                    WHERE symbol = 'NSE:NIFTY' AND timestamp <= ?
                    ORDER BY timestamp DESC
                    LIMIT 1
                """, (alert_time,))
                nifty_sig_row = cursor.fetchone()
                if nifty_sig_row:
                    nifty_sig = nifty_sig_row[0]
                    nifty_change = ((nifty_eod - nifty_sig) / nifty_sig) * 100
                    
            # Evaluate performance status & reason
            status = "NEUTRAL"
            reason = ""
            
            if alert_type in ("BULLISH_CROSSOVER", "MOMENTUM_START", "MACD_INCREASE", "HISTOGRAM_ACCELERATING", "MULTIDAY_ACCUMULATION"):
                if pct_change >= 0.8:
                    status = "SUCCESS"
                elif pct_change <= -0.5:
                    status = "FAILED"
                    # Determine failure reason
                    if rsi is not None and rsi >= 70:
                        reason = f"🔴 RSI Overbought Exhaustion (RSI: {rsi:.1f} at signal)"
                    elif nifty_change <= -0.3:
                        reason = f"📉 Broader Market Drag (Nifty fell {nifty_change:.2f}% after signal)"
                    elif vol is not None and avg_vol is not None and avg_vol > 0 and (vol / avg_vol) < 0.7:
                        reason = f"💧 Low Vol Follow-through (Vol Ratio: {vol/avg_vol*100:.1f}% at signal)"
                    elif eod_hist is not None and eod_hist < 0:
                        reason = "🔄 MACD Whipsaw (Histogram reversed to negative at EOD)"
                    else:
                        reason = "Consolidation / standard price pullback"
                else:
                    status = "NEUTRAL"
                    reason = "Consolidated within ±0.5% margin"
                    
            elif alert_type == "BEARISH_CROSSOVER":
                if pct_change <= -0.8:
                    status = "SUCCESS"
                elif pct_change >= 0.5:
                    status = "FAILED"
                    # Determine failure reason
                    if rsi is not None and rsi <= 30:
                        reason = f"🟢 RSI Oversold Bounce (RSI: {rsi:.1f} at signal)"
                    elif nifty_change >= 0.3:
                        reason = f"📈 Broader Market Rally (Nifty rose {nifty_change:.2f}% after signal)"
                    elif vol is not None and avg_vol is not None and avg_vol > 0 and (vol / avg_vol) < 0.7:
                        reason = f"💧 Low Vol Follow-through (Vol Ratio: {vol/avg_vol*100:.1f}% at signal)"
                    elif eod_hist is not None and eod_hist > 0:
                        reason = "🔄 MACD Whipsaw (Histogram reversed to positive at EOD)"
                    else:
                        reason = "Consolidation / standard price bounce"
                else:
                    status = "NEUTRAL"
                    reason = "Consolidated within ±0.5% margin"
                    
            elif alert_type == "VOLUME_DRYUP":
                # Breakout signal: we check for price expansion (>1.2% in either direction)
                abs_change = abs(pct_change)
                if abs_change >= 1.2:
                    status = "SUCCESS"
                    direction = "Bullish" if pct_change > 0 else "Bearish"
                    reason = f"⚡ Price breakout achieved ({direction} move of {pct_change:.2f}%)"
                else:
                    status = "NEUTRAL"
                    reason = "Price remained compressed (Breakout pending)"
                    
            elif alert_type == "HIGH_VOLUME":
                # High volume breakout: check for positive close change
                if pct_change >= 0.8:
                    status = "SUCCESS"
                    reason = f"⚡ High volume breakout succeeded (Price change {pct_change:.2f}%)"
                elif pct_change <= -0.5:
                    status = "FAILED"
                    reason = f"🔴 Fake breakout / reversal (Price fell {pct_change:.2f}%)"
                else:
                    status = "NEUTRAL"
                    reason = f"Consolidated within standard range (Price change {pct_change:.2f}%)"
                    
            eval_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            retros_to_insert.append((
                alert_time,
                symbol,
                alert_type,
                signal_price,
                eod_price,
                pct_change,
                status,
                reason,
                eval_time,
                rsi,              # signal_rsi
                eod_rsi,          # eod_rsi
                sig_vol_ratio,    # signal_vol_ratio
                eod_vol_ratio,    # eod_vol_ratio
                pcr,              # signal_pcr
                eod_pcr,          # eod_pcr
                nifty_change,     # nifty_change
                sig_hist,         # signal_hist
                eod_hist          # eod_hist
            ))
            
            log_msg = f"🔍 [Retrospective] Evaluated {symbol} ({alert_type}) | Signal Price: ₹{signal_price:.2f} | EOD Price: ₹{eod_price:.2f} ({pct_change:+.2f}%) | Status: {status}"
            if reason:
                log_msg += f" (Reason: {reason})"
            logger.info(log_msg)
            
        if retros_to_insert:
            db_manager.insert_retrospectives(retros_to_insert)
            logger.info(f"🔍 [Retrospective] Saved {len(retros_to_insert)} evaluated retrospective records to database.")
            try:
                logger.info("🤖 [Retrospective] Triggering AI Optimizer parameter tuning based on new retrospective data...")
                opt_data = run_optimization_analysis()
                if opt_data:
                    rules_path = "/Users/sree/macd_momentum_tracker/db/optimized_rules.json"
                    with open(rules_path, "w") as f:
                        json.dump(opt_data, f, indent=2)
                    logger.info("🤖 [Retrospective] AI Optimizer parameter rules recalculated and saved.")
            except Exception as opt_err:
                logger.error(f"⚠️ [Retrospective] Error running optimization rules update: {opt_err}")
            
    conn.close()

def compute_cpr_for_symbols(conn, symbols):
    """Compute Central Pivot Range (CPR) and narrowband classification from macd_records."""
    cursor = conn.cursor()
    # Only include real trading sessions where price moved (high_p > low_p)
    cursor.execute("""
        SELECT symbol,
               substr(timestamp, 1, 10) AS trade_date,
               MAX(price) AS high_p,
               MIN(price) AS low_p,
               (SELECT m2.price FROM macd_records m2
                WHERE m2.symbol = macd_records.symbol
                  AND substr(m2.timestamp, 1, 10) = substr(macd_records.timestamp, 1, 10)
                ORDER BY m2.timestamp DESC LIMIT 1) AS close_p
        FROM macd_records
        WHERE price IS NOT NULL AND price > 0
        GROUP BY symbol, trade_date
        HAVING MAX(price) > MIN(price)
        ORDER BY symbol, trade_date ASC
    """)
    rows = cursor.fetchall()
    by_sym = {}
    for sym, tdate, high_p, low_p, close_p in rows:
        if sym not in by_sym:
            by_sym[sym] = []
        by_sym[sym].append((tdate, float(high_p), float(low_p), float(close_p)))

    # Latest LTP per symbol (including today's latest tick if any)
    cursor.execute("""
        SELECT symbol, price
        FROM macd_records
        WHERE price IS NOT NULL AND price > 0
        GROUP BY symbol
        HAVING timestamp = MAX(timestamp)
    """)
    latest_ltp = {sym: float(p) for sym, p in cursor.fetchall()}

    results = []
    sym_set = set(symbols) if symbols else set(by_sym.keys())
    for sym in sorted(sym_set):
        history = by_sym.get(sym, [])
        if len(history) < 2:
            continue
        prev_date, h, l, c = history[-2]
        ltp = latest_ltp.get(sym, history[-1][3])

        pp = (h + l + c) / 3.0
        bc = (h + l) / 2.0
        tc = 2.0 * pp - bc
        cpr_top = max(tc, bc)
        cpr_bottom = min(tc, bc)
        cpr_width = abs(tc - bc)
        cpr_width_pct = (cpr_width / pp) * 100.0 if pp > 0 else 0.0

        hist_widths = []
        for _, hh, ll, cc in history[-22:-1]:
            hpp = (hh + ll + cc) / 3.0
            hbc = (hh + ll) / 2.0
            htc = 2.0 * hpp - hbc
            if hpp > 0:
                hist_widths.append((abs(htc - hbc) / hpp) * 100.0)

        if hist_widths:
            le_count = sum(1 for w in hist_widths if w <= cpr_width_pct)
            pct_rank = (le_count / len(hist_widths)) * 100.0
            avg_width_pct = sum(hist_widths) / len(hist_widths)
        else:
            pct_rank = 50.0
            avg_width_pct = cpr_width_pct

        is_narrow = (cpr_width_pct < 0.30) or (pct_rank <= 20.0)
        if cpr_width_pct < 0.15:
            band_type = "ULTRA_NARROW"
        elif is_narrow:
            band_type = "NARROW"
        elif cpr_width_pct < 0.60:
            band_type = "NORMAL"
        else:
            band_type = "WIDE"

        if ltp > cpr_top:
            position = "ABOVE_CPR"
        elif ltp < cpr_bottom:
            position = "BELOW_CPR"
        else:
            position = "INSIDE_CPR"

        results.append({
            "symbol": sym,
            "ltp": round(ltp, 2),
            "prev_date": prev_date,
            "pp": round(pp, 2),
            "cpr_top": round(cpr_top, 2),
            "cpr_bottom": round(cpr_bottom, 2),
            "cpr_width": round(cpr_width, 2),
            "cpr_width_pct": round(cpr_width_pct, 3),
            "avg_width_pct": round(avg_width_pct, 3),
            "pct_rank": round(pct_rank, 1),
            "is_narrow": is_narrow,
            "band_type": band_type,
            "position": position,
        })

    results.sort(key=lambda x: x["cpr_width_pct"])
    return results

def generate_dashboard(symbols):
    config = load_config()
    alert_types_meta = [
        ("MULTIDAY_ACCUMULATION", "💎 Multiday Accumulation Breakout"),
        ("BULLISH_CROSSOVER", "🐂 Bullish Crossover"),
        ("BEARISH_CROSSOVER", "🐻 Bearish Crossover"),
        ("MOMENTUM_START", "🔥 Momentum Start (Critical)"),
        ("VOLUME_DRYUP", "💧 Volume Dry-up"),
        ("HIGH_VOLUME", "📊 High Volume Alert"),
        ("MACD_INCREASE", "📈 MACD Line Increase"),
        ("HISTOGRAM_ACCELERATING", "🚀 Histogram Acceleration")
    ]
    
    sound_cards_html = ""
    for atype, display in alert_types_meta:
        sound_cards_html += f"""
        <div style="background: rgba(15, 23, 42, 0.4); border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 12px;">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
                <label style="font-weight: bold; color: #fff; display: flex; align-items: center; gap: 8px; cursor: pointer; font-size: 13px;">
                    <input type="checkbox" id="cfg-sound-enabled-{atype}" style="width: 16px; height: 16px; cursor: pointer; accent-color: var(--primary);"> {display}
                </label>
                <button onclick="testTone('{atype}')" class="btn-reset-filters" style="padding: 4px 10px; font-size: 11px;">⚡ Test Tone</button>
            </div>
            <div style="display: grid; grid-template-columns: 1fr; gap: 8px;">
                <div class="form-group" style="margin-bottom: 4px;">
                    <label style="font-size: 11px; color: var(--text-muted); display: block; margin-bottom: 4px;">Sound Preset / Alert Tone</label>
                    <select id="sound-type-{atype}" onchange="toggleCustomSoundInputs('{atype}')" style="width: 100%; max-width: 100%; background:#1e293b; color:#fff; border:1px solid var(--border); border-radius:6px; padding:6px; font-size:12px; outline:none;">
                        <option value="chirp">Chirp (Ascending)</option>
                        <option value="warning">Warning Buzz (Descending)</option>
                        <option value="siren">Siren (Alert)</option>
                        <option value="double-chirp">Double Chirp</option>
                        <option value="tada">Tada Fanfare</option>
                        <option value="bell">Bell Chime</option>
                        <option value="beep">Simple Beep</option>
                        <option value="beep-low">Low Beep</option>
                        <option value="double-beep">Double Beep</option>
                        <option value="buzz">Low Buzz</option>
                        <option value="custom">🛠️ Custom Notes</option>
                        <option value="none">Disabled</option>
                    </select>
                </div>
                <div id="custom-fields-{atype}" style="display: none; background: rgba(0,0,0,0.25); padding: 10px; border-radius: 8px; border: 1px dashed var(--border);">
                    <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px;">
                        <div class="form-group" style="margin-bottom: 0;">
                            <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 2px;">Frequencies (Hz, csv)</label>
                            <input type="text" id="sound-freq-{atype}" placeholder="523.25, 659.25" style="width: 100%; font-size:11px; padding:4px 6px; background:#0f172a; border:1px solid var(--border); color:#fff; border-radius:4px;">
                        </div>
                        <div class="form-group" style="margin-bottom: 0;">
                            <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 2px;">Durations (sec, csv)</label>
                            <input type="text" id="sound-dur-{atype}" placeholder="0.1, 0.15" style="width: 100%; font-size:11px; padding:4px 6px; background:#0f172a; border:1px solid var(--border); color:#fff; border-radius:4px;">
                        </div>
                        <div class="form-group" style="margin-bottom: 0;">
                            <label style="font-size: 10px; color: var(--text-muted); display: block; margin-bottom: 2px;">Waveform</label>
                            <select id="sound-wave-{atype}" style="width: 100%; background:#0f172a; color:#fff; border:1px solid var(--border); border-radius:4px; padding:4px; font-size:11px; outline:none;">
                                <option value="sine">sine (pure)</option>
                                <option value="triangle">triangle (soft)</option>
                                <option value="sawtooth">sawtooth (buzz)</option>
                                <option value="square">square (retro)</option>
                            </select>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """
    db_path = os.path.join(BASE_DIR, "db/macd_history.db")
    
    if not os.path.exists(db_path):
        return
        
    vol_ratios_data = {}
    vol_ratios_path = os.path.join(BASE_DIR, "vol_ratios.json")
    if os.path.exists(vol_ratios_path):
        try:
            with open(vol_ratios_path, "r") as f_vr:
                vol_ratios_data = json.load(f_vr)
        except Exception as e_vr:
            print(f"Error loading vol_ratios.json: {e_vr}")
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Fetch latest 2 records for all symbols to evaluate trends
    latest_snapshot = []
    multiday_accum_status = {}
    for symbol in symbols:
        cursor.execute("""
            SELECT timestamp, price, macd_line, signal_line, histogram, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, day_change, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45
            FROM macd_records
            WHERE symbol = ?
            ORDER BY timestamp DESC
            LIMIT 2
        """, (symbol,))
        rows = cursor.fetchall()
        if rows:
            latest_snapshot.append((symbol, rows))
            lat_time = rows[0][0]
            has_accum, accum_msg = check_multiday_accumulation(symbol, lat_time, conn)
            multiday_accum_status[symbol] = (has_accum, accum_msg)
            
    # Fetch EOD retrospectives from database
    retros_rows = []
    try:
        cursor.execute("""
            SELECT alert_timestamp, symbol, alert_type, signal_price, eod_price, pct_change, status, failure_reason, eval_timestamp,
                   signal_rsi, eod_rsi, signal_vol_ratio, eod_vol_ratio, signal_pcr, eod_pcr, nifty_change, signal_hist, eod_hist, id
            FROM alert_retrospectives
            ORDER BY alert_timestamp DESC
            LIMIT 300
        """)
        retros_rows = cursor.fetchall()
    except Exception as e:
        print(f"Error loading retrospectives: {e}")
             
    # Compute HighBeta_ORB15 + Bear_ORB15 + Bull/Bear Coiled Radars + 09:30 Snipers + Walk-Forward ML + Gold Summary
    edge_alerts_data = []
    sniper_payload = {"radar_asof": "", "radar": [], "sniper": [], "bear_radar": [], "bear_sniper": []}
    edge_meta_payload = {"regime_info": {}, "model_meta": {}, "bear_model_meta": {}}
    gold_payload = {}
    try:
        import edge_engine
        payload = edge_engine.compute_dashboard_edge_payload(symbols, conn)
        edge_alerts_data = sorted(
            payload.get("orb15_tickets", []) + payload.get("bear_orb15_tickets", []),
            key=lambda r: r[0],
            reverse=True,
        )
        sniper_payload = {
            "radar_asof": payload.get("radar_asof", ""),
            "radar": payload.get("radar_rows", []),
            "sniper": payload.get("sniper_tickets", []),
            "bear_radar": payload.get("bear_radar_rows", []),
            "bear_sniper": payload.get("bear_sniper_tickets", []),
        }
        edge_meta_payload = {
            "regime_info": payload.get("regime_info", {}),
            "model_meta": payload.get("model_meta", {}),
            "bear_model_meta": payload.get("bear_model_meta", {}),
        }
        gold_payload = payload.get("gold_payload", {})
    except Exception as e_edge:
        print(f"Error loading edge scanner alerts: {e_edge}")
    edge_alerts_json_str = json.dumps(edge_alerts_data, separators=(',', ':'))
    sniper_payload_json_str = json.dumps(sniper_payload, separators=(',', ':'))
    edge_meta_json_str = json.dumps(edge_meta_payload, separators=(',', ':'))
    gold_payload_json_str = json.dumps(gold_payload, separators=(',', ':'))

    cpr_data = compute_cpr_for_symbols(conn, symbols)
    cpr_total_count = len(cpr_data)
    cpr_narrow_count = sum(1 for r in cpr_data if r["is_narrow"])
    cpr_ultra_count = sum(1 for r in cpr_data if r["band_type"] == "ULTRA_NARROW")
    cpr_rows_html = ""
    for rank_idx, r in enumerate(cpr_data, start=1):
        if r["band_type"] == "ULTRA_NARROW":
            band_badge = '<span style="background:rgba(245,158,11,0.2);color:#fbbf24;border:1px solid rgba(245,158,11,0.45);padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;">🔥 ULTRA NARROW</span>'
        elif r["band_type"] == "NARROW":
            band_badge = '<span style="background:rgba(16,185,129,0.18);color:#34d399;border:1px solid rgba(16,185,129,0.4);padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;">✅ NARROW</span>'
        elif r["band_type"] == "NORMAL":
            band_badge = '<span style="background:rgba(148,163,184,0.14);color:#94a3b8;padding:2px 8px;border-radius:999px;font-size:11px;">NORMAL</span>'
        else:
            band_badge = '<span style="background:rgba(239,68,68,0.14);color:#f87171;padding:2px 8px;border-radius:999px;font-size:11px;">WIDE</span>'

        if r["position"] == "ABOVE_CPR":
            pos_badge = '<span style="color:#34d399;font-weight:600;">▲ Above CPR</span>'
        elif r["position"] == "BELOW_CPR":
            pos_badge = '<span style="color:#f87171;font-weight:600;">▼ Below CPR</span>'
        else:
            pos_badge = '<span style="color:#fbbf24;font-weight:600;">◆ Inside CPR</span>'

        cpr_rows_html += (
            f'<tr class="cpr-row" data-sym="{r["symbol"].lower()}" data-band="{r["band_type"]}" data-narrow="{"1" if r["is_narrow"] else "0"}" data-pos="{r["position"]}">'
            f'<td style="font-weight:700;color:#94a3b8;">#{rank_idx}</td>'
            f'<td style="font-weight:700;">{r["symbol"]}</td>'
            f'<td>₹{r["ltp"]:.2f}</td>'
            f'<td>₹{r["pp"]:.2f}</td>'
            f'<td>₹{r["cpr_top"]:.2f}</td>'
            f'<td>₹{r["cpr_bottom"]:.2f}</td>'
            f'<td>₹{r["cpr_width"]:.2f}</td>'
            f'<td style="font-weight:700;color:{"#34d399" if r["is_narrow"] else "#e2e8f0"};">{r["cpr_width_pct"]:.3f}%</td>'
            f'<td>{r["avg_width_pct"]:.3f}%</td>'
            f'<td>{r["pct_rank"]:.0f}%</td>'
            f'<td>{band_badge}</td>'
            f'<td>{pos_badge}</td>'
            f'<td style="color:#94a3b8;font-size:12px;">{r["prev_date"]}</td>'
            f'</tr>'
        )
    if not cpr_rows_html:
        cpr_rows_html = '<tr><td colspan="12" style="text-align:center;color:#94a3b8;padding:24px;">Not enough historical sessions in macd_records to compute CPR yet.</td></tr>'

    conn.close()
    
    # Run AI Optimizer analysis
    opt_data = run_optimization_analysis()
    if opt_data:
        try:
            rules_path = "/Users/sree/macd_momentum_tracker/db/optimized_rules.json"
            with open(rules_path, "w") as f:
                json.dump(opt_data, f, indent=2)
        except Exception as opt_err:
            print(f"  ⚠️ Error saving AI Optimizer rules JSON: {opt_err}")
    symbol_rules_html = ""
    symbols_dict = opt_data.get("symbols", {})
    if not symbols_dict:
        symbol_rules_html = """
        <div style="text-align: center; padding: 24px; color: var(--text-muted); font-size: 13px; background: rgba(15, 23, 42, 0.4); border: 1px solid var(--border); border-radius: 8px;">
            No custom symbol-specific patterns discovered yet. Insufficient history per symbol (needs at least 3 trials per stock).
        </div>
        """
    else:
        symbol_rules_html = """
        <div class="table-wrap" style="max-height: 250px; overflow-y: auto;">
            <table>
                <thead>
                    <tr>
                        <th>Symbol</th>
                        <th>Alert Type</th>
                        <th>Custom Rule Condition</th>
                        <th>Success Rate Impact</th>
                        <th>Trials</th>
                    </tr>
                </thead>
                <tbody>
        """
        for symbol, rules in sorted(symbols_dict.items()):
            for alert_type, rule in sorted(rules.items()):
                type_disp = alert_type.replace("_", " ")
                symbol_rules_html += f"""
                <tr>
                    <td style="font-weight: bold; color: #fff;">{symbol}</td>
                    <td style="font-size: 12px; font-weight: 600;">{type_disp}</td>
                    <td><code style="color: #60a5fa; font-family: monospace; font-size: 12px;">{rule.get("condition")}</code></td>
                    <td><span style="color: #10b981; font-weight: bold; font-size: 11px;">{rule.get("impact")}</span></td>
                    <td style="color: var(--text-muted); font-size: 11px;">{rule.get("sample_size")}</td>
                </tr>
                """
        symbol_rules_html += """
                </tbody>
            </table>
        </div>
        """

    rules_html = ""
    rules_dict = opt_data.get("rules", {})
    for alert_type, rule in rules_dict.items():
        type_display = alert_type.replace("_", " ")
        impact_color = "#3b82f6"
        if "→" in rule.get("impact", ""):
            impact_color = "#10b981"
            
        badge_style = f"background: {impact_color}18; color: {impact_color}; border: 1px solid {impact_color}30;"
        
        rules_html += f"""
        <div class="card" style="margin-bottom: 16px; border-left: 4px solid {impact_color};">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
                <div>
                    <span style="font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); font-weight: bold;">Alert Type</span>
                    <h3 style="font-family: 'Outfit', sans-serif; font-size: 17px; color: #fff; margin-top: 2px;">{type_display}</h3>
                </div>
                <span style="{badge_style} font-weight: bold; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-family: 'Outfit', sans-serif;">
                    {rule.get("impact")}
                </span>
            </div>
            
            <div style="margin-bottom: 12px; font-size: 13px; color: #cbd5e1;">
                <strong>Filter Name:</strong> {rule.get("rule_name")}<br>
                <span style="color: var(--text-muted); font-size: 12px;">{rule.get("desc")}</span>
            </div>
            
            <div style="display: flex; justify-content: space-between; align-items: center; background: #0f172a; padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border);">
                <div>
                    <span style="font-size: 9px; text-transform: uppercase; color: var(--text-muted); display: block;">Active Check</span>
                    <code style="color: #60a5fa; font-family: monospace; font-size: 12px; font-weight: bold;">{rule.get("condition")}</code>
                </div>
                <div style="text-align: right;">
                    <span style="font-size: 9px; text-transform: uppercase; color: var(--text-muted); display: block;">EOD Target Metric</span>
                    <span style="color: #fbbf24; font-size: 11px; font-weight: 600;">{rule.get("metrics")}</span>
                </div>
            </div>
        </div>
        """
        
    ai_status_banner = ""
    sample_size = opt_data.get("sample_size", 0)
    is_dynamic = opt_data.get("is_dynamic", False) and sample_size >= 5
    
    if not is_dynamic:
        ai_status_banner = f"""
        <div style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 8px; padding: 16px; margin-bottom: 24px; color: #cbd5e1; font-size: 13px; display: flex; align-items: center; gap: 16px;">
            <div style="font-size: 24px;">📚</div>
            <div>
                <strong>Awaiting More Local Backtest Data:</strong> Showing default expert-prescribed rules. 
                The system requires at least <strong>5</strong> non-neutral EOD retrospectives to activate dynamic learning (current trials: <strong>{sample_size}</strong>). 
                Once the threshold is met, the AI will automatically test RSI, Volume, PCR, and Futures OI parameters to find optimal filters.
            </div>
        </div>
        """
    else:
        ai_status_banner = f"""
        <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 16px; margin-bottom: 24px; color: #cbd5e1; font-size: 13px; display: flex; align-items: center; gap: 16px;">
            <div style="font-size: 24px;">🤖</div>
            <div>
                <strong>Inbuilt Intelligence Optimizer Active:</strong> Dynamically analyzing and optimizing parameters based on <strong>{sample_size}</strong> EOD retrospective trials.
                Recommendations are updated daily on market close to filter out historical whipsaws and increase the alert success rate.
            </div>
        </div>
        """
        
    decoder_html = '<div class="card"><h2>🧬 Algo Decoder</h2><p style="color:#9ca3af;">Loading...</p></div>'
    algo70_json_str = '{"asof":"","scanned":0,"items":[]}'
    try:
        import decoder_panel
        decoder_html, algo70_json_str = decoder_panel.render_decoder_and_payload(symbols=symbols, conn=conn)
    except Exception as _dec_err:
        decoder_html = f'<div class="card"><h2>🧬 Algo Decoder Error</h2><pre style="color:#fca5a5;">{_dec_err}</pre></div>'

    ai_status_badge = '<span style="background: rgba(16, 185, 129, 0.2); color: #10b981; padding: 4px 10px; border-radius: 20px; font-weight: bold; font-size: 12px;">ACTIVE</span>' if config.get("enable_adaptive_ai_filters", False) else '<span style="background: rgba(156, 163, 175, 0.2); color: #9ca3af; padding: 4px 10px; border-radius: 20px; font-weight: bold; font-size: 12px;">DISABLED (MONITORING ONLY)</span>'
    is_ai_active = config.get("enable_adaptive_ai_filters", False)
    is_ai_active_js = "true" if is_ai_active else "false"
    ai_btn_bg = "#ef4444" if is_ai_active else "#10b981"
    ai_btn_text = "🔴 Stop AI Optimization" if is_ai_active else "🟢 Start AI Optimization"

    ai_html = f"""
    <div class="card" style="margin-bottom: 24px; display: flex; justify-content: space-between; align-items: center; background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 20px;">
        <div>
            <h2 style="font-family: 'Outfit', sans-serif; font-size: 20px; color: #fff; margin-bottom: 4px; display: flex; align-items: center; gap: 8px;">
                🤖 Inbuilt AI Optimizer & Parameter Tuning {ai_status_badge}
            </h2>
            <p style="font-size: 12px; color: var(--text-muted); margin-bottom: 0;">
                Learns from local trade retrospectives to formulate filters that suppress false signals (low-conviction whipsaws).
            </p>
        </div>
        <button id="btn-toggle-ai-opt" onclick="toggleAISuppression({is_ai_active_js})"
                style="background: {ai_btn_bg}; color: white; border: none; padding: 8px 16px; border-radius: 8px; font-weight: bold; cursor: pointer; transition: all 0.2s; font-family: inherit;">
            {ai_btn_text}
        </button>
    </div>
    
    {ai_status_banner}
    
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 24px;">
        <div>
            <h2 style="font-size: 15px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-bottom: 12px;">⚡ Active Filter Rules & Recommendations</h2>
            {rules_html}
        </div>
        
        <div class="card" style="height: fit-content;">
            <h3 style="font-family: 'Outfit', sans-serif; font-size: 18px; color: #fff; margin-bottom: 12px;">❓ How it works</h3>
            <div style="font-size: 13px; color: #cbd5e1; line-height: 1.6; display: flex; flex-direction: column; gap: 12px;">
                <p>
                    1. <strong>Data Collection:</strong> Every day after 3:30 PM market close, the EOD Retrospective checks how signals performed and saves the outcome (SUCCESS/FAILED/NEUTRAL) in the database.
                </p>
                <p>
                    2. <strong>Optimization Engine:</strong> The optimizer joins these outcomes with the indicator values (RSI, PCR, Volume, Futures OI) captured at the exact moment of the trigger.
                </p>
                <p>
                    3. <strong>Parameter Tuning:</strong> It tests multiple logical filters (e.g., volume ratio floor, RSI ceilings, PCR ranges) to see if applying them would have filtered out historical losses while keeping winning trades.
                </p>
                <p>
                    4. <strong>Conviction Downgrading:</strong> If <em>"Enable Adaptive AI Filtering"</em> is toggled in the configurations, future signals that fail these rules are flagged as <code>LOW CONVICTION</code>.
                </p>
                <div style="border-top: 1px solid var(--border); padding-top: 12px; margin-top: 8px;">
                    <strong style="color: #fbbf24;">💡 Direct Benefit:</strong> This allows you to completely filter out low-liquidity spikes or overbought momentum exhaustion traps dynamically, optimizing your win rate without manually tweaking code configurations.
                </div>
            </div>
        </div>
    </div>
    
    <div class="card" style="margin-top: 24px;">
        <h3 style="font-family: 'Outfit', sans-serif; font-size: 18px; color: #fff; margin-bottom: 4px; display: flex; align-items: center; gap: 8px;">
            🎯 Symbol-Specific Performance Profiles
        </h3>
        <p style="font-size: 12px; color: var(--text-muted); margin-bottom: 16px;">
            Custom parameter thresholds learned by the AI for individual stocks based on their unique volatility and liquidity behaviors.
        </p>
        {symbol_rules_html}
    </div>
    """

    # Process retrospectives by date
    retros_by_date = {}
    for r in retros_rows:
        alert_time, symbol, alert_type, signal_price, eod_price, pct_change, status, reason, eval_time = r[:9]
        date_part = alert_time.split()[0]
        if date_part not in retros_by_date:
            retros_by_date[date_part] = {
                "success": 0,
                "failed": 0,
                "neutral": 0,
                "total": 0,
                "items": []
            }
        
        retros_by_date[date_part]["total"] += 1
        if status == "SUCCESS":
            retros_by_date[date_part]["success"] += 1
        elif status == "FAILED":
            retros_by_date[date_part]["failed"] += 1
        else:
            retros_by_date[date_part]["neutral"] += 1
            
        retros_by_date[date_part]["items"].append(r)
        
    is_retro_active = config.get("enable_eod_retrospective", True)
    is_retro_active_js = "true" if is_retro_active else "false"
    retro_status_badge = '<span style="background: rgba(16, 185, 129, 0.2); color: #10b981; padding: 4px 10px; border-radius: 20px; font-weight: bold; font-size: 12px;">ACTIVE</span>' if is_retro_active else '<span style="background: rgba(156, 163, 175, 0.2); color: #9ca3af; padding: 4px 10px; border-radius: 20px; font-weight: bold; font-size: 12px;">DISABLED</span>'
    retro_btn_bg = "#ef4444" if is_retro_active else "#10b981"
    retro_btn_text = "🔴 Stop EOD Retrospection" if is_retro_active else "🟢 Start EOD Retrospection"
    
    retro_control_html = f"""
    <div class="card" style="margin-bottom: 24px; display: flex; justify-content: space-between; align-items: center; background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 20px;">
        <div>
            <h3 style="font-family: 'Outfit', sans-serif; font-size: 16px; color: #fff; margin-bottom: 4px; display: flex; align-items: center; gap: 8px;">
                🔄 EOD Retrospective Runner {retro_status_badge}
            </h3>
            <p style="font-size: 12px; color: var(--text-muted); margin-bottom: 0;">
                If enabled, the tracker will automatically grade and backtest signals against closing prices every day after 3:30 PM.
            </p>
        </div>
        <div style="display: flex; gap: 12px;">
            <button id="btn-force-retro" onclick="triggerForceRetrospective()"
                    style="background: #3b82f6; color: white; border: none; padding: 8px 16px; border-radius: 8px; font-weight: bold; cursor: pointer; transition: all 0.2s; font-family: inherit;">
                ⚡ Run Retrospective Now
            </button>
            <button id="btn-toggle-retro" onclick="toggleEODRetrospective({is_retro_active_js})"
                    style="background: {retro_btn_bg}; color: white; border: none; padding: 8px 16px; border-radius: 8px; font-weight: bold; cursor: pointer; transition: all 0.2s; font-family: inherit;">
                {retro_btn_text}
            </button>
        </div>
    </div>
    """

    retro_html = ""
    if not retros_by_date:
        retro_html = """
        <div style="text-align: center; padding: 40px; color: var(--text-muted);">
            <h3>🔍 No EOD Retrospective evaluations run yet.</h3>
            <p style="margin-top: 8px; font-size: 13px;">EOD Retrospectives run automatically daily after 3:30 PM (15:30) market close, evaluating all intraday signals against closing prices.</p>
        </div>
        """
    else:
        for date_str, data in sorted(retros_by_date.items(), reverse=True):
            total = data["total"]
            success = data["success"]
            failed = data["failed"]
            neutral = data["neutral"]
            
            evaluated_total = success + failed
            win_rate = (success / evaluated_total * 100) if evaluated_total > 0 else 0.0
            win_rate_str = f"{win_rate:.1f}%" if evaluated_total > 0 else "N/A"
            
            status_color = "#10b981" if win_rate >= 60 else "#eab308" if win_rate >= 40 else "#ef4444"
            if evaluated_total == 0:
                status_color = "var(--text-muted)"
                
            item_rows = ""
            for item in data["items"]:
                alert_time, symbol, alert_type, sig_price, eod_price, pct_change, status, reason, eval_time, \
                sig_rsi, eod_rsi, sig_vol_ratio, eod_vol_ratio, sig_pcr, eod_pcr, nifty_change, sig_hist, eod_hist, item_id = item
                
                status_badge_color = "#10b981" if status == "SUCCESS" else "#ef4444" if status == "FAILED" else "#9ca3af"
                change_style = "color: #10b981;" if pct_change > 0 else "color: #ef4444;" if pct_change < 0 else "color: var(--text-muted);"
                alert_type_display = alert_type.replace("_", " ")
                
                # Format EOD values for display
                disp_sig_rsi = f"{sig_rsi:.1f}" if sig_rsi is not None else "—"
                disp_eod_rsi = f"{eod_rsi:.1f}" if eod_rsi is not None else "—"
                disp_sig_vol = f"{sig_vol_ratio:.1f}%" if sig_vol_ratio is not None else "—"
                disp_eod_vol = f"{eod_vol_ratio:.1f}%" if eod_vol_ratio is not None else "—"
                disp_sig_pcr = f"{sig_pcr:.2f}" if sig_pcr is not None else "—"
                disp_eod_pcr = f"{eod_pcr:.2f}" if eod_pcr is not None else "—"
                disp_sig_hist = f"{sig_hist:.3f}" if sig_hist is not None else "—"
                disp_eod_hist = f"{eod_hist:.3f}" if eod_hist is not None else "—"
                disp_nifty_change = f"{nifty_change:+.2f}%" if nifty_change is not None else "—"
                
                item_rows += f"""
                <tr onclick="toggleItemDetails('{item_id}')" style="cursor: pointer;" class="retro-row">
                    <td>{alert_time.split()[1]}</td>
                    <td style="font-weight: bold; color: #fff;">{symbol}</td>
                    <td style="font-size: 12px; font-weight: 600;">{alert_type_display}</td>
                    <td>₹{sig_price:.2f}</td>
                    <td>₹{eod_price:.2f}</td>
                    <td style="{change_style} font-weight: bold;">{pct_change:+.2f}%</td>
                    <td><span style="background: {status_badge_color}20; color: {status_badge_color}; font-weight: bold; padding: 2px 8px; border-radius: 4px; font-size: 11px;">{status}</span></td>
                    <td style="color: #cbd5e1; font-size: 12px; display: flex; align-items: center; gap: 6px;">
                        <span>{reason or 'N/A'}</span>
                        <span style="color: #60a5fa; font-size: 10px; text-decoration: underline;">Inspect ➔</span>
                    </td>
                </tr>
                <tr id="details-{item_id}" style="display: none; background: rgba(30, 41, 59, 0.25);">
                    <td colspan="8" style="padding: 16px; border: 1px dashed rgba(255,255,255,0.05); border-radius: 8px;">
                        <div style="display: grid; grid-template-columns: 2fr 3fr; gap: 20px;">
                            <div class="card" style="background: rgba(15, 23, 42, 0.4); border: 1px solid var(--border); padding: 14px; margin: 0; display: flex; flex-direction: column; justify-content: space-between;">
                                <div>
                                    <h4 style="margin: 0 0 8px 0; color: #fff; font-size: 13px; font-family: 'Outfit', sans-serif;">🔍 Diagnostic Assessment</h4>
                                    <p style="font-size: 12px; color: var(--text-muted); margin: 0 0 12px 0; line-height: 1.5;">
                                        Generated at <strong>{alert_time.split()[1]}</strong>. Graded against EOD close to determine signal strength.
                                    </p>
                                </div>
                                <div style="background: {status_badge_color}10; border-left: 4px solid {status_badge_color}; padding: 10px; border-radius: 4px;">
                                    <strong style="color: {status_badge_color}; font-size: 12px; display: block; margin-bottom: 2px;">Result: {status}</strong>
                                    <span style="color: #cbd5e1; font-size: 11px;">{reason or 'Signal behaved within expected parameters.'}</span>
                                </div>
                            </div>
                            
                            <div class="card" style="background: rgba(15, 23, 42, 0.4); border: 1px solid var(--border); padding: 14px; margin: 0;">
                                <h4 style="margin: 0 0 10px 0; color: #fff; font-size: 13px; font-family: 'Outfit', sans-serif;">📊 Signal vs. EOD Metrics</h4>
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; text-align: center; border-bottom: 1px solid var(--border); padding-bottom: 4px; margin-bottom: 4px; font-weight: bold; color: var(--text-muted);">
                                    <div style="text-align: left;">Metric</div>
                                    <div>Signal Time</div>
                                    <div>EOD Close</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">Price</div>
                                    <div style="color: #cbd5e1;">₹{sig_price:.2f}</div>
                                    <div style="font-weight: bold; {change_style}">₹{eod_price:.2f} ({pct_change:+.2f}%)</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">RSI</div>
                                    <div style="color: #cbd5e1;">{disp_sig_rsi}</div>
                                    <div style="color: #cbd5e1;">{disp_eod_rsi}</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">Vol Ratio</div>
                                    <div style="color: #cbd5e1;">{disp_sig_vol}</div>
                                    <div style="color: #cbd5e1;">{disp_eod_vol}</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">Option PCR</div>
                                    <div style="color: #cbd5e1;">{disp_sig_pcr}</div>
                                    <div style="color: #cbd5e1;">{disp_eod_pcr}</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">MACD Hist</div>
                                    <div style="color: #cbd5e1;">{disp_sig_hist}</div>
                                    <div style="color: #cbd5e1;">{disp_eod_hist}</div>
                                </div>
                                
                                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; font-size: 11px; padding: 3px 0; align-items: center; border-top: 1px dashed var(--border); margin-top: 2px; padding-top: 4px;">
                                    <div style="text-align: left; font-weight: bold; color: #fff;">Nifty Index</div>
                                    <div style="color: var(--text-muted);">Signal Time</div>
                                    <div style="font-weight: bold; color: { '#10b981' if (nifty_change is not None and nifty_change > 0) else '#ef4444' if (nifty_change is not None and nifty_change < 0) else 'var(--text-muted)' };">{disp_nifty_change}</div>
                                </div>
                            </div>
                        </div>
                    </td>
                </tr>
                """
                
            retro_html += f"""
            <div class="card" style="margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center; cursor: pointer;" onclick="toggleCollapse('{date_str}')">
                    <div>
                        <h3 style="font-family: 'Outfit', sans-serif; font-size: 16px; color: #fff;">📅 Market Date: {date_str}</h3>
                        <div style="display: flex; gap: 12px; margin-top: 4px; font-size: 12px; color: var(--text-muted);">
                            <span>Total Signals: <strong>{total}</strong></span> |
                            <span style="color: #4ade80;">Success: <strong>{success}</strong></span> |
                            <span style="color: #f87171;">Failed: <strong>{failed}</strong></span> |
                            <span style="color: #9ca3af;">Neutral: <strong>{neutral}</strong></span>
                        </div>
                    </div>
                    <div style="text-align: right; display: flex; align-items: center; gap: 16px;">
                        <div>
                            <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">EOD Win Rate</span>
                            <span style="color: {status_color}; font-size: 20px; font-weight: 800; font-family: 'Outfit', sans-serif;">{win_rate_str}</span>
                        </div>
                        <span id="arrow-{date_str}" style="font-size: 18px; color: var(--text-muted); transition: transform 0.2s;">▼</span>
                    </div>
                </div>
                
                <div id="content-{date_str}" style="display: none; margin-top: 16px; border-top: 1px solid var(--border); padding-top: 16px;">
                    <div class="table-wrap" style="max-height: 350px;">
                        <table>
                            <thead>
                                <tr>
                                    <th>Signal Time</th>
                                    <th>Symbol</th>
                                    <th>Signal Type</th>
                                    <th>Signal Price</th>
                                    <th>EOD Close</th>
                                    <th>Change %</th>
                                    <th>Outcome</th>
                                    <th>Post-Mortem Analysis / Reason</th>
                                </tr>
                            </thead>
                            <tbody>
                                {item_rows}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
            """
            
    # Sort snapshot by latest MACD Line descending
    latest_snapshot.sort(key=lambda x: x[1][0][2] if x[1] and x[1][0][2] is not None else -999999, reverse=True)
    
    # Load recent alerts
    recent_alerts = get_latest_alerts_from_log(50)
    recent_alerts_large = get_latest_alerts_from_log(4000)
    alerts_json_str = json.dumps(recent_alerts_large)
    tracker_logs_text = get_latest_tracker_logs(300)
    
    # Get DB size on disk
    size_mb = db_manager.get_db_size_mb()
    if size_mb < 1.0:
        size_str = f"{size_mb * 1024:.1f} KB"
    else:
        size_str = f"{size_mb:.2f} MB"
    
    # Build HTML rows for recent alerts
    alert_rows = ""
    for a in recent_alerts:
        sev_color = "#ef4444" if a["severity"] == "CRITICAL" else "#f97316" if a["severity"] == "HIGH" else "#eab308" if a["severity"] == "MEDIUM" else "#9ca3af" if a["severity"] == "LOW_CONVICTION" else "#3b82f6"
        rsi_val = a.get("rsi")
        rsi_str = f"{rsi_val:.1f}" if rsi_val is not None else "—"
        alert_rows += f"""
        <tr>
            <td>{a["timestamp"]}</td>
            <td style="font-weight: bold; color: #fff;">{a["symbol"]}</td>
            <td>₹{a["price"]:.2f}</td>
            <td><span style="color: {sev_color}; font-weight: bold; background: {sev_color}18; padding: 2px 8px; border-radius: 12px; font-size: 11px;">{a["severity"]}</span></td>
            <td>{a["alert_type"]}</td>
            <td style="color: #cbd5e1;">{a["message"]}</td>
            <td>{a["macd_line"]:.3f}</td>
            <td>{rsi_str}</td>
        </tr>
        """
        
    # Build HTML rows for all symbols snapshot
    snapshot_rows = ""
    buildup_rows = ""
    dryup_list = []
    next_day_candidate_rows = ""
    next_day_count = 0
    for s_info in latest_snapshot:
        sym, rows = s_info
        if not rows:
            continue
            
        latest = rows[0]
        t_stamp, s_price, s_macd, s_sig, s_hist, s_rsi, s_vol, s_avg_vol, s_ce_oi, s_pe_oi, s_pcr, s_fut_oi, s_fut_oi_chg, s_day_chg, s_rsi_30, s_rsi_60, s_macd_day, s_macd_sig_day, s_macd_hist_day, s_rsi_day, s_macd_45, s_sig_45, s_hist_45 = latest
        
        # Format daily price change
        day_chg_str = "—"
        day_chg_style = "color: #cbd5e1;"
        if s_day_chg is not None:
            day_chg_str = f"{s_day_chg:+.2f}%"
            if s_day_chg > 0:
                day_chg_style = "color: #10b981; font-weight: bold;"
            elif s_day_chg < 0:
                day_chg_style = "color: #ef4444; font-weight: bold;"
        
        if s_macd is None:
            continue
            
        # Calculate MACD Trend (15m change)
        trend_str = "—"
        trend_style = "color: var(--text-muted);"
        macd_change = 0.0
        has_prev = False
        if len(rows) >= 2:
            previous = rows[1]
            prev_macd = previous[2]
            prev_hist = previous[4]
            if prev_macd is not None:
                has_prev = True
                macd_change = s_macd - prev_macd
                if macd_change > 0.001:
                    trend_str = f"▲ +{macd_change:.3f}"
                    trend_style = "color: #10b981; font-weight: 600;"
                elif macd_change < -0.001:
                    trend_str = f"▼ {macd_change:.3f}"
                    trend_style = "color: #ef4444; font-weight: 600;"
                else:
                    trend_str = "▬ 0.000"
                    trend_style = "color: var(--text-muted);"
                    
        # Format RSI highlights
        rsi_str = "—"
        rsi_style = "color: #cbd5e1;"
        if s_rsi is not None:
            rsi_str = f"{s_rsi:.2f}"
            if s_rsi >= 70.0:
                rsi_style = "color: #ef4444; font-weight: bold; background: rgba(239, 68, 68, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif s_rsi <= 30.0:
                rsi_style = "color: #10b981; font-weight: bold; background: rgba(16, 185, 129, 0.15); padding: 2px 6px; border-radius: 4px;"
                
        # Calculate Volume Ratio & Dry-up
        vol_ratio_str = "—"
        vol_ratio_style = "color: #cbd5e1;"
        is_dryup = False
        if s_vol is not None and s_avg_vol is not None and s_avg_vol > 0:
            ratio = (s_vol / s_avg_vol) * 100
            vol_ratio_str = f"{ratio:.1f}%"
            # Decouple is_dryup: Bullish bias requires strict 30% VDU, Bearish bias uses moderate 60%
            is_bullish_bias = (s_day_chg is not None and s_day_chg >= 0) or (s_hist is not None and s_hist > 0)
            vdu_threshold = 30.0 if is_bullish_bias else 60.0
            
            if ratio < vdu_threshold:
                is_dryup = True
                vol_ratio_style = "color: #60a5fa; font-weight: bold; background: rgba(96, 165, 250, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif ratio > 150.0:
                vol_ratio_style = "color: #fbbf24; font-weight: bold; background: rgba(251, 191, 36, 0.15); padding: 2px 6px; border-radius: 4px;"

        # Determine trend based on daily price change if available, fallback to 15m price change or MACD change
        trend_up = False
        trend_down = False
        if s_day_chg is not None and s_day_chg != 0:
            trend_up = s_day_chg > 0
            trend_down = s_day_chg < 0
        else:
            price_change = 0.0
            if len(rows) >= 2:
                prev_price = rows[1][1]
                if prev_price is not None:
                    price_change = s_price - prev_price
            
            trend_up = price_change > 0 if price_change != 0 else (macd_change > 0 if has_prev else False)
            trend_down = price_change < 0 if price_change != 0 else (macd_change < 0 if has_prev else False)
        
        # Options / OI Interpretation Setup
        oi_setup = None
        if s_fut_oi_chg is not None:
            if s_fut_oi_chg > 1.5:
                if trend_up:
                    oi_setup = f"🐂 Long Buildup (OI +{s_fut_oi_chg:.1f}%)"
                elif trend_down:
                    oi_setup = f"🐻 Short Buildup (OI +{s_fut_oi_chg:.1f}%)"
            elif s_fut_oi_chg < -1.5:
                if trend_up:
                    oi_setup = f"🚀 Short Covering (OI {s_fut_oi_chg:.1f}%)"
                elif trend_down:
                    oi_setup = f"📉 Long Unwinding (OI {s_fut_oi_chg:.1f}%)"

        # Generate Smart Interpretation
        interp = "⚪ Neutral"
        interp_style = "color: var(--text-muted);"
        
        if oi_setup:
            interp = oi_setup
            if "Long Buildup" in oi_setup:
                interp_style = "color: #10b981; font-weight: bold; background: rgba(16, 185, 129, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif "Short Buildup" in oi_setup:
                interp_style = "color: #ef4444; font-weight: bold; background: rgba(239, 68, 68, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif "Short Covering" in oi_setup:
                interp_style = "color: #34d399; font-weight: bold; background: rgba(52, 211, 153, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif "Long Unwinding" in oi_setup:
                interp_style = "color: #fbbf24; font-weight: bold; background: rgba(251, 191, 36, 0.1); padding: 2px 8px; border-radius: 6px;"
        else:
            if s_rsi is not None and s_rsi >= 70.0:
                interp = "🔴 Overbought (Exhaustion Risk)"
                interp_style = "color: #f87171; font-weight: 600;"
            elif s_rsi is not None and s_rsi <= 30.0:
                interp = "🟢 Oversold (Bounce Candidate)"
                interp_style = "color: #4ade80; font-weight: 600;"
            elif has_prev and prev_hist is not None and prev_hist <= 0 and s_hist > 0:
                interp = "🟢 Bullish Crossover (BUY)"
                interp_style = "color: #34d399; font-weight: bold; background: rgba(52, 211, 153, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif has_prev and prev_hist is not None and prev_hist >= 0 and s_hist < 0:
                interp = "🔴 Bearish Crossover (EXIT)"
                interp_style = "color: #f87171; font-weight: bold; background: rgba(248, 113, 113, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif s_macd > config["momentum_threshold"]:
                interp = "🔥 Strong Momentum"
                interp_style = "color: #fbbf24; font-weight: bold; text-shadow: 0 0 8px rgba(251, 191, 36, 0.2);"
            elif is_dryup:
                interp = "💧 Vol Dry-up (Watch Breakout)"
                interp_style = "color: #60a5fa; font-weight: bold; background: rgba(96, 165, 250, 0.1); padding: 2px 8px; border-radius: 6px;"
            elif has_prev and macd_change > config["min_macd_increase_alert"]:
                interp = "📈 Momentum Rising"
                interp_style = "color: #60a5fa; font-weight: 600;"
            elif s_hist > 0:
                if has_prev and prev_hist is not None and s_hist < prev_hist:
                    interp = "🟡 Bullish Weakening"
                    interp_style = "color: #fbbf24;"
                else:
                    interp = "🟢 Bullish Trend"
                    interp_style = "color: #34d399;"
            elif s_hist < 0:
                if has_prev and prev_hist is not None and s_hist > prev_hist:
                    interp = "🔵 Bearish Weakening (Covering)"
                    interp_style = "color: #60a5fa;"
                else:
                    interp = "🔴 Bearish Trend"
                    interp_style = "color: #f87171;"
        
        # Add volume dry-up suffix if combined with other signals
        if is_dryup and "Vol Dry-up" not in interp and interp != "⚪ Neutral":
            interp = f"{interp} + 💧 Dry-up"
            
        # Check next-day coiling setups
        if s_vol is not None and s_avg_vol is not None and s_avg_vol > 0:
            ratio = (s_vol / s_avg_vol) * 100
            is_bull_vdu = ratio < 30.0
            is_bear_vdu = ratio < 60.0
            is_tight = s_day_chg is not None and abs(s_day_chg) <= 1.5
            is_daily_bullish = s_macd_hist_day is not None and s_macd_hist_day > 0
            is_daily_bearish = s_macd_hist_day is not None and s_macd_hist_day < 0
            
            is_next_day = False
            setup_type = ""
            setup_color = ""
            
            has_accum, accum_msg = multiday_accum_status.get(sym, (False, ""))
            if is_tight and has_accum:
                if is_bull_vdu and is_daily_bullish:
                    is_next_day = True
                    setup_type = "🟢 Multiday Bullish Coiling"
                    setup_color = "#10b981"
                elif is_bear_vdu and is_daily_bearish:
                    is_next_day = True
                    setup_type = "🔴 Multiday Bearish Coiling"
                    setup_color = "#ef4444"
                    
            if is_next_day:
                pcr_val_str = f"{s_pcr:.2f}" if s_pcr is not None else "—"
                oi_chg_str = f"{s_fut_oi_chg:+.2f}%" if s_fut_oi_chg is not None else "—"
                oi_color = "#10b981" if s_fut_oi_chg is not None and s_fut_oi_chg > 0 else "#ef4444" if s_fut_oi_chg is not None and s_fut_oi_chg < 0 else "#cbd5e1"
                rsi_day_str = f"{s_rsi_day:.1f}" if s_rsi_day is not None else "—"
                macd_hist_day_str = f"{s_macd_hist_day:+.3f}" if s_macd_hist_day is not None else "—"
                
                next_day_candidate_rows += f"""
                <tr>
                    <td class="col-coil-symbol" style="font-weight: bold; color: #fff;">{sym}</td>
                    <td class="col-coil-price">₹{s_price:.2f}</td>
                    <td class="col-coil-setup" style="font-weight: bold; color: {setup_color};">{setup_type}</td>
                    <td class="col-coil-ratio" style="font-weight: bold; color: #60a5fa;">{ratio:.1f}%</td>
                    <td class="col-coil-macd" style="font-weight: bold; color: {setup_color};">{macd_hist_day_str}</td>
                    <td class="col-coil-pcr">{pcr_val_str}</td>
                    <td class="col-coil-oi" style="font-weight: bold; color: {oi_color};">{oi_chg_str}</td>
                    <td class="col-coil-rsi">{rsi_day_str}</td>
                    <td class="col-coil-details" style="color: var(--text-muted); font-size: 11px;">{accum_msg}</td>
                </tr>
                """
                next_day_count += 1

        if is_dryup:
            analysis_text = generate_dryup_analysis(
                sym, s_price, s_day_chg, s_vol, s_avg_vol, s_macd, s_hist,
                s_macd_day, s_macd_hist_day, s_rsi_day, s_pcr, s_fut_oi_chg, s_hist_45
            )
            brk_status, brk_style = check_breakout_indication(
                sym, s_price, s_day_chg, s_vol, s_avg_vol, s_macd, s_hist,
                s_macd_day, s_macd_hist_day, s_rsi_day, s_pcr, s_fut_oi_chg, s_hist_45
            )
            # We store the required elements for the Dry-up Tab row
            dryup_list.append((
                sym, s_price, s_macd, s_sig, s_hist, trend_str, trend_style, rsi_str, rsi_style, s_vol, s_avg_vol, (s_vol / s_avg_vol) * 100, vol_ratio_style, interp, interp_style, s_rsi_30, s_rsi_60, s_macd_day, s_macd_sig_day, s_macd_hist_day, s_rsi_day, s_macd_45, s_sig_45, s_hist_45, analysis_text, brk_status, brk_style
            ))
            
        # Format individual MACD columns
        macd_color = "#22c55e" if s_macd is not None and s_macd > config.get("momentum_threshold", 5.0) else "#cbd5e1"
        hist_color = "#22c55e" if s_hist is not None and s_hist > 0 else "#ef4444" if s_hist is not None else "#cbd5e1"
        
        macd_45_color = "#22c55e" if s_macd_45 is not None and s_macd_45 > config.get("momentum_threshold", 5.0) else "#cbd5e1"
        hist_45_color = "#22c55e" if s_hist_45 is not None and s_hist_45 > 0 else "#ef4444" if s_hist_45 is not None else "#cbd5e1"
        
        macd_day_color = "#22c55e" if s_macd_day is not None and s_macd_day > config.get("momentum_threshold", 5.0) else "#cbd5e1"
        hist_day_color = "#22c55e" if s_macd_hist_day is not None and s_macd_hist_day > 0 else "#ef4444" if s_macd_hist_day is not None else "#cbd5e1"
        
        pcr_str = f"{s_pcr:.2f}" if s_pcr is not None else "—"
        pcr_style = "color: #cbd5e1;"
        if s_pcr is not None:
            if s_pcr >= 1.2:
                pcr_style = "color: #ef4444; font-weight: bold;"
            elif s_pcr <= 0.7:
                pcr_style = "color: #10b981; font-weight: bold;"
                
        oi_chg_str = "—"
        oi_chg_style = "color: #cbd5e1;"
        if s_fut_oi_chg is not None:
            oi_chg_str = f"{s_fut_oi_chg:+.2f}%"
            if s_fut_oi_chg > 1.5:
                oi_chg_style = "color: #10b981; font-weight: bold;"
            elif s_fut_oi_chg < -1.5:
                oi_chg_style = "color: #ef4444; font-weight: bold;"
                
        fut_oi_str = fmt_vol(s_fut_oi)

        snapshot_rows += f"""
        <tr>
            <td class="col-symbol" style="font-weight: bold; color: #fff;">{sym}</td>
            <td class="col-price">₹{s_price:.2f}</td>
            <td class="col-day_change" style="{day_chg_style}">{day_chg_str}</td>
            <td class="col-macd_15" style="color: {macd_color}; font-weight: bold;">{f"{s_macd:.3f}" if s_macd is not None else "—"}</td>
            <td class="col-signal_15">{f"{s_sig:.3f}" if s_sig is not None else "—"}</td>
            <td class="col-hist_15" style="color: {hist_color}; font-weight: bold;">{f"{s_hist:+.3f}" if s_hist is not None else "—"}</td>
            <td class="col-macd_45" style="color: {macd_45_color}; font-weight: bold;">{f"{s_macd_45:.3f}" if s_macd_45 is not None else "—"}</td>
            <td class="col-signal_45">{f"{s_sig_45:.3f}" if s_sig_45 is not None else "—"}</td>
            <td class="col-hist_45" style="color: {hist_45_color}; font-weight: bold;">{f"{s_hist_45:+.3f}" if s_hist_45 is not None else "—"}</td>
            <td class="col-trend" style="{trend_style}">{trend_str}</td>
            <td class="col-rsi_15" style="{rsi_style}">{rsi_str}</td>
            <td class="col-rsi_30">{f"{s_rsi_30:.2f}" if s_rsi_30 is not None else "—"}</td>
            <td class="col-rsi_60">{f"{s_rsi_60:.2f}" if s_rsi_60 is not None else "—"}</td>
            <td class="col-vol">{fmt_vol(s_vol)}</td>
            <td class="col-avg_vol">{fmt_vol(s_avg_vol)}</td>
            <td class="col-ratio" style="{vol_ratio_style}">{vol_ratio_str}</td>
            <td class="col-pcr" style="{pcr_style}">{pcr_str}</td>
            <td class="col-fut_oi">{fut_oi_str}</td>
            <td class="col-oi_chg" style="{oi_chg_style}">{oi_chg_str}</td>
            <td class="col-macd_day" style="color: {macd_day_color}; font-weight: bold;">{f"{s_macd_day:.3f}" if s_macd_day is not None else "—"}</td>
            <td class="col-signal_day">{f"{s_macd_sig_day:.3f}" if s_macd_sig_day is not None else "—"}</td>
            <td class="col-hist_day" style="color: {hist_day_color}; font-weight: bold;">{f"{s_macd_hist_day:+.3f}" if s_macd_hist_day is not None else "—"}</td>
            <td class="col-rsi_day">{f"{s_rsi_day:.2f}" if s_rsi_day is not None else "—"}</td>
            <td class="col-interp" style="{interp_style}">{interp}</td>
        </tr>
        """
        
        # Retrieve intraday volume ratios from cache
        ratios_info = vol_ratios_data.get(sym, {})
        ratio_15m = ratios_info.get("ratio_15m")
        ratio_45m = ratios_info.get("ratio_45m")

        ratio_15m_str = "—"
        ratio_15m_style = "color: #cbd5e1;"
        if ratio_15m is not None:
            ratio_15m_str = f"{ratio_15m:.1f}%"
            if ratio_15m > 200.0:
                ratio_15m_style = "color: #fbbf24; font-weight: bold; background: rgba(251, 191, 36, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif ratio_15m > 120.0:
                ratio_15m_style = "color: #10b981; font-weight: bold; background: rgba(16, 185, 129, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif ratio_15m < 50.0:
                ratio_15m_style = "color: #60a5fa; font-weight: bold; background: rgba(96, 165, 250, 0.15); padding: 2px 6px; border-radius: 4px;"

        ratio_45m_str = "—"
        ratio_45m_style = "color: #cbd5e1;"
        if ratio_45m is not None:
            ratio_45m_str = f"{ratio_45m:.1f}%"
            if ratio_45m > 200.0:
                ratio_45m_style = "color: #fbbf24; font-weight: bold; background: rgba(251, 191, 36, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif ratio_45m > 120.0:
                ratio_45m_style = "color: #10b981; font-weight: bold; background: rgba(16, 185, 129, 0.15); padding: 2px 6px; border-radius: 4px;"
            elif ratio_45m < 50.0:
                ratio_45m_style = "color: #60a5fa; font-weight: bold; background: rgba(96, 165, 250, 0.15); padding: 2px 6px; border-radius: 4px;"

        ratio_val = (s_vol / s_avg_vol) * 100 if s_vol is not None and s_avg_vol is not None and s_avg_vol > 0 else 0.0
        day_chg_val = s_day_chg if s_day_chg is not None else 0.0
        
        buildup_rows += f"""
        <tr class="buildup-row" data-ratio="{ratio_val:.2f}" data-ratio15="{ratio_15m if ratio_15m is not None else 0.0:.2f}" data-ratio45="{ratio_45m if ratio_45m is not None else 0.0:.2f}" data-change="{day_chg_val:.2f}">
            <td class="col-symbol" style="font-weight: bold; color: #fff;">{sym}</td>
            <td class="col-price">₹{s_price:.2f}</td>
            <td class="col-day_change" style="{day_chg_style}">{day_chg_str}</td>
            <td class="col-ratio_15m" style="{ratio_15m_style}">{ratio_15m_str}</td>
            <td class="col-ratio_45m" style="{ratio_45m_style}">{ratio_45m_str}</td>
            <td class="col-ratio" style="{vol_ratio_style}">{vol_ratio_str}</td>
            <td class="col-vol">{fmt_vol(s_vol)}</td>
            <td class="col-avg_vol">{fmt_vol(s_avg_vol)}</td>
            <td class="col-macd_15" style="color: {macd_color}; font-weight: bold;">{f"{s_macd:.3f}" if s_macd is not None else "—"}</td>
            <td class="col-signal_15">{f"{s_sig:.3f}" if s_sig is not None else "—"}</td>
            <td class="col-hist_15" style="color: {hist_color}; font-weight: bold;">{f"{s_hist:+.3f}" if s_hist is not None else "—"}</td>
            <td class="col-macd_45" style="color: {macd_45_color}; font-weight: bold;">{f"{s_macd_45:.3f}" if s_macd_45 is not None else "—"}</td>
            <td class="col-signal_45">{f"{s_sig_45:.3f}" if s_sig_45 is not None else "—"}</td>
            <td class="col-hist_45" style="color: {hist_45_color}; font-weight: bold;">{f"{s_hist_45:+.3f}" if s_hist_45 is not None else "—"}</td>
            <td class="col-trend" style="{trend_style}">{trend_str}</td>
            <td class="col-rsi_15" style="{rsi_style}">{rsi_str}</td>
            <td class="col-rsi_30">{f"{s_rsi_30:.2f}" if s_rsi_30 is not None else "—"}</td>
            <td class="col-rsi_60">{f"{s_rsi_60:.2f}" if s_rsi_60 is not None else "—"}</td>
            <td class="col-pcr" style="{pcr_style}">{pcr_str}</td>
            <td class="col-fut_oi">{fut_oi_str}</td>
            <td class="col-oi_chg" style="{oi_chg_style}">{oi_chg_str}</td>
            <td class="col-macd_day" style="color: {macd_day_color}; font-weight: bold;">{f"{s_macd_day:.3f}" if s_macd_day is not None else "—"}</td>
            <td class="col-signal_day">{f"{s_macd_sig_day:.3f}" if s_macd_sig_day is not None else "—"}</td>
            <td class="col-hist_day" style="color: {hist_day_color}; font-weight: bold;">{f"{s_macd_hist_day:+.3f}" if s_macd_hist_day is not None else "—"}</td>
            <td class="col-rsi_day">{f"{s_rsi_day:.2f}" if s_rsi_day is not None else "—"}</td>
            <td class="col-interp" style="{interp_style}">{interp}</td>
        </tr>
        """
        
    # Process dryup list: sort by ratio ascending (most compressed first)
    dryup_list.sort(key=lambda x: x[11] if x[11] is not None else 999999)
    
    dryup_rows = ""
    dryup_count = len(dryup_list)
    most_compressed_str = "—"
    avg_ratio_str = "—"
    
    if dryup_count > 0:
        ratios = [x[11] for x in dryup_list if x[11] is not None]
        avg_ratio = sum(ratios) / len(ratios) if ratios else 0
        avg_ratio_str = f"{avg_ratio:.1f}%"
        
        best = dryup_list[0]
        most_compressed_str = f"{best[0]} ({best[11]:.1f}%)"
        
        for item in dryup_list:
            sym, price, macd_val, sig_val, hist_val, tr_str, tr_style, r_str, r_style, vol_val, avg_vol_val, ratio_val, ratio_style, interp_val, interp_style, r_30, r_60, m_day, m_sig_day, m_hist_day, r_day, m_45, m_sig_45, m_hist_45, analysis_val, brk_status, brk_style = item
            
            # Format individual MACD columns
            macd_color = "#22c55e" if macd_val is not None and macd_val > config.get("momentum_threshold", 5.0) else "#cbd5e1"
            hist_color = "#22c55e" if hist_val is not None and hist_val > 0 else "#ef4444" if hist_val is not None else "#cbd5e1"
            
            macd_45_color = "#22c55e" if m_45 is not None and m_45 > config.get("momentum_threshold", 5.0) else "#cbd5e1"
            hist_45_color = "#22c55e" if m_hist_45 is not None and m_hist_45 > 0 else "#ef4444" if m_hist_45 is not None else "#cbd5e1"
            
            macd_day_color = "#22c55e" if m_day is not None and m_day > config.get("momentum_threshold", 5.0) else "#cbd5e1"
            hist_day_color = "#22c55e" if m_hist_day is not None and m_hist_day > 0 else "#ef4444" if m_hist_day is not None else "#cbd5e1"

            dryup_rows += f"""
            <tr>
                <td class="col-symbol" style="font-weight: bold; color: #fff;">{sym}</td>
                <td class="col-price">₹{price:.2f}</td>
                <td class="col-ratio" style="{ratio_style} font-weight: bold;">{ratio_val:.1f}%</td>
                <td class="col-vol">{fmt_vol(vol_val)}</td>
                <td class="col-avg_vol">{fmt_vol(avg_vol_val)}</td>
                <td class="col-macd_15" style="color: {macd_color}; font-weight: bold;">{f"{macd_val:.3f}" if macd_val is not None else "—"}</td>
                <td class="col-signal_15">{f"{sig_val:.3f}" if sig_val is not None else "—"}</td>
                <td class="col-hist_15" style="color: {hist_color}; font-weight: bold;">{f"{hist_val:+.3f}" if hist_val is not None else "—"}</td>
                <td class="col-macd_45" style="color: {macd_45_color}; font-weight: bold;">{f"{m_45:.3f}" if m_45 is not None else "—"}</td>
                <td class="col-signal_45">{f"{m_sig_45:.3f}" if m_sig_45 is not None else "—"}</td>
                <td class="col-hist_45" style="color: {hist_45_color}; font-weight: bold;">{f"{m_hist_45:+.3f}" if m_hist_45 is not None else "—"}</td>
                <td class="col-trend" style="{tr_style}">{tr_str}</td>
                <td class="col-rsi_15" style="{r_style}">{r_str}</td>
                <td class="col-rsi_30">{f"{r_30:.2f}" if r_30 is not None else "—"}</td>
                <td class="col-rsi_60">{f"{r_60:.2f}" if r_60 is not None else "—"}</td>
                <td class="col-macd_day" style="color: {macd_day_color}; font-weight: bold;">{f"{m_day:.3f}" if m_day is not None else "—"}</td>
                <td class="col-signal_day">{f"{m_sig_day:.3f}" if m_sig_day is not None else "—"}</td>
                <td class="col-hist_day" style="color: {hist_day_color}; font-weight: bold;">{f"{m_hist_day:+.3f}" if m_hist_day is not None else "—"}</td>
                <td class="col-rsi_day">{f"{r_day:.2f}" if r_day is not None else "—"}</td>
                <td class="col-interp" style="{interp_style}">{interp_val}</td>
                <td class="col-breakout" style="text-align: center;"><span style="{brk_style} padding: 4px 10px; border-radius: 6px; font-size: 10px; font-weight: bold; text-transform: uppercase;">{brk_status}</span></td>
                <td class="col-analysis" style="color: #93c5fd; font-size: 11px; text-align: left; max-width: 320px; white-space: normal; line-height: 1.4;">{analysis_val}</td>
            </tr>
            """
            
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MACD Momentum Tracker Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Plus+Jakarta+Sans:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #090d16;
            --surface: #111827;
            --surface-hover: #1f2937;
            --border: #374151;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --primary: #3b82f6;
            --primary-hover: #2563eb;
            --accent: #10b981;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: var(--bg);
            color: var(--text-main);
            font-family: 'Plus Jakarta Sans', sans-serif;
            padding: 24px;
        }}
        header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 16px;
        }}
        h1 {{ font-family: 'Outfit', sans-serif; font-weight: 800; font-size: 28px; background: linear-gradient(to right, #3b82f6, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
        .meta {{ font-size: 13px; color: var(--text-muted); }}
        
        .tabs-header {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 20px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 8px;
        }}
        .tab-btn {{
            background: transparent;
            border: 1px solid transparent;
            color: var(--text-muted);
            padding: 8px 16px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            font-size: 14px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            transition: all 0.2s ease;
        }}
        .tab-btn:hover {{
            background: var(--surface-hover);
            color: #fff;
        }}
        .tab-btn.active {{
            background: var(--primary);
            color: #fff;
            border-color: var(--primary);
        }}
        .tab-content {{
            display: none;
        }}
        .tab-content.active-content {{
            display: block;
        }}

        .container {{ display: grid; grid-template-columns: minmax(0, 1fr); gap: 24px; }}
        .card {{
            min-width: 0;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 20px;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
            margin-bottom: 24px;
        }}
        h2 {{ font-family: 'Outfit', sans-serif; font-size: 18px; margin-bottom: 16px; color: #fff; display: flex; align-items: center; gap: 8px; }}
        
        /* Interactive Multi-column Filters */
        .filter-row input {{
            width: 100%;
            background: #0f172a;
            border: 1px solid var(--border);
            color: #fff;
            padding: 6px 10px;
            border-radius: 6px;
            font-size: 11px;
            outline: none;
            font-family: inherit;
            transition: all 0.15s ease;
        }}
        .filter-row input:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2);
        }}
        .btn-reset-filters {{
            background: #475569;
            color: white;
            border: none;
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .btn-reset-filters:hover {{
            background: #334155;
        }}
        
        .table-wrap {{ max-height: 550px; overflow-y: auto; overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 8px; border: 1px solid var(--border); }}
        table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }}
        th {{ background: #1e293b; color: var(--text-muted); font-weight: 600; padding: 10px 12px; position: sticky; top: 0; z-index: 10; border-bottom: 1px solid var(--border); text-transform: uppercase; font-size: 10px; letter-spacing: 0.05em; cursor: pointer; user-select: none; transition: background 0.15s; }}
        th:hover {{ background: #334155 !important; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
        tr:hover {{ background: var(--surface-hover); }}
        .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-weight: bold; font-size: 10px; }}
        
        .pulse {{
            width: 8px; height: 8px; background: var(--accent); border-radius: 50%; display: inline-block;
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); animation: pulsing 1.5s infinite;
        }}
        .db-info {{
            font-size: 11px; color: #3b82f6; background: rgba(59, 130, 246, 0.1);
            padding: 4px 10px; border-radius: 12px; border: 1px solid rgba(59, 130, 246, 0.3);
            display: inline-block; margin-top: 4px; font-weight: 600;
        }}
        .checkbox-group {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 12px;
            margin-top: 12px;
            padding: 16px;
            background: #0f172a;
            border: 1px solid var(--border);
            border-radius: 8px;
        }}
        .checkbox-group label {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            color: var(--text-main);
            cursor: pointer;
            user-select: none;
        }}
        .checkbox-group input[type="checkbox"] {{
            width: 16px;
            height: 16px;
            accent-color: var(--primary);
            cursor: pointer;
        }}
        
        .form-group {{
            margin-bottom: 20px;
        }}
        .form-group label {{
            display: block;
            margin-bottom: 6px;
            font-size: 13px;
            color: var(--text-muted);
            font-weight: 600;
        }}
        .form-group input {{
            width: 100%;
            max-width: 400px;
            background: #1e293b;
            border: 1px solid var(--border);
            color: #fff;
            padding: 10px 14px;
            border-radius: 8px;
            font-size: 14px;
            font-family: inherit;
            outline: none;
            transition: all 0.2s ease;
        }}
        .form-group input:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.2);
        }}
        .btn-submit {{
            background: var(--primary);
            color: #fff;
            border: none;
            padding: 10px 20px;
            border-radius: 8px;
            font-size: 14px;
            font-weight: bold;
            cursor: pointer;
            transition: background 0.2s ease;
        }}
        .btn-submit:hover {{
            background: var(--primary-hover);
        }}
        
        .btn-fetch {{
            background: linear-gradient(135deg, #3b82f6, #1d4ed8);
            color: #fff;
            border: none;
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 600;
            font-family: 'Plus Jakarta Sans', sans-serif;
            cursor: pointer;
            transition: all 0.2s ease;
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
            display: inline-flex;
            align-items: center;
            gap: 6px;
            margin-top: 4px;
        }}
        .btn-fetch:hover {{
            background: linear-gradient(135deg, #2563eb, #1e40af);
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(59, 130, 246, 0.4);
        }}
        .btn-fetch:active {{
            transform: translateY(0);
        }}
        .btn-fetch:disabled {{
            background: #4b5563;
            cursor: not-allowed;
            box-shadow: none;
            transform: none;
            opacity: 0.7;
        }}
        
        .toast {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: #10b981;
            color: white;
            padding: 12px 24px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            font-weight: bold;
            display: none;
            z-index: 9999;
        }}

        @keyframes pulsing {{
            0% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
            70% {{ transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }}
            100% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
        }}

        @keyframes glow-pulse {{
            0% {{ opacity: 0.7; }}
            50% {{ opacity: 1.0; }}
            100% {{ opacity: 0.7; }}
        }}

        @media (max-width: 768px) {{
            body {{ padding: 12px; }}
            header {{ flex-direction: column; align-items: flex-start; gap: 10px; margin-bottom: 14px; padding-bottom: 12px; }}
            h1 {{ font-size: 20px; }}
            h2 {{ font-size: 16px; flex-wrap: wrap; }}
            .tabs-header {{ flex-wrap: nowrap; overflow-x: auto; -webkit-overflow-scrolling: touch; scrollbar-width: none; gap: 6px; padding-bottom: 8px; margin-bottom: 14px; }}
            .tabs-header::-webkit-scrollbar {{ display: none; }}
            .tab-btn {{ white-space: nowrap; flex-shrink: 0; padding: 7px 12px; font-size: 13px; }}
            .container {{ gap: 14px; }}
            .card {{ padding: 12px; border-radius: 12px; margin-bottom: 14px; }}
            table {{ font-size: 12px; }}
            th, td {{ padding: 8px 8px; }}
            .checkbox-group {{ grid-template-columns: 1fr; padding: 12px; }}
            .toast {{ left: 12px; right: 12px; bottom: 12px; text-align: center; }}
        }}
    </style>
</head>
<body>
    <header>
        <div>
            <h1>📊 MACD Momentum & Crossover Tracker</h1>
            <div style="display: flex; gap: 12px; align-items: center;">
                <span class="meta">Monitoring all F&O stocks every 2 minutes</span>
                <span class="db-info" id="db-size-info">🗄️ Database Disk Size: {size_str} (Capped at 30 Days)</span>
            </div>
        </div>
        <div style="text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
            <div class="meta" style="display: flex; align-items: center; gap: 8px; justify-content: flex-end;" id="monitoring-status-container">
                <span class="pulse" id="status-pulse"></span> <span id="status-text">LIVE MONITORING</span>
            </div>
            <div class="meta" id="last-updated-meta">Last Updated: <strong>{now_str}</strong></div>
            <div style="display: flex; align-items: center; gap: 12px;">
                <div id="fetch-progress-container" style="display: none; font-size: 11px; text-align: right; background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); padding: 6px 10px; border-radius: 8px; color: #60a5fa; min-width: 180px;">
                    <div id="fetch-progress-text" style="font-weight: 600; margin-bottom: 2px;">Initializing...</div>
                    <div style="width: 100%; height: 4px; background: #1e293b; border-radius: 2px; overflow: hidden; display: block;">
                        <div id="fetch-progress-bar" style="width: 0%; height: 100%; background: #3b82f6; transition: width 0.2s;"></div>
                    </div>
                </div>
                <!-- Start/Stop Buttons -->
                <div style="display: flex; gap: 6px;">
                    <button id="btn-start" onclick="setTrackingActive(true)" class="btn-fetch" style="background: #10b981; border: none; font-weight: bold; box-shadow: 0 4px 12px rgba(16, 185, 129, 0.2);">▶ Start</button>
                    <button id="btn-stop" onclick="setTrackingActive(false)" class="btn-fetch" style="background: #ef4444; border: none; font-weight: bold; box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2);">⏸ Stop</button>
                </div>
                <button id="btn-audio-toggle" onclick="toggleAudioMuteState()" class="btn-fetch" style="background: #3b82f6; border: none; font-weight: bold; box-shadow: 0 4px 12px rgba(59, 130, 246, 0.2);">🔊 Sound Enabled</button>
                <button id="btn-force-fetch" onclick="triggerForceFetch()" class="btn-fetch">⚡ Force Fetch TV Data</button>
            </div>
        </div>
    </header>
    
    <div class="tabs-header">
        <button id="btn-tab-gold" class="tab-btn active" onclick="switchTab('gold')">🏆 Today's Gold</button>
        <button id="btn-tab-dashboard" class="tab-btn" onclick="switchTab('dashboard')">📊 Live Dashboard</button>
        <button id="btn-tab-dryup" class="tab-btn" onclick="switchTab('dryup')">💧 Volume Dry-up</button>
        <button id="btn-tab-buildup" class="tab-btn" onclick="switchTab('buildup')">🚀 Volume Radar</button>
        <button id="btn-tab-focus" class="tab-btn" onclick="switchTab('focus')">⭐ Focus Panel</button>
        <button id="btn-tab-sniper" class="tab-btn" onclick="switchTab('sniper')">🔭 Morning Sniper</button>
        <button id="btn-tab-edge" class="tab-btn" onclick="switchTab('edge')">🎯 Edge Scanner</button>
        <button id="btn-tab-decoder" class="tab-btn" onclick="switchTab('decoder')">⚡ Action Scanner</button>
        <button id="btn-tab-gamma" class="tab-btn" onclick="switchTab('gamma')">💥 Gamma Explosion</button>
        <button id="btn-tab-notifications" class="tab-btn" onclick="switchTab('notifications')">🔔 Notifications</button>
        <button id="btn-tab-retro" class="tab-btn" onclick="switchTab('retro')">🔍 EOD Retrospection</button>
        <button id="btn-tab-ai" class="tab-btn" onclick="switchTab('ai')">🤖 AI Optimizer</button>
        <button id="btn-tab-logs" class="tab-btn" onclick="switchTab('logs')">📝 System Logs</button>
        <button id="btn-tab-config" class="tab-btn" onclick="switchTab('config')">⚙️ Configuration</button>
        <button id="btn-tab-options" class="tab-btn" onclick="switchTab('options')">📈 Options OI</button>
        <button id="btn-tab-cpr" class="tab-btn" onclick="switchTab('cpr')">📐 Narrow CPR</button>
        <button id="btn-tab-index" class="tab-btn" onclick="switchTab('index')">📊 Index Edge</button>
    </div>

    <!-- Tab: Index Edge (NIFTY & BANKNIFTY) -->
    <div id="tab-index" class="tab-content">
        <div class="container">
            <div class="card" style="margin-bottom: 18px; border-left: 5px solid #38bdf8; background: linear-gradient(135deg, rgba(56,189,248,0.08), rgba(15,23,42,0.85));">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div>
                        <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:#38bdf8; font-weight:700; margin-bottom:4px;">📊 Index Strategy Backtest (60 Trading Days • 15m)</div>
                        <h2 style="margin-bottom:4px; font-size:19px;">NIFTY 50 (^NSEI) &amp; BANKNIFTY (^NSEBANK) — Predictability &amp; Edge</h2>
                        <div style="font-size:13px; color:#cbd5e1;">Intraday simulation with <strong>SL = 0.5% / TP = 1.0%</strong> (EOD close fallback), typical-price VWAP proxy (since index cash volume is 0 in yfinance), and <code>prev_atr_pct &gt;= 0.4%</code>.</div>
                    </div>
                    <button id="btn-scan-index-range" onclick="scanIndexRange()" style="background:#0284c7; color:#fff; border:none; border-radius:8px; padding:10px 16px; font-weight:700; cursor:pointer; font-size:13px;">🔍 Scan Today's Range</button>
                </div>
                <div id="index-range-result" style="margin-top:12px; display:block; padding:12px; border-radius:8px; background:rgba(15,23,42,0.75); border:1px solid var(--border); font-size:13px;">
                    <div style="color:#94a3b8; font-size:12px; margin-bottom:8px;">Auto-scans every 1 min. Appends a new timestamped entry only when the decision/recommendation changes.</div>
                    <div id="index-range-history"></div>
                </div>
            </div>
            <script>
            const INDEX_RANGE_STORAGE_KEY = 'indexRangeHistory_v1';

            function renderIndexRangeHistory() {{
                const box = document.getElementById('index-range-history');
                if (!box) return;
                let history = [];
                try {{
                    history = JSON.parse(localStorage.getItem(INDEX_RANGE_STORAGE_KEY) || '[]');
                }} catch (e) {{ history = []; }}
                if (!history.length) {{
                    box.innerHTML = '<span style="color:#94a3b8;">No scans yet. Click "Scan Range" or wait for the 5-min auto-scan.</span>';
                    return;
                }}
                const buildPane = (title, rows) => {{
                    let pane = `<div style="background:rgba(15,23,42,0.65); border:1px solid var(--border); border-radius:8px; padding:10px; overflow-x:auto;">
                        <div style="font-size:13px; font-weight:800; color:#38bdf8; margin-bottom:8px;">${{title}}</div>`;
                    if (!rows.length) {{
                        return pane + '<div style="color:#94a3b8; font-size:12px;">No scans yet.</div></div>';
                    }}
                    pane += '<table style="width:100%; border-collapse:collapse; font-size:12px;"><thead><tr style="border-bottom:1px solid var(--border); color:#94a3b8; text-align:left;"><th style="padding:6px;">Time</th><th style="padding:6px;">Strategy</th><th style="padding:6px;">Rec</th><th style="padding:6px;">Entry</th><th style="padding:6px;">SL</th><th style="padding:6px;">T1 / T2</th><th style="padding:6px;">Range</th></tr></thead><tbody>';
                    for (const row of rows) {{
                        const recColor = (row.recommendation || '').includes('CE') ? '#34d399' : ((row.recommendation || '').includes('PE') ? '#f87171' : '#fbbf24');
                        pane += `<tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                            <td style="padding:6px; color:#94a3b8; white-space:nowrap;">${{row.ts}}</td>
                            <td style="padding:6px; font-weight:600;">${{row.strategy || 'RANGE_WATCH'}}</td>
                            <td style="padding:6px; font-weight:700; color:${{recColor}};">${{row.recommendation || 'WAIT'}}</td>
                            <td style="padding:6px;">${{row.entry || row.spot}}</td>
                            <td style="padding:6px; color:#f87171;">${{row.sl || '-'}}</td>
                            <td style="padding:6px; color:#34d399;">${{row.t1 || '-'}} / ${{row.t2 || '-'}}</td>
                            <td style="padding:6px; color:#cbd5e1;">${{row.start}} &rarr; ${{row.end}}</td>
                        </tr>`;
                    }}
                    pane += '</tbody></table></div>';
                    return pane;
                }};
                const bnfRows = history.filter(r => (r.sym || '').toUpperCase().includes('BANKNIFTY') || (r.sym || '').toUpperCase().includes('NSEBANK'));
                const niftyRows = history.filter(r => !((r.sym || '').toUpperCase().includes('BANKNIFTY') || (r.sym || '').toUpperCase().includes('NSEBANK')));
                box.innerHTML = `<div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap:14px;">${{buildPane('🏦 BANKNIFTY (^NSEBANK)', bnfRows)}}${{buildPane('📈 NIFTY 50 (^NSEI)', niftyRows)}}</div>`;
            }}

            async function scanIndexRange() {{
                const btn = document.getElementById('btn-scan-index-range');
                if (btn) {{
                    btn.disabled = true;
                    btn.textContent = '⏳ Scanning...';
                }}
                try {{
                    const apiBase = (window.location.protocol === 'file:') ? 'http://localhost:8080' : '';
                    const res = await fetch(apiBase + '/api/index-range');
                    const json = await res.json();
                    if (!json.ok) throw new Error(json.error || 'Scan failed');
                    const nowTs = new Date().toLocaleString('en-IN', {{ hour12: false }});
                    let history = [];
                    try {{
                        history = JSON.parse(localStorage.getItem(INDEX_RANGE_STORAGE_KEY) || '[]');
                    }} catch (e) {{ history = []; }}
                    const newRows = [];
                    for (const [sym, info] of Object.entries(json.data)) {{
                        const prevForSym = history.find(r => r.sym === sym);
                        if (prevForSym && prevForSym.recommendation === info.recommendation && prevForSym.strategy === info.strategy) {{
                            continue;
                        }}
                        newRows.push({{
                            ts: nowTs,
                            sym: sym,
                            spot: info.spot,
                            atr14: info.atr14,
                            start: info.start,
                            end: info.end,
                            strategy: info.strategy,
                            recommendation: info.recommendation,
                            entry: info.entry,
                            sl: info.sl,
                            t1: info.t1,
                            t2: info.t2,
                            intraday_low: info.intraday_low,
                            intraday_high: info.intraday_high
                        }});
                    }}
                    if (newRows.length > 0) {{
                        history = newRows.concat(history);
                        localStorage.setItem(INDEX_RANGE_STORAGE_KEY, JSON.stringify(history));
                        renderIndexRangeHistory();
                    }}
                }} catch (err) {{
                    console.error('Index range scan error:', err);
                    const box = document.getElementById('index-range-history');
                    if (box) box.innerHTML = `<div style="color:#f87171; padding:8px;">Scan failed: ${{err.message}}</div>` + box.innerHTML;
                }} finally {{
                    if (btn) {{
                        btn.disabled = false;
                        btn.textContent = "🔍 Scan Today's Range";
                    }}
                }}
            }}

            renderIndexRangeHistory();
            setInterval(scanIndexRange, 60 * 1000);
            </script>

            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:16px; margin-bottom:18px;">
                <div class="card">
                    <h3 style="margin-bottom:10px; color:#38bdf8;">NIFTY 50 (^NSEI)</h3>
                    <table style="width:100%; border-collapse:collapse; font-size:13px;">
                        <thead>
                            <tr style="border-bottom:1px solid var(--border); color:#94a3b8; text-align:left;">
                                <th style="padding:8px 6px;">Strategy</th>
                                <th style="padding:8px 6px;">Trades</th>
                                <th style="padding:8px 6px;">Win Rate</th>
                                <th style="padding:8px 6px;">Avg</th>
                                <th style="padding:8px 6px;">Total</th>
                                <th style="padding:8px 6px;">PF</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12); background:rgba(16,185,129,0.08);">
                                <td style="padding:8px 6px; font-weight:700; color:#34d399;">ORB15_SHORT ★</td>
                                <td style="padding:8px 6px;">14</td>
                                <td style="padding:8px 6px; font-weight:700;">64.3% (9/14)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.18%</td>
                                <td style="padding:8px 6px; color:#34d399;">+2.49%</td>
                                <td style="padding:8px 6px; font-weight:700;">2.50</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12); background:rgba(16,185,129,0.08);">
                                <td style="padding:8px 6px; font-weight:700; color:#34d399;">SNIPER_LONG ★</td>
                                <td style="padding:8px 6px;">10</td>
                                <td style="padding:8px 6px; font-weight:700;">60.0% (6/10)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.24%</td>
                                <td style="padding:8px 6px; color:#34d399;">+2.43%</td>
                                <td style="padding:8px 6px; font-weight:700;">2.59</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                                <td style="padding:8px 6px; font-weight:600;">ORB15_LONG ★</td>
                                <td style="padding:8px 6px;">23</td>
                                <td style="padding:8px 6px;">56.5% (13/23)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.17%</td>
                                <td style="padding:8px 6px; color:#34d399; font-weight:700;">+3.87%</td>
                                <td style="padding:8px 6px;">1.97</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                                <td style="padding:8px 6px;">GOLDEN_RSI_LONG</td>
                                <td style="padding:8px 6px;">20</td>
                                <td style="padding:8px 6px;">60.0% (12/20)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.11%</td>
                                <td style="padding:8px 6px; color:#34d399;">+2.26%</td>
                                <td style="padding:8px 6px;">1.66</td>
                            </tr>
                            <tr>
                                <td style="padding:8px 6px;">TRIPLE_MACD_LONG</td>
                                <td style="padding:8px 6px;">4</td>
                                <td style="padding:8px 6px;">75.0% (3/4)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.15%</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.59%</td>
                                <td style="padding:8px 6px;">2.19</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="card">
                    <h3 style="margin-bottom:10px; color:#a78bfa;">BANKNIFTY (^NSEBANK)</h3>
                    <table style="width:100%; border-collapse:collapse; font-size:13px;">
                        <thead>
                            <tr style="border-bottom:1px solid var(--border); color:#94a3b8; text-align:left;">
                                <th style="padding:8px 6px;">Strategy</th>
                                <th style="padding:8px 6px;">Trades</th>
                                <th style="padding:8px 6px;">Win Rate</th>
                                <th style="padding:8px 6px;">Avg</th>
                                <th style="padding:8px 6px;">Total</th>
                                <th style="padding:8px 6px;">PF</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12); background:rgba(16,185,129,0.08);">
                                <td style="padding:8px 6px; font-weight:700; color:#34d399;">ORB15_LONG ★</td>
                                <td style="padding:8px 6px;">22</td>
                                <td style="padding:8px 6px; font-weight:700;">59.1% (13/22)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.10%</td>
                                <td style="padding:8px 6px; color:#34d399;">+2.16%</td>
                                <td style="padding:8px 6px; font-weight:700;">1.51</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12); background:rgba(16,185,129,0.08);">
                                <td style="padding:8px 6px; font-weight:700; color:#34d399;">GOLDEN_RSI_LONG ★</td>
                                <td style="padding:8px 6px;">19</td>
                                <td style="padding:8px 6px;">52.6% (10/19)</td>
                                <td style="padding:8px 6px; color:#34d399; font-weight:700;">+0.16%</td>
                                <td style="padding:8px 6px; color:#34d399; font-weight:700;">+3.12%</td>
                                <td style="padding:8px 6px; font-weight:700;">1.74</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                                <td style="padding:8px 6px;">ORB15_SHORT</td>
                                <td style="padding:8px 6px;">12</td>
                                <td style="padding:8px 6px;">58.3% (7/12)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.07%</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.83%</td>
                                <td style="padding:8px 6px;">1.40</td>
                            </tr>
                            <tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                                <td style="padding:8px 6px;">SNIPER_LONG</td>
                                <td style="padding:8px 6px;">6</td>
                                <td style="padding:8px 6px;">50.0% (3/6)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.06%</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.36%</td>
                                <td style="padding:8px 6px;">1.24</td>
                            </tr>
                            <tr>
                                <td style="padding:8px 6px;">TRIPLE_MACD_LONG</td>
                                <td style="padding:8px 6px;">3</td>
                                <td style="padding:8px 6px;">33.3% (1/3)</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.04%</td>
                                <td style="padding:8px 6px; color:#34d399;">+0.11%</td>
                                <td style="padding:8px 6px;">1.12</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <!-- Tab: Narrow CPR Scanner -->
    <div id="tab-cpr" class="tab-content">
        <div class="container">
            <div class="card" style="margin-bottom: 18px; border-left: 5px solid #34d399; background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(15,23,42,0.85));">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div>
                        <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:#34d399; font-weight:700; margin-bottom:4px;">📐 Central Pivot Range (CPR) &amp; Narrowband Detector</div>
                        <h2 style="margin-bottom:4px; font-size:19px;">Narrow CPR Breakout Watchlist</h2>
                        <div style="font-size:13px; color:#cbd5e1;">Narrowband = CPR Width &lt; 0.30% of Pivot OR bottom 20th percentile of last 20 sessions. Ultra Narrow &lt; 0.15%.</div>
                    </div>
                    <div style="display:flex; gap:10px; flex-wrap:wrap;">
                        <div style="background:rgba(15,23,42,0.75); border:1px solid var(--border); border-radius:10px; padding:10px 14px; text-align:center;">
                            <div style="font-size:11px; color:#94a3b8;">Total Scanned</div>
                            <div style="font-size:18px; font-weight:800; color:#e2e8f0;">{cpr_total_count}</div>
                        </div>
                        <div style="background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.35); border-radius:10px; padding:10px 14px; text-align:center;">
                            <div style="font-size:11px; color:#34d399;">Narrowband CPR</div>
                            <div style="font-size:18px; font-weight:800; color:#34d399;">{cpr_narrow_count}</div>
                        </div>
                        <div style="background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.35); border-radius:10px; padding:10px 14px; text-align:center;">
                            <div style="font-size:11px; color:#fbbf24;">Ultra Narrow (&lt;0.15%)</div>
                            <div style="font-size:18px; font-weight:800; color:#fbbf24;">{cpr_ultra_count}</div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px;">
                    <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
                        <button type="button" class="cpr-filter-btn" data-filter="NARROW" onclick="setCprFilter('NARROW')" style="padding:6px 12px; border-radius:999px; border:1px solid #34d399; background:rgba(16,185,129,0.2); color:#34d399; font-size:12px; font-weight:700; cursor:pointer;">✅ Narrowband Only</button>
                        <button type="button" class="cpr-filter-btn" data-filter="ULTRA" onclick="setCprFilter('ULTRA')" style="padding:6px 12px; border-radius:999px; border:1px solid var(--border); background:#0f172a; color:#fbbf24; font-size:12px; font-weight:700; cursor:pointer;">🔥 Ultra Narrow</button>
                        <button type="button" class="cpr-filter-btn" data-filter="ALL" onclick="setCprFilter('ALL')" style="padding:6px 12px; border-radius:999px; border:1px solid var(--border); background:#0f172a; color:#cbd5e1; font-size:12px; font-weight:700; cursor:pointer;">📋 All Stocks</button>
                        <select id="cpr-pos-filter" onchange="filterCprTable()" style="padding:6px 10px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:#e2e8f0; font-size:12px;">
                            <option value="ALL">All Positions</option>
                            <option value="ABOVE_CPR">▲ Above CPR</option>
                            <option value="BELOW_CPR">▼ Below CPR</option>
                            <option value="INSIDE_CPR">◆ Inside CPR</option>
                        </select>
                    </div>
                    <input type="text" id="cpr-search-input" onkeyup="filterCprTable()" placeholder="Search symbol..." style="padding:7px 12px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:#e2e8f0; font-size:13px; min-width:190px;" />
                </div>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Rank</th>
                                <th>Symbol</th>
                                <th>LTP</th>
                                <th>Pivot (PP)</th>
                                <th>CPR Top</th>
                                <th>CPR Bottom</th>
                                <th>Width (₹)</th>
                                <th>Width %</th>
                                <th>20D Avg %</th>
                                <th>Pct Rank</th>
                                <th>Band Type</th>
                                <th>Position</th>
                                <th>Prev Session</th>
                            </tr>
                        </thead>
                        <tbody id="cpr-table-body">
                            {cpr_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <!-- Tab 0: Today's Gold (Single Executive Attention Summary) -->
    <div id="tab-gold" class="tab-content active-content">
        <div class="container">
            <!-- Verdict & Regime Hero Card -->
            <div id="gold-verdict-card" class="card" style="margin-bottom: 20px; border-left: 5px solid #f59e0b; background: linear-gradient(135deg, rgba(245,158,11,0.10), rgba(15,23,42,0.85));">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 14px;">
                    <div>
                        <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #fbbf24; font-weight: 700; margin-bottom: 4px;">🏆 Today's Gold — Filtered Action Summary (Calls &amp; Puts)</div>
                        <h2 id="gold-headline" style="margin-bottom: 6px; font-size: 20px;">Loading Today's Gold...</h2>
                        <div id="gold-detail" style="font-size: 13px; color: #cbd5e1;">Filtering all 222 F&amp;O stocks, radar tiers, breadth, and OI/PCR...</div>
                    </div>
                    <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 10px;">
                        <div id="gold-regime-pills" style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12px;"></div>
                        <div style="display: flex; gap: 6px; align-items: center;">
                            <button type="button" class="gold-side-btn" data-side="ALL" onclick="setGoldSideFilter('ALL')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid #3b82f6; background: #3b82f6; color: #fff; font-size: 11px; font-weight: 700; cursor: pointer;">⚡ Both (CE + PE)</button>
                            <button type="button" class="gold-side-btn" data-side="CE" onclick="setGoldSideFilter('CE')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #34d399; font-size: 11px; font-weight: 700; cursor: pointer;">🟢 Calls (CE)</button>
                            <button type="button" class="gold-side-btn" data-side="PE" onclick="setGoldSideFilter('PE')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #f87171; font-size: 11px; font-weight: 700; cursor: pointer;">🔴 Puts (PE)</button>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Section 1: Confirmed Actionable Gold Trades Today -->
            <div class="card" style="margin-bottom: 20px; border-left: 4px solid #10b981;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 style="margin-bottom: 2px; font-size: 17px;">⚡ Act Now — Confirmed Gold Trades Today (CE &amp; PE)</h2>
                        <div style="font-size: 12px; color: var(--text-muted);">Strict HighBeta/Bear ORB15 &amp; 09:30 Sniper triggers that passed breadth, anti-chase, and PCR filters.</div>
                    </div>
                    <button onclick="switchTab('edge')" class="btn-reset-filters" style="padding: 6px 12px; font-size: 12px;">🎯 Full Edge History &rarr;</button>
                </div>
                <div id="gold-confirmed-container"></div>
            </div>

            <!-- Section 1B: 70%+ Proven Institutional Algo Popups (220 F&O Scanner) -->
            <div id="gold-algo70-card" class="card" style="margin-bottom: 20px; border-left: 4px solid #a855f7;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 style="margin-bottom: 2px; font-size: 17px;">🧬 70%+ Proven Institutional Futures &mdash; Live &amp; Next-Open Popup List</h2>
                        <div id="gold-algo70-sub" style="font-size: 12px; color: var(--text-muted);">Auto-scans all ~200 F&amp;O futures every poll; pops up here with chime + toast whenever a 70%+ proven combination is IN ACTION or ARMED, and validates outcomes at EOD.</div>
                    </div>
                    <div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center;">
                        <button type="button" class="algo70-eod-btn" data-eod="ALL" onclick="setAlgo70EodFilter('ALL')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid #a855f7; background: #a855f7; color: #fff; font-size: 11px; font-weight: 700; cursor: pointer;">All</button>
                        <button type="button" class="algo70-eod-btn" data-eod="WIN" onclick="setAlgo70EodFilter('WIN')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #34d399; font-size: 11px; font-weight: 700; cursor: pointer;">✅ Succeeded</button>
                        <button type="button" class="algo70-eod-btn" data-eod="LOSS" onclick="setAlgo70EodFilter('LOSS')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #f87171; font-size: 11px; font-weight: 700; cursor: pointer;">❌ Failed</button>
                        <button type="button" class="algo70-eod-btn" data-eod="PENDING" onclick="setAlgo70EodFilter('PENDING')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #cbd5e1; font-size: 11px; font-weight: 700; cursor: pointer;">⏳ Live / Next</button>
                        <button onclick="switchTab('decoder')" class="btn-reset-filters" style="padding: 6px 12px; font-size: 12px;">⚡ Open Action Scanner &rarr;</button>
                    </div>
                </div>
                <div id="gold-algo70-wrap"></div>
            </div>

            <!-- Section 2A: Call (CE) On Deck -->
            <div id="gold-ce-card" class="card" style="margin-bottom: 20px; border-left: 4px solid #10b981;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 id="gold-ondeck-title" style="margin-bottom: 2px; font-size: 17px;">🟢 Call Setups (CE) — On Deck</h2>
                        <div id="gold-ondeck-sub" style="font-size: 12px; color: var(--text-muted);">Auto-filtered: excludes already-flown names, extended (&gt;4.5% 3d), low PCR (&lt;0.55), and split artifacts.</div>
                    </div>
                    <button onclick="switchTab('sniper')" class="btn-reset-filters" style="padding: 6px 12px; font-size: 12px;">🔭 Full Radar &rarr;</button>
                </div>
                <div class="table-wrap" style="max-height: 320px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Gold Score</th>
                                <th>Symbol &amp; Setup</th>
                                <th>Live ₹ (Day %)</th>
                                <th>Trigger / VWAP Level</th>
                                <th>ATR SL</th>
                                <th>Vol Pace</th>
                                <th>OI% / PCR / RSI</th>
                                <th>Why &amp; Next Action</th>
                            </tr>
                        </thead>
                        <tbody id="gold-ondeck-tbody"></tbody>
                    </table>
                </div>
            </div>

            <!-- Section 2B: Put (PE) On Deck -->
            <div id="gold-pe-card" class="card" style="margin-bottom: 20px; border-left: 4px solid #ef4444;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 id="gold-put-title" style="margin-bottom: 2px; font-size: 17px;">🔴 Put Setups (PE) — On Deck</h2>
                        <div id="gold-put-sub" style="font-size: 12px; color: var(--text-muted);">Auto-filtered bearish breakdowns / VWAP bounce rejections (excludes oversold &lt;-4.5% 3d and high PCR &gt;1.35).</div>
                    </div>
                    <button onclick="switchTab('sniper')" class="btn-reset-filters" style="padding: 6px 12px; font-size: 12px;">🔭 Bear Radar &rarr;</button>
                </div>
                <div class="table-wrap" style="max-height: 320px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Gold Score</th>
                                <th>Symbol &amp; Setup</th>
                                <th>Live ₹ (Day %)</th>
                                <th>Trigger / VWAP Level</th>
                                <th>ATR SL</th>
                                <th>Vol Pace</th>
                                <th>OI% / PCR / RSI</th>
                                <th>Why &amp; Next Action</th>
                            </tr>
                        </thead>
                        <tbody id="gold-put-ondeck-tbody"></tbody>
                    </table>
                </div>
            </div>

            <!-- Section 3: Traps & Names to Avoid Today -->
            <div class="card" style="margin-bottom: 0; border-left: 4px solid #ef4444;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 style="margin-bottom: 2px; font-size: 17px;">🚫 Traps &amp; Names to Avoid Today</h2>
                        <div style="font-size: 12px; color: var(--text-muted);">Opening fades below trigger, low-PCR traps, overextended chasers, and institutional short buildups.</div>
                    </div>
                    <button onclick="switchTab('dashboard')" class="btn-reset-filters" style="padding: 6px 12px; font-size: 12px;">📊 All 222 Stocks &rarr;</button>
                </div>
                <div class="table-wrap" style="max-height: 260px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Trap Type</th>
                                <th>Symbol</th>
                                <th>Live ₹ (Day %)</th>
                                <th>Why Skip</th>
                            </tr>
                        </thead>
                        <tbody id="gold-avoid-tbody"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
    
    <!-- Tab 1: Live Dashboard -->
    <div id="tab-dashboard" class="tab-content">
        <div class="container">
            <!-- Alerts Log Card -->
            <div class="card">
                <h2>🔔 Recent Alerts Log (Latest 50)</h2>
                <div class="table-wrap" style="max-height: 200px; margin-bottom: 24px;">
                    <table id="alerts-log-table">
                        <thead>
                            <tr>
                                <th>Time</th>
                                <th>Symbol</th>
                                <th>Price</th>
                                <th>Severity</th>
                                <th>Trigger</th>
                                <th>Message</th>
                                <th>MACD</th>
                                <th>RSI</th>
                            </tr>
                        </thead>
                        <tbody id="alerts-log-table-body">
                            {alert_rows or '<tr><td colspan="8" style="text-align:center; padding: 30px; color: var(--text-muted);">No alerts logged yet. Awaiting next poll...</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>
            
            <!-- F&O Snapshot Card -->
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                    <h2 style="margin-bottom: 0;">📈 Latest F&O Stock MACD, RSI & Volume Rankings</h2>
                    <button onclick="resetAllFilters()" class="btn-reset-filters">🧹 Clear Filters</button>
                </div>
                
                <div class="table-wrap" style="max-height: 500px;">
                    <table id="snapshot-table">
                        <thead>
                            <tr>
                                <th class="col-symbol">Symbol</th>
                                <th class="col-price">Price</th>
                                <th class="col-day_change">Day Chg %</th>
                                <th class="col-macd_15">MACD (15m)</th>
                                <th class="col-signal_15">Signal (15m)</th>
                                <th class="col-hist_15">Hist (15m)</th>
                                <th class="col-macd_45">MACD (45m)</th>
                                <th class="col-signal_45">Signal (45m)</th>
                                <th class="col-hist_45">Hist (45m)</th>
                                <th class="col-trend">MACD Trend</th>
                                <th class="col-rsi_15">RSI (15m)</th>
                                <th class="col-rsi_30">RSI (30m)</th>
                                <th class="col-rsi_60">RSI (60m)</th>
                                <th class="col-vol">Today's Vol</th>
                                <th class="col-avg_vol">Avg Vol (10d)</th>
                                <th class="col-ratio">Vol Ratio</th>
                                <th class="col-pcr">Option PCR</th>
                                <th class="col-fut_oi">Futures OI</th>
                                <th class="col-oi_chg">OI Chg %</th>
                                <th class="col-macd_day">MACD (Day)</th>
                                <th class="col-signal_day">Signal (Day)</th>
                                <th class="col-hist_day">Hist (Day)</th>
                                <th class="col-rsi_day">RSI (Day)</th>
                                <th class="col-interp">Interpretation</th>
                            </tr>
                            <tr class="filter-row">
                                <td class="col-symbol"><input type="text" id="flt-symbol" oninput="applyAllFilters()" placeholder="Filter symbol..."></td>
                                <td class="col-price"><input type="text" id="flt-price" oninput="applyAllFilters()" placeholder="e.g. >1000"></td>
                                <td class="col-day_change"><input type="text" id="flt-day-change" oninput="applyAllFilters()" placeholder="e.g. >1"></td>
                                <td class="col-macd_15"><input type="text" id="flt-macd-15" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_15"><input type="text" id="flt-signal-15" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_15"><input type="text" id="flt-hist-15" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-macd_45"><input type="text" id="flt-macd-45" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_45"><input type="text" id="flt-signal-45" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_45"><input type="text" id="flt-hist-45" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-trend"><input type="text" id="flt-trend" oninput="applyAllFilters()" placeholder="e.g. >0.1"></td>
                                <td class="col-rsi_15"><input type="text" id="flt-rsi" oninput="applyAllFilters()" placeholder="e.g. >70"></td>
                                <td class="col-rsi_30"><input type="text" id="flt-rsi-30" oninput="applyAllFilters()" placeholder="e.g. >50"></td>
                                <td class="col-rsi_60"><input type="text" id="flt-rsi-60" oninput="applyAllFilters()" placeholder="e.g. >50"></td>
                                <td class="col-vol"><input type="text" id="flt-vol" oninput="applyAllFilters()" placeholder="e.g. >1M"></td>
                                <td class="col-avg_vol"><input type="text" id="flt-avg-vol" oninput="applyAllFilters()" placeholder="e.g. >1M"></td>
                                <td class="col-ratio"><input type="text" id="flt-ratio" oninput="applyAllFilters()" placeholder="e.g. <50"></td>
                                <td class="col-pcr"><input type="text" id="flt-pcr" oninput="applyAllFilters()" placeholder="e.g. >0.9"></td>
                                <td class="col-fut_oi"><input type="text" id="flt-fut-oi" oninput="applyAllFilters()" placeholder="e.g. >10M"></td>
                                <td class="col-oi_chg"><input type="text" id="flt-oi-chg" oninput="applyAllFilters()" placeholder="e.g. >2%"></td>
                                <td class="col-macd_day"><input type="text" id="flt-macd-day" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_day"><input type="text" id="flt-signal-day" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_day"><input type="text" id="flt-hist-day" oninput="applyAllFilters()" placeholder="e.g. >0"></td>
                                <td class="col-rsi_day"><input type="text" id="flt-rsi-day" oninput="applyAllFilters()" placeholder="e.g. >50"></td>
                                <td class="col-interp"><input type="text" id="flt-interp" oninput="applyAllFilters()" placeholder="Filter signal..."></td>
                            </tr>
                        </thead>
                        <tbody id="snapshot-table-body">
                            {snapshot_rows or '<tr><td colspan="24" style="text-align:center; padding: 30px; color: var(--text-muted);">No snapshot data in database.</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
    
    <!-- Tab 4: Volume Dry-up Watchlist -->
    <div id="tab-dryup" class="tab-content">
        <div class="container">
            <!-- Stats cards -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 24px;">
                <div class="card" style="margin-bottom: 0; padding: 16px; display: flex; align-items: center; gap: 16px;">
                    <div style="font-size: 32px;">💧</div>
                    <div>
                        <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Total Dry-up Stocks</span>
                        <span style="font-size: 24px; font-weight: 800; color: #60a5fa; font-family: 'Outfit', sans-serif;">{dryup_count}</span>
                    </div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 16px; display: flex; align-items: center; gap: 16px;">
                    <div style="font-size: 32px;">🌀</div>
                    <div>
                        <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Most Compressed (Lowest Ratio)</span>
                        <span style="font-size: 16px; font-weight: 800; color: #fbbf24; font-family: 'Outfit', sans-serif;">{most_compressed_str}</span>
                    </div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 16px; display: flex; align-items: center; gap: 16px;">
                    <div style="font-size: 32px;">📊</div>
                    <div>
                        <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Average Dry-up Ratio</span>
                        <span style="font-size: 24px; font-weight: 800; color: #34d399; font-family: 'Outfit', sans-serif;">{avg_ratio_str}</span>
                    </div>
                </div>
            </div>

            <!-- Next-Day Breakout Candidates Card -->
            <div class="card" style="margin-bottom: 24px; padding: 20px;">
                <h2 style="margin-top: 0; margin-bottom: 6px; color: #fff; font-family: 'Outfit', sans-serif; display: flex; align-items: center; gap: 8px;">
                    🔮 Tomorrow's Breakout Candidates (EOD Coiling Setups)
                </h2>
                <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 16px;">
                    Stocks exhibiting extreme price compression (Daily Range &le; 1.5%) and decoupled volume dry-up (Bullish &le; 30%, Bearish &le; 60%) alongside daily trend support/resistance. Review near market close (3:15 PM) for next-day breakout entries.
                </div>
                <div class="table-wrap">
                    <table id="coiling-table" style="width: 100%; border-collapse: collapse; text-align: left;">
                        <thead>
                            <tr style="border-bottom: 1px solid var(--border);">
                                <th style="padding: 8px;">Symbol</th>
                                <th style="padding: 8px;">Price</th>
                                <th style="padding: 8px;">Setup Type</th>
                                <th style="padding: 8px;">Today's Vol Ratio</th>
                                <th style="padding: 8px;">Daily MACD Hist</th>
                                <th style="padding: 8px;">Option PCR</th>
                                <th style="padding: 8px;">Futures OI &Delta;%</th>
                                <th style="padding: 8px;">Daily RSI</th>
                                <th style="padding: 8px;">Accumulation Details</th>
                            </tr>
                            <tr class="filter-row">
                                <td class="col-coil-symbol"><input type="text" id="flt-coil-symbol" oninput="applyAllCoilingFilters()" placeholder="Filter symbol..."></td>
                                <td class="col-coil-price"><input type="text" id="flt-coil-price" oninput="applyAllCoilingFilters()" placeholder="e.g. >1000"></td>
                                <td class="col-coil-setup"><input type="text" id="flt-coil-setup" oninput="applyAllCoilingFilters()" placeholder="Filter setup..."></td>
                                <td class="col-coil-ratio"><input type="text" id="flt-coil-ratio" oninput="applyAllCoilingFilters()" placeholder="e.g. <30"></td>
                                <td class="col-coil-macd"><input type="text" id="flt-coil-macd" oninput="applyAllCoilingFilters()" placeholder="e.g. >0"></td>
                                <td class="col-coil-pcr"><input type="text" id="flt-coil-pcr" oninput="applyAllCoilingFilters()" placeholder="e.g. >0.8"></td>
                                <td class="col-coil-oi"><input type="text" id="flt-coil-oi" oninput="applyAllCoilingFilters()" placeholder="e.g. >1%"></td>
                                <td class="col-coil-rsi"><input type="text" id="flt-coil-rsi" oninput="applyAllCoilingFilters()" placeholder="e.g. >50"></td>
                                <td class="col-coil-details"><input type="text" id="flt-coil-details" oninput="applyAllCoilingFilters()" placeholder="Filter details..."></td>
                            </tr>
                        </thead>
                        <tbody id="coiling-table-body">
                            {next_day_candidate_rows if next_day_candidate_rows else '<tr><td colspan="9" style="text-align: center; padding: 24px; color: var(--text-muted);">No coiling next-day setups detected yet (Setups require tight day range and decoupled volume dry-up).</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- Breakout Phase Flow Diagram Card -->
            <div class="card" style="margin-bottom: 24px; padding: 20px;">
                <h3 style="margin-top: 0; margin-bottom: 16px; color: #fff; font-family: 'Outfit', sans-serif; display: flex; align-items: center; gap: 8px;">
                    🔄 Breakout Lifecycle & Flow Phases (Dixon & ABB Pattern)
                </h3>
                <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: rgba(30, 41, 59, 0.5); padding: 16px; border-radius: 8px; border: 1px solid var(--border);">
                    
                    <!-- Phase 1 -->
                    <div style="flex: 1; min-width: 160px; text-align: center; padding: 12px; background: rgba(203, 213, 225, 0.03); border-radius: 6px; border: 1px solid rgba(203, 213, 225, 0.08);">
                        <div style="font-size: 10px; font-weight: bold; color: #94a3b8; text-transform: uppercase; margin-bottom: 6px;">Phase 1: Base</div>
                        <span style="border: 1px solid #cbd5e1; color: #cbd5e1; background: rgba(203, 213, 225, 0.05); padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: bold;">⚪ NEUTRAL</span>
                        <p style="font-size: 11px; color: var(--text-muted); margin: 8px 0 0 0; line-height: 1.3;">Standard consolidation or normal trading activity.</p>
                    </div>
                    
                    <div style="color: var(--text-muted); font-size: 18px; font-weight: bold; margin: 0 4px;">➔</div>
                    
                    <!-- Phase 2 -->
                    <div style="flex: 1; min-width: 160px; text-align: center; padding: 12px; background: rgba(203, 213, 225, 0.05); border-radius: 6px; border: 1px solid rgba(203, 213, 225, 0.15);">
                        <div style="font-size: 10px; font-weight: bold; color: #cbd5e1; text-transform: uppercase; margin-bottom: 6px;">Phase 2: Supply Dry</div>
                        <span style="border: 1px solid #cbd5e1; color: #cbd5e1; background: rgba(203, 213, 225, 0.05); padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: bold; text-transform: uppercase;">💧 VDU ACTIVE</span>
                        <p style="font-size: 11px; color: var(--text-muted); margin: 8px 0 0 0; line-height: 1.3;">Volume drops below 50% average (exhaustion of sellers).</p>
                    </div>
                    
                    <div style="color: var(--text-muted); font-size: 18px; font-weight: bold; margin: 0 4px;">➔</div>
                    
                    <!-- Phase 3 -->
                    <div style="flex: 1; min-width: 160px; text-align: center; padding: 12px; background: rgba(96, 165, 250, 0.05); border-radius: 6px; border: 1px solid rgba(96, 165, 250, 0.2);">
                        <div style="font-size: 10px; font-weight: bold; color: #60a5fa; text-transform: uppercase; margin-bottom: 6px;">Phase 3: Compress</div>
                        <span style="border: 1px solid #60a5fa; color: #60a5fa; background: rgba(96, 165, 250, 0.1); padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: bold; text-transform: uppercase;">⏳ COILING</span>
                        <p style="font-size: 11px; color: var(--text-muted); margin: 8px 0 0 0; line-height: 1.3;">Price compresses within a tight range (consolidating / coiling).</p>
                    </div>
                    
                    <div style="color: var(--text-muted); font-size: 18px; font-weight: bold; margin: 0 4px;">➔</div>
                    
                    <!-- Phase 4 -->
                    <div style="flex: 1; min-width: 160px; text-align: center; padding: 12px; background: rgba(239, 68, 68, 0.03); border-radius: 6px; border: 1px solid rgba(239, 68, 68, 0.15); animation: glow-pulse 2s infinite;">
                        <div style="font-size: 10px; font-weight: bold; color: #f87171; text-transform: uppercase; margin-bottom: 6px;">Phase 4: Launchpad</div>
                        <span style="border: 1px solid #ef4444; color: #f87171; background: rgba(239, 68, 68, 0.1); padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: bold; text-transform: uppercase;">🔥 HIGH PROBABILITY</span>
                        <p style="font-size: 11px; color: var(--text-muted); margin: 8px 0 0 0; line-height: 1.3;">Coiling + Daily MACD Bullish + Option PE Writing support.</p>
                    </div>
                    
                    <div style="color: var(--text-muted); font-size: 18px; font-weight: bold; margin: 0 4px;">➔</div>
                    
                    <!-- Phase 5 -->
                    <div style="flex: 1; min-width: 160px; text-align: center; padding: 12px; background: rgba(16, 185, 129, 0.05); border-radius: 6px; border: 1px solid rgba(16, 185, 129, 0.25);">
                        <div style="font-size: 10px; font-weight: bold; color: #34d399; text-transform: uppercase; margin-bottom: 6px;">Phase 5: Fire Up</div>
                        <span style="border: 1px solid #10b981; color: #34d399; background: rgba(16, 185, 129, 0.1); padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: bold; text-transform: uppercase;">🚀 ACTIVE BREAKOUT</span>
                        <p style="font-size: 11px; color: var(--text-muted); margin: 8px 0 0 0; line-height: 1.3;">Price breaks range on volume explosion & short covering.</p>
                    </div>
                    
                </div>
            </div>

            <!-- F&O Volume Dry-up List Card -->
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                    <h2 style="margin-bottom: 0;">💧 Active Volume Dry-up Watchlist (Sorted by Compression Ratio)</h2>
                    <button onclick="resetAllFilters()" class="btn-reset-filters">🧹 Clear Filters</button>
                </div>
                
                <div class="table-wrap" style="max-height: 500px;">
                    <table id="dryup-table">
                        <thead>
                            <tr>
                                <th class="col-symbol">Symbol</th>
                                <th class="col-price">Price</th>
                                <th class="col-ratio">Vol Ratio</th>
                                <th class="col-vol">Today's Vol</th>
                                <th class="col-avg_vol">Avg Vol (10d)</th>
                                <th class="col-macd_15">MACD (15m)</th>
                                <th class="col-signal_15">Signal (15m)</th>
                                <th class="col-hist_15">Hist (15m)</th>
                                <th class="col-macd_45">MACD (45m)</th>
                                <th class="col-signal_45">Signal (45m)</th>
                                <th class="col-hist_45">Hist (45m)</th>
                                <th class="col-trend">MACD Trend</th>
                                <th class="col-rsi_15">RSI (15m)</th>
                                <th class="col-rsi_30">RSI (30m)</th>
                                <th class="col-rsi_60">RSI (60m)</th>
                                <th class="col-macd_day">MACD (Day)</th>
                                <th class="col-signal_day">Signal (Day)</th>
                                <th class="col-hist_day">Hist (Day)</th>
                                <th class="col-rsi_day">RSI (Day)</th>
                                <th class="col-interp">Interpretation</th>
                                <th class="col-breakout">Breakout Indication</th>
                                <th class="col-analysis" style="text-align: left; min-width: 250px;">Analysis & Reasoning</th>
                            </tr>
                            <tr class="filter-row">
                                <td class="col-symbol"><input type="text" id="flt-dry-symbol" oninput="applyAllDryupFilters()" placeholder="Filter symbol..."></td>
                                <td class="col-price"><input type="text" id="flt-dry-price" oninput="applyAllDryupFilters()" placeholder="e.g. >1000"></td>
                                <td class="col-ratio"><input type="text" id="flt-dry-ratio" oninput="applyAllDryupFilters()" placeholder="e.g. <30"></td>
                                <td class="col-vol"><input type="text" id="flt-dry-vol" oninput="applyAllDryupFilters()" placeholder="e.g. >100K"></td>
                                <td class="col-avg_vol"><input type="text" id="flt-dry-avg-vol" oninput="applyAllDryupFilters()" placeholder="e.g. >100K"></td>
                                <td class="col-macd_15"><input type="text" id="flt-dry-macd-15" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_15"><input type="text" id="flt-dry-signal-15" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_15"><input type="text" id="flt-dry-hist-15" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-macd_45"><input type="text" id="flt-dry-macd-45" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_45"><input type="text" id="flt-dry-signal-45" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_45"><input type="text" id="flt-dry-hist-45" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-trend"><input type="text" id="flt-dry-trend" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-rsi_15"><input type="text" id="flt-dry-rsi" oninput="applyAllDryupFilters()" placeholder="e.g. >50"></td>
                                <td class="col-rsi_30"><input type="text" id="flt-dry-rsi-30" oninput="applyAllDryupFilters()" placeholder="e.g. >50"></td>
                                <td class="col-rsi_60"><input type="text" id="flt-dry-rsi-60" oninput="applyAllDryupFilters()" placeholder="e.g. >50"></td>
                                <td class="col-macd_day"><input type="text" id="flt-dry-macd-day" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-signal_day"><input type="text" id="flt-dry-signal-day" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-hist_day"><input type="text" id="flt-dry-hist-day" oninput="applyAllDryupFilters()" placeholder="e.g. >0"></td>
                                <td class="col-rsi_day"><input type="text" id="flt-dry-rsi-day" oninput="applyAllDryupFilters()" placeholder="e.g. >50"></td>
                                <td class="col-interp"><input type="text" id="flt-dry-interp" oninput="applyAllDryupFilters()" placeholder="Filter signal..."></td>
                                <td class="col-breakout"><input type="text" id="flt-dry-breakout" oninput="applyAllDryupFilters()" placeholder="Filter breakout..."></td>
                                <td class="col-analysis"><input type="text" id="flt-dry-analysis" oninput="applyAllDryupFilters()" placeholder="Filter analysis..."></td>
                            </tr>
                        </thead>
                        <tbody id="dryup-table-body">
                            {dryup_rows or '<tr><td colspan="22" style="text-align:center; padding: 30px; color: var(--text-muted);">No active volume dry-ups detected.</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
    
    <!-- Tab: Volume Buildup Radar -->
    <div id="tab-buildup" class="tab-content">
        <div class="container">
            <!-- Stats cards -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 24px;">
                <div class="card" style="margin-bottom: 0; padding: 16px; display: flex; align-items: center; gap: 16px; grid-column: span 2;">
                    <div style="font-size: 32px;">🚀</div>
                    <div>
                        <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Matching Futures</span>
                        <span id="buildup-count-badge" style="font-size: 24px; font-weight: 800; color: #10b981; font-family: 'Outfit', sans-serif;">0</span>
                    </div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Min 15m Vol %</span>
                    <input type="number" id="buildup-min-15m" value="100" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Max 15m Vol %</span>
                    <input type="number" id="buildup-max-15m" value="500" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Min 45m Vol %</span>
                    <input type="number" id="buildup-min-45m" value="100" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Max 45m Vol %</span>
                    <input type="number" id="buildup-max-45m" value="400" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Min Daily Vol %</span>
                    <input type="number" id="buildup-min-vol" value="80" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Max Daily Vol %</span>
                    <input type="number" id="buildup-max-vol" value="180" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
                <div class="card" style="margin-bottom: 0; padding: 12px 16px; display: flex; flex-direction: column; justify-content: center; gap: 4px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Max Abs Price %</span>
                    <input type="number" id="buildup-max-price-change" value="3.0" step="0.5" oninput="applyBuildupFilters()" style="width: 100%; padding: 6px 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; font-weight: bold; font-family: 'Outfit';">
                </div>
            </div>

            <!-- F&O Volume Buildup List Card -->
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                    <h2 style="margin-bottom: 0;">🚀 Volume Accumulator (Pre-Breakout Radar)</h2>
                    <span style="font-size: 13px; color: var(--text-muted);">
                        Filter for stocks experiencing early volume growth with consolidated prices (Max Price Change constraint) to catch moves before breakout.
                    </span>
                </div>
                
                <div class="table-wrap" style="max-height: 600px;">
                    <table id="buildup-table">
                        <thead>
                            <tr>
                                <th class="col-symbol">Symbol</th>
                                <th class="col-price">Price</th>
                                <th class="col-day_change">Day Change</th>
                                <th class="col-ratio_15m">15m Vol Ratio</th>
                                <th class="col-ratio_45m">45m Vol Ratio</th>
                                <th class="col-ratio">Daily Vol Ratio</th>
                                <th class="col-vol">Today's Vol</th>
                                <th class="col-avg_vol">Avg Vol (10d)</th>
                                <th class="col-macd_15">MACD (15m)</th>
                                <th class="col-signal_15">Signal (15m)</th>
                                <th class="col-hist_15">Hist (15m)</th>
                                <th class="col-macd_45">MACD (45m)</th>
                                <th class="col-signal_45">Signal (45m)</th>
                                <th class="col-hist_45">Hist (45m)</th>
                                <th class="col-trend">MACD Trend</th>
                                <th class="col-rsi_15">RSI (15m)</th>
                                <th class="col-rsi_30">RSI (30m)</th>
                                <th class="col-rsi_60">RSI (60m)</th>
                                <th class="col-pcr">PCR</th>
                                <th class="col-fut_oi">Futures OI</th>
                                <th class="col-oi_chg">OI Change</th>
                                <th class="col-macd_day">MACD (1d)</th>
                                <th class="col-signal_day">Signal (1d)</th>
                                <th class="col-hist_day">Hist (1d)</th>
                                <th class="col-rsi_day">RSI (1d)</th>
                                <th class="col-interp">Signal Interpretation</th>
                            </tr>
                        </thead>
                        <tbody id="buildup-table-body">
                            {buildup_rows or '<tr><td colspan="26" style="text-align:center; padding: 30px; color: var(--text-muted);">No symbols loaded.</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
    
    <!-- Tab: Focus Panel -->
    <div id="tab-focus" class="tab-content">
        <div class="container">
            <!-- Focus config card -->
            <div class="card" style="max-width: 1000px; margin: 0 auto 24px auto;">
                <h2>⭐ Focus Filter Configuration</h2>
                <div style="margin-bottom: 20px; font-size: 13px; color: var(--text-muted);">
                    Customize focus alerts parameters. This panel screens triggered alerts based on minimum Volume Ratio, Severity, and type.
                </div>
                
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 16px; align-items: end;">
                    <div class="form-group" style="margin-bottom: 0; grid-column: span 2;">
                        <label for="inp-focus-preset">🏆 Mined Pattern Presets</label>
                        <select id="inp-focus-preset" onchange="applyFocusPreset()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="NONE" selected>Select a Mined Pattern Confluence Preset...</option>
                            <option value="BULLISH_CONFLUENCE">🟢 Bullish Confluence (RSI 50-70 | PCR < 0.8 | Futures OI Δ >= +3.0% | Vol Ratio >= 100%) - Win Rate: 56.8%</option>
                            <option value="BEARISH_CONFLUENCE">🔴 Bearish Confluence (RSI 50-70 | PCR 0.8-1.2 | Futures OI Δ < 0% | Vol Ratio >= 100%) - Win Rate: 60.0%</option>
                            <option value="SMART_MONEY_CONFLUENCE">💎 Smart Money Confluence (PCR >= 0.8 | Vol Ratio >= 100% | RSI < 65)</option>
                            <option value="CLEAR">🔄 Reset / Clear Filters</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0; grid-column: span 1;">
                        <button onclick="applySmartMoneyFilters()" class="btn-reset-filters" style="width: 100%; padding: 8px 12px; height: 38px; background: #3b82f6; border: none; font-weight: bold; color: white; box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25); display: flex; align-items: center; justify-content: center; gap: 6px; cursor: pointer;">💎 Apply Smart Money Filters</button>
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px;">
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-vol-ratio">💧 Min Vol Ratio %</label>
                        <input type="number" id="inp-focus-vol-ratio" value="100" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-severity">⚠️ Min Severity</label>
                        <select id="inp-focus-severity" onchange="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="CRITICAL">CRITICAL</option>
                            <option value="HIGH">HIGH and above</option>
                            <option value="MEDIUM">MEDIUM and above</option>
                            <option value="INFO" selected>INFO and above</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-type">🔔 Trigger Type</label>
                        <select id="inp-focus-type" onchange="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>ALL TRIGGERS</option>
                            <option value="BULLISH_CROSSOVER">BULLISH CROSSOVER</option>
                            <option value="BEARISH_CROSSOVER">BEARISH CROSSOVER</option>
                            <option value="MOMENTUM_START">MOMENTUM START</option>
                            <option value="VOLUME_DRYUP">VOLUME DRYUP</option>
                            <option value="MACD_INCREASE">MACD INCREASE</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-sort-col">📊 Sort By</label>
                        <select id="inp-focus-sort-col" onchange="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="vol_ratio" selected>Volume Ratio</option>
                            <option value="timestamp">Alert Time</option>
                            <option value="severity">Severity</option>
                            <option value="symbol">Symbol</option>
                            <option value="price">Price</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-sort-order">↕️ Sort Order</label>
                        <select id="inp-focus-sort-order" onchange="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="desc" selected>Descending</option>
                            <option value="asc">Ascending</option>
                        </select>
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-top: 16px;">
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-min-rsi">📉 Min RSI</label>
                        <input type="number" id="inp-focus-min-rsi" value="0" min="0" max="100" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-max-rsi">📈 Max RSI</label>
                        <input type="number" id="inp-focus-max-rsi" value="100" min="0" max="100" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-min-pcr">⚖️ Min Option PCR</label>
                        <input type="number" id="inp-focus-min-pcr" value="0.0" step="0.1" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-max-pcr">⚖️ Max Option PCR</label>
                        <input type="number" id="inp-focus-max-pcr" value="99.0" step="0.1" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-min-oi-chg">📈 Min Futures OI Δ%</label>
                        <input type="number" id="inp-focus-min-oi-chg" value="-99" step="0.5" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-focus-max-oi-chg">📉 Max Futures OI Δ%</label>
                        <input type="number" id="inp-focus-max-oi-chg" value="999" step="0.5" oninput="renderFocusAlerts()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                </div>
            </div>
            
            <!-- Focus table card -->
            <div class="card" style="max-width: 1000px; margin: 0 auto;">
                <h2>⭐ Focus Alerts Screener</h2>
                <div class="table-wrap" style="max-height: 500px;">
                    <table id="focus-table">
                        <thead>
                            <tr>
                                <th>Time</th>
                                <th>Symbol</th>
                                <th>Price</th>
                                <th>Severity</th>
                                <th>Trigger</th>
                                <th>Message</th>
                                <th>Volume Ratio %</th>
                                <th>MACD (15m)</th>
                                <th>RSI (15m)</th>
                                <th>Option PCR</th>
                                <th>Futures OI Δ%</th>
                            </tr>
                        </thead>
                        <tbody id="focus-table-body">
                            <!-- Populated dynamically via JS -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <!-- Tab: Edge Scanner (Single #1 Final Approach: HighBeta_ORB15) -->
    <div id="tab-edge" class="tab-content">
        <div class="container">
            <!-- Live Market Regime & Walk-Forward ML Intelligence Strip -->
            <div id="edge-intel-banner" class="card" style="margin-bottom: 16px; padding: 14px 18px; border-left: 4px solid #8b5cf6; background: linear-gradient(90deg, rgba(139,92,246,0.08), rgba(15,23,42,0.7));">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
                    <div id="edge-regime-box" style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12px;">
                        <span style="color: var(--text-muted);">Loading Regime...</span>
                    </div>
                    <div id="edge-ml-calib-box" style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-size: 12px;">
                        <span style="color: var(--text-muted);">Loading Walk-Forward ML...</span>
                    </div>
                </div>
            </div>

            <!-- Combined KPI Summary Row -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 16px; margin-bottom: 20px;">
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">HighBeta ORB15 Signals</span>
                    <div id="edge-kpi-count" style="font-size: 22px; font-weight: 800; color: #fff; font-family: 'Outfit', sans-serif; margin-top: 4px;">0</div>
                    <div id="edge-kpi-syms" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">0 High Conv | 0 Std</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Win Rate (Net of Cost)</span>
                    <div id="edge-kpi-win" style="font-size: 22px; font-weight: 800; color: #10b981; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="edge-kpi-win-sub" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">EOD: 0 | SL: 0</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Profit Factor</span>
                    <div id="edge-kpi-pf" style="font-size: 22px; font-weight: 800; color: #60a5fa; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="edge-kpi-pf-sub" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Gross Win / Gross Loss</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Net Simulated P&amp;L</span>
                    <div id="edge-kpi-net" style="font-size: 22px; font-weight: 800; color: #34d399; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="edge-kpi-avg" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Avg: — / trade</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Live Active &amp; Peak/DD</span>
                    <div id="edge-kpi-active" style="font-size: 20px; font-weight: 800; color: #fbbf24; font-family: 'Outfit', sans-serif; margin-top: 4px;">0 Active</div>
                    <div id="edge-kpi-mfemae" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">MFE: — | MAE: —</div>
                </div>
            </div>

            <!-- Filter Bar -->
            <div class="card" style="margin-bottom: 20px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px;">
                    <div>
                        <h2 style="margin-bottom: 4px;">🎯 Edge Scanner — Final Approach: HighBeta ORB15 (60d Validated + Walk-Forward ML)</h2>
                        <div style="font-size: 12px; color: var(--text-muted);">
                            60d Proven Engine (ALL F&amp;O Stocks): Daily ATR% &ge; 2.75% + Prior 3d Chg &le; +4.0% + 09:30–10:30 ORB15 Break (Close Pos &ge; 60%) + Above VWAP + 15m/45m Momentum + Vol Pace &ge; 135% + Market Breadth &ge; 58% (PCR &lt; 0.55 skipped). Dynamic ATR SL (0.45&times;ATR, 1.0–2.2%) + Profit Trail (+2.5%&rarr;+0.5%, +4.0%&rarr;+1.5%).
                        </div>
                    </div>
                    <button onclick="resetEdgeFilters()" class="btn-reset-filters" style="padding: 8px 14px; font-size: 12px;">🔄 Reset Filters</button>
                </div>

                <!-- Filter Row -->
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 12px; align-items: end;">
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-date">📅 Date Preset / Older Dates</label>
                        <select id="inp-edge-date" onchange="onEdgeDateSelectChange()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL">All Dates</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-date-picker">🗓️ Pick Specific Date</label>
                        <input type="date" id="inp-edge-date-picker" onchange="onEdgeDatePickerChange()" style="width: 100%; padding: 7px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; color-scheme: dark; cursor: pointer;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-dir">🎯 Direction (CE / PE)</label>
                        <select id="inp-edge-dir" onchange="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>Both Calls &amp; Puts</option>
                            <option value="BUY CE">🟢 Calls Only (HighBeta ORB15)</option>
                            <option value="BUY PE">🔴 Puts Only (Bear ORB15)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-side">⭐ Conviction Tier</label>
                        <select id="inp-edge-side" onchange="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All Conviction Tiers</option>
                            <option value="HIGH CONVICTION">★ High Conviction (Breadth &ge; 65% &amp; Vol &ge; 180%)</option>
                            <option value="STANDARD">Standard (Breadth &ge; 58% + ATR + ORB15)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-status">📍 Status</label>
                        <select id="inp-edge-status" onchange="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All Statuses</option>
                            <option value="ACTIVE">🔵 HOLD / ACTIVE (Open)</option>
                            <option value="TRAIL_SL">🛡️ TRAIL SL (Profit Locked)</option>
                            <option value="SL_HIT">🛑 CUT SL (Initial Stop)</option>
                            <option value="EOD">⏱️ EOD EXIT (15:15)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-ml">🧠 ML Confidence</label>
                        <select id="inp-edge-ml" onchange="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All ML Scores</option>
                            <option value="60">🧠 High Edge (&ge; 60%)</option>
                            <option value="50">✅ Positive (&ge; 50%)</option>
                            <option value="LOW">⚠️ Low Edge (&lt; 50%)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-symbol">🔎 Symbol</label>
                        <input type="text" id="inp-edge-symbol" placeholder="e.g. PRESTIGE" oninput="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-edge-sort">↕️ Sort By</label>
                        <select id="inp-edge-sort" onchange="renderEdgeScanner()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="time_desc" selected>Time (Newest First)</option>
                            <option value="ml_desc">ML Score (High &rarr; Low)</option>
                            <option value="time_asc">Time (Oldest First)</option>
                            <option value="ret_desc">Net P&amp;L (High &rarr; Low)</option>
                            <option value="vr_desc">Vol Pace (High &rarr; Low)</option>
                            <option value="mfe_desc">Peak MFE (High &rarr; Low)</option>
                        </select>
                    </div>
                </div>

                <!-- Quick Date Pills -->
                <div id="edge-date-pills" style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px;">
                    <!-- Populated dynamically via JS -->
                </div>

                <!-- Toggles Row -->
                <div style="display: flex; flex-wrap: wrap; gap: 20px; align-items: center; padding-top: 10px; border-top: 1px solid var(--border); font-size: 13px;">
                    <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; color: #e2e8f0;">
                        <input type="checkbox" id="inp-edge-dedup" checked onchange="renderEdgeScanner()" style="width: 16px; height: 16px; accent-color: var(--primary); cursor: pointer;">
                        First signal per symbol &amp; day (Trade-level deduped)
                    </label>
                    <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; color: #e2e8f0;">
                        <input type="checkbox" id="inp-edge-sound" checked onchange="localStorage.setItem('edge_sound_enabled', this.checked)" style="width: 16px; height: 16px; accent-color: #10b981; cursor: pointer;">
                        🔔 Chime + toast on new live HighBeta ORB15 signal (30s auto-refresh)
                    </label>
                </div>
            </div>

            <!-- Final Single-Approach Trade Desk Container -->
            <div id="edge-approaches-container" style="display: flex; flex-direction: column; gap: 20px;">
                <!-- Populated dynamically via JS -->
            </div>
        </div>
    </div>

    <!-- Tab: Morning Sniper (08:45 Pre-Market Coiled Radar + 09:30 Opening Sniper) -->
    <div id="tab-sniper" class="tab-content">
        <div class="container">
            <!-- Section 1: Pre-Market Coiled Watchlist -->
            <div class="card" style="margin-bottom: 20px; border-left: 4px solid #f59e0b;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px;">
                    <div>
                        <h2 style="margin-bottom: 4px;">🌅 Stage 1: Pre-Market Coiled Radar ("Pre-Loaded Guns" — Next Open Watchlist)</h2>
                        <div style="font-size: 12px; color: var(--text-muted);">
                            Scanned from latest completed EOD bar (<strong id="sniper-radar-asof" style="color:#fbbf24;">—</strong>): stocks with Quiet Institutional Absorption (&ge;180% vol flat), Tight Coils / NR4 under 20d High, ready for a <strong>09:30 Open</strong> break above Yesterday's High.
                        </div>
                    </div>
                    <span id="sniper-radar-count-badge" style="background: rgba(245, 158, 11, 0.16); border: 1px solid rgba(245, 158, 11, 0.4); color: #fbbf24; font-weight: 700; padding: 5px 12px; border-radius: 8px; font-size: 12px;">0 Watch</span>
                </div>

                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 14px; align-items: end;">
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-sniper-dir">🎯 Direction (CE / PE)</label>
                        <select id="inp-sniper-dir" onchange="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>Both Calls &amp; Puts</option>
                            <option value="CE">🟢 Calls Only (Bull Radar + 09:30 CE)</option>
                            <option value="PE">🔴 Puts Only (Bear Radar + 09:30 PE)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-radar-tier">🧬 Coiled Pattern Tier</label>
                        <select id="inp-radar-tier" onchange="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All Pre-Market Tiers</option>
                            <option value="ABSORB">🔥 ABSORB (Call)</option>
                            <option value="COIL">💎 COIL (Call)</option>
                            <option value="READY">⚡ READY (Call)</option>
                            <option value="DIST">🔻 DIST (Put)</option>
                            <option value="COIL_BEAR">🧊 COIL BEAR (Put)</option>
                            <option value="READY_BEAR">🎯 READY BEAR (Put)</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-radar-min-atr">⚡ Min ATR %</label>
                        <input type="number" id="inp-radar-min-atr" value="2.5" step="0.25" oninput="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-radar-sym">🔎 Search Radar Symbol</label>
                        <input type="text" id="inp-radar-sym" placeholder="e.g. PRESTIGE" oninput="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                </div>

                <div class="table-wrap" style="max-height: 360px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Tier</th>
                                <th>Symbol</th>
                                <th>Last Close ₹</th>
                                <th>Break Trigger ₹ (&gt;High)</th>
                                <th>20d High %</th>
                                <th>Absorb Days (5d)</th>
                                <th>Max 5d Vol</th>
                                <th>Last Vol</th>
                                <th>ATR %</th>
                                <th>3d Chg %</th>
                                <th>NR4 / Coil</th>
                                <th>OI% / PCR</th>
                            </tr>
                        </thead>
                        <tbody id="sniper-radar-tbody"></tbody>
                    </table>
                </div>
            </div>

            <!-- Section 2: 09:30 Opening Sniper KPIs & Signals -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 16px; margin-bottom: 20px;">
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">09:30 Sniper Shots</span>
                    <div id="sniper-kpi-count" style="font-size: 22px; font-weight: 800; color: #fff; font-family: 'Outfit', sans-serif; margin-top: 4px;">0</div>
                    <div id="sniper-kpi-sub" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">0 Absorb | 0 Coil</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Sniper Win Rate</span>
                    <div id="sniper-kpi-win" style="font-size: 22px; font-weight: 800; color: #10b981; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="sniper-kpi-win-sub" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">EOD: 0 | SL: 0</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Sniper Profit Factor</span>
                    <div id="sniper-kpi-pf" style="font-size: 22px; font-weight: 800; color: #60a5fa; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="sniper-kpi-pf-sub" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Gross Win / Gross Loss</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Net Simulated P&amp;L</span>
                    <div id="sniper-kpi-net" style="font-size: 22px; font-weight: 800; color: #34d399; font-family: 'Outfit', sans-serif; margin-top: 4px;">—</div>
                    <div id="sniper-kpi-avg" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Avg: — / trade</div>
                </div>
                <div class="card" style="margin-bottom: 0; padding: 14px 16px;">
                    <span style="font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; display: block;">Live Active &amp; Peak/DD</span>
                    <div id="sniper-kpi-active" style="font-size: 20px; font-weight: 800; color: #fbbf24; font-family: 'Outfit', sans-serif; margin-top: 4px;">0 Active</div>
                    <div id="sniper-kpi-mfemae" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">MFE: — | MAE: —</div>
                </div>
            </div>

            <div class="card" style="border-left: 4px solid #3b82f6;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px;">
                    <div>
                        <h2 style="margin-bottom: 4px;">🎯 Stage 2: 09:30 Opening Sniper Signals (Calls &amp; Puts + Walk-Forward ML)</h2>
                        <div style="font-size: 12px; color: var(--text-muted);">
                            CE: Near 20d High + 09:15 Close &gt; Prev High + Breadth &ge; 55% &bull; PE: Near 20d Low + 09:15 Close &lt; Prev Low + Breadth &le; 45% &bull; Dynamic ATR SL + Profit Trail
                        </div>
                    </div>
                    <button onclick="resetSniperFilters()" class="btn-reset-filters" style="padding: 8px 14px; font-size: 12px;">🔄 Reset Filters</button>
                </div>

                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 14px; align-items: end;">
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-sniper-date">📅 Filter Date</label>
                        <select id="inp-sniper-date" onchange="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL">All Dates</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-sniper-conv">🧬 Pre-Market Tier</label>
                        <select id="inp-sniper-conv" onchange="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All Tiers</option>
                            <option value="ABSORB + SNIPER">🔥 ABSORB + SNIPER (Call)</option>
                            <option value="DIST + SNIPER">🔻 DIST + SNIPER (Put)</option>
                            <option value="COIL + SNIPER">💎 COIL + SNIPER</option>
                            <option value="READY SNIPER">⚡ READY SNIPER</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-sniper-status">📍 Status</label>
                        <select id="inp-sniper-status" onchange="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white; cursor: pointer;">
                            <option value="ALL" selected>All Statuses</option>
                            <option value="ACTIVE">🔵 HOLD / ACTIVE</option>
                            <option value="TRAIL_SL">🛡️ TRAIL SL</option>
                            <option value="SL_HIT">🛑 CUT SL</option>
                            <option value="EOD">⏱️ EOD EXIT</option>
                        </select>
                    </div>
                    <div class="form-group" style="margin-bottom: 0;">
                        <label for="inp-sniper-sym">🔎 Symbol</label>
                        <input type="text" id="inp-sniper-sym" placeholder="e.g. PRESTIGE" oninput="renderSniperTab()" style="width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; color: white;">
                    </div>
                </div>

                <div class="table-wrap" style="max-height: 440px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Entry Time (09:30)</th>
                                <th>Action &amp; Tier</th>
                                <th>Symbol</th>
                                <th>Entry ₹</th>
                                <th>ATR SL ₹</th>
                                <th>Live / Exit ₹</th>
                                <th>Status &amp; Time</th>
                                <th>Net P&amp;L %</th>
                                <th>Peak / DD</th>
                                <th>ATR / Gap / 3d%</th>
                                <th>Breadth %</th>
                                <th>09:15 Vol Pace</th>
                                <th>OI% / PCR</th>
                                <th>ML Score &amp; Intel</th>
                            </tr>
                        </thead>
                        <tbody id="sniper-trades-tbody"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <!-- Tab 3: EOD Retrospection -->
    <div id="tab-retro" class="tab-content">
        <div class="container" style="max-width: 1100px; margin: 0 auto;">
            <div style="margin-bottom: 20px;">
                <h2 style="font-family: 'Outfit', sans-serif; font-size: 22px; color: #fff; margin-bottom: 4px;">🔍 End-Of-Day Prediction Retrospection</h2>
                <p style="font-size: 13px; color: var(--text-muted);">
                    Evaluates accuracy of alerts generated throughout the day against 3:30 PM closing prices, performing automated diagnostic analyses on failed signals.
                </p>
            </div>
            {retro_control_html}{retro_html}
        </div>
    </div>
    
    <!-- Tab 5: AI Optimizer -->
    <div id="tab-ai" class="tab-content">
        <div class="container" style="max-width: 1100px; margin: 0 auto;">
            {ai_html}
        </div>
    </div>

    <!-- Tab: Institutional Algo Decoder & Help -->
    <div id="tab-decoder" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; padding:10px 14px; background:rgba(15,23,42,0.7); border:1px solid var(--border); border-radius:8px;">
            <div style="font-size:12px; color:#94a3b8;">Re-scan all F&amp;O futures (Quantsapp + yfinance) and regenerate dashboard</div>
            <button type="button" id="btn-regenerate-scan" onclick="regenerateAndScan()" class="btn-reset-filters" style="padding:7px 14px; font-size:12px; font-weight:600; background:var(--primary); color:#fff; border-color:var(--primary);">🔄 Regenerate &amp; Scan All Futures</button>
        </div>
        <script>
        async function regenerateAndScan() {{
            const btn = document.getElementById('btn-regenerate-scan');
            if (!btn || btn.disabled) return;
            btn.disabled = true;
            btn.textContent = '⏳ Scanning & Regenerating...';
            try {{
                const res = await fetch('/api/regenerate', {{ method: 'POST' }});
                if (res.ok) {{
                    btn.textContent = '✅ Started! Refreshing in ~60s...';
                    setTimeout(() => location.reload(), 65000);
                }} else {{
                    btn.textContent = '❌ Failed (' + res.status + ')';
                    btn.disabled = false;
                }}
            }} catch (e) {{
                btn.textContent = '❌ Error';
                btn.disabled = false;
            }}
        }}
        </script>
        {decoder_html}
    </div>

    <!-- Tab: Gamma Explosion -->
    <div id="tab-gamma" class="tab-content">
        <div class="card" style="max-width: 1200px; margin: 0 auto;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px;">
                <div>
                    <h2 style="margin:0 0 4px 0;">💥 Gamma Explosion Scanner</h2>
                    <div style="font-size:12px; color:#94a3b8;">Detects potential gamma squeezes using Quantsapp live Option OI unwinding (CE/PE OI Chg &lt; 0) + Futures price move, with on-demand Option Chain check.</div>
                </div>
                <button type="button" id="btn-scan-gamma" onclick="scanGammaExplosion()" class="btn-reset-filters" style="padding:7px 14px; font-size:12px; font-weight:600; background:var(--primary); color:#fff; border-color:var(--primary);">🔍 Scan Live Gamma Setups</button>
            </div>
            <div id="gamma-status" style="font-size:12px; color:#94a3b8; margin-bottom:10px;">Click "Scan Live Gamma Setups" to query Quantsapp live OI &amp; Futures data.</div>
            <div class="table-wrap" style="max-height: 620px;">
                <table>
                    <thead>
                        <tr>
                            <th>Symbol</th>
                            <th>Futures Price</th>
                            <th>Day Chg %</th>
                            <th>CE OI Chg</th>
                            <th>PE OI Chg</th>
                            <th>Gamma Setup</th>
                            <th>Option Chain</th>
                        </tr>
                    </thead>
                    <tbody id="gamma-tbody">
                        <tr><td colspan="7" style="text-align:center; color:#94a3b8;">No scan run yet.</td></tr>
                    </tbody>
                </table>
            </div>
        </div>
        <script>
        async function scanGammaExplosion() {{
            const btn = document.getElementById('btn-scan-gamma');
            const status = document.getElementById('gamma-status');
            const tbody = document.getElementById('gamma-tbody');
            btn.disabled = true;
            status.textContent = 'Querying Quantsapp live OI & Futures...';
            try {{
                const [oiRes, futRes] = await Promise.all([
                    fetch('http://localhost:8000/api/options-oi'),
                    fetch('http://localhost:8000/api/futures-prices')
                ]);
                const oiJson = await oiRes.json();
                const futJson = await futRes.json();
                const futMap = {{}};
                (futJson.data || []).forEach(r => {{ futMap[r.symbol] = r; }});
                const oiMap = {{}};
                (oiJson.data || []).forEach(r => {{ oiMap[r.symbol] = r; }});

                // Time-of-day normalized volume pace helper (375m NSE session: 09:15-15:30 IST)
                const nowIst = new Date(new Date().toLocaleString('en-US', {{ timeZone: 'Asia/Kolkata' }}));
                const minsOpen = Math.max(15, Math.min(375, (nowIst.getHours() * 60 + nowIst.getMinutes()) - (9 * 60 + 15)));
                const paceFactor = minsOpen / 375.0;

                const rows = [];
                const seen = new Set();
                document.querySelectorAll('#tab-live tbody tr').forEach(tr => {{
                    const symEl = tr.querySelector('.col-symbol');
                    if (!symEl) return;
                    const sym = symEl.innerText.replace('NSE:', '').trim().toUpperCase();
                    if (seen.has(sym)) return;
                    seen.add(sym);
                    const f = futMap[sym] || {{}};
                    const o = oiMap[sym] || {{}};
                    const price = f.price != null ? f.price : (tr.querySelector('.col-price')?.innerText.replace(/[^0-9.-]/g, '') || '-');
                    const chg = f.change_pct != null ? f.change_pct : (parseFloat(tr.getAttribute('data-change')) || 0);
                    const rsi = parseFloat(tr.getAttribute('data-rsi')) || 50;
                    const macd45 = parseFloat(tr.getAttribute('data-macd45')) || 0;
                    const hist15 = parseFloat(tr.getAttribute('data-hist')) || 0;
                    const ce = o.ce_oi_chg || 0;
                    const pe = o.pe_oi_chg || 0;

                    let setup = null;
                    if (ce < 0 && chg > 0.3) setup = '🟢 GAMMA_BULL_SQUEEZE (CE Unwinding)';
                    else if (pe < 0 && chg < -0.3) setup = '🔴 GAMMA_BEAR_SQUEEZE (PE Unwinding)';
                    else if (chg >= -0.7 && chg <= 1.0 && rsi >= 58 && rsi <= 68 && hist15 > 0 && macd45 > -1.0) setup = `⚡ PRE_GAMMA_BULL (RSI ${{rsi.toFixed(0)}}, 15mHist+, 45m+)`;
                    else if (chg <= 0.7 && chg >= -1.0 && rsi >= 32 && rsi <= 42 && hist15 < 0 && macd45 < 1.0) setup = `⚡ PRE_GAMMA_BEAR (RSI ${{rsi.toFixed(0)}}, 15mHist-, 45m-)`;
                    else if (chg >= -0.7 && chg <= 1.0 && rsi >= 50 && hist15 > 0 && macd45 > -8.0 && macd45 <= -1.0) setup = `🟡 GAMMA_COIL_45M (45m ${{macd45.toFixed(1)}}, 15mHist+)`;
                    else if (chg >= 2.0) setup = '🚀 GAMMA_BULL_EXPANSION (Momentum + OI)';
                    else if (chg <= -2.0) setup = '💥 GAMMA_BEAR_EXPANSION (Momentum + OI)';
                    else if (ce < 0 || pe < 0) setup = '🟡 GAMMA_PRE_SQUEEZE (OI Unwinding)';
                    if (setup) rows.push({{ symbol: sym, price, chg, ce, pe, setup }});
                }});
                if (!rows.length) {{
                    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:#94a3b8;">No active Gamma Unwinding setups right now.</td></tr>';
                }} else {{
                    tbody.innerHTML = rows.map(r => `
                        <tr>
                            <td style="font-weight:700; color:#fff;">NSE:${{r.symbol}}</td>
                            <td>₹${{r.price}}</td>
                            <td style="font-weight:700; color:${{r.chg >= 0 ? '#34d399' : '#f87171'}};">${{r.chg}}%</td>
                            <td>${{r.ce}}</td>
                            <td>${{r.pe}}</td>
                            <td style="font-weight:600;">${{r.setup}}</td>
                            <td><a href="http://localhost:8000/api/option-chain/${{r.symbol}}" target="_blank" style="color:#60a5fa; text-decoration:none;">Inspect Chain ↗</a></td>
                        </tr>
                    `).join('');
                }}
                status.textContent = `Scanned ${{(oiJson.data || []).length}} OI symbols & ${{(futJson.data || []).length}} Futures — found ${{rows.length}} Gamma setups.`;
            }} catch (e) {{
                status.textContent = '❌ Error querying localhost:8000: ' + e;
            }} finally {{
                btn.disabled = false;
            }}
        }}
        </script>
    </div>

    <!-- Tab: Notifications History -->
    <div id="tab-notifications" class="tab-content">
        <div class="card" style="max-width: 1100px; margin: 0 auto;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
                <div>
                    <h2 style="margin:0 0 4px 0;">🔔 Notifications History</h2>
                    <div style="font-size:12px; color:#94a3b8;">All desktop alerts (Skill Updates, Direction Changes, Morning Sniper, Pre-Market Radar)</div>
                </div>
                <button type="button" onclick="loadNotifications()" class="btn-reset-filters" style="padding:6px 12px; font-size:12px;">🔄 Refresh</button>
            </div>
            <div class="table-wrap" style="max-height: 640px;">
                <table>
                    <thead>
                        <tr>
                            <th style="width:170px;">Time (IST)</th>
                            <th style="width:260px;">Title</th>
                            <th>Details</th>
                        </tr>
                    </thead>
                    <tbody id="notifications-tbody">
                        <tr><td colspan="3" style="text-align:center; color:#94a3b8; padding:20px;">Loading notifications...</td></tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>
    
    <!-- Tab 2: Configurations Panel -->
    <div id="tab-config" class="tab-content">
        <div class="card" style="max-width: 600px; margin: 0 auto;">
            <h2>⚙️ System Configurations</h2>
            <div style="margin-bottom: 20px; font-size: 13px; color: var(--text-muted);">
                Modify the operational parameters of the tracking daemon. Changes are applied dynamically on the next poll.
            </div>
            
            <div class="form-group">
                <label for="inp-interval">🕒 Poll Interval (Minutes)</label>
                <input type="number" step="0.5" min="0.5" id="inp-interval">
            </div>
            
            <div class="form-group">
                <label for="inp-momentum">🔥 MACD Momentum Threshold (e.g. 5.0)</label>
                <input type="number" step="0.1" id="inp-momentum">
            </div>
            
            <div class="form-group">
                <label for="inp-increase">📈 Alert Trigger MACD Increase (Minimum Change)</label>
                <input type="number" step="0.05" id="inp-increase">
            </div>

            <div class="form-group">
                <label for="inp-vol-ratio">📊 Volume Ratio Alert Threshold (e.g. 2.0x average)</label>
                <input type="number" step="0.1" min="0.1" id="inp-vol-ratio">
            </div>
            
            <div class="form-group" style="display: flex; align-items: center; gap: 10px; margin-top: 16px; margin-bottom: 12px;">
                <input type="checkbox" id="cfg-enable-ai" style="width: 20px; height: 20px; cursor: pointer; accent-color: var(--primary);">
                <label for="cfg-enable-ai" style="margin-bottom: 0; cursor: pointer; font-weight: bold; color: #fff;">🤖 Enable Adaptive AI Filtering (Low Conviction Suppression)</label>
            </div>
            
            <div class="form-group" style="display: flex; align-items: center; gap: 10px; margin-top: 12px; margin-bottom: 24px;">
                <input type="checkbox" id="cfg-enable-retro" style="width: 20px; height: 20px; cursor: pointer; accent-color: var(--primary);">
                <label for="cfg-enable-retro" style="margin-bottom: 0; cursor: pointer; font-weight: bold; color: #fff;">🔍 Enable EOD Retrospective Analysis</label>
            </div>
            
            <button class="btn-submit" onclick="saveConfig()">💾 Save Configuration</button>
        </div>

        <div class="card" style="max-width: 600px; margin: 24px auto 0 auto;">
            <h2>🔊 Audible Alerts Settings</h2>
            <div style="margin-bottom: 20px; font-size: 13px; color: var(--text-muted);">
                Enable sound alerts and customize how they beep for different indicators.
            </div>
            
            <div class="form-group" style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px;">
                <input type="checkbox" id="cfg-audio-enabled" style="width: 20px; height: 20px; cursor: pointer; accent-color: var(--primary);">
                <label for="cfg-audio-enabled" style="margin-bottom: 0; cursor: pointer; font-weight: bold; color: #fff;">🔊 Enable Sound Alerts in Dashboard</label>
            </div>
            
            <div class="form-group" style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
                <input type="checkbox" id="cfg-audio-startup" style="width: 20px; height: 20px; cursor: pointer; accent-color: var(--primary);">
                <label for="cfg-audio-startup" style="margin-bottom: 0; cursor: pointer; color: var(--text-main);">🎵 Play Startup Chime on Dashboard Load</label>
            </div>

            <div style="border-top: 1px solid var(--border); padding-top: 16px;">
                <h3 style="font-size: 14px; color: #fff; margin-bottom: 12px; font-family: 'Outfit', sans-serif;">Customize Signal Tones</h3>
                <div style="display: flex; flex-direction: column; gap: 12px;">
                    {sound_cards_html}
                </div>
            </div>
        </div>
        
        <div class="card" style="max-width: 800px; margin: 24px auto 0 auto;">
            <h2>📋 Dashboard Column Visibility</h2>
            <div style="margin-bottom: 20px; font-size: 13px; color: var(--text-muted);">
                Toggle the columns you want to display on the live snapshot and volume dry-up dashboards.
            </div>
            <div class="checkbox-group">
                <label><input type="checkbox" id="cfg-col-day_change" onchange="toggleColumn('day_change')"> Day Chg %</label>
                <label><input type="checkbox" id="cfg-col-macd_15" onchange="toggleColumn('macd_15')"> MACD (15m)</label>
                <label><input type="checkbox" id="cfg-col-signal_15" onchange="toggleColumn('signal_15')"> Signal (15m)</label>
                <label><input type="checkbox" id="cfg-col-hist_15" onchange="toggleColumn('hist_15')"> Hist (15m)</label>
                <label><input type="checkbox" id="cfg-col-macd_45" onchange="toggleColumn('macd_45')"> MACD (45m)</label>
                <label><input type="checkbox" id="cfg-col-signal_45" onchange="toggleColumn('signal_45')"> Signal (45m)</label>
                <label><input type="checkbox" id="cfg-col-hist_45" onchange="toggleColumn('hist_45')"> Hist (45m)</label>
                <label><input type="checkbox" id="cfg-col-trend" onchange="toggleColumn('trend')"> MACD Trend</label>
                <label><input type="checkbox" id="cfg-col-rsi_15" onchange="toggleColumn('rsi_15')"> RSI (15m)</label>
                <label><input type="checkbox" id="cfg-col-rsi_30" onchange="toggleColumn('rsi_30')"> RSI (30m)</label>
                <label><input type="checkbox" id="cfg-col-rsi_60" onchange="toggleColumn('rsi_60')"> RSI (60m)</label>
                <label><input type="checkbox" id="cfg-col-vol" onchange="toggleColumn('vol')"> Today's Vol</label>
                <label><input type="checkbox" id="cfg-col-avg_vol" onchange="toggleColumn('avg_vol')"> Avg Vol (10d)</label>
                <label><input type="checkbox" id="cfg-col-ratio" onchange="toggleColumn('ratio')"> Vol Ratio</label>
                <label><input type="checkbox" id="cfg-col-pcr" onchange="toggleColumn('pcr')"> Option PCR</label>
                <label><input type="checkbox" id="cfg-col-fut_oi" onchange="toggleColumn('fut_oi')"> Futures OI</label>
                <label><input type="checkbox" id="cfg-col-oi_chg" onchange="toggleColumn('oi_chg')"> OI Chg %</label>
                <label><input type="checkbox" id="cfg-col-macd_day" onchange="toggleColumn('macd_day')"> MACD (Day)</label>
                <label><input type="checkbox" id="cfg-col-signal_day" onchange="toggleColumn('signal_day')"> Signal (Day)</label>
                <label><input type="checkbox" id="cfg-col-hist_day" onchange="toggleColumn('hist_day')"> Hist (Day)</label>
                <label><input type="checkbox" id="cfg-col-rsi_day" onchange="toggleColumn('rsi_day')"> RSI (Day)</label>
                <label><input type="checkbox" id="cfg-col-interp" onchange="toggleColumn('interp')"> Interpretation</label>
                <label><input type="checkbox" id="cfg-col-breakout" onchange="toggleColumn('breakout')"> Breakout Indication</label>
                <label><input type="checkbox" id="cfg-col-analysis" onchange="toggleColumn('analysis')"> Analysis & Reasoning</label>
            </div>
        </div>
    </div>

    <!-- Tab: Options OI -->
    <div id="tab-options" class="tab-content">
        <div class="container" style="max-width: 1100px; margin: 0 auto;">
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px;">
                    <h2 style="margin-bottom: 0;">📈 Quantsapp Option OI (Ordered by Frequency)</h2>
                    <div style="color: #94a3b8; font-size: 13px;">Last updated: <span id="options-oi-updated">--</span></div>
                </div>
                <div class="table-wrap">
                <table style="width: 100%; border-collapse: collapse;">
                    <thead>
                        <tr style="border-bottom: 1px solid #334155; text-align: left; color: #94a3b8; font-size: 12px; text-transform: uppercase;">
                            <th style="padding: 10px;">Symbol / Strike</th>
                            <th style="padding: 10px;">Frequency</th>
                            <th style="padding: 10px;">CE OI Chg</th>
                            <th style="padding: 10px;">PE OI Chg</th>
                            <th style="padding: 10px;">Price Chg %</th>
                            <th style="padding: 10px;">Signal</th>
                            <th style="padding: 10px;">Last Seen</th>
                        </tr>
                    </thead>
                    <tbody id="options-oi-body">
                        <tr><td colspan="7" style="padding: 16px; text-align: center; color: #94a3b8;">Connecting to Options OI service (http://localhost:8000)...</td></tr>
                    </tbody>
                </table>
                </div>
            </div>
        </div>
        <script>
            async function loadOptionsOI() {{
                try {{
                    const res = await fetch('/api/options-oi');
                    const json = await res.json();
                    document.getElementById('options-oi-updated').textContent = json.last_updated || '--';
                    const tbody = document.getElementById('options-oi-body');
                    if (!json.data || !json.data.length) {{
                        tbody.innerHTML = '<tr><td colspan="7" style="padding: 16px; text-align: center; color: #94a3b8;">Waiting for Quantsapp login / first poll...</td></tr>';
                        return;
                    }}
                    tbody.innerHTML = json.data.map(row => {{
                        const isBull = row.signal === 'Bullish';
                        const isBear = row.signal === 'Bearish';
                        const badgeStyle = isBull
                            ? 'background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.4);'
                            : isBear
                                ? 'background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.4);'
                                : 'background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.4);';
                        return `
                            <tr style="border-bottom: 1px solid #1e293b;">
                                <td style="padding: 10px; font-weight: 600;">${{row.symbol}}</td>
                                <td style="padding: 10px; font-weight: 700; color: #38bdf8;">${{row.frequency}}</td>
                                <td style="padding: 10px;">${{Number(row.ce_oi_chg).toLocaleString()}}</td>
                                <td style="padding: 10px;">${{Number(row.pe_oi_chg).toLocaleString()}}</td>
                                <td style="padding: 10px;">${{row.price_chg > 0 ? '+' : ''}}${{row.price_chg}}%</td>
                                <td style="padding: 10px;"><span style="padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; ${{badgeStyle}}">${{row.signal}}</span></td>
                                <td style="padding: 10px; color: #94a3b8;">${{row.last_seen}}</td>
                            </tr>
                        `;
                    }}).join('');
                }} catch (err) {{
                    document.getElementById('options-oi-body').innerHTML =
                        '<tr><td colspan="7" style="padding: 16px; text-align: center; color: #f59e0b;">Options OI service not running on port 8000. Start it with: uvicorn backend:app --port 8000</td></tr>';
                }}
            }}
            loadOptionsOI();
            setInterval(loadOptionsOI, 60000);
        </script>
    </div>

    <!-- Tab: System Logs -->
    <div id="tab-logs" class="tab-content">
        <div class="container" style="max-width: 1000px; margin: 0 auto;">
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                    <h2 style="margin-bottom: 0;">📝 System Log Viewer (Latest 300 lines)</h2>
                    <div style="display: flex; gap: 12px; align-items: center;">
                        <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; color: white; font-weight: bold; font-size: 13px;">
                            <input type="checkbox" id="cfg-enable-logging" onchange="toggleEnableLogging(this)" style="width: 18px; height: 18px; cursor: pointer; accent-color: var(--primary);"> 
                            Enable System Logging
                        </label>
                        <button onclick="clearSystemLogs()" class="btn-reset-filters" style="background: #ef4444; border: none; box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15);">🗑️ Clear Logs</button>
                        <button onclick="updateDashboardSeamlessly()" class="btn-reset-filters">🔄 Refresh Logs</button>
                    </div>
                </div>
                <div style="margin-bottom: 20px; font-size: 13px; color: var(--text-muted);">
                    Live logs from the daemon process tracking API requests, calculations, database writes, and memory metrics.
                </div>
                <pre id="system-logs-content" style="background: #0f172a; padding: 16px; border-radius: 8px; border: 1px solid var(--border); overflow-x: auto; max-height: 500px; font-family: 'Courier New', Courier, monospace; font-size: 12px; line-height: 1.5; color: #34d399; white-space: pre-wrap; word-wrap: break-word;">{tracker_logs_text}</pre>
                <div id="system-logs-disabled-message" style="display: none; padding: 40px; text-align: center; color: var(--text-muted); border: 1px dashed var(--border); border-radius: 8px; background: #0f172a;">
                    <span style="font-size: 24px; display: block; margin-bottom: 8px;">⏸️</span>
                    System logging is disabled. Check the box above to enable logging and see live updates.
                </div>
            </div>
        </div>
    </div>
    
    <div id="toast" class="toast">Settings saved successfully!</div>
    
    <script>
        let currentCprFilter = 'NARROW';
        function setCprFilter(mode) {{
            currentCprFilter = mode;
            document.querySelectorAll('.cpr-filter-btn').forEach(btn => {{
                const active = btn.getAttribute('data-filter') === mode;
                btn.style.borderColor = active ? '#34d399' : 'var(--border)';
                btn.style.background = active ? 'rgba(16,185,129,0.2)' : '#0f172a';
            }});
            filterCprTable();
        }}

        function filterCprTable() {{
            const q = (document.getElementById('cpr-search-input')?.value || '').trim().toLowerCase();
            const posFilter = document.getElementById('cpr-pos-filter')?.value || 'ALL';
            document.querySelectorAll('#cpr-table-body tr.cpr-row').forEach(row => {{
                const sym = row.getAttribute('data-sym') || '';
                const isNarrow = row.getAttribute('data-narrow') === '1';
                const band = row.getAttribute('data-band') || '';
                const pos = row.getAttribute('data-pos') || '';

                let show = true;
                if (currentCprFilter === 'NARROW' && !isNarrow) show = false;
                if (currentCprFilter === 'ULTRA' && band !== 'ULTRA_NARROW') show = false;
                if (posFilter !== 'ALL' && pos !== posFilter) show = false;
                if (q && !sym.includes(q)) show = false;

                row.style.display = show ? '' : 'none';
            }});
        }}

        function switchTab(tabName) {{
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active-content'));
            
            if (tabName === 'gamma') {{
                document.getElementById('btn-tab-gamma').classList.add('active');
                document.getElementById('tab-gamma').classList.add('active-content');
                localStorage.setItem('activeTab', 'gamma');
            }} else if (tabName === 'options') {{
                document.getElementById('btn-tab-options').classList.add('active');
                document.getElementById('tab-options').classList.add('active-content');
                localStorage.setItem('activeTab', 'options');
                if (typeof loadOptionsOI === 'function') {{
                    loadOptionsOI();
                }}
            }} else if (tabName === 'cpr') {{
                document.getElementById('btn-tab-cpr').classList.add('active');
                document.getElementById('tab-cpr').classList.add('active-content');
                localStorage.setItem('activeTab', 'cpr');
                if (typeof filterCprTable === 'function') {{
                    filterCprTable();
                }}
            }} else if (tabName === 'index') {{
                document.getElementById('btn-tab-index').classList.add('active');
                document.getElementById('tab-index').classList.add('active-content');
                localStorage.setItem('activeTab', 'index');
            }} else if (tabName === 'gold') {{
                document.getElementById('btn-tab-gold').classList.add('active');
                document.getElementById('tab-gold').classList.add('active-content');
                localStorage.setItem('activeTab', 'gold');
                if (typeof renderGoldTab === 'function') {{
                    renderGoldTab();
                }}
                if (typeof filterActionScanner === 'function') {{
                    filterActionScanner();
                }}
            }} else if (tabName === 'dashboard') {{
                document.getElementById('btn-tab-dashboard').classList.add('active');
                document.getElementById('tab-dashboard').classList.add('active-content');
                localStorage.setItem('activeTab', 'dashboard');
            }} else if (tabName === 'dryup') {{
                document.getElementById('btn-tab-dryup').classList.add('active');
                document.getElementById('tab-dryup').classList.add('active-content');
                localStorage.setItem('activeTab', 'dryup');
            }} else if (tabName === 'buildup') {{
                document.getElementById('btn-tab-buildup').classList.add('active');
                document.getElementById('tab-buildup').classList.add('active-content');
                localStorage.setItem('activeTab', 'buildup');
                if (typeof applyBuildupFilters === 'function') {{
                    applyBuildupFilters();
                }}
            }} else if (tabName === 'focus') {{
                document.getElementById('btn-tab-focus').classList.add('active');
                document.getElementById('tab-focus').classList.add('active-content');
                localStorage.setItem('activeTab', 'focus');
            }} else if (tabName === 'sniper') {{
                document.getElementById('btn-tab-sniper').classList.add('active');
                document.getElementById('tab-sniper').classList.add('active-content');
                localStorage.setItem('activeTab', 'sniper');
                if (typeof renderSniperTab === 'function') {{
                    renderSniperTab();
                }}
            }} else if (tabName === 'edge') {{
                document.getElementById('btn-tab-edge').classList.add('active');
                document.getElementById('tab-edge').classList.add('active-content');
                localStorage.setItem('activeTab', 'edge');
                if (typeof renderEdgeScanner === 'function') {{
                    renderEdgeScanner();
                }}
            }} else if (tabName === 'retro') {{
                document.getElementById('btn-tab-retro').classList.add('active');
                document.getElementById('tab-retro').classList.add('active-content');
                localStorage.setItem('activeTab', 'retro');
            }} else if (tabName === 'ai') {{
                document.getElementById('btn-tab-ai').classList.add('active');
                document.getElementById('tab-ai').classList.add('active-content');
                localStorage.setItem('activeTab', 'ai');
            }} else if (tabName === 'decoder') {{
                document.getElementById('btn-tab-decoder').classList.add('active');
                document.getElementById('tab-decoder').classList.add('active-content');
                localStorage.setItem('activeTab', 'decoder');
                if (typeof filterActionScanner === 'function') {{
                    filterActionScanner();
                }}
            }} else if (tabName === 'notifications') {{
                document.getElementById('btn-tab-notifications').classList.add('active');
                document.getElementById('tab-notifications').classList.add('active-content');
                localStorage.setItem('activeTab', 'notifications');
                if (typeof loadNotifications === 'function') {{
                    loadNotifications();
                }}
            }} else if (tabName === 'logs') {{
                document.getElementById('btn-tab-logs').classList.add('active');
                document.getElementById('tab-logs').classList.add('active-content');
                localStorage.setItem('activeTab', 'logs');
            }} else {{
                document.getElementById('btn-tab-config').classList.add('active');
                document.getElementById('tab-config').classList.add('active-content');
                localStorage.setItem('activeTab', 'config');
            }}
        }}
        
        async function loadNotifications() {{
            const tbody = document.getElementById('notifications-tbody');
            if (!tbody) return;
            try {{
                const res = await fetch('/api/notifications');
                const items = await res.json();
                if (!Array.isArray(items) || items.length === 0) {{
                    tbody.innerHTML = '<tr><td colspan="3" style="text-align:center; color:#94a3b8; padding:20px;">No notifications recorded yet.</td></tr>';
                    return;
                }}
                tbody.innerHTML = items.map(n => {{
                    const ts = (n.ts || '').replace(/</g, '&lt;');
                    const title = (n.title || '').replace(/</g, '&lt;');
                    const body = (n.body || '').replace(/</g, '&lt;');
                    return `<tr><td style="font-size:12px; color:#94a3b8; white-space:nowrap;">${{ts}}</td><td style="font-size:12px; font-weight:700; color:#fff;">${{title}}</td><td style="font-size:12px; color:#cbd5e1;">${{body}}</td></tr>`;
                }}).join('');
            }} catch (e) {{
                tbody.innerHTML = '<tr><td colspan="3" style="text-align:center; color:#f87171; padding:20px;">Failed to load notifications.</td></tr>';
            }}
        }}

        function toggleCollapse(dateId) {{
            const content = document.getElementById('content-' + dateId);
            const arrow = document.getElementById('arrow-' + dateId);
            if (content.style.display === 'none') {{
                content.style.display = 'block';
                arrow.style.transform = 'rotate(180deg)';
            }} else {{
                content.style.display = 'none';
                arrow.style.transform = 'rotate(0deg)';
            }}
        }}
        
        async function updateDashboardSeamlessly() {{
            try {{
                const baseUrl = getApiUrl('/alerts_dashboard.html');
                const url = baseUrl + (baseUrl.includes('?') ? '&' : '?') + '_t=' + new Date().getTime();
                const response = await fetch(url);
                if (!response.ok) return;
                const htmlText = await response.text();
                
                const parser = new DOMParser();
                const doc = parser.parseFromString(htmlText, 'text/html');
                
                const activeEl = document.activeElement;
                let activeId = null;
                let selectionStart = 0;
                let selectionEnd = 0;
                if (activeEl && activeEl.tagName === 'INPUT') {{
                    activeId = activeEl.id;
                    selectionStart = activeEl.selectionStart;
                    selectionEnd = activeEl.selectionEnd;
                }}
                
                const tableWrappers = document.querySelectorAll('.table-wrap');
                const scrollPositions = Array.from(tableWrappers).map(el => el.scrollTop);
                
                const selectors = [
                    '#alerts-log-table-body',
                    '#snapshot-table-body',
                    '#dryup-table-body',
                    '#buildup-table-body',
                    '#buildup-count-badge',
                    '#tab-retro',
                    '#tab-ai',
                    '#decoder-tab-root',
                    '#db-size-info',
                    '#last-updated-meta',
                    '#raw-alerts-json',
                    '#edge-alerts-json',
                    '#sniper-data-json',
                    '#edge-meta-json',
                    '#gold-data-json',
                    '#algo70-data-json',
                    '#system-logs-content'
                ];
                
                selectors.forEach(selector => {{
                    const oldEl = document.querySelector(selector);
                    const newEl = doc.querySelector(selector);
                    if (oldEl && newEl) {{
                        oldEl.innerHTML = newEl.innerHTML;
                    }}
                }});
                
                const newTableWrappers = document.querySelectorAll('.table-wrap');
                newTableWrappers.forEach((el, idx) => {{
                    if (scrollPositions[idx] !== undefined) {{
                        el.scrollTop = scrollPositions[idx];
                    }}
                }});
                
                if (typeof restoreFilters === 'function') {{
                    restoreFilters();
                }}
                if (typeof reapplySorting === 'function') {{
                    reapplySorting();
                }}
                if (typeof renderFocusAlerts === 'function') {{
                    renderFocusAlerts();
                }}
                if (typeof applyBuildupFilters === 'function') {{
                    applyBuildupFilters();
                }}
                if (typeof populateEdgeDates === 'function') {{
                    populateEdgeDates();
                }}
                if (typeof renderEdgeScanner === 'function') {{
                    renderEdgeScanner();
                }}
                if (typeof populateSniperDates === 'function') {{
                    populateSniperDates();
                }}
                if (typeof renderSniperTab === 'function') {{
                    renderSniperTab();
                }}
                if (typeof renderGoldTab === 'function') {{
                    renderGoldTab();
                }}
                if (typeof filterActionScanner === 'function') {{
                    filterActionScanner();
                }}
                
                if (activeId) {{
                    const newActiveEl = document.getElementById(activeId);
                    if (newActiveEl) {{
                        newActiveEl.focus();
                        try {{
                            newActiveEl.setSelectionRange(selectionStart, selectionEnd);
                        }} catch (e) {{}}
                    }}
                }}
                
                console.log("⚡ Dashboard seamlessly updated!");
                if (typeof checkForNewAlerts === 'function') {{
                    checkForNewAlerts();
                }}
            }} catch (err) {{
                console.error("Error doing seamless update:", err);
            }}
        }}

        setInterval(() => {{
            const currentTab = localStorage.getItem('activeTab') || 'gold';
            if (currentTab === 'gold' || currentTab === 'dashboard' || currentTab === 'dryup' || currentTab === 'buildup' || currentTab === 'edge' || currentTab === 'sniper') {{
                updateDashboardSeamlessly();
            }}
        }}, 30000);
        
        // Convert abbreviations like 1.5M to raw numbers for JS comparisons
        function parseAbbreviatedValue(valStr) {{
            const str = valStr.trim().toUpperCase();
            if (str === "") return NaN;
            
            let factor = 1;
            let numStr = str;
            
            if (str.endsWith('M')) {{
                factor = 1000000;
                numStr = str.slice(0, -1);
            }} else if (str.endsWith('K')) {{
                factor = 1000;
                numStr = str.slice(0, -1);
            }} else if (str.endsWith('L')) {{
                factor = 100000;
                numStr = str.slice(0, -1);
            }} else if (str.endsWith('CR')) {{
                factor = 10000000;
                numStr = str.slice(0, -2);
            }} else if (str.endsWith('%')) {{
                numStr = str.slice(0, -1);
            }}
            
            return parseFloat(numStr) * factor;
        }}
        
        // Multi-column filter evaluations
        function evaluateFilter(cellText, filterExpression) {{
            if (!filterExpression) return true;
            
            const expr = filterExpression.trim();
            if (expr === "") return true;
            
            // Strip formatting characters from cell text (like ₹, ▲, ▼, %, spaces)
            const valText = cellText.replace(/[₹▼▲ %]/g, '').trim();
            const cellVal = parseAbbreviatedValue(valText);
            
            if (isNaN(cellVal)) return false;
            
            let op = '=';
            let numStr = expr;
            
            if (expr.startsWith('>=')) {{
                op = '>=';
                numStr = expr.substring(2);
            }} else if (expr.startsWith('<=')) {{
                op = '<=';
                numStr = expr.substring(2);
            }} else if (expr.startsWith('>')) {{
                op = '>';
                numStr = expr.substring(1);
            }} else if (expr.startsWith('<')) {{
                op = '<';
                numStr = expr.substring(1);
            }} else if (expr.startsWith('=')) {{
                op = '=';
                numStr = expr.substring(1);
            }}
            
            const filterVal = parseAbbreviatedValue(numStr);
            if (isNaN(filterVal)) {{
                return cellText.toLowerCase().includes(expr.toLowerCase());
            }}
            
            if (op === '>') return cellVal > filterVal;
            if (op === '<') return cellVal < filterVal;
            if (op === '>=') return cellVal >= filterVal;
            if (op === '<=') return cellVal <= filterVal;
            if (op === '=') return Math.abs(cellVal - filterVal) < 0.001;
            
            return true;
        }}
        
        function applyAllFilters() {{
            const filters = {{
                symbol: document.getElementById('flt-symbol').value,
                price: document.getElementById('flt-price').value,
                day_change: document.getElementById('flt-day-change').value,
                macd_15: document.getElementById('flt-macd-15').value,
                signal_15: document.getElementById('flt-signal-15').value,
                hist_15: document.getElementById('flt-hist-15').value,
                macd_45: document.getElementById('flt-macd-45').value,
                signal_45: document.getElementById('flt-signal-45').value,
                hist_45: document.getElementById('flt-hist-45').value,
                trend: document.getElementById('flt-trend').value,
                rsi: document.getElementById('flt-rsi').value,
                rsi_30: document.getElementById('flt-rsi-30').value,
                rsi_60: document.getElementById('flt-rsi-60').value,
                vol: document.getElementById('flt-vol').value,
                avg_vol: document.getElementById('flt-avg-vol').value,
                ratio: document.getElementById('flt-ratio').value,
                pcr: document.getElementById('flt-pcr').value,
                fut_oi: document.getElementById('flt-fut-oi').value,
                oi_chg: document.getElementById('flt-oi-chg').value,
                macd_day: document.getElementById('flt-macd-day').value,
                signal_day: document.getElementById('flt-signal-day').value,
                hist_day: document.getElementById('flt-hist-day').value,
                rsi_day: document.getElementById('flt-rsi-day').value,
                interp: document.getElementById('flt-interp').value
            }};
            
            localStorage.setItem('macd_multi_filters_vol', JSON.stringify(filters));
            
            const rows = document.querySelectorAll('#snapshot-table-body tr');
            rows.forEach(row => {{
                if (row.querySelector('.col-symbol')) {{
                    const matchSymbol = row.querySelector('.col-symbol').textContent.toLowerCase().includes(filters.symbol.toLowerCase().trim());
                    const matchPrice = evaluateFilter(row.querySelector('.col-price').textContent, filters.price);
                    const matchDayChange = evaluateFilter(row.querySelector('.col-day_change').textContent, filters.day_change);
                    const matchMacd15 = evaluateFilter(row.querySelector('.col-macd_15').textContent, filters.macd_15);
                    const matchSignal15 = evaluateFilter(row.querySelector('.col-signal_15').textContent, filters.signal_15);
                    const matchHist15 = evaluateFilter(row.querySelector('.col-hist_15').textContent, filters.hist_15);
                    const matchMacd45 = evaluateFilter(row.querySelector('.col-macd_45').textContent, filters.macd_45);
                    const matchSignal45 = evaluateFilter(row.querySelector('.col-signal_45').textContent, filters.signal_45);
                    const matchHist45 = evaluateFilter(row.querySelector('.col-hist_45').textContent, filters.hist_45);
                    const matchTrend = evaluateFilter(row.querySelector('.col-trend').textContent, filters.trend);
                    const matchRsi = evaluateFilter(row.querySelector('.col-rsi_15').textContent, filters.rsi);
                    const matchRsi30 = evaluateFilter(row.querySelector('.col-rsi_30').textContent, filters.rsi_30);
                    const matchRsi60 = evaluateFilter(row.querySelector('.col-rsi_60').textContent, filters.rsi_60);
                    const matchVol = evaluateFilter(row.querySelector('.col-vol').textContent, filters.vol);
                    const matchAvgVol = evaluateFilter(row.querySelector('.col-avg_vol').textContent, filters.avg_vol);
                    const matchRatio = evaluateFilter(row.querySelector('.col-ratio').textContent, filters.ratio);
                    const matchPcr = evaluateFilter(row.querySelector('.col-pcr').textContent, filters.pcr);
                    const matchFutOi = evaluateFilter(row.querySelector('.col-fut_oi').textContent, filters.fut_oi);
                    const matchOiChg = evaluateFilter(row.querySelector('.col-oi_chg').textContent, filters.oi_chg);
                    const matchMacdDay = evaluateFilter(row.querySelector('.col-macd_day').textContent, filters.macd_day);
                    const matchSignalDay = evaluateFilter(row.querySelector('.col-signal_day').textContent, filters.signal_day);
                    const matchHistDay = evaluateFilter(row.querySelector('.col-hist_day').textContent, filters.hist_day);
                    const matchRsiDay = evaluateFilter(row.querySelector('.col-rsi_day').textContent, filters.rsi_day);
                    const matchInterp = row.querySelector('.col-interp').textContent.toLowerCase().includes(filters.interp.toLowerCase().trim());
                    
                    const matchesAll = matchSymbol && matchPrice && matchDayChange && 
                                       matchMacd15 && matchSignal15 && matchHist15 &&
                                       matchMacd45 && matchSignal45 && matchHist45 &&
                                       matchTrend && matchRsi && matchRsi30 && matchRsi60 && matchVol && 
                                       matchAvgVol && matchRatio && matchPcr && matchFutOi && matchOiChg && 
                                       matchMacdDay && matchSignalDay && matchHistDay &&
                                       matchRsiDay && matchInterp;
                    row.style.display = matchesAll ? '' : 'none';
                }}
            }});
        }}
        
        function applyAllDryupFilters() {{
            const filters = {{
                symbol: document.getElementById('flt-dry-symbol').value,
                price: document.getElementById('flt-dry-price').value,
                ratio: document.getElementById('flt-dry-ratio').value,
                vol: document.getElementById('flt-dry-vol').value,
                avg_vol: document.getElementById('flt-dry-avg-vol').value,
                macd_15: document.getElementById('flt-dry-macd-15').value,
                signal_15: document.getElementById('flt-dry-signal-15').value,
                hist_15: document.getElementById('flt-dry-hist-15').value,
                macd_45: document.getElementById('flt-dry-macd-45').value,
                signal_45: document.getElementById('flt-dry-signal-45').value,
                hist_45: document.getElementById('flt-dry-hist-45').value,
                trend: document.getElementById('flt-dry-trend').value,
                rsi: document.getElementById('flt-dry-rsi').value,
                rsi_30: document.getElementById('flt-dry-rsi-30').value,
                rsi_60: document.getElementById('flt-dry-rsi-60').value,
                macd_day: document.getElementById('flt-dry-macd-day').value,
                signal_day: document.getElementById('flt-dry-signal-day').value,
                hist_day: document.getElementById('flt-dry-hist-day').value,
                rsi_day: document.getElementById('flt-dry-rsi-day').value,
                interp: document.getElementById('flt-dry-interp').value,
                breakout: document.getElementById('flt-dry-breakout').value,
                analysis: document.getElementById('flt-dry-analysis').value
            }};
            
            localStorage.setItem('macd_multi_filters_dryup', JSON.stringify(filters));
            
            const rows = document.querySelectorAll('#dryup-table-body tr');
            rows.forEach(row => {{
                if (row.querySelector('.col-symbol')) {{
                    const matchSymbol = row.querySelector('.col-symbol').textContent.toLowerCase().includes(filters.symbol.toLowerCase().trim());
                    const matchPrice = evaluateFilter(row.querySelector('.col-price').textContent, filters.price);
                    const matchRatio = evaluateFilter(row.querySelector('.col-ratio').textContent, filters.ratio);
                    const matchVol = evaluateFilter(row.querySelector('.col-vol').textContent, filters.vol);
                    const matchAvgVol = evaluateFilter(row.querySelector('.col-avg_vol').textContent, filters.avg_vol);
                    const matchMacd15 = evaluateFilter(row.querySelector('.col-macd_15').textContent, filters.macd_15);
                    const matchSignal15 = evaluateFilter(row.querySelector('.col-signal_15').textContent, filters.signal_15);
                    const matchHist15 = evaluateFilter(row.querySelector('.col-hist_15').textContent, filters.hist_15);
                    const matchMacd45 = evaluateFilter(row.querySelector('.col-macd_45').textContent, filters.macd_45);
                    const matchSignal45 = evaluateFilter(row.querySelector('.col-signal_45').textContent, filters.signal_45);
                    const matchHist45 = evaluateFilter(row.querySelector('.col-hist_45').textContent, filters.hist_45);
                    const matchTrend = evaluateFilter(row.querySelector('.col-trend').textContent, filters.trend);
                    const matchRsi = evaluateFilter(row.querySelector('.col-rsi_15').textContent, filters.rsi);
                    const matchRsi30 = evaluateFilter(row.querySelector('.col-rsi_30').textContent, filters.rsi_30);
                    const matchRsi60 = evaluateFilter(row.querySelector('.col-rsi_60').textContent, filters.rsi_60);
                    const matchMacdDay = evaluateFilter(row.querySelector('.col-macd_day').textContent, filters.macd_day);
                    const matchSignalDay = evaluateFilter(row.querySelector('.col-signal_day').textContent, filters.signal_day);
                    const matchHistDay = evaluateFilter(row.querySelector('.col-hist_day').textContent, filters.hist_day);
                    const matchRsiDay = evaluateFilter(row.querySelector('.col-rsi_day').textContent, filters.rsi_day);
                    const matchInterp = row.querySelector('.col-interp').textContent.toLowerCase().includes(filters.interp.toLowerCase().trim());
                    const matchBreakout = row.querySelector('.col-breakout').textContent.toLowerCase().includes(filters.breakout.toLowerCase().trim());
                    const matchAnalysis = row.querySelector('.col-analysis').textContent.toLowerCase().includes(filters.analysis.toLowerCase().trim());
                    
                    const matchesAll = matchSymbol && matchPrice && matchRatio && matchVol && 
                                       matchAvgVol && matchMacd15 && matchSignal15 && matchHist15 &&
                                       matchMacd45 && matchSignal45 && matchHist45 && matchTrend && 
                                       matchRsi && matchRsi30 && matchRsi60 && 
                                       matchMacdDay && matchSignalDay && matchHistDay &&
                                       matchRsiDay && matchInterp && matchBreakout && matchAnalysis;
                    row.style.display = matchesAll ? '' : 'none';
                }}
            }});
        }}
        
        function applyAllCoilingFilters() {{
            const filters = {{
                symbol: document.getElementById('flt-coil-symbol').value,
                price: document.getElementById('flt-coil-price').value,
                setup: document.getElementById('flt-coil-setup').value,
                ratio: document.getElementById('flt-coil-ratio').value,
                macd: document.getElementById('flt-coil-macd').value,
                pcr: document.getElementById('flt-coil-pcr').value,
                oi: document.getElementById('flt-coil-oi').value,
                rsi: document.getElementById('flt-coil-rsi').value,
                details: document.getElementById('flt-coil-details').value
            }};
            
            localStorage.setItem('macd_multi_filters_coiling', JSON.stringify(filters));
            
            const rows = document.querySelectorAll('#coiling-table-body tr');
            rows.forEach(row => {{
                if (row.querySelector('.col-coil-symbol')) {{
                    const matchSymbol = row.querySelector('.col-coil-symbol').textContent.toLowerCase().includes(filters.symbol.toLowerCase().trim());
                    const matchPrice = evaluateFilter(row.querySelector('.col-coil-price').textContent, filters.price);
                    const matchSetup = row.querySelector('.col-coil-setup').textContent.toLowerCase().includes(filters.setup.toLowerCase().trim());
                    const matchRatio = evaluateFilter(row.querySelector('.col-coil-ratio').textContent, filters.ratio);
                    const matchMacd = evaluateFilter(row.querySelector('.col-coil-macd').textContent, filters.macd);
                    const matchPcr = evaluateFilter(row.querySelector('.col-coil-pcr').textContent, filters.pcr);
                    const matchOi = evaluateFilter(row.querySelector('.col-coil-oi').textContent, filters.oi);
                    const matchRsi = evaluateFilter(row.querySelector('.col-coil-rsi').textContent, filters.rsi);
                    const matchDetails = row.querySelector('.col-coil-details').textContent.toLowerCase().includes(filters.details.toLowerCase().trim());
                    
                    const matchesAll = matchSymbol && matchPrice && matchSetup && matchRatio && 
                                       matchMacd && matchPcr && matchOi && matchRsi && matchDetails;
                    row.style.display = matchesAll ? '' : 'none';
                }}
            }});
        }}
        
        function resetAllFilters() {{
            document.querySelectorAll('.filter-row input').forEach(input => input.value = '');
            localStorage.removeItem('macd_multi_filters_vol');
            localStorage.removeItem('macd_multi_filters_dryup');
            localStorage.removeItem('macd_multi_filters_coiling');
            const rows1 = document.querySelectorAll('#snapshot-table-body tr');
            rows1.forEach(row => row.style.display = '');
            const rows2 = document.querySelectorAll('#dryup-table-body tr');
            rows2.forEach(row => row.style.display = '');
            const rows3 = document.querySelectorAll('#coiling-table-body tr');
            rows3.forEach(row => row.style.display = '');
        }}
        
        function restoreFilters() {{
            const saved = localStorage.getItem('macd_multi_filters_vol');
            if (saved) {{
                try {{
                    const filters = JSON.parse(saved);
                    document.getElementById('flt-symbol').value = filters.symbol || '';
                    document.getElementById('flt-price').value = filters.price || '';
                    document.getElementById('flt-day-change').value = filters.day_change || '';
                    if(document.getElementById('flt-macd-15')) document.getElementById('flt-macd-15').value = filters.macd_15 || '';
                    if(document.getElementById('flt-signal-15')) document.getElementById('flt-signal-15').value = filters.signal_15 || '';
                    if(document.getElementById('flt-hist-15')) document.getElementById('flt-hist-15').value = filters.hist_15 || '';
                    if(document.getElementById('flt-macd-45')) document.getElementById('flt-macd-45').value = filters.macd_45 || '';
                    if(document.getElementById('flt-signal-45')) document.getElementById('flt-signal-45').value = filters.signal_45 || '';
                    if(document.getElementById('flt-hist-45')) document.getElementById('flt-hist-45').value = filters.hist_45 || '';
                    document.getElementById('flt-trend').value = filters.trend || '';
                    document.getElementById('flt-rsi').value = filters.rsi || '';
                    if(document.getElementById('flt-rsi-30')) document.getElementById('flt-rsi-30').value = filters.rsi_30 || '';
                    if(document.getElementById('flt-rsi-60')) document.getElementById('flt-rsi-60').value = filters.rsi_60 || '';
                    document.getElementById('flt-vol').value = filters.vol || '';
                    document.getElementById('flt-avg-vol').value = filters.avg_vol || '';
                    document.getElementById('flt-ratio').value = filters.ratio || '';
                    document.getElementById('flt-pcr').value = filters.pcr || '';
                    document.getElementById('flt-fut-oi').value = filters.fut_oi || '';
                    document.getElementById('flt-oi-chg').value = filters.oi_chg || '';
                    if(document.getElementById('flt-macd-day')) document.getElementById('flt-macd-day').value = filters.macd_day || '';
                    if(document.getElementById('flt-signal-day')) document.getElementById('flt-signal-day').value = filters.signal_day || '';
                    if(document.getElementById('flt-hist-day')) document.getElementById('flt-hist-day').value = filters.hist_day || '';
                    if(document.getElementById('flt-rsi-day')) document.getElementById('flt-rsi-day').value = filters.rsi_day || '';
                    document.getElementById('flt-interp').value = filters.interp || '';
                    applyAllFilters();
                }} catch(e) {{
                    console.error("Error restoring filters:", e);
                }}
            }}
            
            const savedDry = localStorage.getItem('macd_multi_filters_dryup');
            if (savedDry) {{
                try {{
                    const filters = JSON.parse(savedDry);
                    document.getElementById('flt-dry-symbol').value = filters.symbol || '';
                    document.getElementById('flt-dry-price').value = filters.price || '';
                    document.getElementById('flt-dry-ratio').value = filters.ratio || '';
                    document.getElementById('flt-dry-vol').value = filters.vol || '';
                    document.getElementById('flt-dry-avg-vol').value = filters.avg_vol || '';
                    if(document.getElementById('flt-dry-macd-15')) document.getElementById('flt-dry-macd-15').value = filters.macd_15 || '';
                    if(document.getElementById('flt-dry-signal-15')) document.getElementById('flt-dry-signal-15').value = filters.signal_15 || '';
                    if(document.getElementById('flt-dry-hist-15')) document.getElementById('flt-dry-hist-15').value = filters.hist_15 || '';
                    if(document.getElementById('flt-dry-macd-45')) document.getElementById('flt-dry-macd-45').value = filters.macd_45 || '';
                    if(document.getElementById('flt-dry-signal-45')) document.getElementById('flt-dry-signal-45').value = filters.signal_45 || '';
                    if(document.getElementById('flt-dry-hist-45')) document.getElementById('flt-dry-hist-45').value = filters.hist_45 || '';
                    document.getElementById('flt-dry-trend').value = filters.trend || '';
                    document.getElementById('flt-dry-rsi').value = filters.rsi || '';
                    if(document.getElementById('flt-dry-rsi-30')) document.getElementById('flt-dry-rsi-30').value = filters.rsi_30 || '';
                    if(document.getElementById('flt-dry-rsi-60')) document.getElementById('flt-dry-rsi-60').value = filters.rsi_60 || '';
                    if(document.getElementById('flt-dry-macd-day')) document.getElementById('flt-dry-macd-day').value = filters.macd_day || '';
                    if(document.getElementById('flt-dry-signal-day')) document.getElementById('flt-dry-signal-day').value = filters.signal_day || '';
                    if(document.getElementById('flt-dry-hist-day')) document.getElementById('flt-dry-hist-day').value = filters.hist_day || '';
                    if(document.getElementById('flt-dry-rsi-day')) document.getElementById('flt-dry-rsi-day').value = filters.rsi_day || '';
                    document.getElementById('flt-dry-interp').value = filters.interp || '';
                    if(document.getElementById('flt-dry-breakout')) document.getElementById('flt-dry-breakout').value = filters.breakout || '';
                    if(document.getElementById('flt-dry-analysis')) document.getElementById('flt-dry-analysis').value = filters.analysis || '';
                    applyAllDryupFilters();
                }} catch(e) {{
                    console.error("Error restoring dryup filters:", e);
                }}
            }}
            
            const savedCoil = localStorage.getItem('macd_multi_filters_coiling');
            if (savedCoil) {{
                try {{
                    const filters = JSON.parse(savedCoil);
                    document.getElementById('flt-coil-symbol').value = filters.symbol || '';
                    document.getElementById('flt-coil-price').value = filters.price || '';
                    document.getElementById('flt-coil-setup').value = filters.setup || '';
                    document.getElementById('flt-coil-ratio').value = filters.ratio || '';
                    document.getElementById('flt-coil-macd').value = filters.macd || '';
                    document.getElementById('flt-coil-pcr').value = filters.pcr || '';
                    document.getElementById('flt-coil-oi').value = filters.oi || '';
                    document.getElementById('flt-coil-rsi').value = filters.rsi || '';
                    document.getElementById('flt-coil-details').value = filters.details || '';
                    applyAllCoilingFilters();
                }} catch(e) {{
                    console.error("Error restoring coiling filters:", e);
                }}
            }}
            
            // Reapply column visibility settings
            applyColumnVisibility();
        }}

        const DEFAULT_COLUMNS = {{
            day_change: true,
            macd_15: true,
            signal_15: true,
            hist_15: true,
            macd_45: true,
            signal_45: true,
            hist_45: true,
            trend: true,
            rsi_15: true,
            rsi_30: true,
            rsi_60: true,
            vol: true,
            avg_vol: true,
            ratio: true,
            pcr: true,
            fut_oi: true,
            oi_chg: true,
            macd_day: true,
            signal_day: true,
            hist_day: true,
            rsi_day: true,
            interp: true,
            breakout: true,
            analysis: true
        }};

        function getColumnPreferences() {{
            const saved = localStorage.getItem('macd_col_visibility');
            if (saved) {{
                try {{
                    return {{...DEFAULT_COLUMNS, ...JSON.parse(saved)}};
                }} catch(e) {{}}
            }}
            return {{...DEFAULT_COLUMNS}};
        }}

        function saveColumnPreferences(prefs) {{
            localStorage.setItem('macd_col_visibility', JSON.stringify(prefs));
        }}

        function applyColumnVisibility() {{
            const prefs = getColumnPreferences();
            for (const [col, visible] of Object.entries(prefs)) {{
                document.querySelectorAll('.col-' + col).forEach(el => {{
                    el.style.display = visible ? '' : 'none';
                }});
                const checkbox = document.getElementById('cfg-col-' + col);
                if (checkbox) {{
                    checkbox.checked = visible;
                }}
            }}
        }}

        function toggleColumn(colName) {{
            const prefs = getColumnPreferences();
            const checkbox = document.getElementById('cfg-col-' + colName);
            if (checkbox) {{
                prefs[colName] = checkbox.checked;
                saveColumnPreferences(prefs);
                applyColumnVisibility();
            }}
        }}

        function getApiUrl(path) {{
            return window.location.protocol === 'file:' ? 'http://localhost:8080' + path : path;
        }}

        function updateTrackingStatusUI(active) {{
            const btnStart = document.getElementById('btn-start');
            const btnStop = document.getElementById('btn-stop');
            const pulse = document.getElementById('status-pulse');
            const statusText = document.getElementById('status-text');
            
            if (active) {{
                if (btnStart) {{ btnStart.disabled = true; btnStart.style.opacity = 0.5; }}
                if (btnStop) {{ btnStop.disabled = false; btnStop.style.opacity = 1; }}
                if (pulse) {{
                    pulse.style.background = '#10b981';
                    pulse.style.animation = 'pulsing 1.5s infinite';
                }}
                if (statusText) statusText.innerHTML = 'LIVE MONITORING';
            }} else {{
                if (btnStart) {{ btnStart.disabled = false; btnStart.style.opacity = 1; }}
                if (btnStop) {{ btnStop.disabled = true; btnStop.style.opacity = 0.5; }}
                if (pulse) {{
                    pulse.style.background = '#9ca3af';
                    pulse.style.animation = 'none';
                }}
                if (statusText) statusText.innerHTML = 'TRACKING STOPPED';
            }}
        }}

        async function setTrackingActive(active) {{
            try {{
                const r = await fetch(getApiUrl('/config'));
                if (r.ok) {{
                    const cfg = await r.json();
                    cfg.tracking_active = active;
                    
                    const saveRes = await fetch(getApiUrl('/config'), {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify(cfg)
                    }});
                    if (saveRes.ok) {{
                        showToast(active ? "▶ Tracking started successfully!" : "⏸ Tracking stopped successfully!", false);
                        updateTrackingStatusUI(active);
                    }} else {{
                        showToast("Error updating tracking state.", true);
                    }}
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}

        function toggleCustomSoundInputs(alertType) {{
            const select = document.getElementById('sound-type-' + alertType);
            const customDiv = document.getElementById('custom-fields-' + alertType);
            if (select && customDiv) {{
                customDiv.style.display = select.value === 'custom' ? 'block' : 'none';
            }}
        }}

        async function loadConfig() {{
            try {{
                const r = await fetch(getApiUrl('/config'));
                if (r.ok) {{
                    const cfg = await r.json();
                    document.getElementById('inp-interval').value = cfg.poll_interval_minutes;
                    document.getElementById('inp-momentum').value = cfg.momentum_threshold;
                    document.getElementById('inp-increase').value = cfg.min_macd_increase_alert;
                    document.getElementById('inp-vol-ratio').value = cfg.min_volume_ratio_alert !== undefined ? cfg.min_volume_ratio_alert : 2.0;
                    
                    document.getElementById('cfg-audio-enabled').checked = cfg.audio_alerts_enabled !== false;
                    document.getElementById('cfg-audio-startup').checked = cfg.audio_play_on_startup !== false;
                    
                    const profiles = cfg.audio_alert_profiles || {{}};
                    const alertTypes = [
                        "BULLISH_CROSSOVER", "BEARISH_CROSSOVER", "MOMENTUM_START", 
                        "VOLUME_DRYUP", "HIGH_VOLUME", "MACD_INCREASE", "HISTOGRAM_ACCELERATING"
                    ];
                    
                    alertTypes.forEach(atype => {{
                        const prof = profiles[atype] || {{}};
                        const enabledCb = document.getElementById('cfg-sound-enabled-' + atype);
                        if (enabledCb) enabledCb.checked = prof.enabled !== false;
                        
                        const typeSelect = document.getElementById('sound-type-' + atype);
                        if (typeSelect) {{
                            typeSelect.value = prof.sound_type || 'beep';
                            toggleCustomSoundInputs(atype);
                        }}
                        
                        const freqInput = document.getElementById('sound-freq-' + atype);
                        if (freqInput) freqInput.value = prof.custom_frequencies || '';
                        
                        const durInput = document.getElementById('sound-dur-' + atype);
                        if (durInput) durInput.value = prof.custom_durations || '';
                        
                        const waveSelect = document.getElementById('sound-wave-' + atype);
                        if (waveSelect) waveSelect.value = prof.custom_wave || 'sine';
                    }});
                    
                    document.getElementById('cfg-enable-ai').checked = cfg.enable_adaptive_ai_filters || false;
                    document.getElementById('cfg-enable-retro').checked = cfg.enable_eod_retrospective !== false;
                    
                    const loggingEnabled = cfg.logging_enabled !== false;
                    const loggingCb = document.getElementById('cfg-enable-logging');
                    if (loggingCb) loggingCb.checked = loggingEnabled;
                    const logPre = document.getElementById('system-logs-content');
                    if (logPre) logPre.style.display = loggingEnabled ? 'block' : 'none';
                    const logPlaceholder = document.getElementById('system-logs-disabled-message');
                    if (logPlaceholder) logPlaceholder.style.display = loggingEnabled ? 'none' : 'block';
                    
                    const trackingActive = cfg.tracking_active !== false;
                    updateTrackingStatusUI(trackingActive);
                }}
            }} catch (e) {{
                console.error("Error loading config:", e);
            }}
        }}
        
        async function saveConfig() {{
            const alertTypes = [
                "BULLISH_CROSSOVER", "BEARISH_CROSSOVER", "MOMENTUM_START", 
                "VOLUME_DRYUP", "HIGH_VOLUME", "MACD_INCREASE", "HISTOGRAM_ACCELERATING"
            ];
            const profiles = {{}};
            alertTypes.forEach(atype => {{
                profiles[atype] = {{
                    enabled: document.getElementById('cfg-sound-enabled-' + atype).checked,
                    sound_type: document.getElementById('sound-type-' + atype).value,
                    custom_frequencies: document.getElementById('sound-freq-' + atype).value,
                    custom_durations: document.getElementById('sound-dur-' + atype).value,
                    custom_wave: document.getElementById('sound-wave-' + atype).value
                }};
            }});

            const payload = {{
                poll_interval_minutes: parseFloat(document.getElementById('inp-interval').value),
                momentum_threshold: parseFloat(document.getElementById('inp-momentum').value),
                min_macd_increase_alert: parseFloat(document.getElementById('inp-increase').value),
                min_volume_ratio_alert: parseFloat(document.getElementById('inp-vol-ratio').value),
                
                audio_alerts_enabled: document.getElementById('cfg-audio-enabled').checked,
                audio_play_on_startup: document.getElementById('cfg-audio-startup').checked,
                audio_alert_profiles: profiles,
                
                enable_adaptive_ai_filters: document.getElementById('cfg-enable-ai').checked,
                enable_eod_retrospective: document.getElementById('cfg-enable-retro').checked,
                logging_enabled: document.getElementById('cfg-enable-logging') ? document.getElementById('cfg-enable-logging').checked : true
            }};
            
            try {{
                const r = await fetch(getApiUrl('/config'), {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(payload)
                }});
                if (r.ok) {{
                    showToast("Settings saved successfully! Config updated.", false);
                    setTimeout(() => location.reload(), 1000);
                }} else {{
                    showToast("Error saving settings.", true);
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}
        
        async function triggerForceFetch() {{
            const btn = document.getElementById('btn-force-fetch');
            const progressContainer = document.getElementById('fetch-progress-container');
            const progressText = document.getElementById('fetch-progress-text');
            const progressBar = document.getElementById('fetch-progress-bar');
            
            btn.disabled = true;
            btn.innerHTML = '⏳ Initializing...';
            progressContainer.style.display = 'block';
            progressBar.style.width = '0%';
            progressText.innerHTML = 'Starting background fetch...';
            
            try {{
                const r = await fetch(getApiUrl('/force_fetch'), {{
                    method: 'POST'
                }});
                
                if (r.ok) {{
                    showToast("⚡ Force fetch started in background", false);
                    
                    // Poll progress
                    const pollInterval = setInterval(async () => {{
                        try {{
                            const res = await fetch(getApiUrl('/force_fetch_status'));
                            if (res.ok) {{
                                const status = await res.json();
                                if (status.running) {{
                                    btn.innerHTML = '⏳ Fetching...';
                                    const pct = status.total > 0 ? Math.round((status.progress / status.total) * 100) : 0;
                                    progressBar.style.width = pct + '%';
                                    progressText.innerHTML = status.message + ' (' + pct + '%)';
                                }} else {{
                                    clearInterval(pollInterval);
                                    progressBar.style.width = '100%';
                                    
                                    if (status.error) {{
                                        progressText.innerHTML = 'Error: ' + status.error;
                                        showToast("❌ Fetch failed: " + status.error, true);
                                        btn.innerHTML = '⚡ Force Fetch TV Data';
                                        btn.disabled = false;
                                    }} else {{
                                        progressText.innerHTML = 'Success!';
                                        btn.innerHTML = '⚡ Force Fetch TV Data';
                                        btn.disabled = false;
                                        showToast("⚡ Data fetched successfully!", false);
                                        updateDashboardSeamlessly();
                                        setTimeout(() => {{
                                            progressContainer.style.display = 'none';
                                        }}, 3000);
                                    }}
                                }}
                            }}
                        }} catch (err) {{
                            console.error(err);
                        }}
                    }}, 1000);
                    
                }} else {{
                    let errMsg = "Error triggering force fetch.";
                    try {{
                        const errData = await r.json();
                        if (errData && errData.error) errMsg = errData.error;
                    }} catch (e) {{}}
                    showToast(errMsg, true);
                    btn.disabled = false;
                    btn.innerHTML = '⚡ Force Fetch TV Data';
                    progressContainer.style.display = 'none';
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
                btn.disabled = false;
                btn.innerHTML = '⚡ Force Fetch TV Data';
                progressContainer.style.display = 'none';
            }}
        }}
        
        function showToast(msg, isError) {{
            const toast = document.getElementById('toast');
            toast.textContent = msg;
            toast.style.background = isError ? '#ef4444' : '#10b981';
            toast.style.display = 'block';
            setTimeout(() => {{
                toast.style.display = 'none';
            }}, 4000);
        }}
        
        // Table Sorting Logic
        const sortStates = {{}};

        function getTableId(table) {{
            if (table.id) return table.id;
            const parentDiv = table.closest('div[id]');
            if (parentDiv) return parentDiv.id + '-table';
            const allTables = Array.from(document.querySelectorAll('table'));
            return 'table-' + allTables.indexOf(table);
        }}

        function getCellValue(row, index) {{
            const cell = row.children[index];
            if (!cell) return '';
            let text = cell.textContent || cell.innerText || '';
            text = text.trim();
            if (text === '—' || text === '') return -Infinity;
            
            // Clean currency, percentage symbols and commas
            let cleaned = text.replace(/[₹$,%]/g, '');
            
            // Handle K, M, B multipliers
            if (cleaned.toUpperCase().endsWith('K')) {{
                const val = parseFloat(cleaned.slice(0, -1));
                if (!isNaN(val)) return val * 1000;
            }}
            if (cleaned.toUpperCase().endsWith('M')) {{
                const val = parseFloat(cleaned.slice(0, -1));
                if (!isNaN(val)) return val * 1000000;
            }}
            if (cleaned.toUpperCase().endsWith('B')) {{
                const val = parseFloat(cleaned.slice(0, -1));
                if (!isNaN(val)) return val * 1000000000;
            }}
            
            // Parse as float if valid number
            const num = parseFloat(cleaned);
            if (!isNaN(num) && isFinite(cleaned)) {{
                return num;
            }}
            
            return text.toLowerCase();
        }}

        function sortTable(table, colIndex, ascending) {{
            const tbody = table.querySelector('tbody');
            if (!tbody) return;
            
            const rows = Array.from(tbody.querySelectorAll('tr'));
            if (rows.length <= 1) return;
            
            const isPlaceholder = (row) => row.querySelector('td[colspan]');
            const dataRows = rows.filter(row => !isPlaceholder(row));
            const placeholderRows = rows.filter(row => isPlaceholder(row));
            
            if (dataRows.length === 0) return;
            
            dataRows.sort((rowA, rowB) => {{
                const valA = getCellValue(rowA, colIndex);
                const valB = getCellValue(rowB, colIndex);
                
                if (valA === -Infinity) return ascending ? 1 : -1;
                if (valB === -Infinity) return ascending ? -1 : 1;
                
                if (typeof valA === 'number' && typeof valB === 'number') {{
                    return ascending ? valA - valB : valB - valA;
                }}
                
                const strA = String(valA);
                const strB = String(valB);
                return ascending ? strA.localeCompare(strB) : strB.localeCompare(strA);
            }});
            
            tbody.innerHTML = '';
            dataRows.forEach(row => tbody.appendChild(row));
            placeholderRows.forEach(row => tbody.appendChild(row));
        }}

        function updateHeaderIndicators(table, activeColIndex, ascending) {{
            const headers = table.querySelectorAll('th');
            headers.forEach((th, idx) => {{
                let indicator = th.querySelector('.sort-indicator');
                if (!indicator) {{
                    indicator = document.createElement('span');
                    indicator.className = 'sort-indicator';
                    indicator.style.marginLeft = '6px';
                    indicator.style.fontSize = '10px';
                    indicator.style.display = 'inline-block';
                    th.appendChild(indicator);
                }}
                
                if (idx === activeColIndex) {{
                    indicator.textContent = ascending ? ' ▲' : ' ▼';
                    indicator.style.color = '#3b82f6';
                }} else {{
                    indicator.textContent = ' ↕';
                    indicator.style.color = 'rgba(255,255,255,0.2)';
                }}
            }});
        }}

        function reapplySorting() {{
            document.querySelectorAll('table').forEach(table => {{
                const tableId = getTableId(table);
                const state = sortStates[tableId];
                if (state) {{
                    sortTable(table, state.colIndex, state.ascending);
                    updateHeaderIndicators(table, state.colIndex, state.ascending);
                }} else {{
                    // Initialize default sort indicators (↕)
                    table.querySelectorAll('th').forEach((th, idx) => {{
                        let indicator = th.querySelector('.sort-indicator');
                        if (!indicator) {{
                            indicator = document.createElement('span');
                            indicator.className = 'sort-indicator';
                            indicator.style.marginLeft = '6px';
                            indicator.style.fontSize = '10px';
                            indicator.style.display = 'inline-block';
                            indicator.textContent = ' ↕';
                            indicator.style.color = 'rgba(255,255,255,0.2)';
                            th.appendChild(indicator);
                        }}
                    }});
                }}
            }});
        }}

        // Global Event Listener for table header click sorting
        document.addEventListener('click', function(e) {{
            const th = e.target.closest('th');
            if (!th) return;
            
            const table = th.closest('table');
            if (!table) return;
            
            // Do not sort if clicked inside an input element (like filter inputs)
            if (e.target.tagName === 'INPUT') return;
            
            const thIndex = Array.from(th.parentNode.children).indexOf(th);
            const tableId = getTableId(table);
            
            // Toggle direction
            let ascending = true;
            if (sortStates[tableId] && sortStates[tableId].colIndex === thIndex) {{
                ascending = !sortStates[tableId].ascending;
            }}
            
            sortStates[tableId] = {{ colIndex: thIndex, ascending: ascending }};
            
            sortTable(table, thIndex, ascending);
            updateHeaderIndicators(table, thIndex, ascending);
        }});

        let allRecentAlerts = [];

        function applyFocusPreset() {{
            const preset = document.getElementById('inp-focus-preset').value;
            if (preset === 'BULLISH_CONFLUENCE') {{
                document.getElementById('inp-focus-min-rsi').value = 50;
                document.getElementById('inp-focus-max-rsi').value = 70;
                document.getElementById('inp-focus-min-pcr').value = 0.0;
                document.getElementById('inp-focus-max-pcr').value = 0.8;
                document.getElementById('inp-focus-min-oi-chg').value = 3.0;
                document.getElementById('inp-focus-max-oi-chg').value = 999;
                document.getElementById('inp-focus-vol-ratio').value = 100;
                document.getElementById('inp-focus-type').value = 'BULLISH_CROSSOVER';
                document.getElementById('inp-focus-severity').value = 'INFO';
            }} else if (preset === 'BEARISH_CONFLUENCE') {{
                document.getElementById('inp-focus-min-rsi').value = 50;
                document.getElementById('inp-focus-max-rsi').value = 70;
                document.getElementById('inp-focus-min-pcr').value = 0.8;
                document.getElementById('inp-focus-max-pcr').value = 1.2;
                document.getElementById('inp-focus-min-oi-chg').value = -999;
                document.getElementById('inp-focus-max-oi-chg').value = 0.0;
                document.getElementById('inp-focus-vol-ratio').value = 100;
                document.getElementById('inp-focus-type').value = 'BEARISH_CROSSOVER';
                document.getElementById('inp-focus-severity').value = 'INFO';
            }} else if (preset === 'SMART_MONEY_CONFLUENCE') {{
                document.getElementById('inp-focus-min-rsi').value = 0;
                document.getElementById('inp-focus-max-rsi').value = 65;
                document.getElementById('inp-focus-min-pcr').value = 0.8;
                document.getElementById('inp-focus-max-pcr').value = 99.0;
                document.getElementById('inp-focus-min-oi-chg').value = -99;
                document.getElementById('inp-focus-max-oi-chg').value = 999;
                document.getElementById('inp-focus-vol-ratio').value = 100;
                document.getElementById('inp-focus-type').value = 'ALL';
                document.getElementById('inp-focus-severity').value = 'INFO';
            }} else if (preset === 'CLEAR') {{
                document.getElementById('inp-focus-min-rsi').value = 0;
                document.getElementById('inp-focus-max-rsi').value = 100;
                document.getElementById('inp-focus-min-pcr').value = 0.0;
                document.getElementById('inp-focus-max-pcr').value = 99.0;
                document.getElementById('inp-focus-min-oi-chg').value = -99;
                document.getElementById('inp-focus-max-oi-chg').value = 999;
                document.getElementById('inp-focus-vol-ratio').value = 100;
                document.getElementById('inp-focus-type').value = 'ALL';
                document.getElementById('inp-focus-severity').value = 'INFO';
                document.getElementById('inp-focus-preset').value = 'NONE';
            }}
            renderFocusAlerts();
        }}

        function applySmartMoneyFilters() {{
            document.getElementById('inp-focus-preset').value = 'SMART_MONEY_CONFLUENCE';
            applyFocusPreset();
        }}

        function renderFocusAlerts() {{
            const jsonEl = document.getElementById('raw-alerts-json');
            if (jsonEl) {{
                try {{
                    allRecentAlerts = JSON.parse(jsonEl.textContent.trim());
                }} catch (e) {{
                    console.error("Error parsing raw alerts JSON:", e);
                }}
            }}
            
            const tbody = document.getElementById('focus-table-body');
            if (!tbody) return;
            
            const minVolRatio = parseFloat(document.getElementById('inp-focus-vol-ratio').value) || 0;
            const minSeverity = document.getElementById('inp-focus-severity').value;
            const alertTypeFilter = document.getElementById('inp-focus-type').value;
            const sortCol = document.getElementById('inp-focus-sort-col').value;
            const sortOrder = document.getElementById('inp-focus-sort-order').value;
            
            const minRsi = parseFloat(document.getElementById('inp-focus-min-rsi').value) || 0;
            const maxRsi = parseFloat(document.getElementById('inp-focus-max-rsi').value) || 100;
            const minPcr = parseFloat(document.getElementById('inp-focus-min-pcr').value) || 0;
            const maxPcr = parseFloat(document.getElementById('inp-focus-max-pcr').value) || 99;
            const minOiChg = parseFloat(document.getElementById('inp-focus-min-oi-chg').value) || -999;
            const maxOiChg = parseFloat(document.getElementById('inp-focus-max-oi-chg').value) || 999;
            
            const severityOrder = {{ 'INFO': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4 }};
            const minSevLevel = severityOrder[minSeverity] || 1;
            
            let filtered = allRecentAlerts.filter(a => {{
                const vol = a.volume;
                const avgVol = a.average_volume;
                const ratio = (vol && avgVol && avgVol > 0) ? ((vol / avgVol) * 100) : 0;
                
                if (ratio < minVolRatio) return false;
                
                const aSev = a.severity || 'INFO';
                const aSevLevel = severityOrder[aSev] || 1;
                if (aSevLevel < minSevLevel) return false;
                
                if (alertTypeFilter !== 'ALL' && a.alert_type !== alertTypeFilter) return false;
                
                // Mined pattern parameters filtering
                const rsi = a.rsi !== null && a.rsi !== undefined ? a.rsi : 50;
                if (rsi < minRsi || rsi > maxRsi) return false;
                
                const pcr = a.pcr !== null && a.pcr !== undefined ? a.pcr : 1.0;
                if (pcr < minPcr || pcr > maxPcr) return false;
                
                const oiChg = a.futures_oi_change_pct !== null && a.futures_oi_change_pct !== undefined ? a.futures_oi_change_pct : 0.0;
                if (oiChg < minOiChg || oiChg > maxOiChg) return false;
                
                return true;
            }});
            
            filtered.sort((x, y) => {{
                let valX, valY;
                
                if (sortCol === 'vol_ratio') {{
                    valX = (x.volume && x.average_volume && x.average_volume > 0) ? ((x.volume / x.average_volume) * 100) : 0;
                    valY = (y.volume && y.average_volume && y.average_volume > 0) ? ((y.volume / y.average_volume) * 100) : 0;
                }} else if (sortCol === 'severity') {{
                    valX = severityOrder[x.severity || 'INFO'] || 1;
                    valY = severityOrder[y.severity || 'INFO'] || 1;
                }} else if (sortCol === 'price') {{
                    valX = x.price || 0;
                    valY = y.price || 0;
                }} else if (sortCol === 'symbol') {{
                    valX = (x.symbol || '').toLowerCase();
                    valY = (y.symbol || '').toLowerCase();
                }} else {{
                    valX = x.timestamp || '';
                    valY = y.timestamp || '';
                }}
                
                if (valX === valY) return 0;
                
                const asc = (sortOrder === 'asc');
                if (typeof valX === 'number' && typeof valY === 'number') {{
                    return asc ? valX - valY : valY - valX;
                }}
                
                const strX = String(valX);
                const strY = String(valY);
                return asc ? strX.localeCompare(strY) : strY.localeCompare(strX);
            }});
            
            if (filtered.length === 0) {{
                tbody.innerHTML = '<tr><td colspan="11" style="text-align:center; padding: 40px; color: var(--text-muted);">No important alerts match the selected criteria. Try adjusting the thresholds.</td></tr>';
                return;
            }}
            
            let htmlRows = '';
            filtered.forEach(a => {{
                const sevColor = a.severity === 'CRITICAL' ? '#ef4444' : a.severity === 'HIGH' ? '#f97316' : a.severity === 'MEDIUM' ? '#eab308' : '#3b82f6';
                const rsiVal = a.rsi;
                const rsiStr = rsiVal !== null && rsiVal !== undefined ? rsiVal.toFixed(1) : '—';
                const vol = a.volume;
                const avgVol = a.average_volume;
                const ratio = (vol && avgVol && avgVol > 0) ? ((vol / avgVol) * 100) : 0;
                
                const pcrVal = a.pcr !== null && a.pcr !== undefined ? a.pcr.toFixed(3) : '—';
                const oiChgVal = a.futures_oi_change_pct !== null && a.futures_oi_change_pct !== undefined ? a.futures_oi_change_pct.toFixed(2) + '%' : '—';
                const oiColor = a.futures_oi_change_pct > 0 ? '#10b981' : a.futures_oi_change_pct < 0 ? '#ef4444' : '#cbd5e1';
                
                htmlRows += `
                <tr>
                    <td>${{a.timestamp}}</td>
                    <td style="font-weight: bold; color: #fff;">${{a.symbol}}</td>
                    <td>₹${{a.price.toFixed(2)}}</td>
                    <td><span style="color: ${{sevColor}}; font-weight: bold; background: ${{sevColor}}18; padding: 2px 8px; border-radius: 12px; font-size: 11px;">${{a.severity}}</span></td>
                    <td>${{a.alert_type}}</td>
                    <td style="color: #cbd5e1;">${{a.message}}</td>
                    <td style="font-weight: bold; color: ${{ratio >= 100 ? '#10b981' : '#fbbf24'}}">${{ratio.toFixed(1)}}%</td>
                    <td>${{a.macd_line.toFixed(3)}}</td>
                    <td>${{rsiStr}}</td>
                    <td>${{pcrVal}}</td>
                    <td style="font-weight: bold; color: ${{oiColor}};">${{oiChgVal}}</td>
                </tr>
                `;
            }});
            
            tbody.innerHTML = htmlRows;
        }}

        async function clearSystemLogs() {{
            if (!confirm("Are you sure you want to clear all system logs? This will truncate the log file on the server.")) return;
            try {{
                const r = await fetch(getApiUrl('/clear_logs'), {{ method: 'POST' }});
                if (r.ok) {{
                    showToast("📝 Logs successfully cleared!", false);
                    const pre = document.getElementById('system-logs-content');
                    if (pre) pre.textContent = "Logs cleared.";
                }} else {{
                    showToast("Error clearing logs.", true);
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}

        async function toggleEnableLogging(cb) {{
            const enabled = cb.checked;
            const pre = document.getElementById('system-logs-content');
            if (pre) {{
                pre.style.display = enabled ? 'block' : 'none';
            }}
            const placeholder = document.getElementById('system-logs-disabled-message');
            if (placeholder) {{
                placeholder.style.display = enabled ? 'none' : 'block';
            }}
            
            try {{
                const r = await fetch(getApiUrl('/config'), {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ logging_enabled: enabled }})
                }});
                if (r.ok) {{
                    showToast(enabled ? "📝 System logging enabled!" : "⏸ System logging disabled!", false);
                    updateDashboardSeamlessly();
                }} else {{
                    showToast("Error updating logging state.", true);
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}

        async function toggleAISuppression(isActive) {{
            try {{
                const r = await fetch(getApiUrl('/config'), {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ enable_adaptive_ai_filters: !isActive }})
                }});
                if (r.ok) {{
                    showToast(!isActive ? "🤖 AI Optimization activated!" : "⏸ AI Optimization stopped!", false);
                    setTimeout(() => location.reload(), 1000);
                }} else {{
                    showToast("Error updating AI Optimization state.", true);
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}

        async function toggleEODRetrospective(isActive) {{
            try {{
                const r = await fetch(getApiUrl('/config'), {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ enable_eod_retrospective: !isActive }})
                }});
                if (r.ok) {{
                    showToast(!isActive ? "🔄 EOD Retrospective activated!" : "⏸ EOD Retrospective stopped!", false);
                    setTimeout(() => location.reload(), 1000);
                }} else {{
                    showToast("Error updating retrospective state.", true);
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
            }}
        }}

        function toggleItemDetails(itemId) {{
            const detailsRow = document.getElementById('details-' + itemId);
            if (detailsRow) {{
                const isHidden = detailsRow.style.display === 'none';
                detailsRow.style.display = isHidden ? 'table-row' : 'none';
            }}
        }}

        async function triggerForceRetrospective() {{
            const btn = document.getElementById('btn-force-retro');
            if (btn) {{
                btn.disabled = true;
                btn.textContent = "⏳ Running...";
            }}
            try {{
                const r = await fetch(getApiUrl('/force_retro'), {{ method: 'POST' }});
                if (r.ok) {{
                    showToast("⚡ Retrospective evaluation started in the background!", false);
                    setTimeout(() => location.reload(), 1500);
                }} else {{
                    showToast("Error triggering retrospective.", true);
                    if (btn) {{
                        btn.disabled = false;
                        btn.textContent = "⚡ Run Retrospective Now";
                    }}
                }}
            }} catch (e) {{
                showToast("Connection failed.", true);
                if (btn) {{
                    btn.disabled = false;
                    btn.textContent = "⚡ Run Retrospective Now";
                }}
            }}
        }}

        // ── Web Audio API Client Engine ──────────────────────────────────────
        let playedAlerts = new Set();
        let systemConfig = null;

        async function fetchSystemConfigAndInit() {{
            try {{
                const r = await fetch(getApiUrl('/config'));
                if (r.ok) {{
                    systemConfig = await r.json();
                    updateAudioToggleButtonUI();
                    
                    const rawDiv = document.getElementById('raw-alerts-json');
                    if (rawDiv && rawDiv.textContent.trim()) {{
                        try {{
                            const alerts = JSON.parse(rawDiv.textContent);
                            alerts.forEach(a => {{
                                const sig = a.timestamp + '_' + a.symbol + '_' + a.alert_type;
                                playedAlerts.add(sig);
                            }});
                        }} catch(e) {{
                            console.error("Error parsing initial alerts:", e);
                        }}
                    }}
                    
                    if (systemConfig.audio_alerts_enabled && systemConfig.audio_play_on_startup && getLocalAudioEnabled()) {{
                        setTimeout(() => {{
                            playAudioPattern('startup');
                        }}, 800);
                    }}
                }}
            }} catch (e) {{
                console.error("Error loading config for audio:", e);
            }}
        }}

        function getLocalAudioEnabled() {{
            return localStorage.getItem('localAudioEnabled') !== 'false';
        }}

        function setLocalAudioEnabled(val) {{
            localStorage.setItem('localAudioEnabled', val ? 'true' : 'false');
            updateAudioToggleButtonUI();
        }}

        function updateAudioToggleButtonUI() {{
            const btn = document.getElementById('btn-audio-toggle');
            if (!btn) return;
            const localEnabled = getLocalAudioEnabled();
            const globalEnabled = systemConfig ? systemConfig.audio_alerts_enabled : true;
            
            if (!globalEnabled) {{
                btn.innerHTML = '🔇 Sound Disabled Globally';
                btn.style.background = '#dc2626';
                btn.style.boxShadow = 'none';
                btn.disabled = true;
            }} else if (localEnabled) {{
                btn.innerHTML = '🔊 Sound Enabled';
                btn.style.background = '#3b82f6';
                btn.style.boxShadow = '0 4px 12px rgba(59, 130, 246, 0.2)';
                btn.disabled = false;
            }} else {{
                btn.innerHTML = '🔇 Sound Muted';
                btn.style.background = '#6b7280';
                btn.style.boxShadow = 'none';
                btn.disabled = false;
            }}
        }}

        function toggleAudioMuteState() {{
            const nextVal = !getLocalAudioEnabled();
            setLocalAudioEnabled(nextVal);
            if (nextVal) {{
                playAudioPattern('beep');
            }}
        }}

        let audioCtx = null;
        function getAudioContext() {{
            if (!audioCtx) {{
                audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            }}
            if (audioCtx.state === 'suspended') {{
                audioCtx.resume();
            }}
            return audioCtx;
        }}

        function playTone(freq, type, duration, startTime, volume = 0.15) {{
            const ctx = getAudioContext();
            const osc = ctx.createOscillator();
            const gainNode = ctx.createGain();
            
            osc.type = type;
            osc.frequency.setValueAtTime(freq, startTime);
            
            gainNode.gain.setValueAtTime(volume, startTime);
            gainNode.gain.exponentialRampToValueAtTime(0.001, startTime + duration - 0.02);
            
            osc.connect(gainNode);
            gainNode.connect(ctx.destination);
            
            osc.start(startTime);
            osc.stop(startTime + duration);
        }}

        const SOUND_PATTERNS = {{
            startup: [
                {{ freq: 261.63, type: 'sine', duration: 0.12 }},
                {{ freq: 329.63, type: 'sine', duration: 0.12 }},
                {{ freq: 392.00, type: 'sine', duration: 0.12 }},
                {{ freq: 523.25, type: 'sine', duration: 0.25 }}
            ],
            chirp: [
                {{ freq: 523.25, type: 'sine', duration: 0.08 }},
                {{ freq: 659.25, type: 'sine', duration: 0.08 }},
                {{ freq: 783.99, type: 'sine', duration: 0.18 }}
            ],
            warning: [
                {{ freq: 392.00, type: 'triangle', duration: 0.1 }},
                {{ freq: 329.63, type: 'triangle', duration: 0.1 }},
                {{ freq: 261.63, type: 'sawtooth', duration: 0.22 }}
            ],
            siren: [
                {{ freq: 880.00, type: 'sawtooth', duration: 0.12 }},
                {{ freq: 660.00, type: 'sawtooth', duration: 0.12 }},
                {{ freq: 880.00, type: 'sawtooth', duration: 0.12 }},
                {{ freq: 660.00, type: 'sawtooth', duration: 0.22 }}
            ],
            'double-chirp': [
                {{ freq: 659.25, type: 'sine', duration: 0.06 }},
                {{ freq: 783.99, type: 'sine', duration: 0.06 }},
                {{ freq: 0, type: 'sine', duration: 0.04 }},
                {{ freq: 659.25, type: 'sine', duration: 0.06 }},
                {{ freq: 783.99, type: 'sine', duration: 0.12 }}
            ],
            tada: [
                {{ freq: 440.00, type: 'sine', duration: 0.08 }},
                {{ freq: 440.00, type: 'sine', duration: 0.08 }},
                {{ freq: 554.37, type: 'sine', duration: 0.1 }},
                {{ freq: 659.25, type: 'sine', duration: 0.25 }}
            ],
            bell: [
                {{ freq: 987.77, type: 'sine', duration: 0.12 }},
                {{ freq: 783.99, type: 'sine', duration: 0.25 }}
            ],
            beep: [
                {{ freq: 523.25, type: 'sine', duration: 0.15 }}
            ],
            'beep-low': [
                {{ freq: 261.63, type: 'sine', duration: 0.15 }}
            ],
            'double-beep': [
                {{ freq: 523.25, type: 'sine', duration: 0.08 }},
                {{ freq: 0, type: 'sine', duration: 0.04 }},
                {{ freq: 523.25, type: 'sine', duration: 0.12 }}
            ],
            buzz: [
                {{ freq: 196.00, type: 'sawtooth', duration: 0.25 }}
            ]
        }};

        function playAudioPattern(patternName) {{
            try {{
                const pattern = SOUND_PATTERNS[patternName];
                if (!pattern) return;
                const ctx = getAudioContext();
                let time = ctx.currentTime;
                pattern.forEach(note => {{
                    if (note.freq > 0) {{
                        playTone(note.freq, note.type, note.duration, time);
                    }}
                    time += note.duration;
                }});
            }} catch (e) {{
                console.error("Audio playback error:", e);
                const btn = document.getElementById('btn-audio-toggle');
                if (btn) {{
                    btn.innerHTML = '⚠️ Click to Enable Sound';
                    btn.style.background = '#f59e0b';
                }}
            }}
        }}

        function playCustomNotes(freqStr, durStr, waveType) {{
            try {{
                const freqs = freqStr.split(',').map(f => parseFloat(f.trim())).filter(f => !isNaN(f));
                const durs = durStr.split(',').map(d => parseFloat(d.trim())).filter(d => !isNaN(d));
                
                if (freqs.length === 0 || durs.length === 0) return;
                
                const ctx = getAudioContext();
                let time = ctx.currentTime;
                
                for (let i = 0; i < freqs.length; i++) {{
                    const freq = freqs[i];
                    const dur = durs[i] !== undefined ? durs[i] : (durs[durs.length - 1] || 0.15);
                    if (freq > 0) {{
                        playTone(freq, waveType, dur, time);
                    }}
                    time += dur;
                }}
            }} catch(e) {{
                console.error("Error playing custom tone:", e);
            }}
        }}

        function testTone(alertType) {{
            const typeSelect = document.getElementById('sound-type-' + alertType);
            if (!typeSelect) return;
            const soundType = typeSelect.value;
            
            if (soundType === 'none') return;
            
            if (soundType === 'custom') {{
                const freqStr = document.getElementById('sound-freq-' + alertType).value;
                const durStr = document.getElementById('sound-dur-' + alertType).value;
                const waveType = document.getElementById('sound-wave-' + alertType).value;
                playCustomNotes(freqStr, durStr, waveType);
            }} else {{
                playAudioPattern(soundType);
            }}
        }}

        function checkForNewAlerts() {{
            const rawDiv = document.getElementById('raw-alerts-json');
            if (!rawDiv || !rawDiv.textContent.trim()) return;
            
            try {{
                const alerts = JSON.parse(rawDiv.textContent);
                let alertsToPlay = [];
                
                alerts.forEach(a => {{
                    const sig = a.timestamp + '_' + a.symbol + '_' + a.alert_type;
                    if (!playedAlerts.has(sig)) {{
                        playedAlerts.add(sig);
                        alertsToPlay.push(a);
                    }}
                }});
                
                if (alertsToPlay.length > 0 && getLocalAudioEnabled() && systemConfig && systemConfig.audio_alerts_enabled) {{
                    let highestAlert = null;
                    const priorityMap = {{
                        'MOMENTUM_START': 10,
                        'HIGH_VOLUME': 9,
                        'BULLISH_CROSSOVER': 8,
                        'BEARISH_CROSSOVER': 8,
                        'VOLUME_DRYUP': 7,
                        'MACD_INCREASE': 6,
                        'HISTOGRAM_ACCELERATING': 6
                    }};
                    
                    alertsToPlay.forEach(a => {{
                        if (!highestAlert || (priorityMap[a.alert_type] || 0) > (priorityMap[highestAlert.alert_type] || 0)) {{
                            highestAlert = a;
                        }}
                    }});
                    
                    if (highestAlert) {{
                        const profiles = systemConfig.audio_alert_profiles || {{}};
                        const profile = profiles[highestAlert.alert_type] || {{}};
                        
                        if (profile.enabled !== false) {{
                            const soundType = profile.sound_type || 'beep';
                            if (soundType === 'custom') {{
                                playCustomNotes(profile.custom_frequencies || '', profile.custom_durations || '', profile.custom_wave || 'sine');
                            }} else if (soundType !== 'none') {{
                                playAudioPattern(soundType);
                            }}
                            showToast(`🔊 Audible Alert: ${{highestAlert.alert_type}} for ${{highestAlert.symbol}}`, false);
                        }}
                    }}
                }}
            }} catch (e) {{
                console.error("Error checking alerts:", e);
            }}
        }}

        function applyBuildupFilters() {{
            const min15m = parseFloat(document.getElementById('buildup-min-15m').value) || 0;
            const max15m = parseFloat(document.getElementById('buildup-max-15m').value) || 999999;
            const min45m = parseFloat(document.getElementById('buildup-min-45m').value) || 0;
            const max45m = parseFloat(document.getElementById('buildup-max-45m').value) || 999999;
            const minVol = parseFloat(document.getElementById('buildup-min-vol').value) || 0;
            const maxVol = parseFloat(document.getElementById('buildup-max-vol').value) || 999999;
            const maxPriceChange = parseFloat(document.getElementById('buildup-max-price-change').value) || 999999;
            
            const rows = document.querySelectorAll('.buildup-row');
            let visibleCount = 0;
            
            rows.forEach(row => {{
                const ratio15 = parseFloat(row.getAttribute('data-ratio15')) || 0;
                const ratio45 = parseFloat(row.getAttribute('data-ratio45')) || 0;
                const ratio = parseFloat(row.getAttribute('data-ratio')) || 0;
                const change = Math.abs(parseFloat(row.getAttribute('data-change')) || 0);
                
                const matches15m = ratio15 >= min15m && ratio15 <= max15m;
                const matches45m = ratio45 >= min45m && ratio45 <= max45m;
                const matchesVol = ratio >= minVol && ratio <= maxVol;
                const matchesPrice = change <= maxPriceChange;
                
                if (matches15m && matches45m && matchesVol && matchesPrice) {{
                    row.style.display = '';
                    visibleCount++;
                }} else {{
                    row.style.display = 'none';
                }}
            }});
            
            const badge = document.getElementById('buildup-count-badge');
            if (badge) {{
                badge.innerText = visibleCount;
            }}
        }}

        // ── Edge Scanner Tab Logic (Final #1 Approach: HighBeta_ORB15) ──
        let edgeScannerRows = [];
        let seenEdgeTickets = new Set();
        let edgeTicketsPrimed = false;
        let edgeDateInitialized = false;

        const EDGE_APPROACHES = [
            {{
                code: 'HIGHBETA_ORB15',
                title: '🏆 CALL & PUT ORB15 DESK — HighBeta ORB15 (CE) + Bear ORB15 (PE)',
                rule: 'CE: Breadth &ge; 58% + 3d &le; +4% + Close &gt; ORB Hi &amp; VWAP (PCR &ge; 0.55) &bull; PE: Breadth &le; 45% + 3d &ge; -4% + Close &lt; ORB Lo &amp; VWAP (PCR &le; 1.35) &bull; ATR SL + Trail',
                accent: '#10b981'
            }}
        ];

        function parseEdgeAlerts() {{
            const jsonEl = document.getElementById('edge-alerts-json');
            if (!jsonEl || !jsonEl.textContent.trim()) return [];
            try {{
                edgeScannerRows = JSON.parse(jsonEl.textContent.trim());
            }} catch (e) {{
                console.error("Error parsing edge alerts JSON:", e);
                edgeScannerRows = [];
            }}

            const latestDate = edgeScannerRows.length ? (edgeScannerRows[0][0] || '').slice(0, 10) : '';
            const newTickets = [];
            for (const r of edgeScannerRows) {{
                const ticketKey = r[0] + '|' + r[1] + '|' + r[2];
                if (!seenEdgeTickets.has(ticketKey)) {{
                    seenEdgeTickets.add(ticketKey);
                    if (edgeTicketsPrimed && r[0].slice(0, 10) === latestDate) {{
                        newTickets.push(r);
                    }}
                }}
            }}
            edgeTicketsPrimed = true;

            const soundCb = document.getElementById('inp-edge-sound');
            if (newTickets.length > 0) {{
                const newest = newTickets[0];
                if (soundCb && soundCb.checked && typeof playAudioPattern === 'function') {{
                    playAudioPattern('tada');
                }}
                if (typeof showToast === 'function') {{
                    const pStr = newest[4] !== null ? '₹' + newest[4].toFixed(2) : '';
                    showToast(`🏆 HIGHBETA ORB15 BUY: ${{newest[1]}} @ ${{pStr}} (${{newest[5]}})`, false);
                }}
            }}
            return edgeScannerRows;
        }}

        function syncEdgeDateControls(selectedDate) {{
            const sel = document.getElementById('inp-edge-date');
            const picker = document.getElementById('inp-edge-date-picker');
            if (sel) sel.value = selectedDate;
            if (picker) picker.value = (selectedDate && selectedDate !== 'ALL') ? selectedDate : '';
            localStorage.setItem('edge_filter_date', selectedDate || 'ALL');
            document.querySelectorAll('.edge-date-pill').forEach(btn => {{
                const isActive = btn.getAttribute('data-date') === (selectedDate || 'ALL');
                btn.style.background = isActive ? '#3b82f6' : '#0f172a';
                btn.style.borderColor = isActive ? '#3b82f6' : 'var(--border)';
                btn.style.color = isActive ? '#fff' : '#cbd5e1';
            }});
        }}

        function setEdgeDate(dateVal) {{
            const target = dateVal || 'ALL';
            const sel = document.getElementById('inp-edge-date');
            if (sel && target !== 'ALL' && !Array.from(sel.options).some(o => o.value === target)) {{
                const opt = document.createElement('option');
                opt.value = target;
                opt.textContent = target;
                sel.appendChild(opt);
            }}
            syncEdgeDateControls(target);
            renderEdgeScanner();
        }}

        function onEdgeDateSelectChange() {{
            const sel = document.getElementById('inp-edge-date');
            setEdgeDate(sel ? sel.value : 'ALL');
        }}

        function onEdgeDatePickerChange() {{
            const picker = document.getElementById('inp-edge-date-picker');
            const val = picker && picker.value ? picker.value : 'ALL';
            setEdgeDate(val);
        }}

        function populateEdgeDates() {{
            const rows = parseEdgeAlerts();
            const sel = document.getElementById('inp-edge-date');
            const picker = document.getElementById('inp-edge-date-picker');
            const pillsDiv = document.getElementById('edge-date-pills');
            if (!sel) return;

            const activeDate = edgeDateInitialized
                ? (sel.value || 'ALL')
                : (localStorage.getItem('edge_filter_date') || 'ALL');
            edgeDateInitialized = true;

            const dateCounts = {{}};
            rows.forEach(r => {{
                const d = (r[0] || '').slice(0, 10);
                if (d) dateCounts[d] = (dateCounts[d] || 0) + 1;
            }});
            const dates = Object.keys(dateCounts).sort().reverse();

            sel.innerHTML = `<option value="ALL">All Dates (${{dates.length}} days)</option>`;
            dates.forEach((d, idx) => {{
                const opt = document.createElement('option');
                opt.value = d;
                opt.textContent = idx === 0 ? `${{d}} (Latest)` : d;
                sel.appendChild(opt);
            }});

            if (picker && dates.length > 0) {{
                picker.min = dates[dates.length - 1];
                picker.max = dates[0];
            }}

            if (pillsDiv) {{
                let pillsHtml = `<span style="font-size: 11px; color: var(--text-muted); margin-right: 4px;">Quick Dates:</span>`;
                pillsHtml += `<button type="button" class="edge-date-pill" data-date="ALL" onclick="setEdgeDate('ALL')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #cbd5e1; font-size: 11px; font-weight: 600; cursor: pointer;">All (${{dates.length}}d)</button>`;
                dates.slice(0, 8).forEach((d, idx) => {{
                    const label = idx === 0 ? `${{d}} (Latest)` : d;
                    pillsHtml += `<button type="button" class="edge-date-pill" data-date="${{d}}" onclick="setEdgeDate('${{d}}')" style="padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: #0f172a; color: #cbd5e1; font-size: 11px; font-weight: 600; cursor: pointer;">${{label}}</button>`;
                }});
                pillsDiv.innerHTML = pillsHtml;
            }}

            const resolvedDate = (activeDate === 'ALL' || dates.includes(activeDate)) ? activeDate : 'ALL';
            syncEdgeDateControls(resolvedDate);
        }}

        function resetEdgeFilters() {{
            const dirSel = document.getElementById('inp-edge-dir');
            if (dirSel) dirSel.value = 'ALL';
            document.getElementById('inp-edge-side').value = 'ALL';
            document.getElementById('inp-edge-status').value = 'ALL';
            const mlSel = document.getElementById('inp-edge-ml');
            if (mlSel) mlSel.value = 'ALL';
            document.getElementById('inp-edge-symbol').value = '';
            document.getElementById('inp-edge-sort').value = 'time_desc';
            document.getElementById('inp-edge-dedup').checked = true;
            localStorage.removeItem('edge_filter_date');
            syncEdgeDateControls('ALL');
            renderEdgeScanner();
        }}

        function parseEdgeMeta() {{
            const el = document.getElementById('edge-meta-json');
            if (!el || !el.textContent.trim()) return {{ regime_info: {{}}, model_meta: {{}} }};
            try {{
                return JSON.parse(el.textContent.trim());
            }} catch (e) {{
                console.error('Error parsing edge meta JSON:', e);
                return {{ regime_info: {{}}, model_meta: {{}} }};
            }}
        }}

        function renderEdgeMeta() {{
            const meta = parseEdgeMeta();
            const regBox = document.getElementById('edge-regime-box');
            const mlBox = document.getElementById('edge-ml-calib-box');
            const r = meta.regime_info || {{}};
            const m = meta.model_meta || {{}};

            if (regBox) {{
                if (r.regime) {{
                    const regColors = {{
                        'TREND_BULL': '#10b981',
                        'BULL_SUPPORT': '#3b82f6',
                        'CHOPPY': '#f59e0b',
                        'GAP_FADE': '#ef4444'
                    }};
                    const rc = regColors[r.regime] || '#94a3b8';
                    const brdSign = (r.breadth_chg || 0) >= 0 ? '+' : '';
                    const gapSign = (r.gap_med || 0) >= 0 ? '+' : '';
                    const liveTag = r.is_live_session ? '🟢 LIVE' : `📅 ${{r.date}} ${{r.hhmm}}`;
                    regBox.innerHTML = `
                        <span style="font-weight:700; color:#e2e8f0;">Market Regime (${{liveTag}}):</span>
                        <span style="background:${{rc}}22; border:1px solid ${{rc}}66; color:${{rc}}; padding:3px 10px; border-radius:999px; font-weight:800;">${{r.regime}}</span>
                        <span style="color:#cbd5e1;">Breadth: <strong>${{r.breadth_pct}}%</strong> <span style="color:${{(r.breadth_chg || 0) >= 0 ? '#10b981' : '#ef4444'}};">(${{brdSign}}${{r.breadth_chg}}%)</span></span>
                        <span style="color:#cbd5e1;">45m Slope+: <strong>${{r.pos_h45}}%</strong></span>
                        <span style="color:#cbd5e1;">Med Gap: <strong>${{gapSign}}${{r.gap_med}}%</strong></span>
                    `;
                }} else {{
                    regBox.innerHTML = '<span style="color:var(--text-muted);">Regime data pending...</span>';
                }}
            }}

            if (mlBox) {{
                const bm = meta.bear_model_meta || {{}};
                const parts = [];
                if (m.trained_samples > 0) {{
                    const hiTxt = m.high_wr !== null && m.high_wr !== undefined ? `ML&ge;60%: ${{m.high_wr}}% WR (PF ${{m.high_pf}})` : '';
                    parts.push(`<span style="color:#34d399; font-weight:700;">🟢 Call ML (${{m.trained_samples}}t): ${{hiTxt}}</span>`);
                }}
                if (bm.trained_samples > 0) {{
                    const bhiTxt = bm.high_wr !== null && bm.high_wr !== undefined ? `ML&ge;60%: ${{bm.high_wr}}% WR (PF ${{bm.high_pf}})` : '';
                    parts.push(`<span style="color:#f87171; font-weight:700;">🔴 Put ML (${{bm.trained_samples}}t): ${{bhiTxt}}</span>`);
                }}
                const drvTxt = (m.top_drivers || []).slice(0, 3).map(d =>
                    `<span style="background:rgba(15,23,42,0.8); border:1px solid var(--border); padding:2px 7px; border-radius:6px; color:${{d.weight >= 0 ? '#34d399' : '#fca5a5'}};">${{d.weight >= 0 ? '+' : ''}}${{d.name}}</span>`
                ).join(' ');
                mlBox.innerHTML = parts.length > 0
                    ? `<span style="font-weight:700; color:#c4b5fd;">🧠 Walk-Forward ML:</span> ${{parts.join(' &bull; ')}} ${{drvTxt}}`
                    : '<span style="color:var(--text-muted);">🧠 ML warming up (needs &ge;25 closed trades)</span>';
            }}
        }}

        function computeEdgeStats(rows) {{
            const highConvCount = rows.filter(r => r[5] === 'HIGH CONVICTION').length;
            const stdCount = rows.length - highConvCount;
            const activeCount = rows.filter(r => r[9] === 'ACTIVE').length;
            const eodCount = rows.filter(r => r[9] === 'EOD').length;
            const trailCount = rows.filter(r => r[9] === 'TRAIL_SL').length;
            const slCount = rows.filter(r => r[9] === 'SL_HIT').length;

            const simRows = rows.filter(r => r[8] !== null && r[8] !== undefined);
            const wins = simRows.filter(r => r[8] > 0).length;
            const grossWin = simRows.filter(r => r[8] > 0).reduce((acc, r) => acc + r[8], 0);
            const grossLoss = Math.abs(simRows.filter(r => r[8] <= 0).reduce((acc, r) => acc + r[8], 0));
            const netRet = simRows.reduce((acc, r) => acc + r[8], 0);

            const mfeVals = rows.map(r => r[11]).filter(v => v !== null && v !== undefined);
            const maeVals = rows.map(r => r[12]).filter(v => v !== null && v !== undefined);

            const winPct = simRows.length > 0 ? (wins / simRows.length) * 100 : null;
            const avgRet = simRows.length > 0 ? netRet / simRows.length : null;
            const pf = simRows.length > 0 ? (grossLoss > 0 ? (grossWin / grossLoss) : (grossWin > 0 ? 99.0 : 0)) : null;
            const avgMfe = mfeVals.length > 0 ? mfeVals.reduce((a, b) => a + b, 0) / mfeVals.length : null;
            const avgMae = maeVals.length > 0 ? maeVals.reduce((a, b) => a + b, 0) / maeVals.length : null;

            return {{
                total: rows.length, highConvCount, stdCount, activeCount, eodCount, trailCount, slCount,
                winPct, grossWin, grossLoss, netRet, avgRet, pf, avgMfe, avgMae
            }};
        }}

        function buildEdgeRowsHtml(rows) {{
            if (rows.length === 0) {{
                return '<tr><td colspan="14" style="text-align:center; padding: 24px; color: var(--text-muted);">No signals match the current filters.</td></tr>';
            }}
            const displayRows = rows.slice(0, 300);
            let htmlOut = '';
            for (const r of displayRows) {{
                const [ts, sym, setupCode, side, p, convTag, slPct, latPx, simRet, simState, hitTime, mfe, mae, atrPct, breadthPct, volPace, oiPct, pcr, gapPct, sigHhmm, ret3Pct, mlScore, mlReasons, radarTier, regime, clusterCnt] = r;
                const entryDate = (ts || '').slice(0, 10);
                const entryTimeMin = (ts || '').slice(11, 16);
                const isPut = (side === 'BUY PE' || (setupCode || '').startsWith('BEAR_'));
                const isHighlightConv = (convTag === 'HIGH CONVICTION' || convTag === 'ABSORB + SNIPER' || convTag === 'DIST + SNIPER');
                const convLabel = convTag === 'HIGH CONVICTION' ? '★ HIGH CONV'
                    : convTag === 'ABSORB + SNIPER' ? '🔥 ABSORB'
                    : convTag === 'DIST + SNIPER' ? '🔻 DIST'
                    : convTag === 'COIL + SNIPER' ? '💎 COIL'
                    : convTag === 'READY SNIPER' ? '⚡ READY'
                    : 'STANDARD';
                const convBadge = isHighlightConv
                    ? `<span style="color:#fbbf24; background:rgba(251,191,36,0.16); padding:2px 7px; border-radius:6px; font-size:10px; font-weight:700;">${{convLabel}}</span>`
                    : `<span style="color:#94a3b8; background:rgba(148,163,184,0.12); padding:2px 7px; border-radius:6px; font-size:10px; font-weight:600;">${{convLabel}}</span>`;

                const actionPill = isPut
                    ? `<span style="color: #f87171; font-weight: bold; background: rgba(239,68,68,0.16); padding: 3px 8px; border-radius: 6px; font-size: 11px;">🔴 BUY PE</span>`
                    : `<span style="color: #10b981; font-weight: bold; background: rgba(16,185,129,0.12); padding: 3px 8px; border-radius: 6px; font-size: 11px;">🟢 BUY CE</span>`;

                const radarPill = radarTier
                    ? ` <span style="color:#c4b5fd; background:rgba(139,92,246,0.18); padding:1px 6px; border-radius:5px; font-size:10px; font-weight:700;">${{radarTier}}</span>`
                    : '';

                const slPx = p !== null ? (isPut ? p * (1 + slPct / 100) : p * (1 - slPct / 100)) : null;
                const slSign = isPut ? '+' : '-';

                let stLabel = simState || 'ACTIVE';
                let stColor = '#3b82f6';
                if (simState === 'SL_HIT') {{
                    stLabel = `🛑 CUT SL @ ${{hitTime || ''}}`;
                    stColor = '#ef4444';
                }} else if (simState === 'TRAIL_SL') {{
                    stLabel = `🛡️ TRAIL @ ${{hitTime || ''}}`;
                    stColor = '#10b981';
                }} else if (simState === 'ACTIVE') {{
                    stLabel = hitTime ? `🔵 HOLD @ ${{hitTime}}` : '🔵 HOLD';
                    stColor = '#60a5fa';
                }} else {{
                    stLabel = hitTime ? `⏱️ EOD @ ${{hitTime}}` : '⏱️ EOD EXIT';
                    stColor = '#10b981';
                }}

                const retStr = simRet !== null && simRet !== undefined ? `${{simRet > 0 ? '+' : ''}}${{simRet.toFixed(2)}}%` : '—';
                const retColor = simRet === null || simRet === undefined ? 'var(--text-muted)' : simRet > 0 ? '#10b981' : simRet < 0 ? '#ef4444' : '#cbd5e1';
                const mfeMaeStr = (mfe !== null && mae !== null) ? `+${{mfe.toFixed(1)}}% / ${{mae.toFixed(1)}}%` : '—';
                const atrGapStr = (atrPct !== null ? `${{atrPct.toFixed(2)}}%` : '—')
                    + ' / ' + (gapPct !== null ? `${{gapPct >= 0 ? '+' : ''}}${{gapPct.toFixed(2)}}%` : '—')
                    + ' / ' + (ret3Pct !== null && ret3Pct !== undefined ? `${{ret3Pct >= 0 ? '+' : ''}}${{ret3Pct.toFixed(1)}}%` : '—');
                const brStr = breadthPct !== null ? `${{breadthPct.toFixed(1)}}%` : '—';
                const vpStr = volPace !== null ? `${{volPace.toFixed(0)}}%` : '—';
                const vpColor = volPace >= 200 ? '#fbbf24' : '#10b981';
                const oiStr = oiPct !== null && oiPct !== undefined ? `${{oiPct >= 0 ? '+' : ''}}${{oiPct.toFixed(1)}}%` : '—';
                const pcrStr = pcr !== null && pcr !== undefined ? pcr.toFixed(2) : '—';

                const mlVal = (mlScore !== null && mlScore !== undefined) ? mlScore : null;
                const mlColor = mlVal === null ? '#94a3b8' : mlVal >= 65 ? '#10b981' : mlVal >= 55 ? '#60a5fa' : mlVal >= 50 ? '#fbbf24' : '#ef4444';
                const mlBadge = mlVal !== null
                    ? `<span style="color:${{mlColor}}; background:${{mlColor}}20; border:1px solid ${{mlColor}}44; padding:2px 7px; border-radius:6px; font-size:11px; font-weight:800;">${{mlVal.toFixed(0)}}%</span>`
                    : '—';
                const regTag = regime ? `<span style="color:#94a3b8; font-size:10px;">${{regime}}</span>` : '';
                const drvTag = mlReasons ? `<div style="font-size:10px; color:#cbd5e1; margin-top:2px;">${{mlReasons}}</div>` : '';

                htmlOut += `
                <tr>
                    <td style="font-size: 12px;"><strong style="color:#fff;">${{entryTimeMin}}</strong> <span style="font-size:10px; color:var(--text-muted);">(sig ${{sigHhmm || entryTimeMin}}) &bull; ${{entryDate}}</span></td>
                    <td style="white-space: nowrap;">${{actionPill}} ${{convBadge}}${{radarPill}}</td>
                    <td style="font-weight: bold; color: #fff;">${{sym}}</td>
                    <td style="font-weight: 600;">${{p !== null ? '₹' + p.toFixed(2) : '—'}}</td>
                    <td style="color: #ef4444; font-weight: 600;">${{slPx !== null ? '₹' + slPx.toFixed(2) : '—'}} <span style="font-size:10px; color:var(--text-muted);">(${{slSign}}${{slPct}}%)</span></td>
                    <td>${{latPx !== null ? '₹' + latPx.toFixed(2) : '—'}}</td>
                    <td><span style="color: ${{stColor}}; font-weight: bold; background: ${{stColor}}18; padding: 2px 8px; border-radius: 12px; font-size: 11px;">${{stLabel}}</span></td>
                    <td style="font-weight: bold; color: ${{retColor}};">${{retStr}}</td>
                    <td style="font-size: 11px; color: var(--text-muted);">${{mfeMaeStr}}</td>
                    <td style="font-size: 11px; color: #cbd5e1;">${{atrGapStr}}</td>
                    <td style="font-weight: bold; color: #60a5fa;">${{brStr}}</td>
                    <td style="font-weight: bold; color: ${{vpColor}};">${{vpStr}}</td>
                    <td style="font-size: 11px; color: #cbd5e1;">${{oiStr}} / ${{pcrStr}}</td>
                    <td><div>${{mlBadge}} ${{regTag}}</div>${{drvTag}}</td>
                </tr>`;
            }}
            return htmlOut;
        }}

        function renderEdgeScanner() {{
            if (!edgeScannerRows.length) parseEdgeAlerts();
            renderEdgeMeta();
            const container = document.getElementById('edge-approaches-container');
            if (!container) return;

            const dateFilter = document.getElementById('inp-edge-date').value || 'ALL';
            localStorage.setItem('edge_filter_date', dateFilter);

            const dirFilter = document.getElementById('inp-edge-dir')?.value || 'ALL';
            const convFilter = document.getElementById('inp-edge-side').value || 'ALL';
            const statusFilter = document.getElementById('inp-edge-status').value || 'ALL';
            const mlFilter = document.getElementById('inp-edge-ml')?.value || 'ALL';
            const symFilter = (document.getElementById('inp-edge-symbol').value || '').trim().toUpperCase();
            const sortBy = document.getElementById('inp-edge-sort').value || 'time_desc';
            const dedup = document.getElementById('inp-edge-dedup').checked;

            let commonFiltered = edgeScannerRows.filter(r => {{
                const ts = r[0] || '';
                const sym = r[1] || '';
                const sideVal = r[3] || 'BUY CE';
                const conv = r[5] || '';
                const simState = r[9];
                const mlScore = r[21];

                if (dateFilter !== 'ALL' && ts.slice(0, 10) !== dateFilter) return false;
                if (dirFilter !== 'ALL' && sideVal !== dirFilter) return false;
                if (convFilter === 'HIGH CONVICTION' && conv !== 'HIGH CONVICTION') return false;
                if (convFilter === 'STANDARD' && conv === 'HIGH CONVICTION') return false;
                if (statusFilter !== 'ALL' && simState !== statusFilter) return false;
                if (mlFilter === '60' && (mlScore === null || mlScore === undefined || mlScore < 60)) return false;
                if (mlFilter === '50' && (mlScore === null || mlScore === undefined || mlScore < 50)) return false;
                if (mlFilter === 'LOW' && (mlScore === null || mlScore === undefined || mlScore >= 50)) return false;
                if (symFilter && !sym.toUpperCase().includes(symFilter)) return false;
                return true;
            }});

            if (dedup) {{
                commonFiltered.sort((a, b) => a[0].localeCompare(b[0]));
                const seen = new Set();
                const deduped = [];
                for (const r of commonFiltered) {{
                    const key = r[0].slice(0, 10) + '|' + r[1];
                    if (!seen.has(key)) {{
                        seen.add(key);
                        deduped.push(r);
                    }}
                }}
                commonFiltered = deduped;
            }}

            commonFiltered.sort((a, b) => {{
                if (sortBy === 'ml_desc') return (b[21] ?? -1) - (a[21] ?? -1);
                if (sortBy === 'time_asc') return a[0].localeCompare(b[0]);
                if (sortBy === 'ret_desc') return (b[8] ?? -999) - (a[8] ?? -999);
                if (sortBy === 'vr_desc') return (b[15] ?? -999) - (a[15] ?? -999);
                if (sortBy === 'mfe_desc') return (b[11] ?? -999) - (a[11] ?? -999);
                return b[0].localeCompare(a[0]);
            }});

            const tot = computeEdgeStats(commonFiltered);
            document.getElementById('edge-kpi-count').textContent = tot.total;
            document.getElementById('edge-kpi-syms').textContent = `${{tot.highConvCount}} High Conv | ${{tot.stdCount}} Std`;
            document.getElementById('edge-kpi-active').textContent = `${{tot.activeCount}} Active`;

            if (tot.winPct !== null) {{
                document.getElementById('edge-kpi-win').textContent = tot.winPct.toFixed(1) + '%';
                document.getElementById('edge-kpi-win-sub').textContent = `EOD: ${{tot.eodCount}} | Trail: ${{tot.trailCount}} | SL: ${{tot.slCount}}`;
                document.getElementById('edge-kpi-pf').textContent = tot.pf.toFixed(2);
                document.getElementById('edge-kpi-pf').style.color = tot.pf >= 1.5 ? '#10b981' : tot.pf >= 1.0 ? '#fbbf24' : '#ef4444';
                document.getElementById('edge-kpi-pf-sub').textContent = `+${{tot.grossWin.toFixed(1)}}% / -${{tot.grossLoss.toFixed(1)}}%`;
                document.getElementById('edge-kpi-net').textContent = (tot.netRet >= 0 ? '+' : '') + tot.netRet.toFixed(1) + '%';
                document.getElementById('edge-kpi-net').style.color = tot.netRet >= 0 ? '#10b981' : '#ef4444';
                document.getElementById('edge-kpi-avg').textContent = `Avg: ${{(tot.avgRet >= 0 ? '+' : '') + tot.avgRet.toFixed(3)}}% / trade`;
            }} else {{
                document.getElementById('edge-kpi-win').textContent = '—';
                document.getElementById('edge-kpi-win-sub').textContent = 'EOD: 0 | Trail: 0 | SL: 0';
                document.getElementById('edge-kpi-pf').textContent = '—';
                document.getElementById('edge-kpi-pf-sub').textContent = 'Gross Win / Gross Loss';
                document.getElementById('edge-kpi-net').textContent = '—';
                document.getElementById('edge-kpi-avg').textContent = 'Avg: — / trade';
            }}

            if (tot.avgMfe !== null && tot.avgMae !== null) {{
                document.getElementById('edge-kpi-mfemae').textContent = `MFE: +${{tot.avgMfe.toFixed(2)}}% | MAE: ${{tot.avgMae.toFixed(2)}}%`;
            }} else {{
                document.getElementById('edge-kpi-mfemae').textContent = 'MFE: — | MAE: —';
            }}

            const app = EDGE_APPROACHES[0];
            const pfBadge = tot.pf !== null ? `PF ${{tot.pf.toFixed(2)}}` : 'PF —';
            const pfColor = tot.pf === null ? '#9ca3af' : tot.pf >= 1.5 ? '#10b981' : tot.pf >= 1.0 ? '#fbbf24' : '#ef4444';
            const winBadge = tot.winPct !== null ? `Win ${{tot.winPct.toFixed(1)}}%` : 'Win —';
            const netBadge = tot.winPct !== null ? `${{tot.netRet >= 0 ? '+' : ''}}${{tot.netRet.toFixed(1)}}%` : '—';
            const netColor = tot.winPct === null ? '#9ca3af' : tot.netRet >= 0 ? '#10b981' : '#ef4444';
            const countCap = commonFiltered.length > 300 ? `Showing top 300 of ${{commonFiltered.length}}` : `${{commonFiltered.length}} trades`;

            container.innerHTML = `
                <div class="card" style="margin-bottom: 0; border-left: 4px solid ${{app.accent}};">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px;">
                        <div>
                            <h2 style="margin-bottom: 4px; font-size: 17px;">${{app.title}}</h2>
                            <div style="font-size: 12px; color: var(--text-muted);">${{app.rule}} &bull; <strong style="color:#cbd5e1;">${{countCap}}</strong> (${{tot.activeCount}} Active)</div>
                        </div>
                        <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; font-weight: bold;">
                            <span style="background: rgba(15, 23, 42, 0.8); border: 1px solid var(--border); padding: 4px 10px; border-radius: 6px; color: #fff;">${{winBadge}} (EOD ${{tot.eodCount}} / Trail ${{tot.trailCount}} / SL ${{tot.slCount}})</span>
                            <span style="background: ${{pfColor}}18; border: 1px solid ${{pfColor}}40; padding: 4px 10px; border-radius: 6px; color: ${{pfColor}};">${{pfBadge}}</span>
                            <span style="background: ${{netColor}}18; border: 1px solid ${{netColor}}40; padding: 4px 10px; border-radius: 6px; color: ${{netColor}};">Net: ${{netBadge}}</span>
                        </div>
                    </div>
                    <div class="table-wrap" style="max-height: 560px;">
                        <table>
                            <thead>
                                <tr>
                                    <th>Entry Time (Sig)</th>
                                    <th>Action &amp; Conviction</th>
                                    <th>Symbol</th>
                                    <th>Entry ₹</th>
                                    <th>ATR SL ₹</th>
                                    <th>Live / Exit ₹</th>
                                    <th>Status &amp; Time</th>
                                    <th>Net P&amp;L %</th>
                                    <th>Peak / DD</th>
                                    <th>ATR / Gap / 3d%</th>
                                    <th>Breadth %</th>
                                    <th>Vol Pace</th>
                                    <th>OI% / PCR</th>
                                    <th>ML Score &amp; Intel</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${{buildEdgeRowsHtml(commonFiltered)}}
                            </tbody>
                        </table>
                    </div>
                </div>`;
        }}

        function initEdgeScanner() {{
            const soundCb = document.getElementById('inp-edge-sound');
            if (soundCb && localStorage.getItem('edge_sound_enabled') === 'false') {{
                soundCb.checked = false;
            }}
            populateEdgeDates();
            renderEdgeScanner();
        }}

        // ── Morning Sniper Tab Logic (Bull + Bear Coiled Radars + 09:30 Call & Put Snipers) ──
        let sniperPayload = {{ radar_asof: '', radar: [], sniper: [], bear_radar: [], bear_sniper: [] }};
        let seenSniperTickets = new Set();
        let sniperPrimed = false;

        function parseSniperPayload() {{
            const el = document.getElementById('sniper-data-json');
            if (!el || !el.textContent.trim()) return sniperPayload;
            try {{
                sniperPayload = JSON.parse(el.textContent.trim());
            }} catch (e) {{
                console.error('Error parsing sniper payload JSON:', e);
                sniperPayload = {{ radar_asof: '', radar: [], sniper: [], bear_radar: [], bear_sniper: [] }};
            }}
            const sniperRows = [...(sniperPayload.sniper || []), ...(sniperPayload.bear_sniper || [])].sort((a, b) => (b[0] || '').localeCompare(a[0] || ''));
            const latestDate = sniperRows.length ? (sniperRows[0][0] || '').slice(0, 10) : '';
            const newShots = [];
            for (const r of sniperRows) {{
                const key = r[0] + '|' + r[1] + '|' + r[2];
                if (!seenSniperTickets.has(key)) {{
                    seenSniperTickets.add(key);
                    if (sniperPrimed && r[0].slice(0, 10) === latestDate) {{
                        newShots.push(r);
                    }}
                }}
            }}
            sniperPrimed = true;
            if (newShots.length > 0) {{
                const s = newShots[0];
                const soundCb = document.getElementById('inp-edge-sound');
                if (soundCb && soundCb.checked && typeof playAudioPattern === 'function') {{
                    playAudioPattern('tada');
                }}
                if (typeof showToast === 'function') {{
                    showToast(`🔭 09:30 SNIPER (${{s[3]}}): ${{s[1]}} @ ₹${{s[4] !== null ? s[4].toFixed(2) : ''}} (${{s[5]}})`, false);
                }}
            }}
            return sniperPayload;
        }}

        function populateSniperDates() {{
            const data = parseSniperPayload();
            const sel = document.getElementById('inp-sniper-date');
            if (!sel) return;
            const prevVal = sel.value || 'ALL';
            const allSnipers = [...(data.sniper || []), ...(data.bear_sniper || [])];
            const dates = Array.from(new Set(allSnipers.map(r => (r[0] || '').slice(0, 10)).filter(Boolean))).sort().reverse();
            sel.innerHTML = `<option value="ALL">All Dates (${{dates.length}} days)</option>`;
            dates.forEach((d, idx) => {{
                const opt = document.createElement('option');
                opt.value = d;
                opt.textContent = idx === 0 ? `${{d}} (Latest)` : d;
                sel.appendChild(opt);
            }});
            sel.value = (prevVal === 'ALL' || dates.includes(prevVal)) ? prevVal : 'ALL';
        }}

        function resetSniperFilters() {{
            const dirSel = document.getElementById('inp-sniper-dir');
            if (dirSel) dirSel.value = 'ALL';
            document.getElementById('inp-sniper-date').value = 'ALL';
            document.getElementById('inp-sniper-conv').value = 'ALL';
            document.getElementById('inp-sniper-status').value = 'ALL';
            document.getElementById('inp-sniper-sym').value = '';
            renderSniperTab();
        }}

        function renderSniperTab() {{
            if (!(sniperPayload.radar || []).length && !(sniperPayload.sniper || []).length && !(sniperPayload.bear_radar || []).length) parseSniperPayload();
            const asofEl = document.getElementById('sniper-radar-asof');
            if (asofEl) asofEl.textContent = sniperPayload.radar_asof || '—';

            const dirF = document.getElementById('inp-sniper-dir')?.value || 'ALL';

            // 1. Render Pre-Market Coiled Radar (Bull + Bear)
            const tierF = document.getElementById('inp-radar-tier')?.value || 'ALL';
            const minAtr = parseFloat(document.getElementById('inp-radar-min-atr')?.value) || 0;
            const symF = (document.getElementById('inp-radar-sym')?.value || '').trim().toUpperCase();

            const combinedRadar = [
                ...(dirF === 'PE' ? [] : (sniperPayload.radar || []).map(r => ({{ r, isBear: false }}))),
                ...(dirF === 'CE' ? [] : (sniperPayload.bear_radar || []).map(r => ({{ r, isBear: true }}))),
            ];

            const radarFiltered = combinedRadar.filter(({{ r }}) => {{
                if (tierF !== 'ALL' && r[2] !== tierF) return false;
                if ((r[9] || 0) < minAtr) return false;
                if (symF && !r[1].toUpperCase().includes(symF)) return false;
                return true;
            }});

            const badgeEl = document.getElementById('sniper-radar-count-badge');
            if (badgeEl) badgeEl.textContent = `${{radarFiltered.length}} Watch`;

            const rTbody = document.getElementById('sniper-radar-tbody');
            if (rTbody) {{
                if (radarFiltered.length === 0) {{
                    rTbody.innerHTML = '<tr><td colspan="12" style="text-align:center; padding:20px; color:var(--text-muted);">No Pre-Market Coiled candidates match filters.</td></tr>';
                }} else {{
                    const tierStyles = {{
                        'ABSORB': ['🔥 ABSORB', '#fbbf24', 'rgba(251,191,36,0.16)'],
                        'COIL': ['💎 COIL', '#38bdf8', 'rgba(56,189,248,0.16)'],
                        'READY': ['⚡ READY', '#a78bfa', 'rgba(167,139,250,0.16)'],
                        'DIST': ['🔻 DIST', '#f87171', 'rgba(239,68,68,0.18)'],
                        'COIL_BEAR': ['🧊 COIL BEAR', '#fb7185', 'rgba(251,113,133,0.16)'],
                        'READY_BEAR': ['🎯 READY BEAR', '#f97316', 'rgba(249,115,22,0.16)']
                    }};
                    rTbody.innerHTML = radarFiltered.map(({{ r, isBear }}) => {{
                        const [dt, sym, tier, closePx, trigPx, nearPct, cnt5, maxVr5, lastVr, atrPct, nr4, coil, ret3, oiPct, pcr] = r;
                        const [tLbl, tCol, tBg] = tierStyles[tier] || [tier, '#94a3b8', 'rgba(148,163,184,0.14)'];
                        const tBadge = `<span style="color:${{tCol}}; background:${{tBg}}; padding:2px 8px; border-radius:6px; font-size:11px; font-weight:700;">${{tLbl}}</span>`;
                        const trigStr = isBear
                            ? `<span style="font-weight:bold; color:#f87171;">&lt; ₹${{trigPx.toFixed(2)}}</span>`
                            : `<span style="font-weight:bold; color:#10b981;">&gt; ₹${{trigPx.toFixed(2)}}</span>`;
                        const r3Color = ret3 >= 0 ? '#10b981' : '#ef4444';
                        const oiStr = oiPct !== null && oiPct !== undefined ? `${{oiPct >= 0 ? '+' : ''}}${{oiPct.toFixed(1)}}%` : '—';
                        const pcrStr = pcr !== null && pcr !== undefined ? pcr.toFixed(2) : '—';
                        return `
                        <tr>
                            <td>${{tBadge}}</td>
                            <td style="font-weight:bold; color:#fff;">${{sym}}</td>
                            <td>₹${{closePx.toFixed(2)}}</td>
                            <td>${{trigStr}}</td>
                            <td style="font-weight:600; color:#60a5fa;">${{nearPct.toFixed(2)}}%</td>
                            <td style="font-weight:700; color:${{cnt5 > 0 ? '#fbbf24' : '#94a3b8'}};">${{cnt5}}d</td>
                            <td>${{maxVr5.toFixed(0)}}%</td>
                            <td style="color:${{lastVr <= 85 ? '#38bdf8' : '#cbd5e1'}};">${{lastVr.toFixed(0)}}%</td>
                            <td style="font-weight:600;">${{atrPct.toFixed(2)}}%</td>
                            <td style="font-weight:600; color:${{r3Color}};">${{ret3 >= 0 ? '+' : ''}}${{ret3.toFixed(2)}}%</td>
                            <td style="font-size:11px;">${{nr4 ? 'NR4 ' : ''}}${{coil ? 'COIL' : '—'}}</td>
                            <td style="font-size:11px;">${{oiStr}} / ${{pcrStr}}</td>
                        </tr>`;
                    }}).join('');
                }}
            }}

            // 2. Render 09:30 Sniper KPIs & Signals (Calls + Puts)
            const sDate = document.getElementById('inp-sniper-date')?.value || 'ALL';
            const sConv = document.getElementById('inp-sniper-conv')?.value || 'ALL';
            const sStat = document.getElementById('inp-sniper-status')?.value || 'ALL';
            const sSym = (document.getElementById('inp-sniper-sym')?.value || '').trim().toUpperCase();

            const allSniperTrades = [
                ...(dirF === 'PE' ? [] : (sniperPayload.sniper || [])),
                ...(dirF === 'CE' ? [] : (sniperPayload.bear_sniper || [])),
            ].sort((a, b) => (b[0] || '').localeCompare(a[0] || ''));

            const sFiltered = allSniperTrades.filter(r => {{
                if (sDate !== 'ALL' && (r[0] || '').slice(0, 10) !== sDate) return false;
                if (sConv !== 'ALL' && r[5] !== sConv) return false;
                if (sStat !== 'ALL' && r[9] !== sStat) return false;
                if (sSym && !r[1].toUpperCase().includes(sSym)) return false;
                return true;
            }});

            const st = computeEdgeStats(sFiltered);
            const ceCount = sFiltered.filter(r => r[3] === 'BUY CE').length;
            const peCount = sFiltered.filter(r => r[3] === 'BUY PE').length;

            document.getElementById('sniper-kpi-count').textContent = st.total;
            document.getElementById('sniper-kpi-sub').textContent = `${{ceCount}} CE | ${{peCount}} PE`;
            document.getElementById('sniper-kpi-active').textContent = `${{st.activeCount}} Active`;

            if (st.winPct !== null) {{
                document.getElementById('sniper-kpi-win').textContent = st.winPct.toFixed(1) + '%';
                document.getElementById('sniper-kpi-win-sub').textContent = `EOD: ${{st.eodCount}} | Trail: ${{st.trailCount}} | SL: ${{st.slCount}}`;
                document.getElementById('sniper-kpi-pf').textContent = st.pf.toFixed(2);
                document.getElementById('sniper-kpi-pf').style.color = st.pf >= 1.5 ? '#10b981' : '#fbbf24';
                document.getElementById('sniper-kpi-pf-sub').textContent = `+${{st.grossWin.toFixed(1)}}% / -${{st.grossLoss.toFixed(1)}}%`;
                document.getElementById('sniper-kpi-net').textContent = (st.netRet >= 0 ? '+' : '') + st.netRet.toFixed(1) + '%';
                document.getElementById('sniper-kpi-net').style.color = st.netRet >= 0 ? '#10b981' : '#ef4444';
                document.getElementById('sniper-kpi-avg').textContent = `Avg: ${{(st.avgRet >= 0 ? '+' : '') + st.avgRet.toFixed(2)}}% / trade`;
            }} else {{
                document.getElementById('sniper-kpi-win').textContent = '—';
                document.getElementById('sniper-kpi-pf').textContent = '—';
                document.getElementById('sniper-kpi-net').textContent = '—';
            }}
            document.getElementById('sniper-kpi-mfemae').textContent = (st.avgMfe !== null && st.avgMae !== null)
                ? `MFE: +${{st.avgMfe.toFixed(2)}}% | MAE: ${{st.avgMae.toFixed(2)}}%` : 'MFE: — | MAE: —';

            const sTbody = document.getElementById('sniper-trades-tbody');
            if (sTbody) sTbody.innerHTML = buildEdgeRowsHtml(sFiltered);
        }}

        function initSniperTab() {{
            populateSniperDates();
            renderSniperTab();
        }}

        // ── Today's Gold Summary Tab Logic (Calls + Puts) ──
        let goldSideFilter = localStorage.getItem('gold_side_filter') || 'ALL';

        function setGoldSideFilter(side) {{
            goldSideFilter = side || 'ALL';
            localStorage.setItem('gold_side_filter', goldSideFilter);
            document.querySelectorAll('.gold-side-btn').forEach(btn => {{
                const active = btn.getAttribute('data-side') === goldSideFilter;
                btn.style.background = active ? '#3b82f6' : '#0f172a';
                btn.style.borderColor = active ? '#3b82f6' : 'var(--border)';
                btn.style.color = active ? '#fff' : (btn.getAttribute('data-side') === 'CE' ? '#34d399' : btn.getAttribute('data-side') === 'PE' ? '#f87171' : '#cbd5e1');
            }});
            renderGoldTab();
        }}

        function parseGoldPayload() {{
            const el = document.getElementById('gold-data-json');
            if (!el || !el.textContent.trim()) return {{}};
            try {{
                return JSON.parse(el.textContent.trim());
            }} catch (e) {{
                console.error('Error parsing gold payload JSON:', e);
                return {{}};
            }}
        }}

        function renderGoldOnDeckRows(rows, isPut, mode) {{
            if (!rows || rows.length === 0) {{
                const emptyMsg = mode === 'PULLBACK'
                    ? (isPut
                        ? 'No low-risk VWAP bounce-rejection Put setups meet the strict Short-OI/45m- filter right now.'
                        : 'No low-risk VWAP pullback Call setups meet the strict OI/PCR filter right now.')
                    : (isPut ? 'No non-extended Put setups currently meet the Gold quality filters.' : 'No non-extended Call setups currently meet the Gold quality filters.');
                return `<tr><td colspan="8" style="text-align:center; padding:18px; color:var(--text-muted);">${{emptyMsg}}</td></tr>`;
            }}
            const tierLabels = {{
                'ABSORB': '🔥 ABSORB', 'COIL': '💎 COIL', 'READY': '⚡ READY',
                'DIST': '🔻 DIST', 'COIL_BEAR': '🧊 COIL', 'READY_BEAR': '🎯 READY', 'LIVE': '📡 LIVE'
            }};
            return rows.map(d => {{
                const scCol = d.score >= 85 ? (isPut ? '#f87171' : '#10b981') : d.score >= 70 ? '#60a5fa' : '#fbbf24';
                const chgTxt = d.day_chg !== null && d.day_chg !== undefined ? `<span style="color:${{d.day_chg >= 0 ? '#10b981' : '#ef4444'}}; font-weight:700;">${{d.day_chg >= 0 ? '+' : ''}}${{d.day_chg.toFixed(2)}}%</span>` : '—';
                const tierPill = tierLabels[d.tier] || '📡 LIVE';
                const trigTxt = isPut
                    ? (d.above_trig ? `<span style="color:#f87171; font-weight:700;">Below ₹${{d.trig.toFixed(1)}}</span>` : `<span style="color:#fbbf24; font-weight:700;">&lt; ₹${{d.trig.toFixed(1)}}</span>`)
                    : (d.above_trig ? `<span style="color:#10b981; font-weight:700;">Above ₹${{d.trig.toFixed(1)}}</span>` : `<span style="color:#fbbf24; font-weight:700;">&gt; ₹${{d.trig.toFixed(1)}}</span>`);
                const vpTxt = d.vol_pace !== null && d.vol_pace !== undefined ? `${{d.vol_pace.toFixed(0)}}%` : '—';
                const oiTxt = d.oi_pct !== null && d.oi_pct !== undefined ? `${{d.oi_pct >= 0 ? '+' : ''}}${{d.oi_pct.toFixed(1)}}%` : '—';
                const pcrTxt = d.pcr !== null && d.pcr !== undefined ? d.pcr.toFixed(2) : '—';
                const rsiTxt = d.rsi !== null && d.rsi !== undefined ? d.rsi.toFixed(0) : '—';
                const slSign = isPut ? '+' : '-';
                return `
                <tr>
                    <td><span style="color:${{scCol}}; background:${{scCol}}20; border:1px solid ${{scCol}}55; padding:3px 9px; border-radius:8px; font-weight:800; font-size:12px;">${{d.score}}</span></td>
                    <td><strong style="color:#fff;">${{d.sym}}</strong> <span style="font-size:10px; color:#cbd5e1; background:rgba(148,163,184,0.14); padding:2px 6px; border-radius:5px;">${{tierPill}}</span></td>
                    <td><strong>₹${{d.px.toFixed(2)}}</strong> (${{chgTxt}})</td>
                    <td>${{trigTxt}}</td>
                    <td style="color:#ef4444; font-weight:600;">${{slSign}}${{d.sl_pct}}%</td>
                    <td style="font-weight:700; color:${{(d.vol_pace || 0) >= 200 ? '#fbbf24' : '#10b981'}};">${{vpTxt}}</td>
                    <td style="font-size:11px; color:#cbd5e1;">${{oiTxt}} / ${{pcrTxt}} / R${{rsiTxt}}</td>
                    <td style="font-size:11px;"><div style="color:${{isPut ? '#fca5a5' : '#34d399'}}; font-weight:600;">${{d.why}}</div><div style="color:#fbbf24;">${{d.caution}}</div></td>
                </tr>`;
            }}).join('');
        }}

        let seenAlgo70Keys = new Set();
        let algo70Primed = false;
        let algo70EodFilter = localStorage.getItem('algo70EodFilter') || 'ALL';

        function setAlgo70EodFilter(mode) {{
            algo70EodFilter = mode || 'ALL';
            localStorage.setItem('algo70EodFilter', algo70EodFilter);
            renderGoldAlgo70();
        }}

        function renderGoldAlgo70() {{
            const wrap = document.getElementById('gold-algo70-wrap');
            const subEl = document.getElementById('gold-algo70-sub');
            const jsonEl = document.getElementById('algo70-data-json');
            if (!wrap || !jsonEl) return;
            let payload = {{ asof: '', scanned: 0, items: [] }};
            try {{
                if (jsonEl.textContent.trim()) payload = JSON.parse(jsonEl.textContent.trim());
            }} catch (e) {{
                console.error('Error parsing algo70 JSON:', e);
            }}
            const allItems = payload.items || [];
            const newHits = [];
            for (const x of allItems) {{
                if (x.action_mode === 'ACTIVE_TODAY') {{
                    const k = (x.today_dt || '') + '|' + x.symbol + '|' + x.archetype;
                    if (!seenAlgo70Keys.has(k)) {{
                        seenAlgo70Keys.add(k);
                        if (algo70Primed) newHits.push(x);
                    }}
                }}
            }}
            algo70Primed = true;
            if (newHits.length > 0) {{
                const h = newHits[0];
                const soundCb = document.getElementById('inp-edge-sound');
                if (soundCb && soundCb.checked && typeof playAudioPattern === 'function') {{
                    playAudioPattern('tada');
                }}
                if (typeof showToast === 'function') {{
                    showToast(`🧬 70%+ PROVEN BUY ${{h.direction}}: ${{h.symbol}} (${{h.archetype}}) @ ₹${{h.close}} | 60d WR ${{h.st60_pwr}}%`, false);
                }}
            }}

            const sideFiltered = allItems.filter(x => {{
                if (goldSideFilter === 'CE') return x.direction === 'CE';
                if (goldSideFilter === 'PE') return x.direction === 'PE';
                return true;
            }});
            const activeCnt = sideFiltered.filter(x => x.action_mode === 'ACTIVE_TODAY').length;
            const armedCnt = sideFiltered.filter(x => x.action_mode === 'ARMED_NEXT').length;
            const winCnt = sideFiltered.filter(x => x.eod_succeeded === true).length;
            const lossCnt = sideFiltered.filter(x => x.eod_succeeded === false).length;
            const pendCnt = sideFiltered.filter(x => x.eod_succeeded === null || x.eod_succeeded === undefined).length;
            const valCnt = winCnt + lossCnt;
            const wrTxt = valCnt > 0 ? `${{((winCnt / valCnt) * 100).toFixed(1)}}%` : '—';

            document.querySelectorAll('.algo70-eod-btn').forEach(btn => {{
                const m = btn.getAttribute('data-eod');
                const active = m === algo70EodFilter;
                btn.style.background = active ? '#a855f7' : '#0f172a';
                btn.style.borderColor = active ? '#a855f7' : 'var(--border)';
                btn.style.color = active ? '#fff' : (m === 'WIN' ? '#34d399' : m === 'LOSS' ? '#f87171' : '#cbd5e1');
                if (m === 'ALL') btn.textContent = `All (${{sideFiltered.length}})`;
                else if (m === 'WIN') btn.textContent = `✅ Succeeded (${{winCnt}})`;
                else if (m === 'LOSS') btn.textContent = `❌ Failed (${{lossCnt}})`;
                else if (m === 'PENDING') btn.textContent = `⏳ Live / Next (${{pendCnt}})`;
            }});

            const filtered = sideFiltered.filter(x => {{
                if (algo70EodFilter === 'WIN') return x.eod_succeeded === true;
                if (algo70EodFilter === 'LOSS') return x.eod_succeeded === false;
                if (algo70EodFilter === 'PENDING') return x.eod_succeeded === null || x.eod_succeeded === undefined;
                return true;
            }});

            if (subEl) {{
                const eodSummaryTxt = valCnt > 0
                    ? ` | EOD Validated: ${{winCnt}} ✅ / ${{lossCnt}} ❌ (${{wrTxt}} Win Rate)`
                    : '';
                subEl.textContent = `Scanned ${{payload.scanned || 0}} F&O Futures (As Of ${{payload.asof || '—'}}) | Showing ${{filtered.length}}/${{sideFiltered.length}} 70%+ Hits (${{activeCnt}} In Action Today, ${{armedCnt}} Armed Next Open)${{eodSummaryTxt}}`;
            }}
            if (filtered.length === 0) {{
                wrap.innerHTML = `<div style="padding: 16px; text-align: center; background: rgba(15,23,42,0.45); border: 1px dashed var(--border); border-radius: 8px; color: var(--text-muted); font-size: 13px;">No 70%+ proven ${{goldSideFilter === 'ALL' ? 'CE/PE' : goldSideFilter}} futures match this EOD/side filter right now. Check the full scanner for Watch &amp; 60%+ setups.</div>`;
                return;
            }}
            const rowsHtml = filtered.map(x => {{
                const isCe = x.direction === 'CE';
                const dirCol = isCe ? '#34d399' : '#f87171';
                const dirBg = isCe ? 'rgba(16,185,129,0.2)' : 'rgba(239,68,68,0.2)';
                const isAct = x.action_mode === 'ACTIVE_TODAY';
                const actBadge = isAct
                    ? `<span class="badge" style="background:rgba(239,68,68,0.25); color:#fca5a5; border:1px solid #f87171;">🔥 IN ACTION</span>`
                    : `<span class="badge" style="background:rgba(16,185,129,0.25); color:#34d399; border:1px solid #10b981;">🟢 ARMED NEXT</span>`;
                const proofTxt = x.is_3y
                    ? `<span class="badge" style="background:rgba(245,158,11,0.25); color:#fbbf24; border:1px solid #f59e0b;">★ 3Y ${{x.dos_pwr}}% (OOS ${{x.dos_oos_pf}})</span><br>`
                    : '';
                const bktHtml = x.bucket_short ? `<span class="badge" style="background:rgba(59,130,246,0.18); color:${{x.bucket_color || '#93c5fd'}}; border:1px solid ${{x.bucket_color || '#3b82f6'}}; font-size:10px;">${{x.bucket_short}}</span> ` : '';
                const actCall = x.action_call ? `<strong style="color:#34d399;">${{x.action_call}}</strong><br>` : '';
                const condVals = x.cond_vals ? `<span style="color:#fcd34d; font-size:10px;">[${{x.cond_vals}}]</span><br>` : '';
                const oiVol = (x.oi_tag || x.vol_tag) ? `<span style="color:#93c5fd; font-size:10px;">${{x.oi_tag || ''}} &bull; ${{x.vol_tag || ''}}</span>` : '';

                let eodBg = 'rgba(100,116,139,0.20)', eodCol = '#cbd5e1', eodBd = '#64748b';
                if (x.eod_succeeded === true) {{
                    eodBg = 'rgba(16,185,129,0.22)'; eodCol = '#34d399'; eodBd = '#10b981';
                }} else if (x.eod_succeeded === false) {{
                    eodBg = 'rgba(239,68,68,0.22)'; eodCol = '#fca5a5'; eodBd = '#ef4444';
                }}
                const eodLabel = x.eod_label || (isAct ? '⏳ Live' : '⏳ Next Open');
                const eodDetail = x.eod_detail || '';
                const priorTag = x.from_prior_armed ? `<br><span style="font-size:10px; color:#fbbf24;">From Prior Armed</span>` : '';

                return `
                <tr>
                    <td>${{actBadge}}<br><span style="font-size:10px; color:#9ca3af;">${{x.window}}</span>${{priorTag}}</td>
                    <td style="font-weight:800; color:#fff; font-size:13px;">${{x.symbol}}<br>${{bktHtml}}</td>
                    <td><span class="badge" style="background:${{dirBg}}; color:${{dirCol}}; border:1px solid ${{dirCol}};">BUY ${{x.direction}}</span><br><span style="font-size:10px; color:#cbd5e1;">${{x.conf_badge || ''}}</span></td>
                    <td>₹${{x.close !== null ? x.close.toFixed(2) : '—'}} <span style="font-size:10px; color:#9ca3af;">(ATR ${{x.atr_pct !== null ? x.atr_pct + '%' : '—'}})</span><br><span style="font-size:10px; color:#93c5fd;">${{x.today_pnl || ''}}</span></td>
                    <td style="font-size:11px; white-space:normal;">${{actCall}}<strong>${{x.archetype}}</strong><br><code>${{x.rule}}</code><br>${{condVals}}${{oiVol}}<br><span style="color:#93c5fd;">${{x.sl_tp}}</span></td>
                    <td style="font-size:12px;">${{proofTxt}}60d: <strong style="color:#34d399;">${{x.st60_wr}}% &rarr; ${{x.st60_pwr}}% Part+BE</strong><br><span style="font-size:10px; color:#9ca3af;">n=${{x.st60_n}} | PF=${{x.st60_pf}}</span></td>
                    <td style="font-size:11px; white-space:normal; min-width:155px;"><span class="badge" style="background:${{eodBg}}; color:${{eodCol}}; border:1px solid ${{eodBd}}; font-size:11px; font-weight:700;">${{eodLabel}}</span><br><span style="font-size:10px; color:#9ca3af;">${{eodDetail}}</span></td>
                </tr>`;
            }}).join('');
            wrap.innerHTML = `
                <div class="table-wrap" style="max-height: 360px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Status &amp; Window</th>
                                <th>Future &amp; Bucket</th>
                                <th>Skill Action</th>
                                <th>Price &amp; Live Move</th>
                                <th>Skill Conditions, OI/Vol &amp; SL/TP</th>
                                <th>Proven Success Rate</th>
                                <th>EOD Validation</th>
                            </tr>
                        </thead>
                        <tbody>${{rowsHtml}}</tbody>
                    </table>
                </div>`;
        }}

        function renderGoldTab() {{
            const g = parseGoldPayload();
            renderGoldAlgo70();
            const meta = parseEdgeMeta();
            const r = meta.regime_info || {{}};

            document.querySelectorAll('.gold-side-btn').forEach(btn => {{
                const active = btn.getAttribute('data-side') === goldSideFilter;
                btn.style.background = active ? '#3b82f6' : '#0f172a';
                btn.style.borderColor = active ? '#3b82f6' : 'var(--border)';
                btn.style.color = active ? '#fff' : (btn.getAttribute('data-side') === 'CE' ? '#34d399' : btn.getAttribute('data-side') === 'PE' ? '#f87171' : '#cbd5e1');
            }});

            const card = document.getElementById('gold-verdict-card');
            const hl = document.getElementById('gold-headline');
            const det = document.getElementById('gold-detail');
            const pills = document.getElementById('gold-regime-pills');

            const stanceColors = {{
                'ACT': '#10b981',
                'WATCH': '#3b82f6',
                'PUT_BIAS': '#ef4444',
                'MANAGE': '#06b6d4',
                'STANDBY': '#64748b',
                'WAIT': '#f59e0b',
                'PREMARKET': '#8b5cf6',
                'EOD_PREP': '#8b5cf6'
            }};
            const sc = stanceColors[g.stance_code] || '#f59e0b';
            if (card) card.style.borderLeftColor = sc;
            if (hl) hl.textContent = g.headline || "Today's Gold Summary";
            if (det) det.textContent = g.detail || '';

            const ceCard = document.getElementById('gold-ce-card');
            const peCard = document.getElementById('gold-pe-card');
            if (ceCard) ceCard.style.display = (goldSideFilter === 'PE') ? 'none' : 'block';
            if (peCard) peCard.style.display = (goldSideFilter === 'CE') ? 'none' : 'block';

            const odTitle = document.getElementById('gold-ondeck-title');
            const odSub = document.getElementById('gold-ondeck-sub');
            const putTitle = document.getElementById('gold-put-title');
            const putSub = document.getElementById('gold-put-sub');
            if (odTitle && odSub && putTitle && putSub) {{
                if (g.ondeck_mode === 'PULLBACK') {{
                    odTitle.textContent = '🟢 Call Setups (CE) — Strict Pullbacks to VWAP (Post-10:30)';
                    odSub.textContent = 'Quiet OI+ stocks resting within +1% of VWAP (RSI <= 70, Day Chg +0.2% to +1.8%).';
                    putTitle.textContent = '🔴 Put Setups (PE) — Strict Bounce Rejections at VWAP (Post-10:30)';
                    putSub.textContent = 'Weak Short-OI+ stocks rejecting at VWAP (45m-, RSI >= 30, Day Chg -0.2% to -1.8%).';
                }} else if (g.ondeck_mode === 'RADAR_PREP') {{
                    odTitle.textContent = '🟢 Call Radar (CE) — Coiled Triggers for Next Open';
                    odSub.textContent = 'Top ABSORB / COIL / READY setups staged for 09:30 bullish breakouts.';
                    putTitle.textContent = '🔴 Put Radar (PE) — Weak/Distribution Triggers for Next Open';
                    putSub.textContent = 'Top DIST / COIL_BEAR / READY_BEAR setups staged for 09:30 breakdowns.';
                }} else {{
                    odTitle.textContent = '🟢 Call Setups (CE) — Non-Extended Morning Leaders';
                    odSub.textContent = 'Excludes already-flown names (>+2% day or >+1.2% past trigger), extended 3d chasers, and low-PCR traps.';
                    putTitle.textContent = '🔴 Put Setups (PE) — Non-Extended Morning Breakdowns';
                    putSub.textContent = 'Excludes already-crashed names (<-2% day or <-1.2% past trigger), oversold 3d names, and high-PCR support.';
                }}
            }}

            if (pills) {{
                if (r.regime) {{
                    const rc = r.regime === 'TREND_BULL' ? '#10b981' : r.regime === 'BULL_SUPPORT' ? '#3b82f6' : r.regime === 'CHOPPY' ? '#f59e0b' : '#ef4444';
                    const brdSign = (r.breadth_chg || 0) >= 0 ? '+' : '';
                    pills.innerHTML = `
                        <span style="background:${{rc}}22; border:1px solid ${{rc}}66; color:${{rc}}; padding:4px 10px; border-radius:999px; font-weight:800;">${{r.regime}}</span>
                        <span style="background:rgba(15,23,42,0.8); border:1px solid var(--border); padding:4px 10px; border-radius:8px; color:#e2e8f0;">Breadth: <strong>${{r.breadth_pct}}%</strong> (${{brdSign}}${{r.breadth_chg}}%)</span>
                        <span style="background:rgba(15,23,42,0.8); border:1px solid var(--border); padding:4px 10px; border-radius:8px; color:#e2e8f0;">45m+: <strong>${{r.pos_h45}}%</strong></span>
                        <span style="color:var(--text-muted); font-size:11px;">As of ${{g.asof || (r.date + ' ' + r.hhmm)}}</span>
                    `;
                }} else {{
                    pills.innerHTML = '';
                }}
            }}

            // 1. Confirmed Gold Trades (filtered by CE/PE toggle)
            const confWrap = document.getElementById('gold-confirmed-container');
            const confirmed = (g.confirmed || []).filter(t => {{
                if (goldSideFilter === 'CE') return t[3] === 'BUY CE';
                if (goldSideFilter === 'PE') return t[3] === 'BUY PE';
                return true;
            }});
            if (confWrap) {{
                if (confirmed.length === 0) {{
                    confWrap.innerHTML = `<div style="padding: 18px; text-align: center; background: rgba(15,23,42,0.45); border: 1px dashed var(--border); border-radius: 8px; color: var(--text-muted); font-size: 13px;">No confirmed ${{goldSideFilter === 'ALL' ? 'CE/PE' : goldSideFilter}} Edge/Sniper trades match right now. Watch the <strong>On Deck</strong> candidates below.</div>`;
                }} else {{
                    confWrap.innerHTML = `
                        <div class="table-wrap" style="max-height: 320px;">
                            <table>
                                <thead>
                                    <tr>
                                        <th>Entry Time (Sig)</th>
                                        <th>Action &amp; Conviction</th>
                                        <th>Symbol</th>
                                        <th>Entry ₹</th>
                                        <th>ATR SL ₹</th>
                                        <th>Live / Exit ₹</th>
                                        <th>Status &amp; Time</th>
                                        <th>Net P&amp;L %</th>
                                        <th>Peak / DD</th>
                                        <th>ATR / Gap / 3d%</th>
                                        <th>Breadth %</th>
                                        <th>Vol Pace</th>
                                        <th>OI% / PCR</th>
                                        <th>ML Score &amp; Intel</th>
                                    </tr>
                                </thead>
                                <tbody>${{buildEdgeRowsHtml(confirmed)}}</tbody>
                            </table>
                        </div>`;
                }}
            }}

            // 2. Call & Put On Deck
            const odTbody = document.getElementById('gold-ondeck-tbody');
            if (odTbody) odTbody.innerHTML = renderGoldOnDeckRows(g.on_deck || [], false, g.ondeck_mode);

            const putTbody = document.getElementById('gold-put-ondeck-tbody');
            if (putTbody) putTbody.innerHTML = renderGoldOnDeckRows(g.put_on_deck || [], true, g.ondeck_mode);

            // 3. Avoid / Traps
            const avTbody = document.getElementById('gold-avoid-tbody');
            const avoid = g.avoid || [];
            if (avTbody) {{
                if (avoid.length === 0) {{
                    avTbody.innerHTML = '<tr><td colspan="4" style="text-align:center; padding:16px; color:var(--text-muted);">No major opening fades or trap setups flagged right now.</td></tr>';
                }} else {{
                    avTbody.innerHTML = avoid.map(a => {{
                        const chgTxt = a.day_chg !== null && a.day_chg !== undefined ? `${{a.day_chg >= 0 ? '+' : ''}}${{a.day_chg.toFixed(2)}}%` : '—';
                        const chgCol = (a.day_chg || 0) >= 0 ? '#10b981' : '#ef4444';
                        return `
                        <tr>
                            <td><span style="color:#fca5a5; background:rgba(239,68,68,0.18); border:1px solid rgba(239,68,68,0.4); padding:2px 8px; border-radius:6px; font-size:11px; font-weight:700;">🚫 ${{a.tag}}</span></td>
                            <td style="font-weight:bold; color:#fff;">${{a.sym}}</td>
                            <td>₹${{a.px !== null ? a.px.toFixed(2) : '—'}} (<span style="color:${{chgCol}}; font-weight:600;">${{chgTxt}}</span>)</td>
                            <td style="font-size:12px; color:#cbd5e1;">${{a.reason}}</td>
                        </tr>`;
                    }}).join('');
                }}
            }}
        }}

        loadConfig();
        fetchSystemConfigAndInit();
        setTimeout(() => {{
            restoreFilters();
            reapplySorting();
            renderFocusAlerts();
            applyBuildupFilters();
            initEdgeScanner();
            initSniperTab();
            renderGoldTab();
            if (typeof filterActionScanner === 'function') filterActionScanner();
            const savedTab = localStorage.getItem('activeTab') || 'gold';
            switchTab(savedTab);
        }}, 0);
    </script>
    <div id="raw-alerts-json" style="display:none;">{alerts_json_str}</div>
    <div id="edge-alerts-json" style="display:none;">{edge_alerts_json_str}</div>
    <div id="sniper-data-json" style="display:none;">{sniper_payload_json_str}</div>
    <div id="edge-meta-json" style="display:none;">{edge_meta_json_str}</div>
    <div id="gold-data-json" style="display:none;">{gold_payload_json_str}</div>
    <div id="algo70-data-json" style="display:none;">{algo70_json_str}</div>

    <div id="oc-chat-box" style="position:fixed;bottom:20px;right:20px;width:360px;background:#0f172a;border:1px solid #334155;border-radius:10px;box-shadow:0 10px 25px rgba(0,0,0,0.45);overflow:hidden;z-index:9999;font-size:13px;color:#e2e8f0;">
      <div onclick="var b=document.getElementById('oc-chat-body');b.style.display=b.style.display==='none'?'block':'none';" style="padding:10px 14px;background:#1e293b;font-weight:600;border-bottom:1px solid #334155;cursor:pointer;display:flex;justify-content:space-between;">
        <span>F&O Option Chain Assistant</span><span style="color:#94a3b8;">▾</span>
      </div>
      <div id="oc-chat-body">
        <div id="ocChatLog" style="height:220px;overflow-y:auto;padding:10px;">
          <div style="color:#94a3b8;">Ask me: <i>"Analyse RELIANCE option chain"</i> or <i>"Show top bullish stocks"</i></div>
        </div>
        <div style="display:flex;gap:6px;padding:8px;border-top:1px solid #334155;background:#0f172a;">
          <input id="ocChatInput" type="text" placeholder="Ask about any stock or NIFTY..." onkeydown="if(event.key==='Enter')sendOcChat()" style="flex:1;padding:6px 8px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;outline:none;">
          <button onclick="sendOcChat()" style="padding:6px 12px;border-radius:6px;border:none;background:#3b82f6;color:white;cursor:pointer;font-weight:600;">Ask</button>
        </div>
      </div>
    </div>
    <script>
      async function sendOcChat() {{
        const input = document.getElementById('ocChatInput');
        const text = input.value.trim();
        if (!text) return;
        input.value = '';
        const log = document.getElementById('ocChatLog');
        log.innerHTML += `<div style="margin:6px 0;color:#93c5fd;"><b>You:</b> ${{text}}</div>`;
        log.innerHTML += `<div id="ocChatLoading" style="margin:6px 0;color:#94a3b8;"><i>Checking live option chain...</i></div>`;
        log.scrollTop = log.scrollHeight;
        try {{
          const res = await fetch('http://127.0.0.1:8000/api/chat', {{
            method: 'POST',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{message: text}})
          }});
          const data = await res.json();
          document.getElementById('ocChatLoading')?.remove();
          const formatted = (data.reply || 'No response').replace(/\n/g, '<br>');
          log.innerHTML += `<div style="margin:6px 0;padding:8px;background:#1e293b;border-radius:6px;">${{formatted}}</div>`;
        }} catch (e) {{
          document.getElementById('ocChatLoading')?.remove();
          log.innerHTML += `<div style="margin:6px 0;color:#fca5a5;">Error contacting assistant on port 8000.</div>`;
        }}
        log.scrollTop = log.scrollHeight;
      }}
    </script>
</body>
</html>
"""
    with open(DASHBOARD_PATH, "w") as f_out:
        f_out.write(html)
    print(f"📊 Live alerts dashboard updated at {DASHBOARD_PATH} (DB Size: {size_str})")

if __name__ == "__main__":
    with open("/Users/sree/macd_momentum_tracker/watchlist.json", "r") as f:
        syms = json.load(f)
    analyze_all_symbols(syms)
