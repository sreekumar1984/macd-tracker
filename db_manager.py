import os
import sqlite3
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "db")
DB_PATH = os.path.join(DB_DIR, "macd_history.db")

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    
    # Create tables if not exists
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS macd_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            price REAL,
            day_change REAL,
            macd_line REAL,
            signal_line REAL,
            histogram REAL,
            rsi REAL,
            volume REAL,
            average_volume REAL,
            total_ce_oi REAL,
            total_pe_oi REAL,
            pcr REAL,
            futures_oi REAL,
            futures_oi_change_pct REAL,
            rsi_30 REAL,
            rsi_60 REAL,
            macd_day REAL,
            macd_signal_day REAL,
            macd_hist_day REAL,
            rsi_day REAL,
            macd_45 REAL,
            macd_signal_45 REAL,
            macd_hist_45 REAL
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts_triggered (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            price REAL NOT NULL,
            day_change REAL,
            alert_type TEXT NOT NULL,
            message TEXT NOT NULL,
            severity TEXT NOT NULL,
            macd_line REAL,
            signal_line REAL,
            histogram REAL,
            macd_change REAL,
            histogram_change REAL,
            rsi REAL,
            volume REAL,
            average_volume REAL,
            total_ce_oi REAL,
            total_pe_oi REAL,
            pcr REAL,
            futures_oi REAL,
            futures_oi_change_pct REAL,
            rsi_30 REAL,
            rsi_60 REAL,
            macd_day REAL,
            macd_signal_day REAL,
            macd_hist_day REAL,
            rsi_day REAL,
            macd_45 REAL,
            macd_signal_45 REAL,
            macd_hist_45 REAL
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alert_retrospectives (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            signal_price REAL NOT NULL,
            eod_price REAL,
            pct_change REAL,
            status TEXT NOT NULL, -- 'SUCCESS', 'FAILED', 'NEUTRAL'
            failure_reason TEXT,
            eval_timestamp TEXT NOT NULL,
            signal_rsi REAL,
            eod_rsi REAL,
            signal_vol_ratio REAL,
            eod_vol_ratio REAL,
            signal_pcr REAL,
            eod_pcr REAL,
            nifty_change REAL,
            signal_hist REAL,
            eod_hist REAL
        )
    """)

    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS edge_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_key TEXT NOT NULL UNIQUE,
            entry_ts TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            setup_code TEXT NOT NULL,
            conviction TEXT,
            entry_price REAL,
            sl_pct REAL,
            exit_price REAL,
            net_ret REAL,
            status TEXT,
            status_time TEXT,
            mfe REAL,
            mae REAL,
            atr_pct REAL,
            breadth_pct REAL,
            vol_pace REAL,
            oi_pct REAL,
            pcr REAL,
            gap_pct REAL,
            sig_hhmm TEXT,
            ret_3d REAL,
            near_h20 REAL,
            bar_pos REAL,
            h15 REAL,
            h45_slope REAL,
            radar_tier TEXT,
            regime TEXT,
            ml_score REAL,
            ml_reasons TEXT,
            updated_at TEXT NOT NULL
        )
    """)

    ensure_algo70_table(conn)

    # Run automatic database migrations
    cursor.execute("PRAGMA table_info(macd_records)")
    columns = [col[1] for col in cursor.fetchall()]
    if 'rsi' not in columns:
        print("  🗄️ Database Migration: Adding 'rsi' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN rsi REAL")
    if 'volume' not in columns:
        print("  🗄️ Database Migration: Adding 'volume' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN volume REAL")
    if 'average_volume' not in columns:
        print("  🗄️ Database Migration: Adding 'average_volume' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN average_volume REAL")
    if 'total_ce_oi' not in columns:
        print("  🗄️ Database Migration: Adding 'total_ce_oi' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN total_ce_oi REAL")
    if 'total_pe_oi' not in columns:
        print("  🗄️ Database Migration: Adding 'total_pe_oi' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN total_pe_oi REAL")
    if 'pcr' not in columns:
        print("  🗄️ Database Migration: Adding 'pcr' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN pcr REAL")
    if 'futures_oi' not in columns:
        print("  🗄️ Database Migration: Adding 'futures_oi' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN futures_oi REAL")
    if 'futures_oi_change_pct' not in columns:
        print("  🗄️ Database Migration: Adding 'futures_oi_change_pct' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN futures_oi_change_pct REAL")
    if 'day_change' not in columns:
        print("  🗄️ Database Migration: Adding 'day_change' column to 'macd_records'...")
        cursor.execute("ALTER TABLE macd_records ADD COLUMN day_change REAL")
        
    for new_col in ['rsi_30', 'rsi_60', 'macd_day', 'macd_signal_day', 'macd_hist_day', 'rsi_day', 'macd_45', 'macd_signal_45', 'macd_hist_45']:
        if new_col not in columns:
            print(f"  🗄️ Database Migration: Adding '{new_col}' column to 'macd_records'...")
            cursor.execute(f"ALTER TABLE macd_records ADD COLUMN {new_col} REAL")
        
    # Also migrate alerts_triggered
    cursor.execute("PRAGMA table_info(alerts_triggered)")
    alert_columns = [col[1] for col in cursor.fetchall()]
    if 'total_ce_oi' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'total_ce_oi' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN total_ce_oi REAL")
    if 'total_pe_oi' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'total_pe_oi' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN total_pe_oi REAL")
    if 'pcr' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'pcr' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN pcr REAL")
    if 'futures_oi' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'futures_oi' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN futures_oi REAL")
    if 'futures_oi_change_pct' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'futures_oi_change_pct' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN futures_oi_change_pct REAL")
    if 'day_change' not in alert_columns:
        print("  🗄️ Database Migration: Adding 'day_change' column to 'alerts_triggered'...")
        cursor.execute("ALTER TABLE alerts_triggered ADD COLUMN day_change REAL")
        
    for new_col in ['rsi_30', 'rsi_60', 'macd_day', 'macd_signal_day', 'macd_hist_day', 'rsi_day', 'macd_45', 'macd_signal_45', 'macd_hist_45']:
        if new_col not in alert_columns:
            print(f"  🗄️ Database Migration: Adding '{new_col}' column to 'alerts_triggered'...")
            cursor.execute(f"ALTER TABLE alerts_triggered ADD COLUMN {new_col} REAL")
            
    # Also migrate alert_retrospectives
    cursor.execute("PRAGMA table_info(alert_retrospectives)")
    retro_columns = [col[1] for col in cursor.fetchall()]
    new_retro_cols = {
        'signal_rsi': 'REAL',
        'eod_rsi': 'REAL',
        'signal_vol_ratio': 'REAL',
        'eod_vol_ratio': 'REAL',
        'signal_pcr': 'REAL',
        'eod_pcr': 'REAL',
        'nifty_change': 'REAL',
        'signal_hist': 'REAL',
        'eod_hist': 'REAL'
    }
    for col_name, col_type in new_retro_cols.items():
        if col_name not in retro_columns:
            print(f"  🗄️ Database Migration: Adding '{col_name}' column to 'alert_retrospectives'...")
            cursor.execute(f"ALTER TABLE alert_retrospectives ADD COLUMN {col_name} {col_type}")
    
    # Create indexes for fast querying
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_symbol_time ON macd_records (symbol, timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_time ON macd_records (timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_sym_time ON alerts_triggered (symbol, timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_retro_sym_time ON alert_retrospectives (symbol, alert_timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_edge_outcomes_date ON edge_outcomes (trade_date, setup_code)")
    
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")
 
def insert_records(records):
    """
    records is a list of tuples: (timestamp, symbol, price, day_change, macd_line, signal_line, histogram, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45)
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.executemany("""
        INSERT INTO macd_records (timestamp, symbol, price, day_change, macd_line, signal_line, histogram, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, records)
    
    conn.commit()
    conn.close()
 
def cleanup_old_records(days=30):
    threshold = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("DELETE FROM macd_records WHERE timestamp < ?", (threshold,))
    deleted_macd = cursor.rowcount
    
    cursor.execute("DELETE FROM alerts_triggered WHERE timestamp < ?", (threshold,))
    deleted_alerts = cursor.rowcount
    
    cursor.execute("DELETE FROM alert_retrospectives WHERE alert_timestamp < ?", (threshold,))
    deleted_retros = cursor.rowcount
    
    conn.commit()
    conn.close()
    
    total_deleted = deleted_macd + deleted_alerts + deleted_retros
    if total_deleted > 0:
        print(f"  🧹 Housekeeping: Cleaned up {deleted_macd} macd, {deleted_alerts} alerts, {deleted_retros} retros older than {days} days.")
    return total_deleted
 
def get_db_size_mb():
    if os.path.exists(DB_PATH):
        bytes_size = os.path.getsize(DB_PATH)
        return bytes_size / (1024 * 1024)
    return 0.0
 
def insert_alerts(alerts):
    """
    alerts is a list of tuples:
    (timestamp, symbol, price, day_change, alert_type, message, severity, macd_line, signal_line, histogram, macd_change, histogram_change, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45)
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO alerts_triggered (timestamp, symbol, price, day_change, alert_type, message, severity, macd_line, signal_line, histogram, macd_change, histogram_change, rsi, volume, average_volume, total_ce_oi, total_pe_oi, pcr, futures_oi, futures_oi_change_pct, rsi_30, rsi_60, macd_day, macd_signal_day, macd_hist_day, rsi_day, macd_45, macd_signal_45, macd_hist_45)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, alerts)
    conn.commit()
    conn.close()

def insert_retrospectives(retros):
    """
    retros is a list of tuples:
    (alert_timestamp, symbol, alert_type, signal_price, eod_price, pct_change, status, failure_reason, eval_timestamp,
     signal_rsi, eod_rsi, signal_vol_ratio, eod_vol_ratio, signal_pcr, eod_pcr, nifty_change, signal_hist, eod_hist)
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO alert_retrospectives (
            alert_timestamp, symbol, alert_type, signal_price, eod_price, pct_change, status, failure_reason, eval_timestamp,
            signal_rsi, eod_rsi, signal_vol_ratio, eod_vol_ratio, signal_pcr, eod_pcr, nifty_change, signal_hist, eod_hist
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, retros)
    conn.commit()
    conn.close()

def upsert_edge_outcomes(records, conn=None):
    """Idempotently persist Edge/Sniper ticket features, ML scores, and realized outcomes."""
    if not records:
        return
    owns_conn = conn is None
    if owns_conn:
        conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO edge_outcomes (
            ticket_key, entry_ts, trade_date, symbol, setup_code, conviction,
            entry_price, sl_pct, exit_price, net_ret, status, status_time,
            mfe, mae, atr_pct, breadth_pct, vol_pace, oi_pct, pcr, gap_pct,
            sig_hhmm, ret_3d, near_h20, bar_pos, h15, h45_slope, radar_tier,
            regime, ml_score, ml_reasons, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticket_key) DO UPDATE SET
            conviction = excluded.conviction,
            sl_pct = excluded.sl_pct,
            exit_price = excluded.exit_price,
            net_ret = excluded.net_ret,
            status = excluded.status,
            status_time = excluded.status_time,
            mfe = excluded.mfe,
            mae = excluded.mae,
            oi_pct = COALESCE(excluded.oi_pct, edge_outcomes.oi_pct),
            pcr = COALESCE(excluded.pcr, edge_outcomes.pcr),
            regime = excluded.regime,
            ml_score = excluded.ml_score,
            ml_reasons = excluded.ml_reasons,
            updated_at = excluded.updated_at
    """, records)
    conn.commit()
    if owns_conn:
        conn.close()


def ensure_algo70_table(conn):
    """Create the algo70_outcomes table and index if they do not exist yet."""
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS algo70_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pred_key TEXT NOT NULL UNIQUE,
            signal_date TEXT NOT NULL,
            trade_date TEXT,
            action_mode TEXT NOT NULL,
            symbol TEXT NOT NULL,
            archetype TEXT NOT NULL,
            direction TEXT NOT NULL,
            window TEXT NOT NULL,
            entry_bar INTEGER NOT NULL,
            sl_atr_mult REAL NOT NULL,
            tp_pct REAL,
            atr_pct REAL,
            entry_px REAL,
            sl_px REAL,
            p1_px REAL,
            tp_px REAL,
            exit_px REAL,
            net_ret REAL,
            raw_ret REAL,
            mfe_pct REAL,
            mae_pct REAL,
            eod_status TEXT NOT NULL,
            eod_succeeded INTEGER,
            eod_detail TEXT,
            st60_pwr REAL,
            dos_pwr REAL,
            updated_at TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_algo70_outcomes_date ON algo70_outcomes (trade_date, symbol)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_algo70_outcomes_sig ON algo70_outcomes (signal_date, action_mode)")


def upsert_algo70_outcomes(records, conn=None):
    """Idempotently persist 70%+ Institutional Futures predictions and EOD outcomes."""
    if not records:
        return
    owns_conn = conn is None
    if owns_conn:
        conn = sqlite3.connect(DB_PATH)
    ensure_algo70_table(conn)
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO algo70_outcomes (
            pred_key, signal_date, trade_date, action_mode, symbol, archetype,
            direction, window, entry_bar, sl_atr_mult, tp_pct, atr_pct,
            entry_px, sl_px, p1_px, tp_px, exit_px, net_ret, raw_ret,
            mfe_pct, mae_pct, eod_status, eod_succeeded, eod_detail,
            st60_pwr, dos_pwr, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pred_key) DO UPDATE SET
            trade_date = CASE
                WHEN excluded.trade_date IS NOT NULL AND excluded.trade_date != '' THEN excluded.trade_date
                ELSE algo70_outcomes.trade_date
            END,
            atr_pct = COALESCE(excluded.atr_pct, algo70_outcomes.atr_pct),
            entry_px = COALESCE(excluded.entry_px, algo70_outcomes.entry_px),
            sl_px = COALESCE(excluded.sl_px, algo70_outcomes.sl_px),
            p1_px = COALESCE(excluded.p1_px, algo70_outcomes.p1_px),
            tp_px = COALESCE(excluded.tp_px, algo70_outcomes.tp_px),
            exit_px = COALESCE(excluded.exit_px, algo70_outcomes.exit_px),
            net_ret = COALESCE(excluded.net_ret, algo70_outcomes.net_ret),
            raw_ret = COALESCE(excluded.raw_ret, algo70_outcomes.raw_ret),
            mfe_pct = COALESCE(excluded.mfe_pct, algo70_outcomes.mfe_pct),
            mae_pct = COALESCE(excluded.mae_pct, algo70_outcomes.mae_pct),
            eod_status = excluded.eod_status,
            eod_succeeded = excluded.eod_succeeded,
            eod_detail = excluded.eod_detail,
            st60_pwr = COALESCE(excluded.st60_pwr, algo70_outcomes.st60_pwr),
            dos_pwr = COALESCE(excluded.dos_pwr, algo70_outcomes.dos_pwr),
            updated_at = excluded.updated_at
    """, records)
    conn.commit()
    if owns_conn:
        conn.close()


def fetch_unresolved_armed_algo70(before_date: str, conn=None):
    """Fetch prior ARMED_NEXT predictions waiting for next-session EOD validation."""
    owns_conn = conn is None
    if owns_conn:
        conn = sqlite3.connect(DB_PATH)
    ensure_algo70_table(conn)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT pred_key, signal_date, trade_date, symbol, archetype, direction,
               window, entry_bar, sl_atr_mult, tp_pct, st60_pwr, dos_pwr
        FROM algo70_outcomes
        WHERE action_mode = 'ARMED_NEXT'
          AND signal_date < ?
          AND (eod_succeeded IS NULL OR trade_date = ?)
    """, (before_date, before_date))
    rows = cursor.fetchall()
    if owns_conn:
        conn.close()
    return rows


if __name__ == "__main__":
    init_db()
    print(f"Current DB Size: {get_db_size_mb():.3f} MB")
