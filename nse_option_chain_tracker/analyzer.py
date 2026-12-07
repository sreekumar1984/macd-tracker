import sqlite3
from datetime import datetime
from typing import Dict, List, Optional


class OptionChainAnalyzer:
    """Stores option chain snapshots in SQLite and computes intraday OI signals."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    spot REAL NOT NULL,
                    strike REAL NOT NULL,
                    is_atm INTEGER NOT NULL,
                    ce_oi INTEGER NOT NULL,
                    ce_chg_oi INTEGER NOT NULL,
                    ce_vol INTEGER NOT NULL,
                    ce_iv REAL NOT NULL,
                    ce_ltp REAL NOT NULL,
                    pe_oi INTEGER NOT NULL,
                    pe_chg_oi INTEGER NOT NULL,
                    pe_vol INTEGER NOT NULL,
                    pe_iv REAL NOT NULL,
                    pe_ltp REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sym_ts ON snapshots (symbol, ts)"
            )

    def save_snapshot(
        self, symbol: str, expiry: str, spot: float, rows: List[Dict], ts: Optional[str] = None
    ) -> str:
        """Persist a parsed ATM-window snapshot and return its timestamp."""
        timestamp = ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        records = [
            (
                timestamp,
                symbol,
                expiry,
                spot,
                r["strike"],
                1 if r["is_atm"] else 0,
                r["ce_oi"],
                r["ce_chg_oi"],
                r["ce_vol"],
                r["ce_iv"],
                r["ce_ltp"],
                r["pe_oi"],
                r["pe_chg_oi"],
                r["pe_vol"],
                r["pe_iv"],
                r["pe_ltp"],
            )
            for r in rows
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO snapshots (
                    ts, symbol, expiry, spot, strike, is_atm,
                    ce_oi, ce_chg_oi, ce_vol, ce_iv, ce_ltp,
                    pe_oi, pe_chg_oi, pe_vol, pe_iv, pe_ltp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return timestamp

    def analyze(self, symbol: str, expiry: str, spot: float, rows: List[Dict]) -> Dict:
        """Compute PCR, OI walls, net ΔOI, IV, and directional signal."""
        if not rows:
            return {"symbol": symbol, "error": "No option chain rows"}

        total_ce_oi = sum(r["ce_oi"] for r in rows)
        total_pe_oi = sum(r["pe_oi"] for r in rows)
        net_ce_chg = sum(r["ce_chg_oi"] for r in rows)
        net_pe_chg = sum(r["pe_chg_oi"] for r in rows)

        pcr = round(total_pe_oi / total_ce_oi, 2) if total_ce_oi > 0 else 0.0

        call_wall = max(rows, key=lambda r: r["ce_oi"])["strike"]
        put_wall = max(rows, key=lambda r: r["pe_oi"])["strike"]

        atm_row = next((r for r in rows if r["is_atm"]), rows[len(rows) // 2])
        atm_iv = round((atm_row["ce_iv"] + atm_row["pe_iv"]) / 2, 2)

        # Score & signal logic
        score = 50
        reasons: List[str] = []

        if net_pe_chg > 0 and net_ce_chg < 0:
            score += 25
            reasons.append("Put Writing + Call Unwinding")
        elif net_pe_chg > net_ce_chg and net_pe_chg > 0:
            score += 15
            reasons.append("Strong Put Writing")
        elif net_ce_chg > 0 and net_pe_chg < 0:
            score -= 25
            reasons.append("Call Writing + Put Unwinding")
        elif net_ce_chg > net_pe_chg and net_ce_chg > 0:
            score -= 15
            reasons.append("Strong Call Writing")

        if pcr >= 1.2:
            score += 10
            reasons.append(f"Bullish PCR ({pcr})")
        elif pcr <= 0.75:
            score -= 10
            reasons.append(f"Bearish PCR ({pcr})")

        if spot >= call_wall:
            score += 10
            reasons.append(f"Spot above Call Wall ({call_wall})")
        elif spot <= put_wall:
            score -= 10
            reasons.append(f"Spot below Put Wall ({put_wall})")

        score = max(0, min(100, score))

        if score >= 70:
            bias = "BULLISH"
        elif score <= 30:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        return {
            "symbol": symbol,
            "expiry": expiry,
            "spot": spot,
            "atm_strike": atm_row["strike"],
            "atm_iv": atm_iv,
            "pcr": pcr,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "net_ce_chg_oi": net_ce_chg,
            "net_pe_chg_oi": net_pe_chg,
            "score": score,
            "bias": bias,
            "reasons": ", ".join(reasons) if reasons else "Balanced OI",
        }
