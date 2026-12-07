import time
import requests
from typing import Dict, List, Optional, Tuple


class NSEOptionChainFetcher:
    """Fetches and filters NSE India option chain data for equities and indices."""

    BASE_URL = "https://www.nseindia.com"
    EQUITY_API = "https://www.nseindia.com/api/option-chain-equities?symbol={symbol}"
    INDEX_API = "https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }

    def __init__(self, timeout: int = 15):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self._cookies_initialized = False

    def _init_cookies(self) -> None:
        """Visit NSE homepage and option-chain page to obtain valid session cookies."""
        self.session.cookies.clear()
        self.session.get(self.BASE_URL, timeout=self.timeout)
        time.sleep(0.5)
        self.session.get(f"{self.BASE_URL}/option-chain", timeout=self.timeout)
        self._cookies_initialized = True

    def fetch_raw(self, symbol: str, is_index: bool = False, retries: int = 2) -> Optional[Dict]:
        """Fetch raw option chain JSON from NSE with automatic cookie refresh."""
        if not self._cookies_initialized:
            self._init_cookies()

        url = (self.INDEX_API if is_index else self.EQUITY_API).format(symbol=symbol.upper())

        for attempt in range(retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code in (401, 403):
                    self._init_cookies()
                    time.sleep(1.0)
                    continue
                resp.raise_for_status()
                data = resp.json()
                if "records" in data and "data" in data["records"]:
                    return data
            except (requests.RequestException, ValueError):
                if attempt < retries:
                    self._init_cookies()
                    time.sleep(1.5)
                else:
                    return None
        return None

    @staticmethod
    def parse_atm_window(
        raw_data: Dict, strikes_around_atm: int = 5
    ) -> Tuple[float, str, List[Dict]]:
        """
        Extract spot price, nearest expiry, and ATM +/- N strikes.

        Returns:
            (spot_price, nearest_expiry, list_of_strike_rows)
        """
        records = raw_data.get("records", {})
        spot_price = float(records.get("underlyingValue", 0.0))
        expiry_dates = records.get("expiryDates", [])
        if not expiry_dates or spot_price <= 0:
            return spot_price, "", []

        nearest_expiry = expiry_dates[0]
        rows = [
            r for r in records.get("data", []) if r.get("expiryDate") == nearest_expiry
        ]
        if not rows:
            return spot_price, nearest_expiry, []

        # Sort by strikePrice and find ATM index
        rows.sort(key=lambda r: float(r.get("strikePrice", 0)))
        strikes = [float(r["strikePrice"]) for r in rows]
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot_price))

        start = max(0, atm_idx - strikes_around_atm)
        end = min(len(rows), atm_idx + strikes_around_atm + 1)
        window = rows[start:end]

        parsed: List[Dict] = []
        for r in window:
            strike = float(r["strikePrice"])
            ce = r.get("CE") or {}
            pe = r.get("PE") or {}
            parsed.append(
                {
                    "strike": strike,
                    "is_atm": strike == strikes[atm_idx],
                    "ce_oi": int(ce.get("openInterest", 0) or 0),
                    "ce_chg_oi": int(ce.get("changeinOpenInterest", 0) or 0),
                    "ce_vol": int(ce.get("totalTradedVolume", 0) or 0),
                    "ce_iv": float(ce.get("impliedVolatility", 0.0) or 0.0),
                    "ce_ltp": float(ce.get("lastPrice", 0.0) or 0.0),
                    "pe_oi": int(pe.get("openInterest", 0) or 0),
                    "pe_chg_oi": int(pe.get("changeinOpenInterest", 0) or 0),
                    "pe_vol": int(pe.get("totalTradedVolume", 0) or 0),
                    "pe_iv": float(pe.get("impliedVolatility", 0.0) or 0.0),
                    "pe_ltp": float(pe.get("lastPrice", 0.0) or 0.0),
                }
            )

        return spot_price, nearest_expiry, parsed
