import argparse
import os
import time
from typing import List, Dict

from config import (
    DASHBOARD_PATH,
    DB_PATH,
    INDICES,
    POLL_INTERVAL_SECONDS,
    STRIKES_AROUND_ATM,
    WATCHLIST,
)
from nse_fetcher import NSEOptionChainFetcher
from analyzer import OptionChainAnalyzer
from dashboard import render_dashboard


def run_cycle(
    fetcher: NSEOptionChainFetcher,
    analyzer: OptionChainAnalyzer,
    include_indices: bool = True,
) -> List[Dict]:
    results: List[Dict] = []
    targets = [(sym, False) for sym in WATCHLIST]
    if include_indices:
        targets = [(idx, True) for idx in INDICES] + targets

    for symbol, is_index in targets:
        raw = fetcher.fetch_raw(symbol, is_index=is_index)
        if not raw:
            results.append({"symbol": symbol, "error": "Fetch failed (NSE rate limit/network)"})
            time.sleep(1.0)
            continue

        spot, expiry, rows = fetcher.parse_atm_window(raw, STRIKES_AROUND_ATM)
        if not rows:
            results.append({"symbol": symbol, "error": "No option chain rows"})
            continue

        analyzer.save_snapshot(symbol, expiry, spot, rows)
        analysis = analyzer.analyze(symbol, expiry, spot, rows)
        results.append(analysis)
        time.sleep(0.8)  # Polite delay between NSE requests

    base_dir = os.path.dirname(os.path.abspath(__file__))
    render_dashboard(results, os.path.join(base_dir, DASHBOARD_PATH), POLL_INTERVAL_SECONDS)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE Option Chain Tracker & Analyzer")
    parser.add_argument("--once", action="store_true", help="Run a single fetch/analysis cycle and exit")
    parser.add_argument("--no-indices", action="store_true", help="Skip NIFTY/BANKNIFTY")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_file = os.path.join(base_dir, DB_PATH)

    fetcher = NSEOptionChainFetcher()
    analyzer = OptionChainAnalyzer(db_file)

    while True:
        print(f"\n[{time.strftime('%H:%M:%S')}] Fetching NSE Option Chains...")
        results = run_cycle(fetcher, analyzer, include_indices=not args.no_indices)
        for r in results:
            if "error" in r:
                print(f"  {r['symbol']:<12} | ERROR: {r['error']}")
            else:
                print(
                    f"  {r['symbol']:<12} | Spot: {r['spot']:>8.2f} | PCR: {r['pcr']:>4.2f} "
                    f"| {r['bias']:<7} ({r['score']:>2}) | {r['reasons']}"
                )
        if args.once:
            break
        print(f"Sleeping {POLL_INTERVAL_SECONDS}s...")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
