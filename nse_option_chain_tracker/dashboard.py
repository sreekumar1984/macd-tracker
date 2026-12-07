from datetime import datetime
from typing import Dict, List


def render_dashboard(results: List[Dict], output_path: str, refresh_sec: int = 180) -> None:
    """Generate a clean auto-refreshing HTML dashboard from analysis results."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows_html = []
    for r in sorted(results, key=lambda x: x.get("score", 50), reverse=True):
        if "error" in r:
            rows_html.append(
                f"<tr><td><b>{r['symbol']}</b></td><td colspan='10'>{r['error']}</td></tr>"
            )
            continue

        bias = r["bias"]
        badge_cls = "bull" if bias == "BULLISH" else ("bear" if bias == "BEARISH" else "neut")
        rows_html.append(
            f"""
            <tr>
                <td><b>{r['symbol']}</b></td>
                <td>{r['expiry']}</td>
                <td>{r['spot']:,.2f}</td>
                <td>{r['atm_strike']:,.0f}</td>
                <td>{r['pcr']:.2f}</td>
                <td>{r['atm_iv']:.1f}%</td>
                <td>{r['put_wall']:,.0f}</td>
                <td>{r['call_wall']:,.0f}</td>
                <td>{r['net_pe_chg_oi']:+,}</td>
                <td>{r['net_ce_chg_oi']:+,}</td>
                <td><span class="badge {badge_cls}">{bias} ({r['score']})</span></td>
                <td>{r['reasons']}</td>
            </tr>
            """
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="{refresh_sec}">
<title>NSE Option Chain Tracker</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1 {{ margin-bottom: 4px; font-size: 22px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; }}
  th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
  tr:hover {{ background: #263349; }}
  .badge {{ padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 12px; }}
  .bull {{ background: #065f46; color: #6ee7b7; }}
  .bear {{ background: #7f1d1d; color: #fca5a5; }}
  .neut {{ background: #334155; color: #cbd5e1; }}
</style>
</head>
<body>
  <h1>NSE Option Chain Intraday Tracker</h1>
  <div class="meta">Last Updated: {now} | Auto-refresh: {refresh_sec}s</div>
  <table>
    <thead>
      <tr>
        <th>Symbol</th><th>Expiry</th><th>Spot</th><th>ATM</th><th>PCR</th>
        <th>ATM IV</th><th>Put Wall</th><th>Call Wall</th>
        <th>Net PE ΔOI</th><th>Net CE ΔOI</th><th>Signal</th><th>Drivers</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
