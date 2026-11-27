/**
 * Reusable Kite Historical Candle Extractor (via logged-in Chrome CDP on :9222).
 * Fetches chunked 5m, 15m, and 1D OHLCV (+ OI where available) into research/data/.
 */
const { chromium } = require('/opt/homebrew/lib/node_modules/@playwright/cli/node_modules/playwright-core');
const fs = require('fs');
const path = require('path');

const OUT_DIR = '/Users/sree/macd_momentum_tracker/research/data';
fs.mkdirSync(OUT_DIR, { recursive: true });

function dateChunks(startStr, endStr, stepDays) {
  const chunks = [];
  let cur = new Date(startStr + 'T00:00:00Z');
  const end = new Date(endStr + 'T00:00:00Z');
  while (cur <= end) {
    const nxt = new Date(cur.getTime() + stepDays * 86400000);
    const to = nxt > end ? end : nxt;
    chunks.push([cur.toISOString().slice(0, 10), to.toISOString().slice(0, 10)]);
    cur = new Date(to.getTime() + 86400000);
  }
  return chunks;
}

async function fetchSeries(page, authHdr, token, interval, startStr, endStr, stepDays, continuous = false) {
  const chunks = dateChunks(startStr, endStr, stepDays);
  return await page.evaluate(async ({ authHdr, token, interval, chunks, continuous }) => {
    const hdrs = authHdr ? { 'Authorization': authHdr } : {};
    const all = [];
    const seen = new Set();
    for (const [f, t] of chunks) {
      const url = `https://kite.zerodha.com/oms/instruments/historical/${token}/${interval}?user_id=TS4099&oi=1${continuous ? '&continuous=1' : ''}&from=${f}&to=${t}`;
      const r = await fetch(url, { headers: hdrs });
      if (!r.ok) continue;
      const j = await r.json();
      const cs = j?.data?.candles || [];
      for (const c of cs) {
        if (!seen.has(c[0])) {
          seen.add(c[0]);
          all.push(c);
        }
      }
      await new Promise(res => setTimeout(res, 120));
    }
    all.sort((a, b) => a[0].localeCompare(b[0]));
    return all;
  }, { authHdr, token, interval, chunks, continuous });
}

function saveCsv(filename, candles) {
  const p = path.join(OUT_DIR, filename);
  const lines = ['timestamp,open,high,low,close,volume,oi'];
  for (const c of candles) {
    lines.push(`${c[0]},${c[1]},${c[2]},${c[3]},${c[4]},${c[5] ?? 0},${c[6] ?? 0}`);
  }
  fs.writeFileSync(p, lines.join('\n'));
  console.log(`Saved ${filename}: ${candles.length} bars (${candles[0]?.[0] || ''} -> ${candles[candles.length - 1]?.[0] || ''})`);
}

(async () => {
  const b = await chromium.connectOverCDP('http://127.0.0.1:9222');
  const page = b.contexts()[0].pages()[0];
  let authHdr = '';
  page.on('request', req => {
    if (req.url().includes('/oms/instruments/historical/') && req.headers()['authorization']) {
      authHdr = req.headers()['authorization'];
    }
  });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(4000);

  // 1. PRESTIGE Spot (3 years of 15m, 2 years of 5m, 5 years of 1D)
  saveCsv('PRESTIGE_day.csv', await fetchSeries(page, authHdr, '5197313', 'day', '2022-01-01', '2026-11-27', 1000));
  saveCsv('PRESTIGE_15m.csv', await fetchSeries(page, authHdr, '5197313', '15minute', '2023-11-27', '2026-11-27', 120));
  saveCsv('PRESTIGE_5m.csv',  await fetchSeries(page, authHdr, '5197313', '5minute',  '2024-11-27', '2026-11-27', 55));

  // 2. PRESTIGE Continuous Futures Daily (with OI!) + Current Month FUT 15m
  saveCsv('PRESTIGE_FUT_day.csv', await fetchSeries(page, authHdr, '15127810', 'day', '2023-11-27', '2026-11-27', 400, true));
  saveCsv('PRESTIGE_CURFUT_15m.csv', await fetchSeries(page, authHdr, '15127810', '15minute', '2026-09-01', '2026-11-27', 90, false));

  // 3. NIFTY 50 & Realty Peers (3 years 15m + 1D)
  saveCsv('NIFTY50_day.csv', await fetchSeries(page, authHdr, '256265', 'day', '2022-01-01', '2026-11-27', 1000));
  saveCsv('NIFTY50_15m.csv', await fetchSeries(page, authHdr, '256265', '15minute', '2023-11-27', '2026-11-27', 120));
  saveCsv('LODHA_15m.csv',   await fetchSeries(page, authHdr, '824321', '15minute', '2023-11-27', '2026-11-27', 120));
  saveCsv('GODREJPROP_15m.csv', await fetchSeries(page, authHdr, '4576001', '15minute', '2023-11-27', '2026-11-27', 120));
  saveCsv('OBEROIRLTY_15m.csv', await fetchSeries(page, authHdr, '5181953', '15minute', '2023-11-27', '2026-11-27', 120));

  await b.close();
})();
