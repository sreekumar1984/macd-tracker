import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nse_option_chain_tracker"))
from analyzer import OptionChainAnalyzer
from nse_fetcher import NSEOptionChainFetcher

oc_fetcher = NSEOptionChainFetcher()
oc_analyzer = OptionChainAnalyzer(str(Path(__file__).resolve().parent / "option_chain_data.db"))

QUANTSAPP_URL = "https://web.quantsapp.com/synopsis/Option-OI?pg_id=options-oi"
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))

# In-memory store keyed by symbol
oi_tracker: dict[str, dict[str, Any]] = {}
last_updated: str | None = None
captured_api_url: str | None = None
recent_responses: list[dict[str, Any]] = []
browser_context: Any = None


def classify_signal(ce_oi_chg: float, pe_oi_chg: float, price_chg: float) -> str:
    """Determine Bullish vs Bearish from OI and price changes."""
    if pe_oi_chg > ce_oi_chg and price_chg >= 0:
        return "Bullish"
    if ce_oi_chg > pe_oi_chg and price_chg <= 0:
        return "Bearish"
    return "Bullish" if pe_oi_chg >= ce_oi_chg else "Bearish"


def update_tracker(raw_items: list[dict[str, Any]]) -> None:
    """Normalize Option OI rows and update frequency counts."""
    global last_updated
    now_str = datetime.now().strftime("%H:%M:%S")
    for item in raw_items:
        sym = str(
            item.get("symbol")
            or item.get("scrip")
            or item.get("instrument")
            or "UNKNOWN"
        )
        if sym == "UNKNOWN":
            continue
        ce_chg = float(item.get("ce_oi_chg", item.get("call_oi_change", 0)) or 0)
        pe_chg = float(item.get("pe_oi_chg", item.get("put_oi_change", 0)) or 0)
        price_chg = float(item.get("price_chg", item.get("ltp_change_pct", 0)) or 0)

        entry = oi_tracker.get(sym, {"symbol": sym, "frequency": 0})
        entry["frequency"] += 1
        entry["ce_oi_chg"] = ce_chg
        entry["pe_oi_chg"] = pe_chg
        entry["price_chg"] = price_chg
        entry["signal"] = classify_signal(ce_chg, pe_chg, price_chg)
        entry["last_seen"] = now_str
        oi_tracker[sym] = entry
    last_updated = now_str


async def browser_poller() -> None:
    """Open Quantsapp in a persistent visible browser for login, then poll every 60s."""
    global captured_api_url, browser_context
    profile_dir = str(Path(__file__).parent / ".browser_profile")
    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            profile_dir, headless=False
        )
        browser_context = context
        page = context.pages[0] if context.pages else await context.new_page()

        async def handle_response(response):
            global captured_api_url
            if response.request.resource_type not in ("xhr", "fetch"):
                return
            if response.status != 200:
                return
            try:
                data = await response.json()
                sample_keys = (
                    list(data[0].keys())[:10]
                    if isinstance(data, list) and data and isinstance(data[0], dict)
                    else list(data.keys())[:10]
                    if isinstance(data, dict)
                    else []
                )
                recent_responses.append({"url": response.url, "keys": sample_keys})
                if len(recent_responses) > 15:
                    recent_responses.pop(0)

                items = data if isinstance(data, list) else data.get("data", [])
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    keys = {k.lower() for k in items[0].keys()}
                    if keys & {"symbol", "scrip", "ce_oi_chg", "pe_oi_chg", "call_oi_change", "put_oi_change"}:
                        captured_api_url = response.url
                        update_tracker(items)
                        print(f"[Quantsapp] Captured {len(items)} rows from {captured_api_url}")
            except Exception:
                pass

        page.on("response", handle_response)

        def handle_ws(ws):
            def on_frame(payload):
                if not isinstance(payload, str):
                    return
                try:
                    import json
                    data = json.loads(payload)
                    if isinstance(data, dict) and data.get("screen") == "oi":
                        bullish_cats = {"Long Call", "Short Put", "Short-Covering Call", "Long-Unwinding Put"}
                        bearish_cats = {"Long Put", "Short Call", "Long-Unwinding Call", "Short-Covering Put"}
                        now_str = datetime.now().strftime("%H:%M:%S")
                        global last_updated
                        snapshot: dict[str, dict[str, Any]] = {}
                        count = 0
                        for cat in bullish_cats | bearish_cats:
                            cat_data = data.get(cat)
                            if not isinstance(cat_data, dict):
                                continue
                            symbols = cat_data.get("symbol") or []
                            sig = "Bullish" if cat in bullish_cats else "Bearish"
                            for sym in symbols:
                                sym_str = str(sym)
                                entry = snapshot.get(sym_str, {"symbol": sym_str, "frequency": 0, "bullish_count": 0, "bearish_count": 0, "ce_oi_chg": 0, "pe_oi_chg": 0, "price_chg": 0})
                                entry["frequency"] += 1
                                if sig == "Bullish":
                                    entry["bullish_count"] += 1
                                else:
                                    entry["bearish_count"] += 1
                                b_cnt = entry["bullish_count"]
                                br_cnt = entry["bearish_count"]
                                if b_cnt > 0 and br_cnt == 0:
                                    entry["signal"] = "Bullish"
                                elif br_cnt > 0 and b_cnt == 0:
                                    entry["signal"] = "Bearish"
                                else:
                                    entry["signal"] = f"{b_cnt} Bullish / {br_cnt} Bearish"
                                entry["last_seen"] = now_str
                                snapshot[sym_str] = entry
                                count += 1
                        if count:
                            oi_tracker.clear()
                            oi_tracker.update(snapshot)
                            last_updated = now_str
                            print(f"[Quantsapp WS] Captured {count} OI entries ({len(snapshot)} unique symbols)")
                except Exception as exc:
                    print(f"[Quantsapp WS Error] {exc}")
            ws.on("framereceived", on_frame)

        page.on("websocket", handle_ws)
        print(f"[Browser] Opening {QUANTSAPP_URL} — please log in if prompted.")
        await page.goto(QUANTSAPP_URL, wait_until="domcontentloaded")

        try:
            while True:
                await asyncio.sleep(5 if not oi_tracker else POLL_INTERVAL_SECONDS)
                try:
                    if "Option-OI" not in page.url and "login" not in page.url.lower():
                        await page.goto(QUANTSAPP_URL, wait_until="domcontentloaded")
                    elif oi_tracker:
                        await page.reload(wait_until="domcontentloaded")

                    # DOM fallback if XHR/WS didn't populate yet
                    if not oi_tracker:
                        dom_rows = await page.evaluate("""() => {
                            const rows = [];
                            document.querySelectorAll('table tbody tr').forEach(tr => {
                                const cells = Array.from(tr.querySelectorAll('td')).map(td => td.innerText.trim());
                                if (cells.length >= 3 && cells[0]) {
                                    rows.push({
                                        symbol: cells[0],
                                        ce_oi_chg: parseFloat((cells[1] || '0').replace(/[^0-9.-]/g, '')) || 0,
                                        pe_oi_chg: parseFloat((cells[2] || '0').replace(/[^0-9.-]/g, '')) || 0,
                                        price_chg: parseFloat((cells[3] || '0').replace(/[^0-9.-]/g, '')) || 0
                                    });
                                }
                            });
                            return rows;
                        }""")
                        if dom_rows:
                            update_tracker(dom_rows)
                            print(f"[Quantsapp DOM] Captured {len(dom_rows)} rows")
                except Exception as exc:
                    print(f"[Browser Reload Error] {exc}")
        finally:
            await context.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(browser_poller())
    yield
    task.cancel()


app = FastAPI(title="Options OI Tracker", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_ui():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/options-oi")
async def get_options_oi():
    sorted_rows = sorted(
        oi_tracker.values(),
        key=lambda x: x["frequency"],
        reverse=True,
    )
    return {
        "demo_mode": False,
        "captured_api_url": captured_api_url,
        "last_updated": last_updated,
        "poll_interval": POLL_INTERVAL_SECONDS,
        "data": sorted_rows,
    }


@app.get("/api/debug-responses")
async def get_debug_responses():
    return {"recent_responses": recent_responses}


async def fetch_quantsapp_option_chain(symbol: str, expiry: str | None = None) -> dict[str, Any]:
    """Dynamically fetch option chain data from Quantsapp using the active Playwright context."""
    if browser_context is None:
        return {"symbol": symbol, "error": "Playwright browser context not initialized yet"}

    url = f"https://web.quantsapp.com/option-chain/{symbol}?symbol={symbol}"
    if expiry:
        url += f"&expiry={expiry}"

    captured: list[dict[str, Any]] = []
    ws_frames: list[Any] = []
    page = await browser_context.new_page()

    def on_websocket(ws):
        def on_frame(payload):
            try:
                import json
                text = payload if isinstance(payload, str) else payload.decode("utf-8", errors="ignore")
                if text.startswith("{") or text.startswith("["):
                    parsed = json.loads(text)
                    ws_frames.append(parsed)
            except Exception:
                pass
        ws.on("framereceived", on_frame)

    async def on_response(response):
        if response.request.resource_type not in ("xhr", "fetch") or response.status != 200:
            return
        try:
            data = await response.json()
            if isinstance(data, (dict, list)) and ("option" in response.url.lower() or "chain" in response.url.lower()):
                captured.append({"url": response.url, "data": data})
        except Exception:
            pass

    page.on("websocket", on_websocket)
    page.on("response", on_response)
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        await asyncio.sleep(4)
        if ws_frames:
            return {"symbol": symbol, "expiry": expiry, "source": "quantsapp_ws", "frames_count": len(ws_frames), "data": ws_frames[-1]}
        if captured:
            return {"symbol": symbol, "expiry": expiry, "source": "quantsapp", "api_url": captured[-1]["url"], "data": captured[-1]["data"]}

        # Fallback: extract visible table rows from DOM
        rows = await page.evaluate(
            """() => {
                const trs = Array.from(document.querySelectorAll('table tr'));
                return trs.slice(0, 40).map(tr => Array.from(tr.querySelectorAll('th,td')).map(td => td.innerText.trim()));
            }"""
        )
        return {"symbol": symbol, "expiry": expiry, "source": "quantsapp_dom", "rows": rows}
    except Exception as exc:
        return {"symbol": symbol, "error": f"Quantsapp fetch failed: {exc}"}
    finally:
        await page.close()


class ChatRequest(BaseModel):
    message: str


def _extract_symbol(text: str) -> str | None:
    """Extract a stock or index symbol from user text."""
    upper = text.upper()
    known = set(oi_tracker.keys()) | {
        "NIFTY", "BANKNIFTY", "FINNIFTY", "RELIANCE", "HDFCBANK",
        "ICICIBANK", "INFY", "TCS", "SBIN", "TATAMOTORS", "AXISBANK",
        "KOTAKBANK", "LT", "ITC", "BHARTIARTL", "BAJFINANCE", "MARUTI",
    }
    for sym in sorted(known, key=len, reverse=True):
        if sym in upper:
            return sym
    return None


async def _ask_gemini(user_message: str, market_context: dict[str, Any]) -> str | None:
    """Call Google Gemini API with live F&O market context."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    prompt = (
        "You are an expert Indian F&O (NSE) quantitative analyst. "
        "Analyze the user's question using ONLY the live market data provided below. "
        "Be concise, highlight key OI/price/PCR/option-chain signals, and state if data is incomplete.\n\n"
        f"Live Market Context:\n{json.dumps(market_context, default=str)[:12000]}\n\n"
        f"User Question: {user_message}"
    )
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as exc:
        return f"(Gemini error: {exc})"


async def _ask_ollama(user_message: str, market_context: dict[str, Any]) -> str | None:
    """Call local Ollama if running (zero API key required)."""
    prompt = (
        "You are an expert Indian F&O (NSE) quantitative analyst. "
        "Analyze the user's question using ONLY the live market data provided below. "
        "Be concise and highlight key OI/price/option-chain signals.\n\n"
        f"Live Market Context:\n{json.dumps(market_context, default=str)[:8000]}\n\n"
        f"User Question: {user_message}"
    )
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            tags = await client.get("http://127.0.0.1:11434/api/tags")
            if tags.status_code != 200:
                return None
            models = tags.json().get("models", [])
            if not models:
                return None
            model_name = models[0]["name"]
            resp = await client.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": model_name, "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            return resp.json().get("response")
    except Exception:
        return None


@app.post("/api/chat")
async def chat_assistant(req: ChatRequest):
    """Intelligent F&O chatbot that fetches live option chain & OI data and uses Google Gemini."""
    msg = req.message.strip()
    lower = msg.lower()
    sym = _extract_symbol(msg)

    context: dict[str, Any] = {
        "top_oi_tracker": sorted(oi_tracker.values(), key=lambda x: x["frequency"], reverse=True)[:10]
    }
    oc = None
    if sym:
        oc = await fetch_quantsapp_option_chain(sym)
        context["requested_symbol"] = sym
        context["oi_tracker_entry"] = oi_tracker.get(sym)
        context["option_chain"] = oc

    gemini_reply = await _ask_gemini(msg, context)
    if gemini_reply:
        return {"reply": gemini_reply, "symbol": sym, "powered_by": "gemini-2.5-flash"}

    ollama_reply = await _ask_ollama(msg, context)
    if ollama_reply:
        return {"reply": ollama_reply, "symbol": sym, "powered_by": "ollama-local"}

    if sym:
        oi_info = oi_tracker.get(sym)
        lines = [f"### {sym} Live Analysis"]
        if oi_info:
            lines.append(
                f"- **Quantsapp OI Tracker:** {oi_info['signal']} | "
                f"CE ΔOI: {oi_info['ce_oi_chg']:+,} | PE ΔOI: {oi_info['pe_oi_chg']:+,} | "
                f"Price Δ: {oi_info['price_chg']:+.2f}% (Seen {oi_info['frequency']}x)"
            )
        if oc and "error" in oc:
            lines.append(f"- **Option Chain:** {oc['error']}")
        elif oc:
            lines.append(
                f"- **Option Chain Source:** `{oc.get('source')}` "
                f"(Captured {oc.get('frames_count', len(oc.get('rows', [])))} frames)"
            )
        lines.append("\n*Tip: Set `GEMINI_API_KEY` to enable full Google AI reasoning.*")
        return {"reply": "\n".join(lines), "symbol": sym, "raw": oc}

    if "bullish" in lower or "bearish" in lower or "top" in lower or "market" in lower:
        rows = sorted(oi_tracker.values(), key=lambda x: x["frequency"], reverse=True)
        if "bullish" in lower:
            rows = [r for r in rows if r["signal"] == "Bullish"]
        elif "bearish" in lower:
            rows = [r for r in rows if r["signal"] == "Bearish"]
        top = rows[:8]
        if not top:
            return {"reply": "No matching symbols in the OI tracker yet. Wait a moment for Quantsapp data."}
        lines = ["### Top Tracked Symbols"]
        for r in top:
            lines.append(
                f"- **{r['symbol']}** ({r['signal']}) — Freq: {r['frequency']}x | "
                f"CE ΔOI: {r['ce_oi_chg']:+,} | PE ΔOI: {r['pe_oi_chg']:+,} | Price: {r['price_chg']:+.2f}%"
            )
        return {"reply": "\n".join(lines)}

    return {
        "reply": (
            "Ask me to analyse any F&O stock or index! For example:\n"
            "- *Analyse the option chain of RELIANCE*\n"
            "- *What's happening in NIFTY?*\n"
            "- *Show me top bullish stocks*"
        )
    }


@app.get("/api/option-chain/{symbol}")
async def get_symbol_option_chain(
    symbol: str,
    expiry: str | None = None,
    source: str = "quantsapp",
    is_index: bool = False,
):
    """Fetch option chain dynamically from Quantsapp (Playwright) or NSE."""
    sym = symbol.upper()
    if source == "quantsapp":
        return await fetch_quantsapp_option_chain(sym, expiry=expiry)

    raw = oc_fetcher.fetch_raw(sym, is_index=is_index)
    if not raw:
        return {"symbol": sym, "error": "Fetch failed (NSE rate limit/network)"}
    spot, nearest_exp, rows = oc_fetcher.parse_atm_window(raw, strikes_around_atm=5)
    if not rows:
        return {"symbol": sym, "error": "No option chain rows"}
    oc_analyzer.save_snapshot(sym, nearest_exp, spot, rows)
    return oc_analyzer.analyze(sym, nearest_exp, spot, rows)
