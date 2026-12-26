import os
import time
import threading
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import xml.etree.ElementTree as ET
from urllib.parse import quote
from datetime import datetime
import pytz
from flask import Flask, jsonify, request

app = Flask(__name__)
application = app


# ==========================================================
# 1. CONFIGURATION (Render Environment Variables లో సెట్ చేయండి)
# ==========================================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "YOUR_BOT_TOKEN_HERE")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID_HERE")

CAPITAL = float(os.environ.get("CAPITAL", "50000"))       # మీ క్యాపిటల్ (₹)
RISK_PCT = float(os.environ.get("RISK_PCT", "1.0"))         # ఒక ట్రేడ్‌కి రిస్క్ %
SCAN_INTERVAL_SEC = 300                                     # ప్రతి 5 నిమిషాలకు స్కాన్

IST = pytz.timezone("Asia/Kolkata")

# స్టాక్స్ & క్రిప్టో లిస్ట్
STOCKS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "SBIN.NS", "INFY.NS",
    "TCS.NS", "AXISBANK.NS", "KOTAKBANK.NS", "LT.NS", "BHARTIARTL.NS"
]

CRYPTO_PAIRS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT"
]

# ఒకే క్యాండిల్‌పై డూప్లికేట్ అలర్ట్స్ రాకుండా ట్రాకింగ్
LAST_ALERT = {}
DAILY_STATS = {"date": "", "signals": [], "wins": 0, "losses": 0}
AUDIT_SENT_DATE = ""

# ==========================================================
# 2. TELEGRAM HELPER
# ==========================================================
def send_telegram(message):
    if "YOUR_BOT_TOKEN" in TELEGRAM_TOKEN or "YOUR_CHAT_ID" in TELEGRAM_CHAT_ID:
        print("[TG SKIP] Token/Chat ID set కాలేదు:", message[:80])
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code != 200:
            print(f"[TG ERR] HTTP {r.status_code}: {r.text}")
            return False
        return True
    except Exception as e:
        print(f"[TG EXC] {e}")
        return False

# ==========================================================
# 3. TIME MACHINE (10,000 Monte Carlo Simulation)
# ==========================================================
def run_time_machine(win_rate_pct=45.0, avg_win_r=2.0, avg_loss_r=-1.0,
                     num_trades=100, risk_per_trade_pct=1.0, simulations=10000):
    win_prob = win_rate_pct / 100.0
    rng = np.random.default_rng()

    outcomes = rng.random((simulations, num_trades))
    r_matrix = np.where(outcomes < win_prob, avg_win_r, avg_loss_r)

    cum_r = np.cumsum(r_matrix, axis=1)
    final_r = cum_r[:, -1]

    running_max = np.maximum.accumulate(np.maximum(0, cum_r), axis=1)
    drawdowns = running_max - cum_r
    max_dds_r = np.max(drawdowns, axis=1)

    # Worst losing streak (first 1,000 paths for speed)
    losses_bool = (r_matrix < 0).astype(int)
    worst_streak = 0
    for row in losses_bool[:1000]:
        curr = 0
        for val in row:
            if val == 1:
                curr += 1
                if curr > worst_streak:
                    worst_streak = curr
            else:
                curr = 0

    return {
        "simulations": simulations,
        "trades_per_sim": num_trades,
        "prob_profit_pct": round(float(np.mean(final_r > 0) * 100.0), 2),
        "median_final_r": round(float(np.median(final_r)), 2),
        "median_return_pct": round(float(np.median(final_r) * risk_per_trade_pct), 2),
        "avg_max_dd_pct": round(float(np.mean(max_dds_r) * risk_per_trade_pct), 2),
        "worst_95_dd_pct": round(float(np.percentile(max_dds_r, 95) * risk_per_trade_pct), 2),
        "est_worst_losing_streak": int(worst_streak)
    }

# ==========================================================
# 4. RISK & BUDGET MANAGER
# ==========================================================
def calculate_position_size(capital, risk_pct, entry_price, sl_price, is_crypto=False):
    risk_amount = capital * (risk_pct / 100.0)
    sl_diff = abs(entry_price - sl_price)
    if sl_diff <= 0:
        return {"qty": 0, "risk_amount": round(risk_amount, 2), "sl_distance": 0}
    raw_qty = risk_amount / sl_diff
    qty = round(raw_qty, 4) if is_crypto else max(1, int(raw_qty))
    return {
        "qty": qty,
        "risk_amount": round(risk_amount, 2),
        "sl_distance": round(sl_diff, 4 if is_crypto else 2)
    }

# ==========================================================
# 5. NEWS MONITOR (Free Google News RSS - Non-blocking)
# ==========================================================
POS_WORDS = ["profit", "surge", "jump", "order win", "rally", "bullish", "growth", "high", "upgrade", "partnership", "approval"]
NEG_WORDS = ["loss", "fall", "drop", "penalty", "fraud", "bearish", "probe", "downgrade", "cut", "crash", "fine", "lawsuit"]

def get_news_mood(symbol_name):
    clean_name = symbol_name.replace(".NS", "").replace("USDT", " crypto")
    query = quote(f"{clean_name} stock OR market")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        res = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        if res.status_code != 200:
            return "🟡 Neutral"
        root = ET.fromstring(res.content)
        titles = [item.find("title").text.lower() for item in root.findall(".//item")[:5] if item.find("title") is not None]
        if not titles:
            return "🟡 Neutral"
        score = 0
        for t in titles:
            for w in POS_WORDS:
                if w in t:
                    score += 1
            for w in NEG_WORDS:
                if w in t:
                    score -= 1
        if score >= 2:
            return f"🟢 Positive (+{score})"
        elif score <= -2:
            return f"🔴 Negative ({score})"
        return f"🟡 Neutral ({score})"
    except Exception:
        return "🟡 Neutral"

# ==========================================================
# 6. DATA FETCHERS (Binance -> KuCoin -> yfinance 3-Step Fallback)
# ==========================================================
def fetch_crypto_candles(symbol="BTCUSDT", interval="5m", limit=120):
    """
    1) Binance Vision API
    2) KuCoin Public API (Render US లో సాధారణంగా బ్లాక్ కాదు)
    3) Yahoo Finance Fallback (ఉదా: BTC-USD)
    """
    # --- 1) Binance Vision ---
    try:
        r = requests.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=6
        )
        if r.status_code == 200:
            data = r.json()
            df = pd.DataFrame(data, columns=[
                "OpenTime", "Open", "High", "Low", "Close", "Volume",
                "CloseTime", "QAV", "Trades", "TBBAV", "TBQAV", "Ignore"
            ])
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = df[col].astype(float)
            df["Datetime"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True).dt.tz_convert(IST)
            return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]]
        else:
            print(f"[BINANCE ERR] {symbol} HTTP {r.status_code}")
    except Exception as e:
        print(f"[BINANCE EXC] {symbol}: {e}")

    # --- 2) KuCoin Public API ---
    try:
        base = symbol.replace("USDT", "")
        kc_sym = f"{base}-USDT"
        kc_type = "5min" if interval == "5m" else "15min"
        r = requests.get(
            "https://api.kucoin.com/api/v1/market/candles",
            params={"type": kc_type, "symbol": kc_sym},
            timeout=8
        )
        if r.status_code == 200:
            raw = r.json().get("data", [])
            if raw:
                df = pd.DataFrame(raw[:limit][::-1], columns=[
                    "OpenTime", "Open", "Close", "High", "Low", "Volume", "Turnover"
                ])
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col] = df[col].astype(float)
                df["Datetime"] = pd.to_datetime(df["OpenTime"].astype(int), unit="s", utc=True).dt.tz_convert(IST)
                return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]]
        else:
            print(f"[KUCOIN ERR] {kc_sym} HTTP {r.status_code}")
    except Exception as e:
        print(f"[KUCOIN EXC] {symbol}: {e}")

    # --- 3) Yahoo Finance Fallback ---
    try:
        yf_sym = symbol.replace("USDT", "-USD")
        df = yf.download(yf_sym, period="2d", interval="5m", progress=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()
            dt_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
            df["Datetime"] = pd.to_datetime(df[dt_col]).dt.tz_convert(IST)
            return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]].dropna().tail(limit)
    except Exception as e:
        print(f"[YF CRYPTO EXC] {symbol}: {e}")

    return None

def fetch_stock_candles(symbol):
    try:
        df = yf.download(symbol, period="5d", interval="5m", progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        dt_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
        df["Datetime"] = pd.to_datetime(df[dt_col]).dt.tz_convert(IST)
        df = df[["Datetime", "Open", "High", "Low", "Close", "Volume"]].dropna()
        return df
    except Exception as e:
        print(f"[STOCK EXC] {symbol}: {e}")
        return None

# ==========================================================
# 7. VN-SNIPER PRO SIGNAL ENGINE (9/20 EMA + Vol + Sweep)
# ==========================================================
def generate_vn_sniper_signal(df, symbol, is_crypto=False):
    if df is None or len(df) < 30:
        return None

    df = df.copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["VolSMA"] = df["Volume"].rolling(20).mean()

    curr = df.iloc[-2]   # తాజాగా క్లోజ్ అయిన క్యాండిల్ (నో రీపెయింట్)
    prev = df.iloc[-3]
    recent_low = df["Low"].iloc[-12:-2].min()
    recent_high = df["High"].iloc[-12:-2].max()

    candle_key = f"{symbol}_{curr['Datetime']}"
    if LAST_ALERT.get(symbol) == candle_key:
        return None

    vol_ok = (curr["VolSMA"] > 0) and (curr["Volume"] >= 1.2 * curr["VolSMA"])
    signal = None

    # LONG SETUP: EMA9 > EMA20 లేదా Recent Low Sweep + Bullish Close + Volume
    if ((curr["Close"] > curr["EMA9"] > curr["EMA20"] and prev["Close"] <= prev["EMA9"]) or
        (curr["Low"] < recent_low and curr["Close"] > recent_low and curr["Close"] > curr["Open"])) and vol_ok:
        entry = float(curr["Close"])
        sl = float(min(curr["Low"], prev["Low"]))
        risk = entry - sl
        if risk > 0:
            tp = entry + (2.0 * risk)
            reason = "Bullish EMA Cross / Liquidity Sweep + Volume"
            signal = ("LONG 🟢", entry, sl, tp, reason, curr["Datetime"])

    # SHORT SETUP: EMA9 < EMA20 లేదా Recent High Sweep + Bearish Close + Volume
    elif ((curr["Close"] < curr["EMA9"] < curr["EMA20"] and prev["Close"] >= prev["EMA9"]) or
          (curr["High"] > recent_high and curr["Close"] < recent_high and curr["Close"] < curr["Open"])) and vol_ok:
        entry = float(curr["Close"])
        sl = float(max(curr["High"], prev["High"]))
        risk = sl - entry
        if risk > 0:
            tp = entry - (2.0 * risk)
            reason = "Bearish EMA Cross / Liquidity Sweep + Volume"
            signal = ("SHORT 🔴", entry, sl, tp, reason, curr["Datetime"])

    if signal:
        LAST_ALERT[symbol] = candle_key
    return signal

def format_and_send_alert(symbol, sig, is_crypto=False):
    direction, entry, sl, tp, reason, ts = sig
    prec = 4 if is_crypto else 2
    pos = calculate_position_size(CAPITAL, RISK_PCT, entry, sl, is_crypto=is_crypto)
    news_mood = get_news_mood(symbol)
    tag = "CRYPTO 24/7" if is_crypto else "NSE INTRADAY"

    msg = (
        f"🎯 *VN-SNIPER PRO | {tag}*\n"
        f"📌 *Symbol:* `{symbol}` | *{direction}*\n"
        f"⏰ *Time:* {ts.strftime('%d-%b %H:%M IST')}\n"
        f"💰 *Entry:* `{round(entry, prec)}`\n"
        f"🛑 *SL:* `{round(sl, prec)}` | 🎯 *TP (1:2):* `{round(tp, prec)}`\n"
        f"🛡️ *Risk Manager:* Qty = `{pos['qty']}` (Risk ₹{pos['risk_amount']})\n"
        f"📰 *News Mood:* {news_mood}\n"
        f"💡 *Reason:* {reason}"
    )
    send_telegram(msg)
    DAILY_STATS["signals"].append(f"{symbol} ({direction})")

# ==========================================================
# 8. BACKGROUND SCANNER THREAD (Stocks + 24/7 Crypto)
# ==========================================================
def is_nse_market_open(now_ist):
    if now_ist.weekday() >= 5:  # శని, ఆది
        return False
    t = now_ist.strftime("%H:%M")
    return "09:15" <= t <= "15:25"

def scanner_loop():
    global AUDIT_SENT_DATE
    print("[VN-SNIPER] Background scanner started!")
    while True:
        try:
            now_ist = datetime.now(IST)
            today_str = now_ist.strftime("%Y-%m-%d")

            if DAILY_STATS["date"] != today_str:
                DAILY_STATS["date"] = today_str
                DAILY_STATS["signals"] = []

            # 1) CRYPTO SCAN (24/7 — ఎలాంటి టైమ్ ఫిల్టర్ లేదు!)
            for sym in CRYPTO_PAIRS:
                df = fetch_crypto_candles(sym, interval="5m", limit=120)
                sig = generate_vn_sniper_signal(df, sym, is_crypto=True)
                if sig:
                    format_and_send_alert(sym, sig, is_crypto=True)

            # 2) NSE STOCKS SCAN (కేవలం 09:15 - 15:25 IST)
            if is_nse_market_open(now_ist):
                for sym in STOCKS:
                    df = fetch_stock_candles(sym)
                    sig = generate_vn_sniper_signal(df, sym, is_crypto=False)
                    if sig:
                        format_and_send_alert(sym, sig, is_crypto=False)

            # 3) DAILY 3:20 PM IST AUDIT REPORT
            if now_ist.strftime("%H:%M") >= "15:20" and now_ist.weekday() < 5 and AUDIT_SENT_DATE != today_str:
                AUDIT_SENT_DATE = today_str
                count = len(DAILY_STATS["signals"])
                sig_list = ", ".join(DAILY_STATS["signals"][:10]) if count > 0 else "No signals today"
                send_telegram(
                    f"📊 *VN-SNIPER PRO | Daily 3:20 PM Audit*\n"
                    f"📅 *Date:* {today_str}\n"
                    f"🔔 *Total Signals:* {count}\n"
                    f"📝 *List:* {sig_list}"
                )

        except Exception as e:
            print(f"[LOOP EXC] {e}")

        time.sleep(SCAN_INTERVAL_SEC)

# Start background thread
threading.Thread(target=scanner_loop, daemon=True).start()

# ==========================================================
# 9. FLASK ROUTES (Health, Crypto Test, Time Machine)
# ==========================================================
@app.route("/")
@app.route("/ping")
def home():
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return jsonify({
        "status": "VN-Sniper Pro is LIVE",
        "time_ist": now_ist,
        "stocks_count": len(STOCKS),
        "crypto_count": len(CRYPTO_PAIRS),
        "today_signals": len(DAILY_STATS["signals"])
    })

@app.route("/test_crypto")
def test_crypto():
    df = fetch_crypto_candles("BTCUSDT", "5m", 5)
    if df is None:
        return jsonify({"status": "ERROR", "msg": "All crypto data sources failed"}), 500
    return jsonify({
        "status": "OK",
        "symbol": "BTCUSDT",
        "latest_time_ist": str(df.iloc[-1]["Datetime"]),
        "latest_close": float(df.iloc[-1]["Close"]),
        "rows": len(df)
    })

@app.route("/test_telegram")
def test_telegram():
    ok = send_telegram("✅ *VN-Sniper Pro* Telegram connection is working perfectly!")
    return jsonify({"status": "OK" if ok else "ERROR"})

@app.route("/time_machine")
def time_machine():
    wr = float(request.args.get("wr", 45.0))
    win_r = float(request.args.get("win_r", 2.0))
    loss_r = float(request.args.get("loss_r", -1.0))
    trades = int(request.args.get("trades", 100))
    res = run_time_machine(wr, win_r, loss_r, trades, RISK_PCT, simulations=10000)
    return jsonify(res)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
