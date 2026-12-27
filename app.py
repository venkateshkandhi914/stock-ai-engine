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
# 1. CONFIGURATION
# ==========================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

CAPITAL = float(os.getenv("CAPITAL", "50000"))
RISK_PCT = float(os.getenv("RISK_PCT", "1.0"))
USD_TO_INR = float(os.getenv("USD_TO_INR", "85.0"))
SCAN_INTERVAL_SEC = 300  # ప్రతి 5 నిమిషాలకు స్కాన్

IST = pytz.timezone("Asia/Kolkata")

# 1) ప్రత్యేక ఇండెక్స్ ఆప్షన్స్ (Options Buying Focus)
INDICES = {
    "^NSEI": {"name": "NIFTY 50", "step": 50},
    "^NSEBANK": {"name": "BANKNIFTY", "step": 100},
}

# 2) మీ కస్టమ్ స్టాక్స్ + Nifty 50 + Nifty Next 50
CUSTOM_STOCKS = ["DHANBANK.NS", "YATRA.NS", "MMTC.NS"]

NIFTY50_STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS",
    "TCS.NS", "TATAMOTORS.NS", "AXISBANK.NS", "BHARTIARTL.NS", "LT.NS",
    "ITC.NS", "KOTAKBANK.NS", "SUNPHARMA.NS", "MARUTI.NS", "BAJFINANCE.NS",
    "TITAN.NS", "ASIANPAINT.NS", "NTPC.NS", "POWERGRID.NS", "TATASTEEL.NS",
    "JSWSTEEL.NS", "M&M.NS", "HCLTECH.NS", "WIPRO.NS"
]

NIFTY_NEXT50_STOCKS = [
    "ZOMATO.NS", "DMART.NS", "TATAPOWER.NS", "DLF.NS", "HAL.NS",
    "BEL.NS", "SIEMENS.NS", "PIDILITIND.NS", "TRENT.NS", "VBL.NS",
    "GAIL.NS", "IOC.NS", "CHOLAFIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS"
]

STOCKS = list(dict.fromkeys(CUSTOM_STOCKS + NIFTY50_STOCKS + NIFTY_NEXT50_STOCKS))

# 3) టాప్ మెయిన్ క్రిప్టో కాయిన్స్ మాత్రమే
CRYPTO_PAIRS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "ADAUSDT", "DOGEUSDT"
]

LAST_ALERT = {}
TODAY_TRADES = []  # {"category": "INDEX"|"STOCK"|"CRYPTO", "symbol": ..., "direction": ..., "entry": ..., "sl": ..., "tp": ...}
STATS_DATE = ""
AUDIT_SENT_DATE = ""

# ==========================================================
# 2. TELEGRAM HELPER
# ==========================================================
def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TG SKIP] Token/Chat ID దొరకలేదు!")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        return r.status_code == 200
    except Exception as e:
        print(f"[TG EXC] {e}")
        return False

# ==========================================================
# 3. SUPPORT & RESISTANCE (S1, S2, R1, R2)
# ==========================================================
def calculate_support_resistance(df, prec=2):
    if df is None or len(df) < 20:
        return None
    recent = df.iloc[-30:-1] if len(df) >= 30 else df.iloc[:-1]
    high = float(recent["High"].max())
    low = float(recent["Low"].min())
    close = float(df.iloc[-2]["Close"])

    pp = (high + low + close) / 3.0
    return {
        "pp": round(pp, prec),
        "s1": round((2.0 * pp) - high, prec),
        "s2": round(pp - (high - low), prec),
        "r1": round((2.0 * pp) - low, prec),
        "r2": round(pp + (high - low), prec)
    }

# ==========================================================
# 4. TIME MACHINE (10,000 Monte Carlo Simulation)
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
    max_dds_r = np.max(running_max - cum_r, axis=1)

    losses_bool = (r_matrix < 0).astype(int)
    worst_streak = 0
    for row in losses_bool[:1000]:
        curr = 0
        for val in row:
            curr = curr + 1 if val == 1 else 0
            if curr > worst_streak:
                worst_streak = curr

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
# 5. RISK & BUDGET MANAGER
# ==========================================================
def calculate_position_size(capital, risk_pct, entry_price, sl_price, category="STOCK"):
    risk_inr = capital * (risk_pct / 100.0)
    sl_diff = abs(entry_price - sl_price)
    if sl_diff <= 0:
        return {"qty": 0, "risk_inr": round(risk_inr, 2), "risk_usd": 0.0}

    if category == "CRYPTO":
        risk_usd = risk_inr / USD_TO_INR
        qty = round(risk_usd / sl_diff, 4)
        return {"qty": qty, "risk_inr": round(risk_inr, 2), "risk_usd": round(risk_usd, 2)}
    else:
        qty = max(1, int(risk_inr / sl_diff))
        return {"qty": qty, "risk_inr": round(risk_inr, 2), "risk_usd": 0.0}

# ==========================================================
# 6. NEWS MONITOR (Free Google News RSS)
# ==========================================================
POS_WORDS = ["profit", "surge", "jump", "order win", "rally", "bullish", "growth", "high", "upgrade", "partnership", "approval"]
NEG_WORDS = ["loss", "fall", "drop", "penalty", "fraud", "bearish", "probe", "downgrade", "cut", "crash", "fine", "lawsuit"]

def get_news_mood(symbol_name):
    clean_name = symbol_name.replace(".NS", "").replace("USDT", " crypto").replace("^NSEI", "Nifty 50").replace("^NSEBANK", "Bank Nifty")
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
        score = sum((1 for t in titles for w in POS_WORDS if w in t)) - sum((1 for t in titles for w in NEG_WORDS if w in t))
        if score >= 2:
            return f"🟢 Positive (+{score})"
        elif score <= -2:
            return f"🔴 Negative ({score})"
        return f"🟡 Neutral ({score})"
    except Exception:
        return "🟡 Neutral"

# ==========================================================
# 7. DATA FETCHERS
# ==========================================================
def fetch_crypto_candles(symbol="BTCUSDT", interval="5m", limit=120):
    try:
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=6)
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
    except Exception:
        pass

    try:
        kc_sym = f"{symbol.replace('USDT', '')}-USDT"
        r = requests.get("https://api.kucoin.com/api/v1/market/candles",
                         params={"type": "5min", "symbol": kc_sym}, timeout=8)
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
    except Exception:
        pass

    try:
        df = yf.download(symbol.replace("USDT", "-USD"), period="2d", interval="5m", progress=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()
            dt_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
            df["Datetime"] = pd.to_datetime(df[dt_col]).dt.tz_convert(IST)
            return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]].dropna().tail(limit)
    except Exception:
        pass
    return None

def fetch_yf_candles(symbol, period="5d", interval="5m"):
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        dt_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
        df["Datetime"] = pd.to_datetime(df[dt_col]).dt.tz_convert(IST)
        return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception as e:
        print(f"[YF EXC] {symbol}: {e}")
        return None

# ==========================================================
# 8. SIGNAL ENGINE (Index Options / Stocks / Crypto)
# ==========================================================
def generate_vn_sniper_signal(df, symbol, category="STOCK"):
    if df is None or len(df) < 30:
        return None

    df = df.copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["VolSMA"] = df["Volume"].rolling(20).mean()

    curr = df.iloc[-2]
    prev = df.iloc[-3]
    recent_low = df["Low"].iloc[-12:-2].min()
    recent_high = df["High"].iloc[-12:-2].max()

    candle_key = f"{symbol}_{curr['Datetime']}"
    if LAST_ALERT.get(symbol) == candle_key:
        return None

    # ఇండెక్స్‌లకు Yahoo Finance లో వాల్యూమ్ 0 వస్తుంది కాబట్టి వాల్యూమ్ ఫిల్టర్ స్కిప్ చేస్తాము
    if category == "INDEX":
        vol_ok = True
        min_risk_pct = 0.002  # 0.2% index points
    elif category == "CRYPTO":
        vol_ok = (curr["VolSMA"] > 0) and (curr["Volume"] >= 1.2 * curr["VolSMA"])
        min_risk_pct = 0.005  # 0.5% crypto
    else:
        vol_ok = (curr["VolSMA"] > 0) and (curr["Volume"] >= 1.2 * curr["VolSMA"])
        min_risk_pct = 0.0035  # 0.35% stocks

    min_risk = float(curr["Close"]) * min_risk_pct
    signal = None

    bullish = (
        (curr["Close"] > curr["EMA9"] > curr["EMA20"] and prev["Close"] <= prev["EMA9"]) or
        (curr["Low"] < recent_low and curr["Close"] > recent_low and curr["Close"] > curr["Open"])
    )
    bearish = (
        (curr["Close"] < curr["EMA9"] < curr["EMA20"] and prev["Close"] >= prev["EMA9"]) or
        (curr["High"] > recent_high and curr["Close"] < recent_high and curr["Close"] < curr["Open"])
    )

    if bullish and vol_ok:
        entry = float(curr["Close"])
        raw_sl = float(min(curr["Low"], prev["Low"]))
        risk = max(entry - raw_sl, min_risk)
        sl = entry - risk
        tp = entry + (2.0 * risk)
        direction = "LONG"
        reason = "Bullish EMA Cross / Liquidity Sweep" + ("" if category == "INDEX" else " + Volume")
        signal = (direction, entry, sl, tp, reason, curr["Datetime"])

    elif bearish and vol_ok:
        entry = float(curr["Close"])
        raw_sl = float(max(curr["High"], prev["High"]))
        risk = max(raw_sl - entry, min_risk)
        sl = entry + risk
        tp = entry - (2.0 * risk)
        direction = "SHORT"
        reason = "Bearish EMA Cross / Liquidity Sweep" + ("" if category == "INDEX" else " + Volume")
        signal = (direction, entry, sl, tp, reason, curr["Datetime"])

    if signal:
        LAST_ALERT[symbol] = candle_key
    return signal

def format_and_send_alert(symbol, sig, df, category="STOCK"):
    direction, entry, sl, tp, reason, ts = sig
    prec = 4 if category == "CRYPTO" else 2
    sr = calculate_support_resistance(df, prec=prec)
    news_mood = get_news_mood(symbol)

    sr_text = (
        f"📉 *Support:* S1 `{sr['s1']}` | S2 `{sr['s2']}`\n"
        f"📈 *Resistance:* R1 `{sr['r1']}` | R2 `{sr['r2']}`\n"
        if sr else ""
    )

    if category == "INDEX":
        meta = INDICES[symbol]
        atm_strike = int(round(entry / meta["step"]) * meta["step"])
        opt_type = "CALL (CE) BUY 🟢" if direction == "LONG" else "PUT (PE) BUY 🔴"
        display_name = meta["name"]
        msg = (
            f"🔥 *VN-SNIPER PRO | OPTIONS BUYING*\n"
            f"📌 *Index:* `{display_name}` | *{opt_type}*\n"
            f"🎯 *Suggested Strike:* `{atm_strike} {'CE' if direction == 'LONG' else 'PE'}` (ATM)\n"
            f"⏰ *Time:* {ts.strftime('%d-%b %H:%M IST')}\n"
            f"💰 *Spot Entry:* `{round(entry, 2)}`\n"
            f"🛑 *Spot SL:* `{round(sl, 2)}` | 🎯 *Spot TP (1:2):* `{round(tp, 2)}`\n"
            f"{sr_text}"
            f"📰 *Mood:* {news_mood}\n"
            f"💡 *Reason:* {reason}"
        )
    else:
        pos = calculate_position_size(CAPITAL, RISK_PCT, entry, sl, category=category)
        tag = "CRYPTO 24/7" if category == "CRYPTO" else "NSE INTRADAY"
        dir_emoji = "LONG 🟢" if direction == "LONG" else "SHORT 🔴"
        risk_text = (
            f"Qty = `{pos['qty']}` (Risk ₹{pos['risk_inr']} / ~${pos['risk_usd']})"
            if category == "CRYPTO" else
            f"Qty = `{pos['qty']}` (Risk ₹{pos['risk_inr']})"
        )
        msg = (
            f"🎯 *VN-SNIPER PRO | {tag}*\n"
            f"📌 *Symbol:* `{symbol}` | *{dir_emoji}*\n"
            f"⏰ *Time:* {ts.strftime('%d-%b %H:%M IST')}\n"
            f"💰 *Entry:* `{round(entry, prec)}`\n"
            f"🛑 *SL:* `{round(sl, prec)}` | 🎯 *TP (1:2):* `{round(tp, prec)}`\n"
            f"{sr_text}"
            f"🛡️ *Risk Manager:* {risk_text}\n"
            f"📰 *News Mood:* {news_mood}\n"
            f"💡 *Reason:* {reason}"
        )

    send_telegram(msg)
    TODAY_TRADES.append({
        "category": category,
        "symbol": symbol,
        "direction": direction,
        "entry": entry,
        "sl": sl,
        "tp": tp
    })

# ==========================================================
# 9. SEPARATE 3:20 PM IST AUDIT REPORT (Index / Stock / Crypto)
# ==========================================================
def send_separate_320_audit():
    today_str = datetime.now(IST).strftime("%d-%b-%Y")
    buckets = {"INDEX": [], "STOCK": [], "CRYPTO": []}

    for t in TODAY_TRADES:
        buckets[t["category"]].append(t)

    def evaluate_bucket(trades, label):
        if not trades:
            return f"*{label}:* ఈరోజు సిగ్నల్స్ లేవు."
        wins = losses = flat = 0
        for t in trades:
            sym = t["symbol"]
            df = fetch_crypto_candles(sym, "5m", 5) if t["category"] == "CRYPTO" else fetch_yf_candles(sym, "1d", "5m")
            if df is None or df.empty:
                flat += 1
                continue
            cmp_p = float(df.iloc[-1]["Close"])
            if t["direction"] == "LONG":
                if cmp_p > t["entry"]:
                    wins += 1
                elif cmp_p < t["entry"]:
                    losses += 1
                else:
                    flat += 1
            else:
                if cmp_p < t["entry"]:
                    wins += 1
                elif cmp_p > t["entry"]:
                    losses += 1
                else:
                    flat += 1

        total = wins + losses
        wr = round((wins / total) * 100.0, 1) if total > 0 else 0.0
        return (
            f"*{label}*\n"
            f"  Total: `{len(trades)}` | ✅ Wins: `{wins}` | ❌ Losses: `{losses}` | ⏳ Flat: `{flat}`\n"
            f"  🎯 *Success Rate:* `{wr}%`"
        )

    report = (
        f"📊 *VN-SNIPER PRO — 3:20 PM Daily Audit* ({today_str})\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"{evaluate_bucket(buckets['INDEX'], '1️⃣ OPTIONS BUYING (NIFTY & BANKNIFTY)')}\n\n"
        f"{evaluate_bucket(buckets['STOCK'], '2️⃣ NSE STOCKS (Custom + Nifty50 + Next50)')}\n\n"
        f"{evaluate_bucket(buckets['CRYPTO'], '3️⃣ CRYPTO (Top 7 Coins)')}\n"
        f"━━━━━━━━━━━━━━━━━━"
    )
    send_telegram(report)

# ==========================================================
# 10. BACKGROUND SCANNER THREAD
# ==========================================================
def is_nse_market_open(now_ist):
    if now_ist.weekday() >= 5:
        return False
    t = now_ist.strftime("%H:%M")
    return "09:15" <= t <= "15:25"

def scanner_loop():
    global STATS_DATE, AUDIT_SENT_DATE
    print("[VN-SNIPER] Background scanner started!")
    while True:
        try:
            now_ist = datetime.now(IST)
            today_str = now_ist.strftime("%Y-%m-%d")

            if STATS_DATE != today_str:
                STATS_DATE = today_str
                TODAY_TRADES.clear()
                LAST_ALERT.clear()

            # A. CRYPTO 24/7 (Top 7 Coins)
            for sym in CRYPTO_PAIRS:
                df = fetch_crypto_candles(sym, "5m", 120)
                sig = generate_vn_sniper_signal(df, sym, category="CRYPTO")
                if sig:
                    format_and_send_alert(sym, sig, df, category="CRYPTO")

            # B. NSE MARKET HOURS: INDEX OPTIONS & STOCKS
            if is_nse_market_open(now_ist):
                # 1) NIFTY & BANKNIFTY OPTIONS (మొదట ప్రాధాన్యత)
                for idx_sym in INDICES:
                    df = fetch_yf_candles(idx_sym, "5d", "5m")
                    sig = generate_vn_sniper_signal(df, idx_sym, category="INDEX")
                    if sig:
                        format_and_send_alert(idx_sym, sig, df, category="INDEX")

                # 2) DHANBANK, YATRA, MMTC + NIFTY 50 + NEXT 50
                for sym in STOCKS:
                    df = fetch_yf_candles(sym, "5d", "5m")
                    sig = generate_vn_sniper_signal(df, sym, category="STOCK")
                    if sig:
                        format_and_send_alert(sym, sig, df, category="STOCK")

            # C. DAILY 3:20 PM IST SEPARATE AUDIT REPORT
            if now_ist.strftime("%H:%M") >= "15:20" and now_ist.weekday() < 5 and AUDIT_SENT_DATE != today_str:
                AUDIT_SENT_DATE = today_str
                send_separate_320_audit()

        except Exception as e:
            print(f"[LOOP EXC] {e}")

        time.sleep(SCAN_INTERVAL_SEC)

threading.Thread(target=scanner_loop, daemon=True).start()

# ==========================================================
# 11. FLASK ROUTES
# ==========================================================
@app.route("/")
@app.route("/ping")
def home():
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return jsonify({
        "status": "VN-Sniper Pro is LIVE",
        "time_ist": now_ist,
        "indices": list(INDICES.keys()),
        "stocks_count": len(STOCKS),
        "crypto_pairs": CRYPTO_PAIRS,
        "today_trades": len(TODAY_TRADES)
    })

@app.route("/test_crypto")
def test_crypto():
    df = fetch_crypto_candles("BTCUSDT", "5m", 30)
    if df is None:
        return jsonify({"status": "ERROR", "msg": "All crypto sources failed"}), 500
    sr = calculate_support_resistance(df, prec=2)
    return jsonify({
        "status": "OK",
        "symbol": "BTCUSDT",
        "latest_time_ist": str(df.iloc[-1]["Datetime"]),
        "latest_close": float(df.iloc[-1]["Close"]),
        "support_resistance": sr
    })

@app.route("/test_audit")
def test_audit():
    send_separate_320_audit()
    return jsonify({"status": "AUDIT_SENT", "trades_tracked": len(TODAY_TRADES)})

@app.route("/test_telegram")
def test_telegram():
    ok = send_telegram("🔥 *VN-Sniper Pro* (Options Buying + Custom Stocks + Separate 3:20 PM Audit) Online!")
    return jsonify({"status": "OK" if ok else "ERROR"})

@app.route("/time_machine")
def time_machine():
    wr = float(request.args.get("wr", 45.0))
    win_r = float(request.args.get("win_r", 2.0))
    loss_r = float(request.args.get("loss_r", -1.0))
    trades = int(request.args.get("trades", 100))
    return jsonify(run_time_machine(wr, win_r, loss_r, trades, RISK_PCT, simulations=10000))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
