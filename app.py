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

INDICES = {
    "^NSEI": {"name": "NIFTY 50", "step": 50},
    "^NSEBANK": {"name": "BANKNIFTY", "step": 100},
}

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

CRYPTO_PAIRS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "ADAUSDT", "DOGEUSDT"
]

LAST_ALERT = {}
TODAY_TRADES = []
CRYPTO_24H_TRADES = []
STATS_DATE = ""
AUDIT_SENT_DATE = ""
LAST_SCAN_TIME = "Not yet scanned"
LAST_SCAN_SIGNALS = 0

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
# 3. SUPPORT & RESISTANCE (1D CLASSIC PIVOTS + FALLBACK)
# ==========================================================
def calculate_daily_pivots_from_df(df_daily, prec=2):
    if df_daily is None or len(df_daily) < 2:
        return None
    prev = df_daily.iloc[-2]
    high = float(prev["High"])
    low = float(prev["Low"])
    close = float(prev["Close"])
    if high <= 0 or low <= 0 or close <= 0:
        return None

    pp = (high + low + close) / 3.0
    return {
        "pp": round(pp, prec),
        "s1": round((2.0 * pp) - high, prec),
        "s2": round(pp - (high - low), prec),
        "r1": round((2.0 * pp) - low, prec),
        "r2": round(pp + (high - low), prec)
    }

def calculate_support_resistance(df_intraday, df_daily=None, prec=2):
    piv = calculate_daily_pivots_from_df(df_daily, prec=prec)
    if piv:
        return piv
    if df_intraday is None or len(df_intraday) < 20:
        return None
    recent = df_intraday.iloc[-30:-1] if len(df_intraday) >= 30 else df_intraday.iloc[:-1]
    high = float(recent["High"].max())
    low = float(recent["Low"].min())
    close = float(df_intraday.iloc[-2]["Close"])
    pp = (high + low + close) / 3.0
    return {
        "pp": round(pp, prec),
        "s1": round((2.0 * pp) - high, prec),
        "s2": round(pp - (high - low), prec),
        "r1": round((2.0 * pp) - low, prec),
        "r2": round(pp + (high - low), prec)
    }

# ==========================================================
# 4. RSI & ATR HELPERS
# ==========================================================
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

# ==========================================================
# 5. TIME MACHINE (10,000 Monte Carlo Simulation)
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
# 6. RISK & BUDGET MANAGER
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
# 7. NEWS MONITOR (Free Google News RSS)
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
# 8. DATA FETCHERS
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

def fetch_crypto_daily_pivots(symbol="BTCUSDT", prec=2):
    try:
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": symbol, "interval": "1d", "limit": 3}, timeout=6)
        if r.status_code == 200:
            raw = r.json()
            if len(raw) >= 2:
                prev = raw[-2]
                df_d = pd.DataFrame([
                    {"High": float(prev[2]), "Low": float(prev[3]), "Close": float(prev[4])},
                    {"High": float(raw[-1][2]), "Low": float(raw[-1][3]), "Close": float(raw[-1][4])}
                ])
                return calculate_daily_pivots_from_df(df_d, prec=prec)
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

def fetch_yf_daily(symbol, period="10d"):
    try:
        df = yf.download(symbol, period=period, interval="1d", progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["High", "Low", "Close"]].dropna()
    except Exception:
        return None

# ==========================================================
# 9. STRICT SIGNAL ENGINE (VN_SNIPER + PDH_VOL + COMBINED)
#    9:15 AM IST నుండే PDH_VOL సిగ్నల్స్ వస్తాయి
# ==========================================================
def generate_vn_sniper_signal(df, symbol, category="STOCK", df_daily=None):
    if df is None or len(df) < 25:
        return None

    df = df.copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI"] = compute_rsi(df["Close"], 14)
    df["ATR"] = compute_atr(df, 14)
    df["VolSMA"] = df["Volume"].rolling(20).mean()

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    candle_key = f"{symbol}_{curr['Datetime']}"
    if LAST_ALERT.get(symbol) == candle_key:
        return None

    entry = float(curr["Close"])
    c_high = float(curr["High"])
    c_low = float(curr["Low"])
    c_open = float(curr["Open"])
    c_vol = float(curr["Volume"])
    vol_sma = float(curr["VolSMA"]) if pd.notna(curr["VolSMA"]) else 0.0

    # A. PDH / PDL Sweep + Volume > 20 SMA (9:15 AM నుండే యాక్టివ్)
    pdh, pdl = None, None
    if df_daily is not None and len(df_daily) >= 2:
        pdh = float(df_daily.iloc[-2]["High"])
        pdl = float(df_daily.iloc[-2]["Low"])

    vol_pdh_ok = True if category == "INDEX" else (vol_sma > 0 and c_vol > vol_sma)
    pdh_long = (pdl is not None) and (c_low < pdl) and (entry > pdl) and vol_pdh_ok
    pdh_short = (pdh is not None) and (c_high > pdh) and (entry < pdh) and vol_pdh_ok

    # B. VN-Sniper Pro (కనీసం 60 క్యాండిల్స్ ఉన్నప్పుడు మాత్రమే)
    vn_long = False
    vn_short = False
    rsi = float(curr["RSI"]) if pd.notna(curr["RSI"]) else 50.0
    if len(df) >= 60:
        recent_low = df["Low"].iloc[-12:-2].min()
        recent_high = df["High"].iloc[-12:-2].max()
        atr = float(curr["ATR"]) if pd.notna(curr["ATR"]) and curr["ATR"] > 0 else entry * 0.003
        body_ok = abs(entry - c_open) >= 0.4 * atr
        vol_sniper_ok = True if category == "INDEX" else (vol_sma > 0 and c_vol >= 1.5 * vol_sma)

        trend_bull = (curr["EMA9"] > curr["EMA20"] > curr["EMA50"]) and (entry > curr["EMA50"])
        trend_bear = (curr["EMA9"] < curr["EMA20"] < curr["EMA50"]) and (entry < curr["EMA50"])

        ema_cross_bull = (entry > curr["EMA9"]) and (float(prev["Close"]) <= float(prev["EMA9"]))
        sweep_bull = (c_low < recent_low) and (entry > recent_low) and (entry > c_open)

        ema_cross_bear = (entry < curr["EMA9"]) and (float(prev["Close"]) >= float(prev["EMA9"]))
        sweep_bear = (c_high > recent_high) and (entry < recent_high) and (entry < c_open)

        vn_long = trend_bull and (ema_cross_bull or sweep_bull) and vol_sniper_ok and body_ok and (55.0 <= rsi <= 78.0)
        vn_short = trend_bear and (ema_cross_bear or sweep_bear) and vol_sniper_ok and body_ok and (22.0 <= rsi <= 45.0)

    # C. స్ట్రాటజీ వర్గీకరణ: VN_SNIPER / PDH_VOL / COMBINED
    min_risk_pct = 0.002 if category == "INDEX" else (0.005 if category == "CRYPTO" else 0.004)
    min_risk = entry * min_risk_pct

    signal = None
    if (vn_long and pdh_long) or (vn_short and pdh_short):
        direction = "LONG" if vn_long else "SHORT"
        tag = "COMBINED"
        if direction == "LONG":
            raw_sl = float(min(c_low, prev["Low"]))
            risk = max(entry - raw_sl, min_risk)
            sl = entry - risk
            tp = pdh if (pdh and pdh > entry + risk) else (entry + 2.0 * risk)
        else:
            raw_sl = float(max(c_high, prev["High"]))
            risk = max(raw_sl - entry, min_risk)
            sl = entry + risk
            tp = pdl if (pdl and pdl < entry - risk) else (entry - 2.0 * risk)
        reason = f"VN_SNIPER + PDH/PDL Sweep | RSI {round(rsi, 1)} | Vol>20SMA"
        signal = (direction, entry, sl, tp, reason, curr["Datetime"], tag)

    elif vn_long or vn_short:
        direction = "LONG" if vn_long else "SHORT"
        tag = "VN_SNIPER"
        if direction == "LONG":
            raw_sl = float(min(c_low, prev["Low"]))
            risk = max(entry - raw_sl, min_risk)
            sl, tp = entry - risk, entry + (2.0 * risk)
        else:
            raw_sl = float(max(c_high, prev["High"]))
            risk = max(raw_sl - entry, min_risk)
            sl, tp = entry + risk, entry - (2.0 * risk)
        reason = f"EMA9/20/50 + RSI {round(rsi, 1)}" + ("" if category == "INDEX" else " | Vol>=1.5x")
        signal = (direction, entry, sl, tp, reason, curr["Datetime"], tag)

    elif pdh_long or pdh_short:
        direction = "LONG" if pdh_long else "SHORT"
        tag = "PDH_VOL"
        if direction == "LONG":
            risk = entry - c_low
            if risk > 0 and pdh and pdh > entry:
                sl, tp = c_low, pdh
                reason = "PDL Sweep Reclaim" + ("" if category == "INDEX" else " | Vol>20SMA")
                signal = ("LONG", entry, sl, tp, reason, curr["Datetime"], tag)
        else:
            risk = c_high - entry
            if risk > 0 and pdl and pdl < entry:
                sl, tp = c_high, pdl
                reason = "PDH Sweep Reject" + ("" if category == "INDEX" else " | Vol>20SMA")
                signal = ("SHORT", entry, sl, tp, reason, curr["Datetime"], tag)

    if signal:
        LAST_ALERT[symbol] = candle_key
    return signal

def format_and_send_alert(symbol, sig, df, category="STOCK", df_daily=None):
    direction, entry, sl, tp, reason, ts, strategy_tag = sig
    prec = 4 if category == "CRYPTO" else 2

    if strategy_tag == "COMBINED":
        head_badge = "🟣 *COMBINED (VN_SNIPER + PDH_VOL)* 🟣"
    elif strategy_tag == "PDH_VOL":
        head_badge = "🟠 *PDH_VOL (PDH/PDL Sweep + Vol)* 🟠"
    else:
        head_badge = "🔵 *VN_SNIPER PRO* 🔵"

    if category == "CRYPTO":
        sr = fetch_crypto_daily_pivots(symbol, prec=prec) or calculate_support_resistance(df, prec=prec)
    else:
        if df_daily is None:
            df_daily = fetch_yf_daily(symbol, period="10d")
        sr = calculate_support_resistance(df, df_daily=df_daily, prec=prec)

    news_mood = get_news_mood(symbol)
    sr_text = (
        f"📉 *1D Support:* S1 `{sr['s1']}` | S2 `{sr['s2']}`\n"
        f"📈 *1D Resistance:* R1 `{sr['r1']}` | R2 `{sr['r2']}`\n"
        if sr else ""
    )

    pos = calculate_position_size(CAPITAL, RISK_PCT, entry, sl, category=category)
    if category == "INDEX":
        meta = INDICES[symbol]
        atm_strike = int(round(entry / meta["step"]) * meta["step"])
        opt_type = "CALL (CE) BUY 🟢" if direction == "LONG" else "PUT (PE) BUY 🔴"
        msg = (
            f"{head_badge}\n"
            f"📌 *Index:* `{meta['name']}` | *{opt_type}*\n"
            f"🎯 *Suggested Strike:* `{atm_strike} {'CE' if direction == 'LONG' else 'PE'}` (ATM)\n"
            f"⏰ *Time:* {ts.strftime('%d-%b %H:%M IST')}\n"
            f"💰 *Spot Entry:* `{round(entry, 2)}`\n"
            f"🛑 *Spot SL:* `{round(sl, 2)}` | 🎯 *Spot TP:* `{round(tp, 2)}`\n"
            f"{sr_text}"
            f"📰 *Mood:* {news_mood}\n"
            f"💡 *Reason:* {reason}"
        )
    else:
        tag = "CRYPTO 24/7" if category == "CRYPTO" else "NSE INTRADAY"
        dir_emoji = "LONG 🟢" if direction == "LONG" else "SHORT 🔴"
        risk_text = (
            f"Qty = `{pos['qty']}` (Risk ₹{pos['risk_inr']} / ~${pos['risk_usd']})"
            if category == "CRYPTO" else
            f"Qty = `{pos['qty']}` (Risk ₹{pos['risk_inr']})"
        )
        msg = (
            f"{head_badge}\n"
            f"🏷️ *Segment:* `{tag}`\n"
            f"📌 *Symbol:* `{symbol}` | *{dir_emoji}*\n"
            f"⏰ *Time:* {ts.strftime('%d-%b %H:%M IST')}\n"
            f"💰 *Entry:* `{round(entry, prec)}`\n"
            f"🛑 *SL:* `{round(sl, prec)}` | 🎯 *TP:* `{round(tp, prec)}`\n"
            f"{sr_text}"
            f"🛡️ *Risk Manager:* {risk_text}\n"
            f"📰 *News Mood:* {news_mood}\n"
            f"💡 *Reason:* {reason}"
        )

    send_telegram(msg)
    trade_obj = {
        "category": category,
        "strategy": strategy_tag,
        "symbol": symbol,
        "direction": direction,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "entry_ts": ts,
        "ts": time.time(),
        "risk_inr": pos["risk_inr"]
    }
    TODAY_TRADES.append(trade_obj)
    if category == "CRYPTO":
        CRYPTO_24H_TRADES.append(trade_obj)

# ==========================================================
# 10. SEPARATE 3:20 PM IST AUDIT REPORT (కలర్స్ + ₹ అమౌంట్)
# ==========================================================
def send_separate_320_audit():
    now_ts = time.time()
    cutoff_24h = now_ts - 86400
    crypto_trades = [t for t in CRYPTO_24H_TRADES if t.get("ts", now_ts) >= cutoff_24h]

    today_str = datetime.now(IST).strftime("%d-%b-%Y")
    buckets = {
        "INDEX": [],
        "INDEX_SELL": [],
        "STOCK": [],
        "CRYPTO": crypto_trades
    }
    for t in TODAY_TRADES:
        if t["category"] in ("INDEX", "INDEX_SELL", "STOCK"):
            buckets[t["category"]].append(t)

    def evaluate_bucket(trades, label):
        if not trades:
            return f"*{label}*\n  సిగ్నల్స్ లేవు. | 💵 *Net P&L:* `₹0.00`"

        wins = losses = open_cnt = 0
        net_pnl_inr = 0.0
        for t in trades:
            sym = t["symbol"]
            df = fetch_crypto_candles(sym, "5m", 120) if t["category"] == "CRYPTO" else fetch_yf_candles(sym, "2d", "5m")
            if df is None or df.empty:
                open_cnt += 1
                continue

            entry_ts = t.get("entry_ts")
            if entry_ts is not None:
                df = df[df["Datetime"] > entry_ts]

            if df.empty:
                open_cnt += 1
                continue

            entry, sl, tp = t["entry"], t["sl"], t["tp"]
            risk_per_unit = abs(entry - sl)
            risk_inr = t.get("risk_inr", CAPITAL * (RISK_PCT / 100.0))

            outcome = "OPEN"
            for _, row in df.iterrows():
                h, l = float(row["High"]), float(row["Low"])
                if t["direction"] == "LONG":
                    if l <= sl:
                        outcome = "SL"
                        break
                    if h >= tp:
                        outcome = "TP"
                        break
                else:
                    if h >= sl:
                        outcome = "SL"
                        break
                    if l <= tp:
                        outcome = "TP"
                        break

            if outcome == "TP":
                wins += 1
                rr = (abs(tp - entry) / risk_per_unit) if risk_per_unit > 0 else 2.0
                net_pnl_inr += risk_inr * rr
            elif outcome == "SL":
                losses += 1
                net_pnl_inr -= risk_inr
            else:
                open_cnt += 1

        closed = wins + losses
        wr = round((wins / closed) * 100.0, 1) if closed > 0 else 0.0
        pnl_sign = "+" if net_pnl_inr >= 0 else "-"
        return (
            f"*{label}*\n"
            f"  Total: `{len(trades)}` | ✅ TP Wins: `{wins}` | ❌ SL Losses: `{losses}` | ⏳ Open: `{open_cnt}`\n"
            f"  🎯 *Win Rate:* `{wr}%` | 💵 *Est. P&L:* `{pnl_sign}₹{abs(round(net_pnl_inr, 2))}`"
        )

    report = (
        f"📊 *VN-SNIPER PRO — 3:20 PM Audit* ({today_str})\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"{evaluate_bucket(buckets['INDEX'], '🟢 OPTIONS BUYING (NIFTY & BANKNIFTY)')}\n\n"
        f"{evaluate_bucket(buckets['INDEX_SELL'], '🔴 OPTIONS SELLING')}\n\n"
        f"{evaluate_bucket(buckets['STOCK'], '🟡 NSE STOCKS (Custom + Nifty50 + Next50)')}\n\n"
        f"{evaluate_bucket(buckets['CRYPTO'], '🍇🔵 CRYPTO 24H (Top 7 Coins)')}\n"
        f"━━━━━━━━━━━━━━━━━━"
    )
    send_telegram(report)

# ==========================================================
# 11. SINGLE SCAN RUNNER & BACKGROUND SCANNER THREAD
# ==========================================================
def is_nse_market_open(now_ist):
    if now_ist.weekday() >= 5:
        return False
    t = now_ist.strftime("%H:%M")
    return "09:15" <= t <= "15:25"

def run_single_scan(force_nse=False):
    global LAST_SCAN_TIME, LAST_SCAN_SIGNALS
    now_ist = datetime.now(IST)
    signals_found = 0

    for sym in CRYPTO_PAIRS:
        df = fetch_crypto_candles(sym, "5m", 120)
        sig = generate_vn_sniper_signal(df, sym, category="CRYPTO")
        if sig:
            format_and_send_alert(sym, sig, df, category="CRYPTO")
            signals_found += 1

    if force_nse or is_nse_market_open(now_ist):
        for idx_sym in INDICES:
            df = fetch_yf_candles(idx_sym, "5d", "5m")
            df_d = fetch_yf_daily(idx_sym, period="10d")
            sig = generate_vn_sniper_signal(df, idx_sym, category="INDEX", df_daily=df_d)
            if sig:
                format_and_send_alert(idx_sym, sig, df, category="INDEX", df_daily=df_d)
                signals_found += 1

        for sym in STOCKS:
            df = fetch_yf_candles(sym, "5d", "5m")
            df_d = fetch_yf_daily(sym, period="10d")
            sig = generate_vn_sniper_signal(df, sym, category="STOCK", df_daily=df_d)
            if sig:
                format_and_send_alert(sym, sig, df, category="STOCK", df_daily=df_d)
                signals_found += 1

    LAST_SCAN_TIME = now_ist.strftime("%d-%b %H:%M:%S IST")
    LAST_SCAN_SIGNALS = signals_found
    return signals_found

def scanner_loop():
    global STATS_DATE, AUDIT_SENT_DATE, CRYPTO_24H_TRADES
    print("[VN-SNIPER] Background scanner started!")
    while True:
        try:
            now_ist = datetime.now(IST)
            today_str = now_ist.strftime("%Y-%m-%d")

            if STATS_DATE != today_str:
                STATS_DATE = today_str
                TODAY_TRADES.clear()
                LAST_ALERT.clear()
                cutoff = time.time() - 86400
                CRYPTO_24H_TRADES = [t for t in CRYPTO_24H_TRADES if t.get("ts", 0) >= cutoff]

            run_single_scan(force_nse=False)

            if now_ist.strftime("%H:%M") >= "15:20" and now_ist.weekday() < 5 and AUDIT_SENT_DATE != today_str:
                AUDIT_SENT_DATE = today_str
                send_separate_320_audit()

        except Exception as e:
            print(f"[LOOP EXC] {e}")

        time.sleep(SCAN_INTERVAL_SEC)

threading.Thread(target=scanner_loop, daemon=True).start()

# ==========================================================
# 12. FLASK ROUTES (/scan ఫిక్స్‌తో సహా)
# ==========================================================
@app.route("/")
@app.route("/ping")
def home():
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return jsonify({
        "status": "VN-Sniper Pro is LIVE",
        "time_ist": now_ist,
        "last_scan_time": LAST_SCAN_TIME,
        "last_scan_signals": LAST_SCAN_SIGNALS,
        "indices": list(INDICES.keys()),
        "stocks_count": len(STOCKS),
        "crypto_pairs": CRYPTO_PAIRS,
        "today_trades": len(TODAY_TRADES),
        "crypto_24h_trades": len(CRYPTO_24H_TRADES)
    })

@app.route("/scan", methods=["GET", "POST"])
def manual_scan():
    now_ist = datetime.now(IST).strftime("%d-%b %H:%M:%S IST")
    market_open = is_nse_market_open(datetime.now(IST))
    # యాప్‌లో SCAN నొక్కితే 404 రాకుండా బ్యాక్‌గ్రౌండ్‌లో స్కాన్ ట్రిగ్గర్ చేసి వెంటనే స్టేటస్ ఇస్తుంది
    threading.Thread(target=run_single_scan, kwargs={"force_nse": False}, daemon=True).start()
    return jsonify({
        "status": "OK",
        "message": "Scan Started Successfully!",
        "time_ist": now_ist,
        "nse_market_open": market_open,
        "last_scan_time": LAST_SCAN_TIME,
        "last_scan_signals": LAST_SCAN_SIGNALS,
        "today_trades": len(TODAY_TRADES),
        "crypto_24h_trades": len(CRYPTO_24H_TRADES)
    })

@app.route("/test_crypto")
def test_crypto():
    df = fetch_crypto_candles("BTCUSDT", "5m", 30)
    if df is None:
        return jsonify({"status": "ERROR", "msg": "All crypto sources failed"}), 500
    sr = fetch_crypto_daily_pivots("BTCUSDT", prec=2) or calculate_support_resistance(df, prec=2)
    return jsonify({
        "status": "OK",
        "symbol": "BTCUSDT",
        "latest_time_ist": str(df.iloc[-1]["Datetime"]),
        "latest_close": float(df.iloc[-1]["Close"]),
        "support_resistance_1d": sr
    })

@app.route("/test_audit")
def test_audit():
    send_separate_320_audit()
    return jsonify({"status": "AUDIT_SENT", "trades_tracked": len(TODAY_TRADES)})

@app.route("/test_telegram")
def test_telegram():
    ok = send_telegram("🔥 *VN-Sniper Pro* (VN_SNIPER + PDH_VOL + COMBINED | /scan Fixed | Colored Audit) Online!")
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
