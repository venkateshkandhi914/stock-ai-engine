import os
import sys
import threading
import time
from datetime import datetime, timezone, timedelta
from flask import Flask, jsonify
import joblib
import numpy as np
import pandas as pd
import requests
import pytz

app = Flask(__name__)
application = app

# Render Environment Variables నుండి మాత్రమే సురక్షితంగా లోడ్ అవుతుంది
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# AI మోడల్స్ లోడింగ్
ai_model_fvg = None
if os.path.exists("fvg_ai_model.pkl"):
    try:
        ai_model_fvg = joblib.load("fvg_ai_model.pkl")
    except Exception as e:
        print("FVG Model Load Error: " + str(e))

ai_model_pa = None
if os.path.exists("price_action_ai_model.pkl"):
    try:
        ai_model_pa = joblib.load("price_action_ai_model.pkl")
    except Exception as e:
        print("PA Model Load Error: " + str(e))

# =========================================================
# STOCKS & CRYPTO UNIVERSE (NIFTY 50 + NEXT 50 + CRYPTO)
# =========================================================
NIFTY50_STOCKS = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "INFY", "TCS",
    "TATAMOTORS", "AXISBANK", "BHARTIARTL", "LT", "ITC", "KOTAKBANK",
    "SUNPHARMA", "MARUTI", "BAJFINANCE", "TITAN", "ASIANPAINT", "NTPC",
    "POWERGRID", "TATASTEEL", "JSWSTEEL", "M&M", "HCLTECH", "WIPRO"
]

NIFTY_NEXT50_STOCKS = [
    "DHANBANK", "YATRA", "ZOMATO", "DMART", "TATAPOWER", "DLF",
    "HAL", "BEL", "SIEMENS", "PIDILITIND", "TRENT", "VBL",
    "GAIL", "IOC", "CHOLAFIN", "PNB", "BANKBARODA", "CANBK"
]

# మొత్తం స్కాన్ లిస్ట్ (Nifty 50 + Next 50)
NSE_STOCKS = list(dict.fromkeys(NIFTY50_STOCKS + NIFTY_NEXT50_STOCKS))

# PDH/PDL బ్యాక్‌టెస్ట్ చేసిన 10 క్రిప్టో కాయిన్స్ (Binance Pairs)
PDH_PDL_COINS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT"
]

# టాప్ 5 IST గంటలు (00:00, 01:00, 12:00, 19:00, 21:00)
TOP5_IST_HOURS = {0, 1, 12, 19, 21}

STRATEGIES = [
    "VN_SNIPER_PRO",
    "STOCKS_TYPE1_AI_FVG",
    "STOCKS_TYPE3_HYBRID",
    "STOCKS_TYPE5_15EMA_AI",
    "STOCKS_SMC_LIQUIDITY",
    "STOCKS_EMA_VWAP_RSI_FILTERED",
    "CRYPTO_24X7_SMC_AND_15EMA",
    "CRYPTO_EMA_VWAP_RSI_FILTERED",
    "CRYPTO_PDH_PDL_TOP5_IST"
]

ALERT_TIMESTAMPS = {}
ACTIVE_TRADES = {s: {} for s in STRATEGIES}
AUDIT_LOGS = {s: [] for s in STRATEGIES}
VN_SNIPER_TODAY_TRADES = []  # 3:20 PM Win/Loss ఆడిట్ కోసం ప్రత్యేక ట్రాకర్
AUDIT_SENT_TODAY = False
VN_AUDIT_SENT_TODAY = False

def send_telegram_msg(msg_text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    url = "https://api.telegram.org/bot" + TELEGRAM_BOT_TOKEN + "/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg_text, "parse_mode": "Markdown"}
    try:
        resp = requests.post(url, json=payload, timeout=6.0)
        return resp.status_code == 200
    except:
        return False

# =====================================
# COMMON TECHNICAL INDICATORS
# =====================================
def calculate_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        abs(high - prev_close),
        abs(low - prev_close)
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_vwap(df):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    tpv = tp * df["Volume"]
    if isinstance(df.index, pd.DatetimeIndex):
        dates = df.index.date
        cum_tpv = tpv.groupby(dates).cumsum()
        cum_vol = df["Volume"].groupby(dates).cumsum()
    else:
        cum_tpv = tpv.cumsum()
        cum_vol = df["Volume"].cumsum()
    return np.where(cum_vol > 0, cum_tpv / cum_vol, df["Close"])

# =========================================================
# 🔥 VN-SNIPER PRO ENGINE (VENKAT & NIDHI JOINT PROJECT)
# =========================================================
def get_vn_sniper_config(symbol):
    sym = symbol.upper()
    if "USDT" in sym or sym in ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "TRX"]:
        return {"mode": "V2", "type": "SWEEP", "use_volume": True, "label": "VN-Sniper Pro (Crypto V2 Sweep)"}
    if sym in ["NIFTY50", "BANKNIFTY", "^NSEI", "^NSEBANK"]:
        return {"mode": "V1", "type": "BREAKOUT", "use_volume": False, "label": "VN-Sniper Pro (Index V1 Breakout)"}
    if sym in ["RELIANCE", "DHANBANK"]:
        return {"mode": "V2", "type": "SWEEP", "use_volume": True, "label": "VN-Sniper Pro (V2 Sweep)"}
    if sym in NIFTY_NEXT50_STOCKS or sym in ["YATRA"]:
        return {"mode": "V2", "type": "BREAKOUT", "use_volume": True, "label": "VN-Sniper Pro (Next50 V2 Breakout)"}
    return {"mode": "V1", "type": "BREAKOUT", "use_volume": True, "label": "VN-Sniper Pro (Nifty50 V1 Breakout)"}

def compute_pdh_pdl_from_df(df):
    if df is None or len(df) < 10 or not isinstance(df.index, pd.DatetimeIndex):
        return None, None
    dates = sorted(list(set(df.index.date)))
    if len(dates) >= 2:
        prev_day = dates[-2]
        prev_df = df[df.index.date == prev_day]
        if len(prev_df) > 0:
            return float(prev_df["High"].max()), float(prev_df["Low"].min())
    return float(df["High"].iloc[:-1].max()), float(df["Low"].iloc[:-1].min())

def generate_vn_sniper_signal(df, symbol, pdh=None, pdl=None):
    if df is None or len(df) < 55:
        return None

    cfg = get_vn_sniper_config(symbol)
    d = df.copy()

    if pdh is None or pdl is None:
        pdh, pdl = compute_pdh_pdl_from_df(d)
    if pdh is None or pdl is None or pdh <= pdl:
        return None

    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["ATR"] = calculate_atr(d, 14).bfill()
    d["RSI"] = calculate_rsi(d["Close"], 14)
    d["VolMA20"] = d["Volume"].rolling(20).mean()
    d["SwingHigh"] = d["High"].rolling(5).max().shift(1)
    d["SwingLow"] = d["Low"].rolling(5).min().shift(1)

    row = d.iloc[-1]
    prev = d.iloc[-2]

    close = float(row["Close"])
    ema20 = float(row["EMA20"])
    ema50 = float(row["EMA50"])
    atr = float(row["ATR"]) if not pd.isna(row["ATR"]) and row["ATR"] > 0 else close * 0.002
    rsi = float(row["RSI"]) if not pd.isna(row["RSI"]) else 50.0
    vol = float(row["Volume"])
    vol_ma = float(row["VolMA20"]) if not pd.isna(row["VolMA20"]) else 0.0

    ema_long = ema20 > ema50
    ema_short = ema20 < ema50
    choch_long = close > float(row["SwingHigh"])
    choch_short = close < float(row["SwingLow"])

    vol_ratio = round(vol / vol_ma, 2) if vol_ma > 0 else 1.0
    vol_ok = True
    if cfg["use_volume"] and vol_ma > 0:
        vol_ok = vol >= 1.2 * vol_ma

    v2_long_ok, v2_short_ok = True, True
    if cfg["mode"] == "V2":
        candle_size = float(row["High"]) - float(row["Low"])
        candle_ok = candle_size <= 2.0 * atr
        v2_long_ok = candle_ok and (55.0 <= rsi <= 80.0)
        v2_short_ok = candle_ok and (20.0 <= rsi <= 45.0)

    signal = None
    reason_parts = []

    if cfg["type"] == "SWEEP":
        # ప్రస్తుత రోజు (Today's session) డేటాలో ఎప్పుడైనా PDH/PDL స్వీప్ జరిగిందేమో చెక్ చేయడం
        today_date = d.index[-1].date()
        today_df = d[d.index.date == today_date]
        swept_low = ((today_df["Low"] < pdl) & (today_df["Close"] > pdl)).any() and (close > pdl)
        swept_high = ((today_df["High"] > pdh) & (today_df["Close"] < pdh)).any() and (close < pdh)

        if swept_low and ema_long and choch_long and vol_ok and v2_long_ok:
            signal = "BUY (SWEEP)"
            reason_parts = [
                f"PDL ({round(pdl, 2)}) Today's Session Sweep + Close Inside",
                f"EMA20 > EMA50 (Bullish Trend)",
                f"CHoCH Break Above {round(float(row['SwingHigh']), 2)}"
            ]
        elif swept_high and ema_short and choch_short and vol_ok and v2_short_ok:
            signal = "SELL (SWEEP)"
            reason_parts = [
                f"PDH ({round(pdh, 2)}) Today's Session Sweep + Close Inside",
                f"EMA20 < EMA50 (Bearish Trend)",
                f"CHoCH Break Below {round(float(row['SwingLow']), 2)}"
            ]
    else:
        if float(prev["Close"]) <= pdh and close > pdh and ema_long and choch_long and vol_ok and v2_long_ok:
            signal = "BUY (BREAKOUT)"
            reason_parts = [
                f"PDH ({round(pdh, 2)}) Strong Breakout",
                f"EMA20 > EMA50 (Bullish Trend)",
                f"CHoCH Break Above {round(float(row['SwingHigh']), 2)}"
            ]
        elif float(prev["Close"]) >= pdl and close < pdl and ema_short and choch_short and vol_ok and v2_short_ok:
            signal = "SELL (BREAKOUT)"
            reason_parts = [
                f"PDL ({round(pdl, 2)}) Strong Breakdown",
                f"EMA20 < EMA50 (Bearish Trend)",
                f"CHoCH Break Below {round(float(row['SwingLow']), 2)}"
            ]

    if not signal:
        return None

    if cfg["use_volume"]:
        reason_parts.append(f"Vol {vol_ratio}x (>=1.2x)")
    if cfg["mode"] == "V2":
        reason_parts.append(f"RSI {round(rsi, 1)} & Candle<=2xATR")

    entry = round(close, 4)
    if "BUY" in signal:
        sl = round(float(row["Low"]), 4)
        risk = max(entry - sl, atr * 0.5)
        tp = round(entry + (2.0 * risk), 4)
    else:
        sl = round(float(row["High"]), 4)
        risk = max(sl - entry, atr * 0.5)
        tp = round(entry - (2.0 * risk), 4)

    return {
        "indicator": cfg["label"],
        "symbol": symbol,
        "signal": signal,
        "entry": entry,
        "sl": sl,
        "tp_1_2": tp,
        "risk": round(risk, 4),
        "reason": " | ".join(reason_parts),
        "pdh": round(pdh, 4),
        "pdl": round(pdl, 4),
        "rsi": round(rsi, 1),
        "vol_ratio": vol_ratio
    }

def format_vn_sniper_alert(res, is_crypto=False):
    cur = "$" if is_crypto else "₹"
    emoji = "🟢" if "BUY" in res["signal"] else "🔴"
    return (
        f"🔥 *VN-Sniper Pro Signal* 🔥\n"
        f"_(Venkat & Nidhi Smart Engine)_\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"{emoji} *Asset:* `{res['symbol']}`\n"
        f"⚙️ *Mode:* `{res['indicator']}`\n"
        f"📊 *Signal:* *{res['signal']}*\n"
        f"🎯 *Entry:* `{cur}{res['entry']}`\n"
        f"🛑 *Stop Loss:* `{cur}{res['sl']}`\n"
        f"✅ *Target (1:2 RR):* `{cur}{res['tp_1_2']}`\n"
        f"💡 *Reason:* {res['reason']}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🤝 *Powered by VN-Sniper Pro*"
    )

def record_vn_trade(res, is_crypto=False):
    """రోజువారీ 3:20 PM Win/Loss రిపోర్ట్ కోసం ట్రేడ్‌ను సేవ్ చేస్తుంది"""
    global VN_SNIPER_TODAY_TRADES
    for t in VN_SNIPER_TODAY_TRADES:
        if t["symbol"] == res["symbol"] and t["signal"] == res["signal"]:
            return
    VN_SNIPER_TODAY_TRADES.append({
        "symbol": res["symbol"],
        "signal": res["signal"],
        "entry": res["entry"],
        "sl": res["sl"],
        "tp": res["tp_1_2"],
        "is_crypto": is_crypto,
        "time": datetime.now(pytz.timezone("Asia/Kolkata")).strftime("%H:%M IST")
    })

def get_latest_price(symbol, is_crypto=False):
    try:
        if is_crypto:
            url = "https://api.binance.com/api/v3/ticker/price?symbol=" + symbol
            r = requests.get(url, timeout=4.0)
            if r.status_code == 200:
                return float(r.json()["price"])
        else:
            stk, _ = fetch_nse_candles_and_live(symbol)
            if stk:
                return float(stk["close"])
    except:
        pass
    return None

def send_vn_sniper_320_report():
    """3:20 PM IST తర్వాత VN-Sniper Pro Win/Loss లిస్ట్ పంపుతుంది"""
    if not VN_SNIPER_TODAY_TRADES:
        send_telegram_msg(
            "📋 *VN-Sniper Pro — 3:20 PM Daily Report*\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "ఈరోజు VN-Sniper Pro సెటప్‌పై ఏ ట్రేడ్స్ ఎగ్జిక్యూట్ కాలేదు."
        )
        return

    wins = 0
    losses = 0
    pending = 0
    lines = []

    for t in VN_SNIPER_TODAY_TRADES:
        cur_p = get_latest_price(t["symbol"], t["is_crypto"])
        cur_sym = "$" if t["is_crypto"] else "₹"
        status = "⏳ OPEN"
        if cur_p is not None:
            is_buy = "BUY" in t["signal"]
            if is_buy:
                if cur_p >= t["tp"] or cur_p > t["entry"]:
                    status = "✅ WIN"
                    wins += 1
                elif cur_p <= t["sl"] or cur_p < t["entry"]:
                    status = "❌ LOSS"
                    losses += 1
                else:
                    pending += 1
            else:
                if cur_p <= t["tp"] or cur_p < t["entry"]:
                    status = "✅ WIN"
                    wins += 1
                elif cur_p >= t["sl"] or cur_p > t["entry"]:
                    status = "❌ LOSS"
                    losses += 1
                else:
                    pending += 1
        else:
            pending += 1

        lines.append(
            f"{status} | `{t['symbol']}` ({t['signal']}) | Entry: `{cur_sym}{t['entry']}` | CMP: `{cur_sym}{round(cur_p, 2) if cur_p else 'N/A'}`"
        )

    total = len(VN_SNIPER_TODAY_TRADES)
    win_rate = round((wins / (wins + losses)) * 100, 1) if (wins + losses) > 0 else 0.0

    report = (
        f"📊 *VN-Sniper Pro — 3:20 PM Win/Loss Report*\n"
        f"_(Venkat & Nidhi Smart Engine)_\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📌 *Total Signals:* `{total}`\n"
        f"✅ *Wins:* `{wins}` | ❌ *Losses:* `{losses}` | ⏳ *Flat:* `{pending}`\n"
        f"🎯 *Win Rate:* `{win_rate}%`\n"
        f"──────────────────\n"
        + "\n".join(lines) +
        f"\n━━━━━━━━━━━━━━━━━━"
    )
    send_telegram_msg(report)

# =========================================================
# EXISTING: PDH / PDL LIQUIDITY SWEEP (TOP 5 IST HOURS ONLY)
# =========================================================
def fetch_binance_daily_pdh_pdl(symbol="BTCUSDT"):
    try:
        url = "https://api.binance.com/api/v3/klines?symbol=" + symbol + "&interval=1d&limit=2"
        resp = requests.get(url, timeout=4.0)
        if resp.status_code == 200:
            raw = resp.json()
            if len(raw) >= 2:
                prev_day = raw[-2]
                return float(prev_day[2]), float(prev_day[3])
    except:
        pass
    return None, None

def analyze_pdh_pdl_sweep(df_c, pdh, pdl, enforce_time_filter=True):
    if df_c is None or len(df_c) < 2 or pdh is None or pdl is None or pdh <= pdl:
        return None
    last = df_c.iloc[-1]
    candle_time_ist = df_c.index[-1]
    if enforce_time_filter and candle_time_ist.hour not in TOP5_IST_HOURS:
        return None

    h, l, c = float(last["High"]), float(last["Low"]), float(last["Close"])
    if (l < pdl) and (c > pdl) and (c < pdh):
        risk = c - l
        if risk > 0 and (pdh - c) > 0:
            return {
                "signal": "BUY", "time_ist": candle_time_ist.strftime("%H:%M IST"),
                "pdh": round(pdh, 4), "pdl": round(pdl, 4), "entry": round(c, 4),
                "stop": round(l, 4), "risk": round(risk, 4),
                "half_tp": round(c + (pdh - c) * 0.5, 4), "full_tp": round(pdh, 4),
                "tp_1_2": round(c + risk * 2.0, 4), "tp_1_3": round(c + risk * 3.0, 4)
            }
    if (h > pdh) and (c < pdh) and (c > pdl):
        risk = h - c
        if risk > 0 and (c - pdl) > 0:
            return {
                "signal": "SELL", "time_ist": candle_time_ist.strftime("%H:%M IST"),
                "pdh": round(pdh, 4), "pdl": round(pdl, 4), "entry": round(c, 4),
                "stop": round(h, 4), "risk": round(risk, 4),
                "half_tp": round(c - (c - pdl) * 0.5, 4), "full_tp": round(pdl, 4),
                "tp_1_2": round(c - risk * 2.0, 4), "tp_1_3": round(c - risk * 3.0, 4)
            }
    return None

# =========================================================
# EXISTING: EMA 9/21 + VWAP + RSI + TIME + VOL + EMA50
# =========================================================
def analyze_ema_vwap_rsi_filtered(df, is_crypto=False):
    if df is None or len(df) < 55:
        return None
    d = df.copy()
    d["EMA9"] = d["Close"].ewm(span=9, adjust=False).mean()
    d["EMA21"] = d["Close"].ewm(span=21, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["RSI"] = calculate_rsi(d["Close"], 14)
    d["VWAP"] = calculate_vwap(d)
    d["ATR"] = calculate_atr(d, 14)
    d["VolMA20"] = d["Volume"].rolling(20).mean()

    curr, prev = d.iloc[-1], d.iloc[-2]
    if not is_crypto:
        ist_now = datetime.now(pytz.timezone("Asia/Kolkata"))
        cur_mins = ist_now.hour * 60 + ist_now.minute
        if not (585 <= cur_mins <= 855):
            return None

    close, vwap = float(curr["Close"]), float(curr["VWAP"])
    ema9, ema21, ema50 = float(curr["EMA9"]), float(curr["EMA21"]), float(curr["EMA50"])
    prev_ema9, prev_ema21 = float(prev["EMA9"]), float(prev["EMA21"])
    rsi, vol, vol_ma, atr = float(curr["RSI"]), float(curr["Volume"]), float(curr["VolMA20"]), float(curr["ATR"])

    if any(pd.isna(x) for x in [close, vwap, ema9, ema21, ema50, rsi, vol, vol_ma, atr]) or atr <= 0 or vwap <= 0:
        return None
    if not (vol >= vol_ma and abs(close - vwap) / vwap <= 0.008):
        return None

    vol_ratio = round(vol / vol_ma, 2) if vol_ma > 0 else 1.0
    sl_dist = max(atr * 1.5, close * 0.0015)

    if (ema9 > ema21) and (prev_ema9 <= prev_ema21) and (close > vwap) and (close > ema50) and (rsi >= 55.0):
        return {
            "signal": "BUY", "entry": round(close, 4), "stop": round(close - sl_dist, 4),
            "target1": round(close + sl_dist, 4), "target2": round(close + sl_dist * 2.0, 4),
            "vwap": round(vwap, 4), "rsi": round(rsi, 1), "vol_ratio": vol_ratio
        }
    if (ema9 < ema21) and (prev_ema9 >= prev_ema21) and (close < vwap) and (close < ema50) and (rsi <= 45.0):
        return {
            "signal": "SELL", "entry": round(close, 4), "stop": round(close + sl_dist, 4),
            "target1": round(close - sl_dist, 4), "target2": round(close - sl_dist * 2.0, 4),
            "vwap": round(vwap, 4), "rsi": round(rsi, 1), "vol_ratio": vol_ratio
        }
    return None

# =====================================
# SMC LIQUIDITY + MSS ENGINE (CORE)
# =====================================
def get_pivots(df, window=2):
    highs, lows = [], []
    for i in range(window, len(df) - window):
        h, l = df["High"].iloc[i], df["Low"].iloc[i]
        if h > max(df["High"].iloc[i-window:i].max(), df["High"].iloc[i+1:i+window+1].max()):
            highs.append((i, h))
        if l < min(df["Low"].iloc[i-window:i].min(), df["Low"].iloc[i+1:i+window+1].min()):
            lows.append((i, l))
    return highs, lows

def find_liquidity_levels(pivots, tolerance):
    if not pivots:
        return []
    levels = []
    for i, price in pivots:
        matched = False
        for level in levels:
            if abs(price - np.mean(level["prices"])) <= tolerance:
                level["prices"].append(price)
                matched = True
                break
        if not matched:
            levels.append({"prices": [price]})
    return [float(np.mean(lvl["prices"])) for lvl in levels if len(lvl["prices"]) >= 2]

def analyze_smc_liquidity(df, lookback=80):
    if df is None or len(df) < lookback:
        return None
    df = df.copy()
    df["ATR"] = calculate_atr(df)
    last = df.iloc[-1]
    atr = last["ATR"]
    if pd.isna(atr) or atr <= 0:
        return None

    pivots_high, pivots_low = get_pivots(df.iloc[:-1])
    if not pivots_high or not pivots_low:
        return None
    recent_highs = [p for p in pivots_high if p[0] >= len(df) - 60]
    recent_lows = [p for p in pivots_low if p[0] >= len(df) - 60]
    if not recent_highs or not recent_lows:
        return None

    tolerance, buffer = atr * 0.15, atr * 0.05
    equal_highs = find_liquidity_levels(recent_highs, tolerance)
    equal_lows = find_liquidity_levels(recent_lows, tolerance)

    bsl = max(equal_highs) if equal_highs else max(p[1] for p in recent_highs)
    ssl = min(equal_lows) if equal_lows else min(p[1] for p in recent_lows)

    o, h, l, c = last["Open"], last["High"], last["Low"], last["Close"]
    strong_candle = abs(c - o) >= atr * 0.8

    if (l < ssl - buffer) and (c > ssl) and (c > recent_highs[-1][1]) and (c > o) and strong_candle:
        entry, stop = float(c), float(l - atr * 0.1)
        risk = entry - stop
        if risk > 0:
            return {
                "signal": "BUY", "entry": round(entry, 4), "stop": round(stop, 4),
                "target1": round(entry + risk, 4), "target2": round(entry + risk * 2.0, 4),
                "liquidity": round(float(ssl), 4)
            }
    if (h > bsl + buffer) and (c < bsl) and (c < recent_lows[-1][1]) and (c < o) and strong_candle:
        entry, stop = float(c), float(h + atr * 0.1)
        risk = stop - entry
        if risk > 0:
            return {
                "signal": "SELL", "entry": round(entry, 4), "stop": round(stop, 4),
                "target1": round(entry - risk, 4), "target2": round(entry - risk * 2.0, 4),
                "liquidity": round(float(bsl), 4)
            }
    return None

# =====================================
# ZERO-LAG DATA FEEDS (BINANCE & TV)
# =====================================
def get_top_momentum_crypto(limit=10):
    return list(PDH_PDL_COINS[:limit])

def fetch_binance_candles(symbol="BTCUSDT", limit=90):
    try:
        url = "https://api.binance.com/api/v3/klines?symbol=" + symbol + "&interval=5m&limit=" + str(limit)
        resp = requests.get(url, timeout=4.0)
        if resp.status_code == 200:
            raw = resp.json()
            df = pd.DataFrame(raw, columns=[
                'open_time', 'Open', 'High', 'Low', 'Close', 'Volume',
                'close_time', 'qav', 'num_trades', 'tbb', 'tbq', 'ignore'
            ])
            df['Datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True).dt.tz_convert('Asia/Kolkata')
            df.set_index('Datetime', inplace=True)
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = df[col].astype(float)
            return df[['Open', 'High', 'Low', 'Close', 'Volume']].iloc[:-1]
    except:
        pass
    return None

def fetch_nse_candles_and_live(symbol):
    live_info = None
    try:
        url = "https://scanner.tradingview.com/india/scan"
        payload = {
            "symbols": {"tickers": ["NSE:" + symbol], "query": {"types": []}},
            "columns": ["open", "high", "low", "close", "volume", "VWAP", "RSI", "EMA5", "EMA13", "EMA15"]
        }
        resp = requests.post(url, json=payload, headers={"User-Agent": "Mozilla/5.0"}, timeout=3.5)
        if resp.status_code == 200:
            d = resp.json().get('data', [])
            if d:
                v = d[0]['d']
                live_info = {
                    "open": float(v[0]), "high": float(v[1]), "low": float(v[2]),
                    "close": float(v[3]), "volume": float(v[4]),
                    "vwap": float(v[5]) if v[5] else float(v[3]),
                    "rsi": float(v[6]) if v[6] else 50.0,
                    "ema_5": float(v[7]) if v[7] else float(v[3]),
                    "ema_13": float(v[8]) if v[8] else float(v[3]),
                    "ema_15": float(v[9]) if v[9] else float(v[3])
                }
    except:
        pass

    df_candles = None
    try:
        yf_url = "https://query1.finance.yahoo.com/v8/finance/chart/" + symbol + ".NS?range=2d&interval=5m"
        r = requests.get(yf_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4.0)
        if r.status_code == 200:
            res = r.json()['chart']['result'][0]
            ts = res['timestamp']
            q = res['indicators']['quote'][0]
            df_candles = pd.DataFrame({
                "Open": q['open'], "High": q['high'],
                "Low": q['low'], "Close": q['close'], "Volume": q['volume']
            }, index=pd.to_datetime(ts, unit='s', utc=True).tz_convert('Asia/Kolkata')).dropna().iloc[:-1]
    except:
        pass
    return live_info, df_candles

def is_nse_market_open():
    ist_now = datetime.now(pytz.timezone("Asia/Kolkata"))
    if ist_now.weekday() in [5, 6]:
        return False
    cur_mins = ist_now.hour * 60 + ist_now.minute
    return 555 <= cur_mins <= 930

# =====================================
# BACKGROUND LIVE SCANNER & AUDIT LOOP
# =====================================
def background_scanner_and_audit():
    global ALERT_TIMESTAMPS, AUDIT_SENT_TODAY, VN_AUDIT_SENT_TODAY, ACTIVE_TRADES, AUDIT_LOGS, VN_SNIPER_TODAY_TRADES
    ist = pytz.timezone("Asia/Kolkata")

    while True:
        try:
            now = datetime.now(ist)

            # ఉదయం 9:00-9:15 మధ్య డేటా రీసెట్
            if now.hour == 9 and now.minute < 15:
                ALERT_TIMESTAMPS.clear()
                ACTIVE_TRADES = {s: {} for s in STRATEGIES}
                AUDIT_LOGS = {s: [] for s in STRATEGIES}
                VN_SNIPER_TODAY_TRADES = []
                AUDIT_SENT_TODAY = False
                VN_AUDIT_SENT_TODAY = False

            # 3:20 PM IST: VN-Sniper Pro Win/Loss ఆడిట్ రిపోర్ట్
            if (now.hour == 15 and now.minute >= 20) or now.hour > 15:
                if not VN_AUDIT_SENT_TODAY:
                    send_vn_sniper_320_report()
                    VN_AUDIT_SENT_TODAY = True

            curr_epoch = time.time()

            # A. 24/7 క్రిప్టో స్కాన్ (VN-Sniper Pro + PDH/PDL + EWR + SMC)
            for pair in PDH_PDL_COINS:
                df_c = fetch_binance_candles(pair, limit=90)
                if df_c is None or len(df_c) < 55:
                    continue

                pdh, pdl = fetch_binance_daily_pdh_pdl(pair)
                vn_res = generate_vn_sniper_signal(df_c, pair, pdh=pdh, pdl=pdl)
                if vn_res:
                    k_vn = "VN_CRYPTO_" + pair + "_" + vn_res["signal"]
                    if curr_epoch - ALERT_TIMESTAMPS.get(k_vn, 0) > 1800:
                        ALERT_TIMESTAMPS[k_vn] = curr_epoch
                        record_vn_trade(vn_res, is_crypto=True)
                        send_telegram_msg(format_vn_sniper_alert(vn_res, is_crypto=True))

            # B. NSE స్టాక్స్ స్కాన్ (Nifty 50 + Next 50)
            if is_nse_market_open():
                for sym in NSE_STOCKS:
                    stk, df_stk = fetch_nse_candles_and_live(sym)
                    if df_stk is not None and len(df_stk) >= 55:
                        vn_stk = generate_vn_sniper_signal(df_stk, sym)
                        if vn_stk:
                            k_vn = "VN_STK_" + sym + "_" + vn_stk["signal"]
                            if curr_epoch - ALERT_TIMESTAMPS.get(k_vn, 0) > 1800:
                                ALERT_TIMESTAMPS[k_vn] = curr_epoch
                                record_vn_trade(vn_stk, is_crypto=False)
                                send_telegram_msg(format_vn_sniper_alert(vn_stk, is_crypto=False))

            time.sleep(60)
        except Exception:
            time.sleep(30)

threading.Thread(target=background_scanner_and_audit, daemon=True).start()

# =====================================
# యాప్ SCAN బటన్ ఎండ్‌పాయింట్ (VN-Sniper Pro)
# =====================================
@application.route('/scan_top', methods=['GET'])
def scan_top():
    ist_now = datetime.now(pytz.timezone("Asia/Kolkata"))
    today_str = ist_now.strftime("%d-%b %I:%M %p")
    found_signals = []

    # 1. Nifty 50 + Next 50 స్టాక్స్ స్కాన్
    if is_nse_market_open():
        for sym in NSE_STOCKS:
            stk, df_stk = fetch_nse_candles_and_live(sym)
            if df_stk is not None and len(df_stk) >= 55:
                vn_stk = generate_vn_sniper_signal(df_stk, sym)
                if vn_stk:
                    record_vn_trade(vn_stk, is_crypto=False)
                    send_telegram_msg(format_vn_sniper_alert(vn_stk, is_crypto=False))
                    found_signals.append({
                        "date": today_str,
                        "pred": f"{sym} ({vn_stk['signal']})",
                        "actual": f"Entry: ₹{vn_stk['entry']} | SL: ₹{vn_stk['sl']} | TP: ₹{vn_stk['tp_1_2']}",
                        "accuracy": vn_stk["reason"]
                    })

    # 2. Crypto స్కాన్ (24/7)
    for pair in PDH_PDL_COINS:
        df_c = fetch_binance_candles(pair, limit=90)
        if df_c is not None and len(df_c) >= 55:
            pdh, pdl = fetch_binance_daily_pdh_pdl(pair)
            vn_c = generate_vn_sniper_signal(df_c, pair, pdh=pdh, pdl=pdl)
            if vn_c:
                record_vn_trade(vn_c, is_crypto=True)
                send_telegram_msg(format_vn_sniper_alert(vn_c, is_crypto=True))
                found_signals.append({
                    "date": today_str,
                    "pred": f"{pair} ({vn_c['signal']})",
                    "actual": f"Entry: ${vn_c['entry']} | SL: ${vn_c['sl']} | TP: ${vn_c['tp_1_2']}",
                    "accuracy": vn_c["reason"]
                })

    if found_signals:
        return jsonify(found_signals)

    send_telegram_msg(
        f"🔍 *VN-Sniper Pro Scan Complete* ({today_str})\n"
        f"ప్రస్తుతం Nifty 50, Next 50 & Crypto లో ఏదీ VN-Sniper Pro సెటప్‌లో లేదు."
    )
    return jsonify([{
        "date": today_str,
        "pred": "VN-SNIPER PRO (NO SETUP)",
        "actual": "Scanned Nifty50 + Next50 + Crypto",
        "accuracy": "Waiting for clean PDH/PDL + EMA + CHoCH"
    }])

@application.route('/vn_report', methods=['GET'])
def manual_vn_report():
    send_vn_sniper_320_report()
    return jsonify({"status": "REPORT_SENT", "total_trades": len(VN_SNIPER_TODAY_TRADES)})

@application.route('/test_telegram', methods=['GET'])
def test_telegram():
    status = send_telegram_msg("🔥 VN-Sniper Pro (Venkat & Nidhi Smart Engine) Online!")
    return jsonify({"status": "SUCCESS" if status else "FAILED"})

@application.route('/')
def home():
    return jsonify({
        "status": "ONLINE",
        "engine": "VN-Sniper Pro (Venkat & Nidhi Smart PDH-CHoCH Sniper)",
        "universe": {
            "nifty50": len(NIFTY50_STOCKS),
            "nifty_next50": len(NIFTY_NEXT50_STOCKS),
            "crypto": len(PDH_PDL_COINS)
        }
    })

if __name__ == '__main__':
    application.run(host='0.0.0.0', port=5000)
