import os
import gc
import threading
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import pytz
from flask import Flask, jsonify

app = Flask(__name__)

# ==================== CONFIG & ENV ====================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
IST = pytz.timezone("Asia/Kolkata")

# స్టాక్స్ & ఇండిసెస్ లిస్ట్ (బ్యాక్‌టెస్ట్‌లో పాజిటివ్ వచ్చిన లార్జ్-క్యాప్స్ + మీ కస్టమ్ స్టాక్స్)
STOCKS = [
    "^NSEI", "^NSEBANK",
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS", "RELIANCE.NS",
    "YATRA.NS", "DHANBANK.NS", "MMTC.NS"
]

# క్రిప్టో లిస్ట్ (Major Coins)
CRYPTOS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

scan_lock = threading.Lock()
daily_signal_lock = {}  # ఒక స్టాక్‌కు రోజుకు 1 క్లీన్ సిగ్నల్ మాత్రమే (No BUY/SELL flips)


# ==================== TELEGRAM HELPER ====================
def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing!")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        return r.status_code == 200
    except Exception as e:
        print(f"Telegram Error: {e}")
        return False


def can_alert_today(symbol, today_str):
    # పాత రోజుల డేటాను క్లీన్ చేయడం (Memory Safe)
    for k in list(daily_signal_lock.keys()):
        if k != today_str:
            del daily_signal_lock[k]
    if today_str not in daily_signal_lock:
        daily_signal_lock[today_str] = set()
    return symbol not in daily_signal_lock[today_str]


def mark_alerted_today(symbol, today_str):
    if today_str not in daily_signal_lock:
        daily_signal_lock[today_str] = set()
    daily_signal_lock[today_str].add(symbol)


def is_good_trading_time(dt_ist, is_crypto=False):
    if is_crypto:
        return True
    # శనివారం (5) మరియు ఆదివారం (6) మార్కెట్ సెలవు -> స్టాక్స్ స్కాన్ బ్లాక్
    if dt_ist.weekday() >= 5:
        return False
    hhmm = dt_ist.hour * 100 + dt_ist.minute
    return 925 <= hhmm <= 1445


# ==================== PIVOT LEVELS (S1, S2, R1, R2) ====================
def calc_pivots(prev_high, prev_low, prev_close):
    pp = (prev_high + prev_low + prev_close) / 3.0
    r1 = (2 * pp) - prev_low
    s1 = (2 * pp) - prev_high
    r2 = pp + (prev_high - prev_low)
    s2 = pp - (prev_high - prev_low)
    return round(s1, 2), round(s2, 2), round(r1, 2), round(r2, 2)


# ==================== HISTORICAL BIAS (STOCKS: 15d | CRYPTO: 3d) ====================
def get_hist_bias(df, idx, trend_val="UP", is_crypto=False, window=6, lookahead=6, max_range_pct=0.60, move_thresh=0.15, min_hist=3, min_prob=55.0):
    trends = df["Trend"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    idx_times = df.index

    # క్రిప్టో 24/7 (288 * 3 = 864 క్యాండిల్స్ = గత 3 రోజులు) | స్టాక్స్ (75 * 15 = 1125 క్యాండిల్స్ = గత 15 ట్రేడింగ్ రోజులు)
    lookback_bars = 864 if is_crypto else 1125
    start_i = max(25, idx - lookback_bars)
    max_i = idx - lookahead - 2
    if max_i <= start_i:
        return None

    up_cnt = 0
    down_cnt = 0
    matched_times = []

    for i in range(start_i, max_i):
        if trends[i] != trend_val:
            continue
        bc = closes[i]
        if bc <= 0:
            continue
        hw_max = highs[i - window + 1 : i + 1].max()
        hw_min = lows[i - window + 1 : i + 1].min()
        if (hw_max - hw_min) / bc * 100.0 > max_range_pct:
            continue
        mv = (closes[i + lookahead] - bc) / bc * 100.0
        if mv >= move_thresh:
            up_cnt += 1
            matched_times.append(idx_times[i].strftime("%d-%b %H:%M"))
        elif mv <= -move_thresh:
            down_cnt += 1
            matched_times.append(idx_times[i].strftime("%d-%b %H:%M"))

    total = up_cnt + down_cnt
    if total < min_hist:
        return None

    up_prob = (up_cnt / total) * 100.0
    down_prob = (down_cnt / total) * 100.0
    best_side = "BUY" if up_prob >= down_prob else "SELL"
    win_prob = up_prob if best_side == "BUY" else down_prob

    if win_prob < min_prob:
        return None

    if win_prob >= 80.0:
        stars = "⭐⭐⭐⭐⭐ (5/5)"
    elif win_prob >= 70.0:
        stars = "⭐⭐⭐⭐ (4/5)"
    else:
        stars = "⭐⭐⭐ (3/5)"

    return {
        "side": best_side,
        "trend": trend_val,
        "prob": round(win_prob, 1),
        "up_cnt": up_cnt,
        "down_cnt": down_cnt,
        "total": total,
        "stars": stars,
        "prev_times": ", ".join(matched_times[-3:])
    }


# ==================== COMBINED BACKTEST-PROVEN SIGNAL ENGINE ====================
def generate_vn_sniper_signal(df, symbol, is_crypto=False):
    if df is None or len(df) < 55:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)

    now_ist = datetime.now(IST)
    if not is_good_trading_time(now_ist, is_crypto=is_crypto):
        return None

    # ఇండికేటర్స్
    df["Vol_SMA20"] = df["Volume"].rolling(20).mean()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["Trend"] = np.where(df["EMA9"] > df["EMA20"], "UP",
                  np.where(df["EMA9"] < df["EMA20"], "DOWN", "FLAT"))

    df["Date"] = df.index.date
    dates = sorted(df["Date"].unique())
    if len(dates) < 2:
        return None

    today_date = dates[-1]
    prev_date = dates[-2]
    prev_df = df[df["Date"] == prev_date]
    day_df = df[df["Date"] == today_date].copy()
    if len(prev_df) < 5 or len(day_df) < 4:
        return None

    pdh = float(prev_df["High"].max())
    pdl = float(prev_df["Low"].min())
    pdc = float(prev_df["Close"].iloc[-1])

    # నేటి VWAP
    tp = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
    cum_vol = day_df["Volume"].cumsum()
    day_df["VWAP"] = np.where(cum_vol > 0, (tp * day_df["Volume"]).cumsum() / cum_vol, day_df["Close"])

    # క్లోజ్ అయిన చివరి క్యాండిల్ (iloc[-2]) -> No flickering!
    idx = len(df) - 2
    last = df.iloc[idx]
    last_time = df.index[idx]

    # పాత రోజు/హాలిడే క్యాండిల్స్‌ను కఠినంగా ఆపడం (Stocks must match today's IST date)
    if not is_crypto and last_time.date() != now_ist.date():
        return None
    if last_time.date() != today_date:
        return None

    c = float(last["Close"])
    h = float(last["High"])
    l = float(last["Low"])
    vol = float(last["Volume"])
    vol_sma = float(last["Vol_SMA20"]) if not pd.isna(last["Vol_SMA20"]) else 0.0
    ema9 = float(last["EMA9"])
    ema20 = float(last["EMA20"])
    vwap_val = float(day_df["VWAP"].iloc[-2]) if len(day_df) >= 2 else c

    # Volume > 20 SMA (ఇండెక్స్ స్పాట్‌కు వాల్యూమ్ 0 కాబట్టి మినహాయింపు)
    is_index = symbol.startswith("^")
    vol_ok = True if (is_index or vol_sma == 0) else (vol > vol_sma)
    if not vol_ok:
        return None

    bull_trend = (c > ema9 and ema9 >= ema20) and (c > vwap_val)
    bear_trend = (c < ema9 and ema9 <= ema20) and (c < vwap_val)

    # SETUP 1: PDH/PDL Sweep + Vol > 20 SMA + EMA9/20 + VWAP
    pdh_buy = bull_trend and (l < pdl and c > pdl)
    pdh_sell = bear_trend and (h > pdh and c < pdh)

    # SETUP 2: UP లేదా DOWN Trend + Sideways (చివరి 6 క్యాండిల్స్ <= 0.60%) + Hist Bias (Crypto: 3d | Stocks: 15d) + Vol>20SMA + VWAP
    c_win_high = float(df["High"].iloc[idx - 5 : idx + 1].max())
    c_win_low = float(df["Low"].iloc[idx - 5 : idx + 1].min())
    range_pct = (c_win_high - c_win_low) / c * 100.0 if c > 0 else 99.0
    current_trend = last["Trend"]
    is_sideways = (current_trend in ["UP", "DOWN"]) and (range_pct <= 0.60)
    hist = get_hist_bias(df, idx, trend_val=current_trend, is_crypto=is_crypto) if is_sideways else None

    hist_label = "3d" if is_crypto else "15d"
    chosen = None
    raw_sl_ref = None
    setup_tag = ""
    stars = ""
    hist_summary = "PDH/PDL Sweep Setup"
    prev_times = "N/A"

    if pdh_buy:
        chosen, raw_sl_ref = "BUY", l
        setup_tag = "PDL Sweep + Vol>20SMA + EMA9/20 & VWAP"
        if hist is not None and hist["side"] == "BUY":
            stars = hist["stars"]
            hist_summary = f"{hist_label} {hist['total']} matches (UP: {hist['up_cnt']} | DOWN: {hist['down_cnt']}) → {hist['prob']}%"
            prev_times = hist["prev_times"]
        else:
            stars = ""
            hist_summary = "PDH/PDL Sweep Setup"
    elif pdh_sell:
        chosen, raw_sl_ref = "SELL", h
        setup_tag = "PDH Sweep + Vol>20SMA + EMA9/20 & VWAP"
        if hist is not None and hist["side"] == "SELL":
            stars = hist["stars"]
            hist_summary = f"{hist_label} {hist['total']} matches (UP: {hist['up_cnt']} | DOWN: {hist['down_cnt']}) → {hist['prob']}%"
            prev_times = hist["prev_times"]
        else:
            stars = ""
            hist_summary = "PDH/PDL Sweep Setup"
    elif hist is not None:
        if hist["side"] == "BUY" and c > vwap_val:
            chosen, raw_sl_ref = "BUY", c_win_low
            setup_tag = f"⭐ {current_trend} Trend Sideways → Prev UP + Vol>20SMA + Above VWAP (Range {round(range_pct,2)}%)"
            stars = hist["stars"]
            hist_summary = f"{hist_label} {hist['total']} matches (UP: {hist['up_cnt']} | DOWN: {hist['down_cnt']}) → {hist['prob']}%"
            prev_times = hist["prev_times"]
        elif hist["side"] == "SELL" and c < vwap_val:
            chosen, raw_sl_ref = "SELL", c_win_high
            setup_tag = f"⭐ {current_trend} Trend Sideways → Prev DOWN + Vol>20SMA + Below VWAP (Range {round(range_pct,2)}%)"
            stars = hist["stars"]
            hist_summary = f"{hist_label} {hist['total']} matches (UP: {hist['up_cnt']} | DOWN: {hist['down_cnt']}) → {hist['prob']}%"
            prev_times = hist["prev_times"]

    if not chosen:
        return None

    # Risk-Reward (1:2 RR, కనిష్ట SL రిస్క్ 0.2%)
    entry = c
    if chosen == "BUY":
        risk = max(entry - raw_sl_ref, entry * 0.002)
        sl = entry - risk
        target = entry + (2.0 * risk)
        signal_label = "BUY (LONG)"
    else:
        risk = max(raw_sl_ref - entry, entry * 0.002)
        sl = entry + risk
        target = entry - (2.0 * risk)
        signal_label = "SELL (SHORT)"

    s1, s2, r1, r2 = calc_pivots(pdh, pdl, pdc)
    return {
        "symbol": symbol,
        "signal": signal_label,
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "target": round(target, 2),
        "pdh": round(pdh, 2),
        "pdl": round(pdl, 2),
        "s1": s1, "s2": s2, "r1": r1, "r2": r2,
        "setup_tag": setup_tag,
        "stars": stars,
        "hist_summary": hist_summary,
        "prev_times": prev_times,
        "time": last_time.strftime("%d-%b %H:%M IST")
    }


# ==================== CRYPTO DATA FETCHER (WITH FALLBACK) ====================
def fetch_crypto_5m(symbol):
    # 1. Try Binance first
    try:
        url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=5m&limit=1000"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            data = r.json()
            df = pd.DataFrame(data, columns=[
                "Open_time", "Open", "High", "Low", "Close", "Volume",
                "Close_time", "qav", "num_trades", "tbbav", "tbqav", "ignore"
            ])
            df["Datetime"] = pd.to_datetime(df["Open_time"], unit="ms", utc=True)
            df.set_index("Datetime", inplace=True)
            for c in ["Open", "High", "Low", "Close", "Volume"]:
                df[c] = df[c].astype(float)
            return df[["Open", "High", "Low", "Close", "Volume"]], "Binance"
        else:
            print(f"Binance HTTP {r.status_code} for {symbol}")
    except Exception as e:
        print(f"Binance error for {symbol}: {e}")

    # 2. Fallback: KuCoin (e.g., BTCUSDT -> BTC-USDT)
    try:
        kc_sym = symbol.replace("USDT", "-USDT")
        url = f"https://api.kucoin.com/api/v1/market/candles?type=5min&symbol={kc_sym}"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            res_json = r.json()
            if res_json.get("code") == "200000" and res_json.get("data"):
                raw = res_json["data"]
                df = pd.DataFrame(raw, columns=[
                    "Open_time", "Open", "Close", "High", "Low", "Volume", "Turnover"
                ])
                df["Datetime"] = pd.to_datetime(df["Open_time"].astype(int), unit="s", utc=True)
                df.set_index("Datetime", inplace=True)
                df.sort_index(inplace=True)
                for c in ["Open", "High", "Low", "Close", "Volume"]:
                    df[c] = df[c].astype(float)
                return df[["Open", "High", "Low", "Close", "Volume"]], "KuCoin"
    except Exception as e:
        print(f"KuCoin error for {symbol}: {e}")

    # 3. Fallback: Yahoo Finance (e.g., BTCUSDT -> BTC-USD)
    try:
        yf_sym = symbol.replace("USDT", "-USD")
        df = yf.download(yf_sym, period="5d", interval="5m", progress=False, auto_adjust=False)
        if df is not None and len(df) > 55:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df[["Open", "High", "Low", "Close", "Volume"]], "Yahoo"
    except Exception as e:
        print(f"Yahoo fallback error for {symbol}: {e}")

    return None, "FAILED"


# ==================== SCANNERS (RENDER MEMORY SAFE) ====================
def scan_all_markets():
    if not scan_lock.acquire(blocking=False):
        return {"status": "skipped", "reason": "Scan already running"}

    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    alerts = []
    try:
        # 1. Stocks Scan (కేవలం ట్రేడింగ్ రోజు & టైమ్‌లో మాత్రమే)
        if is_good_trading_time(now_ist, is_crypto=False):
            for sym in STOCKS:
                if not can_alert_today(sym, today_str):
                    continue
                df = None
                try:
                    df = yf.download(sym, period="15d", interval="5m", progress=False, auto_adjust=False)
                    res = generate_vn_sniper_signal(df, sym, is_crypto=False)
                    if res:
                        mark_alerted_today(sym, today_str)
                        msg = (
                            f"🎯 <b>VN-SNIPER PRO (COMBINED)</b> {res['stars']}\n"
                            f"📌 <b>{res['symbol']}</b> | <b>{res['signal']}</b>\n"
                            f"⏰ Closed Candle: {res['time']}\n"
                            f"━━━━━━━━━━━━━━━━\n"
                            f"🎯 Entry: <code>{res['entry']}</code>\n"
                            f"🛑 SL: <code>{res['sl']}</code>\n"
                            f"✅ Target (1:2): <code>{res['target']}</code>\n"
                            f"━━━━━━━━━━━━━━━━\n"
                            f"📊 <b>Setup:</b> {res['setup_tag']}\n"
                            f"🕰️ <b>History:</b> {res['hist_summary']}\n"
                            f"🕒 <b>Prev Times:</b> {res['prev_times']}\n"
                            f"📈 PDH: {res['pdh']} | PDL: {res['pdl']}\n"
                            f"🛡️ S1: {res['s1']} | S2: {res['s2']} | R1: {res['r1']} | R2: {res['r2']}"
                        )
                        send_telegram(msg)
                        alerts.append(res)
                except Exception as e:
                    print(f"Stock scan error {sym}: {e}")
                finally:
                    if df is not None:
                        del df
                    gc.collect()

        # 2. Crypto Scan (24/7)
        for sym in CRYPTOS:
            if not can_alert_today(sym, today_str):
                continue
            df = None
            try:
                df, src = fetch_crypto_5m(sym)
                res = generate_vn_sniper_signal(df, sym, is_crypto=True)
                if res:
                    mark_alerted_today(sym, today_str)
                    msg = (
                        f"🪙 <b>VN-SNIPER CRYPTO (COMBINED)</b> {res['stars']}\n"
                        f"📌 <b>{res['symbol']}</b> | <b>{res['signal']}</b> ({src})\n"
                        f"⏰ Closed Candle: {res['time']}\n"
                        f"🎯 Entry: <code>{res['entry']}</code>\n"
                        f"🛑 SL: <code>{res['sl']}</code>\n"
                        f"✅ Target (1:2): <code>{res['target']}</code>\n"
                        f"📊 <b>Setup:</b> {res['setup_tag']}\n"
                        f"🕰️ <b>History:</b> {res['hist_summary']}\n"
                        f"🕒 <b>Prev Times:</b> {res['prev_times']}"
                    )
                    send_telegram(msg)
                    alerts.append(res)
            except Exception as e:
                print(f"Crypto scan error {sym}: {e}")
            finally:
                if df is not None:
                    del df
                gc.collect()

        return {"status": "ok", "alerts_sent": len(alerts), "time": datetime.now(IST).strftime("%H:%M:%S IST")}
    finally:
        scan_lock.release()
        gc.collect()


# ==================== FLASK ROUTES ====================
@app.route("/")
def home():
    return jsonify({
        "app": "VN-Sniper Pro v5 (Combined Backtest-Proven - Stocks 15d / Crypto 3d + Multi-Source Fallback + Holiday Safe)",
        "strategy": "PDH/PDL Sweep + UP/DOWN Sideways (⭐ Prev UP/DOWN) + Vol>20SMA + VWAP",
        "routes": ["/", "/scan", "/scan_top", "/ping", "/test_telegram", "/debug_crypto"],
        "time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    })


@app.route("/scan")
@app.route("/scan_top")
def run_scan():
    return jsonify(scan_all_markets())


@app.route("/ping")
def ping():
    return jsonify({"status": "alive", "time_ist": datetime.now(IST).strftime("%H:%M:%S IST")})


@app.route("/test_telegram")
def test_telegram():
    ok = send_telegram("✅ <b>VN-Sniper Pro v5 Test:</b> Stocks 15d / Crypto 3d UP/DOWN Sideways + Multi-Source Fallback + Weekend/Holiday Block Active!")
    return jsonify({"telegram_sent": ok})


@app.route("/debug_crypto")
def debug_crypto():
    report = {}
    for sym in CRYPTOS:
        df, src = fetch_crypto_5m(sym)
        if df is None or len(df) < 55:
            report[sym] = {"source": src, "status": "NO DATA"}
            continue
        res = generate_vn_sniper_signal(df, sym, is_crypto=True)
        last_close = round(float(df["Close"].iloc[-2]), 2)
        last_vol = round(float(df["Volume"].iloc[-2]), 2)
        vol_sma = round(float(df["Volume"].rolling(20).mean().iloc[-2]), 2)
        report[sym] = {
            "source": src,
            "candles": len(df),
            "last_close": last_close,
            "vol_ok": last_vol > vol_sma,
            "vol": last_vol,
            "vol_sma20": vol_sma,
            "signal": res["signal"] if res else "No setup matched"
        }
    return jsonify(report)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
