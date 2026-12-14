#!/usr/bin/env python3
"""Motor de señales XAU/USD (M5) -> ntfy.sh.  Uso: python signals.py [run|test|once]"""
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ============================ CONFIG ============================
SYMBOL = "XAU/USD"
SESSIONS = [((7, 0), (11, 0)), ((12, 30), (16, 30))]  # horas UTC
OVERLAP = ((13, 0), (16, 0))                          # solape Londres/NY
MIN_SCORE = 70
MAX_SIGNALS_PER_SESSION = 3
COOLDOWN_MIN = 15
NEWS_WINDOW_MIN = 30
VALID_CANDLES = 2        # velas M5 de validez de la señal
TIME_STOP_CANDLES = 4    # salida por tiempo
TD_KEY = os.environ.get("TWELVEDATA_KEY", "")
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
CALC_URL = os.environ.get("CALC_URL", "")
CAPITAL = float(os.environ.get("CAPITAL") or 0)        # saldo de tu cuenta
RISK_PCT = float(os.environ.get("RISK_PCT") or 1)      # % de riesgo por operación
FX = float(os.environ.get("FX_USD") or 1)              # USD por 1 de tu divisa (EUR ~ 1.05)
OZ_PER_LOT = float(os.environ.get("OZ_PER_LOT") or 100)
NEWS_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
MADRID = ZoneInfo("Europe/Madrid")
UTC = timezone.utc


def log(*a):
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


# ============================ DATOS ============================
def fetch(interval, size, minutes):
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params=dict(symbol=SYMBOL, interval=interval, outputsize=size,
                    timezone="UTC", order="ASC", apikey=TD_KEY),
        timeout=20,
    )
    j = r.json()
    if "values" not in j:
        raise RuntimeError(j.get("message", str(j)))
    df = pd.DataFrame(j["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime")[["open", "high", "low", "close"]].astype(float).sort_index()
    if df.index[-1] + timedelta(minutes=minutes) > datetime.now(UTC):
        df = df.iloc[:-1]  # descarta la vela en formación
    return df


_cache = {}


def get(interval, size, minutes, ttl_min):
    c = _cache.get(interval)
    if c and time.time() - c[0] < ttl_min * 60:
        return c[1]
    df = fetch(interval, size, minutes)
    _cache[interval] = (time.time(), df)
    time.sleep(1)
    return df


def load_news():
    try:
        ev = requests.get(NEWS_URL, timeout=15).json()
        return [(datetime.fromisoformat(e["date"]).astimezone(UTC), e.get("title", ""))
                for e in ev if e.get("country") == "USD" and e.get("impact") == "High"]
    except Exception as ex:
        log("calendario de noticias no disponible:", ex)
        return None


def news_block(events, now):
    for t, title in events or []:
        if abs((now - t).total_seconds()) <= NEWS_WINDOW_MIN * 60:
            return title
    return None


# ========================== INDICADORES ==========================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# =========================== ESTRATEGIA ===========================
def build(side, entry, m5, a):
    if side == 1:
        sl = m5.low.iloc[-5:].min() - 0.2 * a
        dist = entry - sl
    else:
        sl = m5.high.iloc[-5:].max() + 0.2 * a
        dist = sl - entry
    if dist > 1.8 * a:
        return None  # stop demasiado ancho
    if dist < 1.0 * a:
        dist = 1.0 * a
        sl = entry - side * dist
    return dict(sl=sl, tp1=entry + side * 1.5 * dist, tp2=entry + side * 2.0 * dist, dist=dist)


def evaluate(m5, m15, h1, now):
    c = m5.close
    a = atr(m5)
    an = a.iloc[-1]
    pct = (a.iloc[-200:] <= an).mean()
    if not 0.30 <= pct <= 0.90:
        return None, f"ATR percentil {pct:.2f} fuera de rango"

    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    r = rsi(c)
    l, p = m5.iloc[-1], m5.iloc[-2]
    entry = float(l.close)

    h1c = h1.close
    h1e200, h1e50 = ema(h1c, 200), ema(h1c, 50)
    if h1c.iloc[-1] > h1e200.iloc[-1] and h1e50.iloc[-1] > h1e50.iloc[-4]:
        h1b = 1
    elif h1c.iloc[-1] < h1e200.iloc[-1] and h1e50.iloc[-1] < h1e50.iloc[-4]:
        h1b = -1
    else:
        h1b = 0
    m15c = m15.close
    m15e20, m15e50 = ema(m15c, 20), ema(m15c, 50)
    if m15e20.iloc[-1] > m15e50.iloc[-1] and m15c.iloc[-1] > m15e50.iloc[-1]:
        m15b = 1
    elif m15e20.iloc[-1] < m15e50.iloc[-1] and m15c.iloc[-1] < m15e50.iloc[-1]:
        m15b = -1
    else:
        m15b = 0

    # niveles de liquidez: rango asiático de hoy y máx/mín del día anterior
    dates = m5.index.date
    today = now.date()
    asian = m5[(dates == today) & (m5.index.hour < 7)]
    prev_days = sorted(set(dates) - {today})
    prev = m5[dates == prev_days[-1]] if prev_days else m5.iloc[0:0]
    highs = [float(x.high.max()) for x in (asian, prev) if len(x)]
    lows = [float(x.low.min()) for x in (asian, prev) if len(x)]

    in_overlap = hm(OVERLAP[0]) <= now.hour * 60 + now.minute < hm(OVERLAP[1])
    sess_pts = 10 if in_overlap else 5
    best, why = None, "sin setup"

    for side in (1, -1):
        if h1b == -side:
            continue
        htf = (15 if h1b == side else 5) + (10 if m15b == side else 5)

        # ---- Setup A: pullback a favor de tendencia ----
        if m15b == side:
            if side == 1:
                struct = e9.iloc[-1] > e21.iloc[-1] > e50.iloc[-1]
                touched = (m5.low.iloc[-3:] <= e21.iloc[-3:] + 0.25 * an).any()
                trig = l.close > l.open and l.close > e9.iloc[-1]
                rsi_ok = 45 <= r.iloc[-1] <= 65 and r.iloc[-1] > r.iloc[-2]
            else:
                struct = e9.iloc[-1] < e21.iloc[-1] < e50.iloc[-1]
                touched = (m5.high.iloc[-3:] >= e21.iloc[-3:] - 0.25 * an).any()
                trig = l.close < l.open and l.close < e9.iloc[-1]
                rsi_ok = 35 <= r.iloc[-1] <= 55 and r.iloc[-1] < r.iloc[-2]
            if struct and touched and trig and rsi_ok:
                lv = build(side, entry, m5, an)
                if lv:
                    opp = [x for x in (highs if side == 1 else lows) if (x - entry) * side > 0]
                    room = min(abs(x - entry) for x in opp) if opp else 1e9
                    liq = 15 if room >= 1.5 * lv["dist"] else 0
                    score = htf + 15 + 15 + 10 + liq + 10 + sess_pts
                    if best is None or score > best["score"]:
                        best = dict(score=score, side=side, setup="Pullback", entry=entry, atr=an, **lv)

        # ---- Setup B: barrido de liquidez ----
        levels = lows if side == 1 else highs
        if side == 1:
            swept = any(m5.low.iloc[-2:].min() < L - 0.1 * an and l.close > L for L in levels)
            engulf = l.close > l.open and l.close > p.high
            rsi_ok = r.iloc[-6:].min() < 40 and r.iloc[-1] > r.iloc[-2]
        else:
            swept = any(m5.high.iloc[-2:].max() > L + 0.1 * an and l.close < L for L in levels)
            engulf = l.close < l.open and l.close < p.low
            rsi_ok = r.iloc[-6:].max() > 60 and r.iloc[-1] < r.iloc[-2]
        if swept and engulf and rsi_ok and m15b != -side:
            lv = build(side, entry, m5, an)
            if lv:
                score = htf + 15 + 15 + 10 + 15 + 10 + sess_pts
                if best is None or score > best["score"]:
                    best = dict(score=score, side=side, setup="Barrido de liquidez", entry=entry, atr=an, **lv)

    if best and best["score"] >= MIN_SCORE:
        return best, f"señal {best['setup']} score {best['score']}"
    if best:
        return None, f"score {best['score']} < {MIN_SCORE}"
    return None, why


# ============================ ALERTAS ============================
def notify(title, msg, priority=3, tags=None, click=True):
    body = {"topic": NTFY_TOPIC, "title": title, "message": msg,
            "priority": priority, "tags": tags or []}
    if CALC_URL and click:
        body["click"] = CALC_URL
        body["actions"] = [{"action": "view", "label": "Calcular lote", "url": CALC_URL}]
    requests.post("https://ntfy.sh", json=body, timeout=15).raise_for_status()


def send_signal(s, candle_close):
    buy = s["side"] == 1
    d = s["dist"]
    valid = (candle_close + timedelta(minutes=5 * VALID_CANDLES)).astimezone(MADRID)
    tstop = (candle_close + timedelta(minutes=5 * TIME_STOP_CANDLES)).astimezone(MADRID)
    cancel = s["entry"] + s["side"] * 0.3 * s["atr"]
    conf = "Alta" if s["score"] >= 85 else "Media-alta"
    title = f"{'🟢 COMPRA' if buy else '🔴 VENTA'} XAU/USD · {s['score']}/100"
    lot_line = ""
    if CAPITAL > 0:
        risk_usd = CAPITAL * FX * RISK_PCT / 100
        lot = int(risk_usd / (d * OZ_PER_LOT) * 100) / 100
        if lot < 0.01:
            lot = 0.01
            real = 0.01 * d * OZ_PER_LOT / FX
            lot_line = f"LOTE: 0.01 (⚠️ arriesga {real:.2f} = {real / CAPITAL * 100:.1f}% de tu capital)\n"
        else:
            lot_line = f"LOTE: {lot:.2f} (riesgo {RISK_PCT:g}%)\n"
    dist_line = f"Desde TU precio: SL a {d:.2f} · TP1 a {1.5 * d:.2f} · TP2 a {2 * d:.2f}\n"
    msg = (
        f"{'COMPRA (BUY)' if buy else 'VENTA (SELL)'} XAU/USD · M5\n"
        f"{lot_line}"
        f"Entrada: {s['entry']:.2f}\n"
        f"SL: {s['sl']:.2f} ({d:.2f} USD)\n"
        f"TP1: {s['tp1']:.2f} (+{1.5 * d:.2f}) 1.5R\n"
        f"TP2: {s['tp2']:.2f} (+{2 * d:.2f}) 2R\n"
        f"Válida hasta {valid:%H:%M} (hora España)\n"
        f"Anular si el precio {'supera' if buy else 'baja de'} {cancel:.2f}\n"
        f"Salida por tiempo: {tstop:%H:%M}\n"
        f"Confianza: {s['score']}/100 ({conf}) · {s['setup']}\n"
        f"{dist_line}"
    )
    notify(title, msg, priority=4, tags=["green_circle" if buy else "red_circle"])


# ============================ EJECUCIÓN ============================
def hm(t):
    return t[0] * 60 + t[1]


def at(now, t):
    return now.replace(hour=t[0], minute=t[1], second=0, microsecond=0)


def run():
    now = datetime.now(UTC)
    if now.weekday() >= 5:
        log("fin de semana: nada que hacer")
        return
    sess = next(((at(now, s), at(now, e)) for s, e in SESSIONS if now < at(now, e)), None)
    if not sess:
        log("no quedan sesiones hoy")
        return
    start, end = sess
    news = load_news()
    if news is None:
        notify("⚠️ Sin filtro de noticias", "No pude cargar el calendario. Evita operar cerca de datos USD de alto impacto.", click=False)
    while datetime.now(UTC) < start:
        time.sleep(20)
    log("sesión activa hasta", end.strftime("%H:%M"), "UTC")

    sent, last_sent, errors = 0, None, 0
    while True:
        now = datetime.now(UTC)
        nxt = now.replace(second=0, microsecond=0) + timedelta(minutes=5 - now.minute % 5)
        time.sleep(max(1, (nxt + timedelta(seconds=8) - now).total_seconds()))
        now = datetime.now(UTC)
        if now >= end:
            break
        try:
            title = news_block(news, now)
            if title:
                log("bloqueado por noticia:", title)
                continue
            if sent >= MAX_SIGNALS_PER_SESSION:
                continue
            if last_sent and (now - last_sent).total_seconds() < COOLDOWN_MIN * 60:
                continue
            m5 = get("5min", 600, 5, 4)
            if now - m5.index[-1] > timedelta(minutes=12):
                log("datos desactualizados (mercado cerrado?)")
                continue
            m15 = get("15min", 300, 15, 14)
            h1 = get("1h", 260, 60, 55)
            sig, why = evaluate(m5, m15, h1, now)
            log(why)
            if sig:
                send_signal(sig, m5.index[-1] + timedelta(minutes=5))
                sent += 1
                last_sent = now
            errors = 0
        except Exception as ex:
            errors += 1
            log("error:", ex)
            if errors == 3:
                notify("⚠️ Error del sistema", str(ex)[:200], click=False)
    log("sesión terminada. Señales enviadas:", sent)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if not TD_KEY or not NTFY_TOPIC:
        sys.exit("Faltan TWELVEDATA_KEY y/o NTFY_TOPIC")
    if mode == "test":
        price = get("5min", 50, 5, 0).close.iloc[-1]
        notify("✅ Prueba XAU/USD", f"Conexión correcta. Último cierre M5: {price:.2f}")
        log("notificación de prueba enviada")
    elif mode == "once":
        now = datetime.now(UTC)
        sig, why = evaluate(get("5min", 600, 5, 0), get("15min", 300, 15, 0), get("1h", 260, 60, 0), now)
        log(why, sig)
    else:
        run()


if __name__ == "__main__":
    main()
