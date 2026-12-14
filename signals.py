#!/usr/bin/env python3
"""Escáner multi-activo (M5) -> ntfy.sh.  Uso: python signals.py [run|test|demo|once]"""
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ============================ CONFIG ============================
MIN_SCORE = 60            # modo práctica. Sube a 70 cuando pases a dinero real
MAX_SIGNALS_PER_JOB = 6
COOLDOWN_MIN = 15         # espera entre señales del mismo activo
NEWS_WINDOW_MIN = 30
VALID_MIN = 5             # minutos que dura válida la señal
TIME_STOP_MIN = 20        # cerrar a mano pasado este tiempo
PRACTICE_LOT = "0.01"     # volumen mínimo, para practicar
OVERLAP = ((13, 0), (16, 0))
TD_KEY = os.environ.get("TWELVEDATA_KEY", "")
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
NEWS_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
MADRID = ZoneInfo("Europe/Madrid")
UTC = timezone.utc

# Ventana de escaneo (horas UTC), lunes a viernes. Dos tramos seguidos de 5,5 h
# (el límite gratis de GitHub es 6 h por ejecución). En España (invierno): 08:00-19:00
WD = (0, 1, 2, 3, 4)
FX_WIN = [(WD, (7, 0), (12, 30)), (WD, (12, 30), (18, 0))]

# td = nombre en Twelve Data, mt5 = nombre que buscarás en MT5 (puede variar según bróker)
WATCH = [
    dict(td="XAU/USD", mt5="XAUUSD", name="ORO", dec=2, cur=("USD",), win=FX_WIN),
    dict(td="GBP/USD", mt5="GBPUSD", name="LIBRA/DÓLAR", dec=5, cur=("GBP", "USD"), win=FX_WIN),
    dict(td="USD/JPY", mt5="USDJPY", name="DÓLAR/YEN", dec=3, cur=("USD", "JPY"), win=FX_WIN),
]
CALL_GAP = 2  # segundos entre llamadas (3 activos = 3 llamadas, bajo el límite de 8 por minuto)


def log(*a):
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def hm(t):
    return t[0] * 60 + t[1]


def at(now, t):
    return now.replace(hour=t[0], minute=t[1], second=0, microsecond=0)


# ============================ DATOS ============================
def fetch_m5(sym):
    j = {}
    for attempt in (1, 2):
        r = requests.get(
            "https://api.twelvedata.com/time_series",
            params=dict(symbol=sym, interval="5min", outputsize=3000,
                        timezone="UTC", order="ASC", apikey=TD_KEY),
            timeout=40,
        )
        j = r.json()
        if "values" in j:
            break
        msg = str(j.get("message", j))
        if attempt == 1 and ("credits" in msg.lower() or j.get("code") == 429):
            log("límite por minuto alcanzado, espero 62 s")
            time.sleep(62)
            continue
        break
    if "values" not in j:
        raise RuntimeError(f"{sym}: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime")[["open", "high", "low", "close"]].astype(float).sort_index()
    if df.index[-1] + timedelta(minutes=5) > datetime.now(UTC):
        df = df.iloc[:-1]  # descarta la vela en formación
    return df


def resample(m5, rule, minutes):
    o = m5.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    end = m5.index[-1] + timedelta(minutes=5)
    return o[o.index + timedelta(minutes=minutes) <= end]


def load_news():
    try:
        ev = requests.get(NEWS_URL, timeout=15).json()
        return [(datetime.fromisoformat(e["date"]).astimezone(UTC), e.get("country"), e.get("title", ""))
                for e in ev if e.get("impact") == "High" and e.get("country") in ("USD", "EUR", "GBP", "JPY")]
    except Exception as ex:
        log("calendario de noticias no disponible:", ex)
        return None


def news_block(events, now, curs):
    for t, cur, title in events or []:
        if cur in curs and abs((now - t).total_seconds()) <= NEWS_WINDOW_MIN * 60:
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
        return None
    if dist < 1.0 * a:
        dist = 1.0 * a
        sl = entry - side * dist
    return dict(sl=sl, tp1=entry + side * 1.5 * dist, tp2=entry + side * 2.0 * dist, dist=dist)


def evaluate(m5, m15, h1, now):
    if len(m5) < 250 or len(m15) < 60 or len(h1) < 30:
        return None, "pocos datos"
    c = m5.close
    a = atr(m5)
    an = a.iloc[-1]
    pct = (a.iloc[-200:] <= an).mean()
    if not 0.30 <= pct <= 0.90:
        return None, f"volatilidad fuera de rango (percentil {pct:.2f})"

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

    dates = m5.index.date
    today = now.date()
    asian = m5[(dates == today) & (m5.index.hour < 7)]
    prev_days = sorted(set(dates) - {today})
    prev = m5[dates == prev_days[-1]] if prev_days else m5.iloc[0:0]
    highs = [float(x.high.max()) for x in (asian, prev) if len(x)]
    lows = [float(x.low.min()) for x in (asian, prev) if len(x)]

    in_overlap = hm(OVERLAP[0]) <= now.hour * 60 + now.minute < hm(OVERLAP[1])
    sess_pts = 10 if in_overlap else 5
    best = None

    for side in (1, -1):
        if h1b == -side:
            continue
        htf = (15 if h1b == side else 5) + (10 if m15b == side else 5)

        # Setup A: pullback a favor de tendencia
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

        # Setup B: barrido de liquidez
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
        return best, f"SEÑAL {best['setup']} puntuación {best['score']}"
    if best:
        return None, f"puntuación {best['score']} < {MIN_SCORE}"
    return None, "sin setup"


# ============================ ALERTAS ============================
def notify(title, msg, priority=3, tags=None):
    body = {"topic": NTFY_TOPIC, "title": title, "message": msg,
            "priority": priority, "tags": tags or []}
    requests.post("https://ntfy.sh", json=body, timeout=15).raise_for_status()


def send_signal(sym, s, now, example=False):
    buy = s["side"] == 1
    d, dec = s["dist"], sym["dec"]

    def f(x):
        return f"{x:.{dec}f}"

    valid = (now + timedelta(minutes=VALID_MIN)).astimezone(MADRID)
    tstop = (now + timedelta(minutes=TIME_STOP_MIN)).astimezone(MADRID)
    cancel = s["entry"] + s["side"] * 0.3 * s["atr"]
    word = "COMPRAR" if buy else "VENDER"
    sign = "−" if buy else "+"
    sign_tp = "+" if buy else "−"
    head = "⚠️ EJEMPLO DE ENTRENAMIENTO (no es señal real)\n" if example else "PRÁCTICA EN DEMO. COPIA ESTO EN MT5:\n"
    title = f"{'🟢' if buy else '🔴'} {word} {sym['name']} ({sym['mt5']})"
    if not example:
        title += f" · {s['score']}/100"
    msg = (
        f"{head}"
        f"1) Símbolo: {sym['mt5']}\n"
        f"2) Acción: {word}\n"
        f"3) Volumen: {PRACTICE_LOT}\n"
        f"4) Stop Loss: {f(s['sl'])}\n"
        f"5) Take Profit: {f(s['tp1'])}\n"
        f"Tienes hasta las {valid:%H:%M} (hora España) para abrirla.\n"
        f"Si tu precio actual es otro: SL = tu precio {sign} {f(d)} · TP = tu precio {sign_tp} {f(1.5 * d)}\n"
        f"No la abras si el precio {'supera' if buy else 'baja de'} {f(cancel)}.\n"
        f"Si sigue abierta a las {tstop:%H:%M}, ciérrala a mano.\n"
        f"Precio de referencia: {f(s['entry'])}"
    )
    if not example:
        msg += f"\nConfianza: {s['score']}/100 · {s['setup']}"
    notify(title, msg, priority=3 if example else 4, tags=["green_circle" if buy else "red_circle"])


# ============================ EJECUCIÓN ============================
def is_active(sym, now):
    t = now.hour * 60 + now.minute
    return any(now.weekday() in d and hm(s) <= t < hm(e) for d, s, e in sym["win"])


def current_window(now):
    ws = [(at(now, s), at(now, e)) for d, s, e in FX_WIN
          if now.weekday() in d and now < at(now, e)]
    return min(ws) if ws else None


def run():
    now = datetime.now(UTC)
    w = current_window(now)
    if not w:
        log("no quedan ventanas de escaneo hoy")
        return
    start, end = w
    if start - now > timedelta(minutes=25):
        log("la próxima ventana empieza en más de 25 min; salgo")
        return
    events = load_news()
    if events is None:
        notify("⚠️ Sin filtro de noticias", "No pude cargar el calendario. Evita operar cerca de datos importantes.")
    while datetime.now(UTC) < start:
        time.sleep(20)
    log("ventana activa hasta", end.strftime("%H:%M"), "UTC")
    names = ", ".join(x["mt5"] for x in WATCH if any(now.weekday() in d for d, _, _ in x["win"]))
    notify("🟢 Escáner activo",
           f"Vigilando hasta las {end.astimezone(MADRID):%H:%M} (hora España).\nActivos: {names}.\n"
           "Si no hay oportunidades, no llegará ninguna alerta: es normal.", priority=2)

    last, sent, errors, scans, near = {}, 0, 0, 0, ("", 0)
    while True:
        now = datetime.now(UTC)
        nxt = now.replace(second=0, microsecond=0) + timedelta(minutes=5 - now.minute % 5)
        time.sleep(max(1, (nxt + timedelta(seconds=8) - now).total_seconds()))
        if datetime.now(UTC) >= end:
            break
        for sym in WATCH:
            now = datetime.now(UTC)
            if now >= end or sent >= MAX_SIGNALS_PER_JOB:
                break
            if not is_active(sym, now):
                continue
            title = news_block(events, now, sym["cur"])
            if title:
                log(sym["td"], "bloqueado por noticia:", title)
                continue
            if sym["td"] in last and (now - last[sym["td"]]).total_seconds() < COOLDOWN_MIN * 60:
                continue
            try:
                m5 = fetch_m5(sym["td"])
                if now - m5.index[-1] > timedelta(minutes=12):
                    log(sym["td"], "datos antiguos (mercado cerrado?)")
                    continue
                sig, why = evaluate(m5, resample(m5, "15min", 15), resample(m5, "1h", 60), now)
                log(sym["td"], why)
                scans += 1
                if why.startswith("puntuación") and int(why.split()[1]) > near[1]:
                    near = (sym["mt5"], int(why.split()[1]))
                if sig:
                    send_signal(sym, sig, now)
                    sent += 1
                    last[sym["td"]] = now
                errors = 0
            except Exception as ex:
                errors += 1
                log("error:", ex)
                if errors == 3:
                    notify("⚠️ Error del sistema", str(ex)[:200])
            finally:
                time.sleep(CALL_GAP)
    log("ventana terminada. Señales enviadas:", sent)
    extra = f"\nMás cerca estuvo {near[0]} con {near[1]} puntos (mínimo {MIN_SCORE})." if near[1] else ""
    notify("🔵 Ventana terminada",
           f"Señales enviadas: {sent}. Revisiones hechas: {scans}.{extra}", priority=2)


def demo():
    """Envía alertas de EJEMPLO con precios reales, para ensayar el proceso ya."""
    for td in ("XAU/USD", "GBP/USD"):
        sym = next(x for x in WATCH if x["td"] == td)
        m5 = fetch_m5(td)
        a = atr(m5).iloc[-1]
        entry = float(m5.close.iloc[-1])
        d = 1.2 * a
        s = dict(side=1, entry=entry, atr=a, dist=d, sl=entry - d, tp1=entry + 1.5 * d, tp2=entry + 2 * d)
        send_signal(sym, s, datetime.now(UTC), example=True)
        log("ejemplo enviado:", td)
        time.sleep(CALL_GAP)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if not TD_KEY or not NTFY_TOPIC:
        sys.exit("Faltan TWELVEDATA_KEY y/o NTFY_TOPIC")
    if mode == "test":
        price = fetch_m5("XAU/USD").close.iloc[-1]
        notify("✅ Prueba del sistema", f"Conexión correcta. Último cierre M5 del oro: {price:.2f}")
        log("notificación de prueba enviada")
    elif mode == "demo":
        demo()
    elif mode == "once":
        now = datetime.now(UTC)
        for sym in WATCH:
            m5 = fetch_m5(sym["td"])
            sig, why = evaluate(m5, resample(m5, "15min", 15), resample(m5, "1h", 60), now)
            log(sym["td"], why)
            time.sleep(CALL_GAP)
    else:
        run()


if __name__ == "__main__":
    main()
