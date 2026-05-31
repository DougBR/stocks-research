import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

TICKERS_B3 = [
    "ABEV3","ALOS3","ALPA4","AMAR3","AMBP3","AMER3","ANIM3","ARML3",
    "ASAI3","AURE3","AZUL4","B3SA3","BBAS3","BBDC3","BBDC4","BBSE3",
    "BEEF3","BPAC11","BPAN4","BRAP4","BRFS3","BRKM5","BRSR6","CAML3",
    "CASH3","CBAV3","CCRO3","CEAB3","CIEL3","CMIG4","CMIN3","COGN3",
    "CPFE3","CPLE6","CRFB3","CSAN3","CSMG3","CSNA3","CVCB3","CXSE3",
    "CYRE3","DXCO3","ECOR3","EGIE3","ELET3","ELET6","EMBR3","ENAT3",
    "ENEV3","ENGI11","EQTL3","ESPA3","EVEN3","EZTC3","FESA4","FLRY3",
    "GGBR4","GOAU4","GOLL4","GRND3","GUAR3","HAPV3","HYPE3","IGTI11",
    "IRBR3","ISAE4","ITSA4","ITUB4","JBSS3","JHSF3","KEPL3","KLBN11",
    "LEVE3","LIGT3","LJQQ3","LOGG3","LREN3","LWSA3","MBLY3","MDIA3",
    "MEEI3","MGLU3","MILS3","MLAS3","MOVI3","MRFG3","MRVE3","MULT3",
    "MYPK3","NEOE3","NTCO3","ODPV3","OMGE3","ONCO3","ORVR3","PCAR3",
    "PETR3","PETR4","PETZ3","PNVL3","POMO4","POSI3","PRIO3","PTBL3",
    "QUAL3","RADL3","RAIL3","RAIZ4","RDOR3","RECV3","RENT3","ROMI3",
    "SANB11","SBSP3","SEER3","SIMH3","SLCE3","SMFT3","SMTO3","SOMA3",
    "SUZB3","TAEE11","TASA4","TEND3","TGMA3","TIMS3","TOTS3","TPVT3",
    "TRPL4","UGPA3","UNIP6","USIM5","VALE3","VBBR3","VIVT3","VLID3",
    "VVEO3","WEGE3","WIZC3","YDUQ3",
]

IBOV_TICKER = "^BVSP"
MIN_AVG_VOLUME = 500_000
FUNDAMENTALS_TOP_N = 40  # only fetch fundamentals for top N by technical score


# ── Technical indicators ──────────────────────────────────────────────────────

def period_change(close, days):
    target = close.index[-1] - timedelta(days=days)
    past = close[close.index >= target]
    if len(past) < 2:
        return None
    try:
        return (float(close.iloc[-1]) - float(past.iloc[0])) / float(past.iloc[0]) * 100
    except:
        return None

def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_ema(close, period):
    return close.ewm(span=period, adjust=False).mean()

def technicals(close, volume):
    if len(close) < 30:
        return None

    w1  = period_change(close, 7)
    m1  = period_change(close, 30)
    m3  = period_change(close, 90)
    y1  = period_change(close, 365)

    rsi_series = calc_rsi(close)
    rsi        = float(rsi_series.iloc[-1]) if not rsi_series.empty else None
    rsi_prev   = float(rsi_series.iloc[-4]) if len(rsi_series) >= 4 else None
    rsi_rising = (rsi > rsi_prev) if (rsi and rsi_prev) else None

    ema21      = calc_ema(close, 21)
    price      = float(close.iloc[-1])
    above_ema  = price > float(ema21.iloc[-1])
    # fresh cross: price above EMA now but was below 5 sessions ago
    cross_ema  = above_ema and (float(close.iloc[-6]) < float(ema21.iloc[-6]) if len(close) >= 6 else False)

    high_52w   = float(close.rolling(252).max().iloc[-1])
    dist_high  = (price - high_52w) / high_52w * 100  # negative = below high

    vol_10d    = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else None
    vol_90d    = float(volume.iloc[-90:].mean()) if len(volume) >= 90 else None
    vol_ratio  = (vol_10d / vol_90d) if (vol_10d and vol_90d and vol_90d > 0) else None

    accel      = (w1 > (m1 / 4)) if (w1 is not None and m1 is not None and m1 != 0) else None

    return {
        "price": price, "1W": w1, "1M": m1, "3M": m3, "52W": y1,
        "RSI": rsi, "rsi_rising": rsi_rising,
        "above_ema21": above_ema, "cross_ema21": cross_ema,
        "dist_52h": dist_high,
        "vol_ratio": vol_ratio,
        "accel": accel,
        "avg_vol": vol_10d,
    }


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_technical(t, ibov):
    s = 0
    y1   = t.get("52W")
    ibov_y1 = ibov.get("52W")
    w1   = t.get("1W")
    ibov_w1 = ibov.get("1W")
    rsi  = t.get("RSI")

    # 52W vs IBOV (2pts)
    if y1 is not None and ibov_y1 is not None:
        diff = y1 - ibov_y1
        if diff > 50:   s += 2
        elif diff > 20: s += 1

    # 1W vs IBOV — momentum agora (2pts)
    if w1 is not None and ibov_w1 is not None:
        diff_w = w1 - ibov_w1
        if diff_w > 2:   s += 2
        elif diff_w > 0: s += 1

    # RSI 35–55 e subindo (2pts)
    if rsi is not None:
        in_zone = 35 <= rsi <= 55
        if in_zone and t.get("rsi_rising"): s += 2
        elif in_zone:                        s += 1

    # EMA21 (2pts): fresh cross = 2, apenas acima = 1
    if t.get("cross_ema21"):  s += 2
    elif t.get("above_ema21"): s += 1

    # Volume ratio (2pts)
    vr = t.get("vol_ratio")
    if vr is not None:
        if vr >= 1.5:  s += 2
        elif vr >= 1.2: s += 1

    # Momentum acceleration (1pt)
    if t.get("accel"): s += 1

    return s

def score_fundamental(info):
    s = 0
    def g(k):
        v = info.get(k)
        try:
            f = float(v)
            return None if f != f else f
        except:
            return None

    roe  = (g("returnOnEquity") or 0) * 100 if g("returnOnEquity") else None
    beta = g("beta")

    # ROE > 10% (1pt)
    if roe and roe > 10: s += 1

    # Beta 0.5–1.5 (1pt)
    if beta and 0.5 <= beta <= 1.5: s += 1

    return s, {
        "PL":     g("trailingPE"),
        "PVP":    g("priceToBook"),
        "ROE":    roe,
        "Margem": (g("profitMargins") or 0) * 100 if g("profitMargins") else None,
        "Beta":   beta,
        "MktCap": g("marketCap"),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_screener():
    print(f"\nB3 Swing Trade Screener  [{datetime.now().strftime('%Y-%m-%d %H:%M')}]")
    print(f"Universo: {len(TICKERS_B3)} tickers\n")

    # IBOV reference
    ibov_raw  = yf.Ticker(IBOV_TICKER).history(period="1y")
    ibov_perf = {
        "1W":  period_change(ibov_raw["Close"], 7),
        "1M":  period_change(ibov_raw["Close"], 30),
        "3M":  period_change(ibov_raw["Close"], 90),
        "52W": period_change(ibov_raw["Close"], 365),
    }

    # Batch download
    print("Baixando histórico (batch)...")
    yf_syms = [t + ".SA" for t in TICKERS_B3]
    raw = yf.download(yf_syms, period="1y", auto_adjust=True, progress=True)

    # Phase 1 — technical screening
    print("\nCalculando indicadores técnicos...")
    phase1 = []
    for ticker in TICKERS_B3:
        sym = ticker + ".SA"
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                close  = raw["Close"][sym].dropna()
                volume = raw["Volume"][sym].dropna()
            else:
                close  = raw["Close"].dropna()
                volume = raw["Volume"].dropna()
        except:
            continue

        if len(close) < 30:
            continue
        avg_vol = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else 0
        if avg_vol < MIN_AVG_VOLUME:
            continue

        t = technicals(close, volume)
        if t is None:
            continue
        t["ticker"] = ticker
        t["tech_score"] = score_technical(t, ibov_perf)
        phase1.append(t)

    phase1.sort(key=lambda x: x["tech_score"], reverse=True)
    print(f"  {len(phase1)} tickers passaram o filtro de volume")

    # Phase 2 — fundamentals for top N only
    top_tech = phase1[:FUNDAMENTALS_TOP_N]
    print(f"\nBaixando fundamentos para top {len(top_tech)} tickers...")
    results = []
    for i, t in enumerate(top_tech):
        print(f"  [{i+1:2d}/{len(top_tech)}] {t['ticker']}", end="\r")
        try:
            info = yf.Ticker(t["ticker"] + ".SA").info
        except:
            info = {}
        f_score, f_data = score_fundamental(info)
        row = {**t, **f_data, "fund_score": f_score, "score": t["tech_score"] + f_score}
        results.append(row)

    results.sort(key=lambda x: x["score"], reverse=True)

    # ── Display ──────────────────────────────────────────────────────────────
    def fp(v, d=1):
        try:
            f = float(v)
            return f"{f:+.{d}f}%" if f == f else "  N/A"
        except:
            return "  N/A"

    def fn(v, d=1):
        try:
            f = float(v)
            return f"{f:.{d}f}" if f == f else "N/A"
        except:
            return "N/A"

    def fv(v):
        try:
            f = float(v)
            return f"{f:.1f}x" if f == f else " N/A"
        except:
            return " N/A"

    w = 125
    print(f"\n\n{'─'*w}")
    hdr = (f"{'Ticker':<8} {'Preço':>7}  {'1W':>7} {'1M':>7} {'3M':>8} {'52W':>8} {'vsIBOV':>8}"
           f"  {'RSI':>5} {'EMA21':>6} {'VolR':>5} {'52Whi%':>7}"
           f"  {'P/L':>5} {'ROE':>7} {'Marg':>7} {'Beta':>5}  {'Score':>5}")
    print(hdr)
    print(f"{'─'*w}")

    ibov_y1 = ibov_perf.get("52W") or 0
    ibov_w1 = ibov_perf.get("1W") or 0

    for r in results:
        ema_tag  = "CROSS" if r.get("cross_ema21") else ("acima" if r.get("above_ema21") else "abaixo")
        rsi_tag  = f"{fn(r['RSI'], 0)}{'↑' if r.get('rsi_rising') else '↓'}" if r.get("RSI") else "N/A"
        vs_ibov  = (r.get("52W") or 0) - ibov_y1

        print(
            f"{r['ticker']:<8} {r['price']:>7.2f}"
            f"  {fp(r['1W']):>8} {fp(r['1M']):>8} {fp(r['3M']):>8} {fp(r['52W']):>8} {fp(vs_ibov):>8}"
            f"  {rsi_tag:>6} {ema_tag:>6} {fv(r.get('vol_ratio')):>5} {fp(r.get('dist_52h')):>8}"
            f"  {fn(r.get('PL')):>5} {fp(r.get('ROE')):>8} {fp(r.get('Margem')):>8} {fn(r.get('Beta')):>5}"
            f"  {int(r['score']):>4}"
        )

    print(f"{'─'*w}")
    print(f"\nIBOV:          {'':>7}  {fp(ibov_perf['1W']):>8} {fp(ibov_perf['1M']):>8} {fp(ibov_perf['3M']):>8} {fp(ibov_perf['52W']):>8}")
    print()
    print("Score (max 13): 52W vs IBOV(2) + 1W vs IBOV(2) + RSI zona+direção(2) + EMA21(2) + Volume ratio(2) + Aceleração(1) + ROE(1) + Beta(1)")
    print()


if __name__ == "__main__":
    run_screener()
