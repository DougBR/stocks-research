"""
Walk-forward backtest — Estratégia v3:
  - Sempre vende no fim do período (sem carryover)
  - Stop loss fixo: -5% da entrada (corta perda a qualquer momento)
  - Trailing stop que só ativa após +4%:
      cruza 4% → stop em +3.5%
      cruza 5% → stop em +4.0%
      cruza N% (N≥5) → stop em +(N-1)%
  - Entre 0% e +4%: só o stop loss de -5% protege
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import warnings
warnings.filterwarnings("ignore")

TICKERS_B3 = [
    "ABEV3","ALOS3","ALPA4","ASAI3","AURE3","B3SA3","BBAS3","BBDC3","BBDC4","BBSE3",
    "BEEF3","BPAC11","BRAP4","BRKM5","BRSR6","CAML3","CBAV3","CEAB3","CMIG4","CMIN3",
    "COGN3","CPFE3","CSAN3","CSMG3","CSNA3","CVCB3","CXSE3","CYRE3","DXCO3","ECOR3",
    "EGIE3","EMBR3","ENEV3","ENGI11","EQTL3","EVEN3","EZTC3","FESA4","FLRY3","GGBR4",
    "GOAU4","GRND3","HAPV3","HYPE3","IGTI11","IRBR3","ISAE4","ITSA4","ITUB4","JBSS3",
    "JHSF3","KEPL3","KLBN11","LEVE3","LIGT3","LJQQ3","LOGG3","LREN3","LWSA3","MDIA3",
    "MGLU3","MILS3","MLAS3","MOVI3","MRVE3","MULT3","MYPK3","NEOE3","ODPV3","ORVR3",
    "PCAR3","PETR3","PETR4","PNVL3","POMO4","POSI3","PRIO3","QUAL3","RADL3","RAIL3",
    "RAIZ4","RDOR3","RECV3","RENT3","ROMI3","SANB11","SBSP3","SEER3","SIMH3","SLCE3",
    "SMTO3","SUZB3","TAEE11","TASA4","TEND3","TGMA3","TIMS3","TOTS3","UGPA3","UNIP6",
    "USIM5","VALE3","VBBR3","VIVT3","VLID3","VVEO3","WEGE3","WIZC3","YDUQ3",
]
IBOV       = "^BVSP"
MIN_VOL    = 500_000
INITIAL    = 10_000.0
ACTIVATION = 4      # trailing stop só ativa após +4%
STOP_LOSS  = -5     # stop loss fixo abaixo da entrada


# ── Indicadores técnicos ────────────────────────────────────────────────────

def pct_change(close, days):
    tgt = close.index[-1] - pd.Timedelta(days=days)
    sub = close[close.index >= tgt]
    if len(sub) < 2: return None
    try: return (float(close.iloc[-1]) - float(sub.iloc[0])) / float(sub.iloc[0]) * 100
    except: return None

def calc_rsi(close, p=14):
    d  = close.diff()
    g  = d.clip(lower=0).ewm(alpha=1/p, min_periods=p).mean()
    l  = (-d.clip(upper=0)).ewm(alpha=1/p, min_periods=p).mean()
    rs = g / l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def score_at(close, volume, ibov_1w, ibov_52w):
    if len(close) < 30: return None
    w1 = pct_change(close, 7); m1 = pct_change(close, 30); y1 = pct_change(close, 365)
    rsi_s  = calc_rsi(close)
    rsi    = float(rsi_s.iloc[-1]) if not rsi_s.empty else None
    rsi_up = (rsi > float(rsi_s.iloc[-4])) if rsi and len(rsi_s) >= 4 else None
    ema21  = close.ewm(span=21, adjust=False).mean()
    price  = float(close.iloc[-1])
    above  = price > float(ema21.iloc[-1])
    cross  = above and len(close) >= 6 and float(close.iloc[-6]) < float(ema21.iloc[-6])
    v10 = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else None
    v90 = float(volume.iloc[-90:].mean()) if len(volume) >= 90 else None
    vr  = (v10/v90) if (v10 and v90 and v90 > 0) else None
    accel = (w1 > m1/4) if (w1 and m1 and m1 != 0) else None
    s = 0
    if y1 and ibov_52w:
        d = y1 - ibov_52w
        if d > 50: s += 2
        elif d > 20: s += 1
    if w1 and ibov_1w:
        d = w1 - ibov_1w
        if d > 2: s += 2
        elif d > 0: s += 1
    if rsi:
        z = 35 <= rsi <= 55
        if z and rsi_up: s += 2
        elif z: s += 1
    if cross: s += 2
    elif above: s += 1
    if vr:
        if vr >= 1.5: s += 2
        elif vr >= 1.2: s += 1
    if accel: s += 1
    return {"ticker": None, "price": price, "1W": w1, "1M": m1, "52W": y1,
            "RSI": rsi, "cross_ema": cross, "above_ema": above, "vol_ratio": vr,
            "vs_ibov": (y1-ibov_52w) if (y1 and ibov_52w) else None, "score": s}

def screener_at(raw, period_start, top_n=5):
    as_of    = pd.Timestamp(period_start) - pd.Timedelta(days=1)
    ibov_cl  = raw["Close"][IBOV][:as_of].dropna()
    ibov_1w  = pct_change(ibov_cl, 7)
    ibov_52w = pct_change(ibov_cl, 365)
    results  = []
    for ticker in TICKERS_B3:
        sym = ticker + ".SA"
        try:
            cl = raw["Close"][sym][:as_of].dropna()
            vo = raw["Volume"][sym][:as_of].dropna()
        except: continue
        if len(cl) < 30: continue
        if float(vo.iloc[-10:].mean()) < MIN_VOL if len(vo) >= 10 else True: continue
        t = score_at(cl, vo, ibov_1w, ibov_52w)
        if t is None: continue
        t["ticker"] = ticker
        results.append(t)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


# ── Trailing stop simulation ────────────────────────────────────────────────

def trailing_stop_pct(milestone):
    """Return trailing stop % for a given milestone.
    Activates at ACTIVATION%, first stop 0.5% below, then 1% below each subsequent %.
    """
    if milestone < ACTIVATION: return None
    if milestone == ACTIVATION: return float(ACTIVATION) - 0.5   # 3.5% for activation=4
    return float(milestone - 1)

def simulate(raw, ticker, p_start, p_end, capital):
    sym = ticker + ".SA"
    try:
        op = raw["Open"][sym]; hi = raw["High"][sym]
        lo = raw["Low"][sym];  cl = raw["Close"][sym]
    except: return None

    mask = (cl.index.date >= p_start) & (cl.index.date <= p_end)
    df   = pd.DataFrame({"o": op[mask], "h": hi[mask], "l": lo[mask], "c": cl[mask]}).dropna()
    if df.empty: return None

    entry      = float(df.iloc[0]["o"])
    shares     = capital / entry
    stop_loss  = entry * (1 + STOP_LOSS / 100)   # absolute price floor

    milestone  = 0        # highest 1%-milestone crossed (starts below ACTIVATION)
    stop_pct   = None     # trailing stop level (None = not yet active)
    days_held  = 0

    sold = False; sell_px = None; sell_dt = None; sell_why = None

    for ts, row in df.iterrows():
        days_held += 1
        h = float(row["h"]); l = float(row["l"])

        # 1. Update milestones from today's high (ACTIVATION% upward)
        nxt = max(milestone + 1, ACTIVATION)
        while h >= entry * (1 + nxt / 100):
            milestone = nxt
            nxt += 1
        stop_pct = trailing_stop_pct(milestone)

        # 2. Determine active stop price
        if stop_pct is not None:
            active_stop = entry * (1 + stop_pct / 100)   # trailing (always > stop_loss)
        else:
            active_stop = stop_loss                        # fixed -5% floor

        # 3. Trigger if Low hits active stop
        if l <= active_stop:
            sell_px  = active_stop
            sell_dt  = ts.date()
            if stop_pct is not None:
                sell_why = f"trailing stop +{stop_pct:.1f}% (após máx +{milestone}%)"
            else:
                sell_why = f"stop loss {STOP_LOSS}%"
            sold = True
            break

    if not sold:
        sell_px = float(df.iloc[-1]["c"])
        sell_dt = df.index[-1].date()
        if milestone >= ACTIVATION:
            sell_why = f"fim do período (trailing stop +{stop_pct:.1f}% não atingido)"
        else:
            sell_why = f"fim do período (nunca chegou a +{ACTIVATION}%)"

    gain_pct = (sell_px - entry) / entry * 100
    return {
        "ticker": ticker, "entry": entry, "stop_loss": stop_loss,
        "sell_price": sell_px, "sell_date": sell_dt,
        "sell_reason": sell_why, "max_milestone": milestone, "stop_pct": stop_pct,
        "gain_pct": gain_pct, "capital_in": capital,
        "capital_out": round(shares * sell_px, 2), "days_held": days_held,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def build_periods():
    ps, s = [], date(2026, 2, 2)
    while s < date(2026, 5, 31):
        ps.append((s, min(s + timedelta(days=13), date(2026, 5, 29))))
        s += timedelta(days=14)
    return ps

def run():
    periods = build_periods()
    print("Baixando histórico (jan/2025 → hoje)...")
    syms = [t + ".SA" for t in TICKERS_B3] + [IBOV]
    raw  = yf.download(syms, start="2025-01-01", end="2026-05-31",
                       auto_adjust=True, progress=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    capital = INITIAL
    records = []

    w = 112
    print(f"\n{'='*w}")
    print(f"WALK-FORWARD v3  —  Stop Loss -{abs(STOP_LOSS)}% | Trailing Stop ativa em +{ACTIVATION}%  (sem carryover)")
    print(f"{'='*w}")

    for idx, (p_start, p_end) in enumerate(periods):
        partial = p_end >= date(2026, 5, 25)
        label   = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"

        ibov_mask = (raw["Close"][IBOV].index.date >= p_start) & \
                    (raw["Close"][IBOV].index.date <= p_end)
        ibov_s = raw["Close"][IBOV][ibov_mask].dropna()
        ibov_r = (float(ibov_s.iloc[-1])-float(ibov_s.iloc[0]))/float(ibov_s.iloc[0])*100 \
                  if len(ibov_s)>=2 else 0.0

        top = screener_at(raw, p_start, top_n=5)
        if not top: continue
        pick1, pick2 = top[0]["ticker"], (top[1]["ticker"] if len(top)>1 else top[0]["ticker"])

        cap1 = round(capital * 0.60, 2)
        cap2 = round(capital * 0.40, 2)

        r1 = simulate(raw, pick1, p_start, p_end, cap1)
        r2 = simulate(raw, pick2, p_start, p_end, cap2)
        if not r1 or not r2: continue

        capital = r1["capital_out"] + r2["capital_out"]
        port_pct = (capital - INITIAL) / INITIAL * 100

        records.append({"idx": idx+1, "start": p_start, "end": p_end, "partial": partial,
                         "pick1": pick1, "r1": r1, "pick2": pick2, "r2": r2,
                         "top5": [t["ticker"] for t in top],
                         "capital": capital, "port_pct": port_pct, "ibov_r": ibov_r})

        star = "*" if partial else ""
        top5_str = ", ".join(f"{t['ticker']}({t['score']})" for t in top)
        print(f"\n{'─'*w}")
        print(f"  PER {idx+1}{star}  [{label}]   IBOV: {ibov_r:+.1f}%   Portfólio: R${capital:,.0f} ({port_pct:+.1f}%)")
        print(f"  Top 5: {top5_str}")
        print()

        def show(r, w_pct):
            mx  = r["max_milestone"]
            bar = ("▓"*mx + "░"*(max(0,8-mx)))[:8] if mx > 0 else "░░░░░░░░"
            gain_sym = "✓" if r["gain_pct"] > 0 else ("✗" if r["gain_pct"] < -1 else "~")
            print(f"  {w_pct}%  {r['ticker']:6}  entrada R${r['entry']:>7.2f}  "
                  f"máx +{mx:>2}%  [{bar}]  "
                  f"→ {gain_sym} {r['gain_pct']:>+6.2f}%  ({r['sell_reason']:<45})  "
                  f"R${r['capital_in']:>7,.0f} → R${r['capital_out']:>7,.0f}")

        show(r1, 60)
        show(r2, 40)

    # ── Comparison table ────────────────────────────────────────────────────
    print(f"\n\n{'='*w}")
    print("RESUMO  —  v3: stop loss -5% | trailing stop ativa em +4%")
    print(f"{'='*w}")
    print(f"\n{'Per':>3}  {'Período':>12}  {'60%':>6}  {'Ganho60%':>10}  {'40%':>6}  {'Ganho40%':>10}  "
          f"{'Portfólio':>11}  {'IBOV%':>7}  {'Max%60':>7}  {'Max%40':>7}")
    print(f"{'─'*w}")

    ibov_cum_start = None
    for rec in records:
        r1, r2 = rec["r1"], rec["r2"]
        star  = "*" if rec["partial"] else " "
        label = f"{rec['start'].strftime('%d/%m')}–{rec['end'].strftime('%d/%m')}"
        print(f"{rec['idx']:>3}{star} {label:>12}  {r1['ticker']:>6}  {r1['gain_pct']:>+9.2f}%  "
              f"{r2['ticker']:>6}  {r2['gain_pct']:>+9.2f}%  "
              f"R${rec['capital']:>8,.0f}  {rec['ibov_r']:>+6.1f}%  "
              f"+{r1['max_milestone']:>2}% máx  +{r2['max_milestone']:>2}% máx")

    print(f"{'─'*w}")

    # IBOV buy-and-hold
    ib_cl = raw["Close"][IBOV]
    ib_s  = ib_cl[ib_cl.index.date >= periods[0][0]].dropna()
    ib_e  = ib_cl[ib_cl.index.date <= periods[-1][1]].dropna()
    ibov_bh = (float(ib_e.iloc[-1])-float(ib_s.iloc[0]))/float(ib_s.iloc[0])*100 if len(ib_s) and len(ib_e) else 0

    final    = records[-1]["capital"] if records else INITIAL
    fin_pct  = (final - INITIAL) / INITIAL * 100
    hits1    = sum(1 for r in records if r["r1"]["gain_pct"] >= ACTIVATION)
    hits2    = sum(1 for r in records if r["r2"]["gain_pct"] >= ACTIVATION)
    best1    = max((r["r1"]["gain_pct"] for r in records), default=0)
    best2    = max((r["r2"]["gain_pct"] for r in records), default=0)
    worst1   = min((r["r1"]["gain_pct"] for r in records), default=0)
    worst2   = min((r["r2"]["gain_pct"] for r in records), default=0)
    avg_gain = np.mean([r["r1"]["gain_pct"] + r["r2"]["gain_pct"] for r in records]) if records else 0

    n = len(records)
    print(f"\n  Capital inicial:        R$ {INITIAL:>10,.2f}")
    print(f"  Capital final:          R$ {final:>10,.2f}   {fin_pct:>+.2f}%")
    print(f"  IBOV buy-and-hold:                         {ibov_bh:>+.2f}%")
    print(f"  Alpha vs IBOV:                             {fin_pct - ibov_bh:>+.2f}pp")
    print()
    print(f"  Períodos com ganho ≥ +{ACTIVATION}%: 60%: {hits1}/{n}  |  40%: {hits2}/{n}")
    print(f"  Melhor resultado:          60%: {best1:>+.2f}%  |  40%: {best2:>+.2f}%")
    print(f"  Pior resultado:            60%: {worst1:>+.2f}%  |  40%: {worst2:>+.2f}%")
    print(f"  Ganho médio por período (soma das 2 posições): {avg_gain/2:>+.2f}%")
    print()

    # Max milestone distribution
    all_mx = [r["r1"]["max_milestone"] for r in records] + [r["r2"]["max_milestone"] for r in records]
    print(f"  Distribuição de máximas atingidas:")
    for mx in sorted(set(all_mx)):
        c = all_mx.count(mx)
        bar = "█" * c
        label = f"+{mx}%" if mx > 0 else "<+2%"
        print(f"    {label:>6}  {bar}  ({c}x)")
    print(f"\n  * período incompleto/em andamento\n")


if __name__ == "__main__":
    run()
