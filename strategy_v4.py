"""
Walk-forward backtest — Estratégia v4:
  - Stop loss fixo: -8% da entrada
  - Trailing stop ativa em +4%:
      cruza 4% → stop em +3.5%
      cruza 5% → stop em +4.0%
      cruza N% (N≥5) → stop em +(N-1)%
  - Carryover inteligente: ao fim do período, mantém a posição se o screener
    do próximo período ainda recomenda aquela ação (top 2). Se não, vende no fechamento.
  - 60-40 aplicado apenas sobre capital disponível (não rebalanceia posições carregadas)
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
ACTIVATION = 4      # trailing stop ativa após +4%
STOP_LOSS  = -8     # stop loss fixo (% abaixo da entrada)


# ── Indicadores técnicos ────────────────────────────────────────────────────

def pct_change(close, days):
    tgt = close.index[-1] - pd.Timedelta(days=days)
    sub = close[close.index >= tgt]
    if len(sub) < 2: return None
    try: return (float(close.iloc[-1]) - float(sub.iloc[0])) / float(sub.iloc[0]) * 100
    except: return None

def score_at(close, volume, ibov_1w, ibov_52w):
    if len(close) < 30: return None
    w1 = pct_change(close, 7); m1 = pct_change(close, 30); y1 = pct_change(close, 365)
    rsi_s = close.diff().pipe(lambda d: pd.Series(
        100 - 100/(1 + d.clip(lower=0).ewm(alpha=1/14,min_periods=14).mean() /
                   (-d.clip(upper=0)).ewm(alpha=1/14,min_periods=14).mean().replace(0,np.nan)),
        index=close.index))
    rsi    = float(rsi_s.iloc[-1]) if not rsi_s.empty else None
    rsi_up = (rsi > float(rsi_s.iloc[-4])) if rsi and len(rsi_s)>=4 else None
    ema21  = close.ewm(span=21, adjust=False).mean()
    price  = float(close.iloc[-1])
    above  = price > float(ema21.iloc[-1])
    cross  = above and len(close)>=6 and float(close.iloc[-6]) < float(ema21.iloc[-6])
    v10 = float(volume.iloc[-10:].mean()) if len(volume)>=10 else None
    v90 = float(volume.iloc[-90:].mean()) if len(volume)>=90 else None
    vr  = (v10/v90) if (v10 and v90 and v90>0) else None
    accel = (w1 > m1/4) if (w1 and m1 and m1!=0) else None
    s = 0
    if y1 and ibov_52w:
        d = y1-ibov_52w
        if d>50: s+=2
        elif d>20: s+=1
    if w1 and ibov_1w:
        d = w1-ibov_1w
        if d>2: s+=2
        elif d>0: s+=1
    if rsi:
        z = 35<=rsi<=55
        if z and rsi_up: s+=2
        elif z: s+=1
    if cross: s+=2
    elif above: s+=1
    if vr:
        if vr>=1.5: s+=2
        elif vr>=1.2: s+=1
    if accel: s+=1
    return {"ticker": None, "score": s, "price": price, "1W": w1, "52W": y1,
            "RSI": rsi, "cross_ema": cross, "vol_ratio": vr}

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
        if len(vo) >= 10 and float(vo.iloc[-10:].mean()) < MIN_VOL: continue
        t = score_at(cl, vo, ibov_1w, ibov_52w)
        if t is None: continue
        t["ticker"] = ticker
        results.append(t)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


# ── Trailing stop ────────────────────────────────────────────────────────────

def trailing_stop_pct(milestone):
    if milestone < ACTIVATION: return None
    if milestone == ACTIVATION: return float(ACTIVATION) - 0.5   # 3.5%
    return float(milestone - 1)


# ── Simulate one position ────────────────────────────────────────────────────

def simulate(raw, ticker, p_start, p_end, capital, was_carried=False):
    sym = ticker + ".SA"
    try:
        op = raw["Open"][sym]; hi = raw["High"][sym]
        lo = raw["Low"][sym];  cl = raw["Close"][sym]
    except: return None

    mask = (cl.index.date >= p_start) & (cl.index.date <= p_end)
    df   = pd.DataFrame({"o":op[mask],"h":hi[mask],"l":lo[mask],"c":cl[mask]}).dropna()
    if df.empty: return None

    entry      = float(df.iloc[0]["o"])
    shares     = capital / entry
    stop_floor = entry * (1 + STOP_LOSS / 100)

    milestone = 0; stop_pct = None; days_held = 0
    sold = False; sell_px = None; sell_dt = None; sell_why = None

    for ts, row in df.iterrows():
        days_held += 1
        h = float(row["h"]); l = float(row["l"])

        # Advance milestones from today's high
        nxt = max(milestone + 1, ACTIVATION)
        while h >= entry * (1 + nxt / 100):
            milestone = nxt; nxt += 1
        stop_pct = trailing_stop_pct(milestone)

        active_stop = entry * (1 + stop_pct/100) if stop_pct is not None else stop_floor

        if l <= active_stop:
            sell_px  = active_stop
            sell_dt  = ts.date()
            sell_why = (f"trailing stop +{stop_pct:.1f}% (após máx +{milestone}%)"
                        if stop_pct is not None else f"stop loss {STOP_LOSS}%")
            sold = True
            break

    survived = not sold
    if not sold:
        sell_px  = float(df.iloc[-1]["c"])
        sell_dt  = df.index[-1].date()
        sell_why = ("fim do período" if milestone < ACTIVATION
                    else f"fim do período (trailing stop +{stop_pct:.1f}% não atingido)")

    gain_pct = (sell_px - entry) / entry * 100
    return {
        "ticker": ticker, "entry": entry, "sell_price": sell_px, "sell_date": sell_dt,
        "sell_reason": sell_why, "max_milestone": milestone, "stop_pct": stop_pct,
        "gain_pct": gain_pct, "capital_in": capital, "capital_out": round(shares*sell_px,2),
        "days_held": days_held, "survived": survived, "was_carried": was_carried,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def build_periods():
    ps, s = [], date(2026, 2, 2)
    while s < date(2026, 5, 31):
        ps.append((s, min(s+timedelta(days=13), date(2026, 5, 29))))
        s += timedelta(days=14)
    return ps

def run():
    periods = build_periods()
    print("Baixando histórico (jan/2025 → hoje)...")
    syms = [t+".SA" for t in TICKERS_B3] + [IBOV]
    raw  = yf.download(syms, start="2025-01-01", end="2026-06-01",
                       auto_adjust=True, progress=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    # Pre-compute all screener results (one per period + one lookahead)
    print("Rodando screener em cada período...")
    screeners = {}
    for p_start, _ in periods:
        screeners[p_start] = screener_at(raw, p_start, top_n=5)
    # Lookahead for last period: use same result (no next period)

    capital   = INITIAL
    carry     = {}   # {ticker: capital_value} – positions surviving into next period
    records   = []

    w = 118
    print(f"\n{'='*w}")
    print(f"WALK-FORWARD v4  —  Stop Loss {STOP_LOSS}% | Trailing stop em +{ACTIVATION}% | Carryover por screener")
    print(f"{'='*w}")

    for idx, (p_start, p_end) in enumerate(periods):
        partial = p_end >= date(2026, 5, 25)
        label   = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"

        top = screeners[p_start]
        if not top: continue
        pick1 = top[0]["ticker"]
        pick2 = top[1]["ticker"] if len(top)>1 else top[0]["ticker"]

        # ── Resolve capitals ────────────────────────────────────────────────
        p1_carried = pick1 in carry
        p2_carried = pick2 in carry

        if p1_carried and p2_carried:
            cap1, cap2 = carry[pick1], carry[pick2]
        elif p1_carried:
            cap1 = carry[pick1]
            cap2 = max(capital - cap1, 0)
        elif p2_carried:
            cap2 = carry[pick2]
            cap1 = max(capital - cap2, 0)
        else:
            cap1 = round(capital * 0.60, 2)
            cap2 = round(capital * 0.40, 2)

        # ── Simulate ────────────────────────────────────────────────────────
        r1 = simulate(raw, pick1, p_start, p_end, cap1, was_carried=p1_carried)
        r2 = simulate(raw, pick2, p_start, p_end, cap2, was_carried=p2_carried)
        if not r1 or not r2: continue

        capital = r1["capital_out"] + r2["capital_out"]
        port_pct = (capital - INITIAL) / INITIAL * 100

        # ── Carryover decision ──────────────────────────────────────────────
        carry = {}
        if idx + 1 < len(periods):
            next_p_start = periods[idx+1][0]
            next_top     = screeners.get(next_p_start, [])
            next_picks   = [t["ticker"] for t in next_top[:2]]
        else:
            next_picks = []

        for r in [r1, r2]:
            if r["survived"] and r["ticker"] in next_picks:
                carry[r["ticker"]] = r["capital_out"]

        # ── IBOV ────────────────────────────────────────────────────────────
        ibov_m = (raw["Close"][IBOV][(raw["Close"][IBOV].index.date>=p_start)&
                                      (raw["Close"][IBOV].index.date<=p_end)].dropna())
        ibov_r = (float(ibov_m.iloc[-1])-float(ibov_m.iloc[0]))/float(ibov_m.iloc[0])*100 \
                  if len(ibov_m)>=2 else 0.0

        records.append({"idx":idx+1,"start":p_start,"end":p_end,"partial":partial,
                         "pick1":pick1,"r1":r1,"pick2":pick2,"r2":r2,
                         "top5":[t["ticker"] for t in top],
                         "carry_next": list(carry.keys()),
                         "capital":capital,"port_pct":port_pct,"ibov_r":ibov_r})

        # ── Print ───────────────────────────────────────────────────────────
        star = "*" if partial else ""
        top5_str = ", ".join(f"{t['ticker']}({t['score']})" for t in top)
        print(f"\n{'─'*w}")
        print(f"  PER {idx+1}{star}  [{label}]   IBOV: {ibov_r:+.1f}%   Portfólio: R${capital:,.0f} ({port_pct:+.1f}%)")
        print(f"  Top 5: {top5_str}")
        if carry:
            print(f"  → Carrega para próximo período: {', '.join(carry.keys())}")
        print()

        def show(r, w_pct):
            mx   = r["max_milestone"]
            bar  = ("▓"*min(mx,8) + "░"*max(0,8-mx))[:8]
            sym  = "✓" if r["gain_pct"]>0 else ("✗" if r["gain_pct"]<-1 else "~")
            tag  = " [carry]" if r["was_carried"] else ""
            nxt  = " →carry" if r["ticker"] in carry else ""
            print(f"  {w_pct}%  {r['ticker']:6}{tag}  entrada R${r['entry']:>7.2f}  "
                  f"máx +{mx:>2}%  [{bar}]  "
                  f"→ {sym} {r['gain_pct']:>+6.2f}%  ({r['sell_reason']:<48})  "
                  f"R${r['capital_in']:>7,.0f} → R${r['capital_out']:>7,.0f}{nxt}")
        show(r1, 60)
        show(r2, 40)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n\n{'='*w}")
    print("RESUMO COMPARATIVO — todas as versões")
    print(f"{'='*w}")

    print(f"\n{'Per':>3}  {'Período':>12}  {'60%':>6} {'G60':>8}  {'40%':>6} {'G40':>8}  "
          f"{'Portfólio':>11} {'IBOV':>7}  {'Carry':>12}")
    print(f"{'─'*w}")

    for rec in records:
        r1, r2 = rec["r1"], rec["r2"]
        star  = "*" if rec["partial"] else " "
        label = f"{rec['start'].strftime('%d/%m')}–{rec['end'].strftime('%d/%m')}"
        carry_str = ",".join(rec["carry_next"]) if rec["carry_next"] else "—"
        g1 = f"{r1['gain_pct']:>+7.2f}%"
        g2 = f"{r2['gain_pct']:>+7.2f}%"
        tag1 = "©" if r1["was_carried"] else " "
        tag2 = "©" if r2["was_carried"] else " "
        print(f"{rec['idx']:>3}{star} {label:>12}  {tag1}{r1['ticker']:>5} {g1}  "
              f"{tag2}{r2['ticker']:>5} {g2}  "
              f"R${rec['capital']:>8,.0f} {rec['ibov_r']:>+6.1f}%  {carry_str:>12}")
    print(f"{'─'*w}")
    print("  © = posição carregada do período anterior")

    ib_cl  = raw["Close"][IBOV]
    ib_s   = ib_cl[ib_cl.index.date >= periods[0][0]].dropna()
    ib_e   = ib_cl[ib_cl.index.date <= periods[-1][1]].dropna()
    ibov_bh = (float(ib_e.iloc[-1])-float(ib_s.iloc[0]))/float(ib_s.iloc[0])*100 \
               if len(ib_s) and len(ib_e) else 0

    final   = records[-1]["capital"] if records else INITIAL
    fin_pct = (final - INITIAL) / INITIAL * 100
    n       = len(records)
    hits1   = sum(1 for r in records if r["r1"]["gain_pct"] >= ACTIVATION)
    hits2   = sum(1 for r in records if r["r2"]["gain_pct"] >= ACTIVATION)
    carries = sum(len(r["carry_next"]) for r in records)
    stops   = sum(1 for r in records
                  for pos in [r["r1"], r["r2"]]
                  if f"stop loss {STOP_LOSS}" in pos["sell_reason"])
    trailing_exits = sum(1 for r in records
                         for pos in [r["r1"], r["r2"]]
                         if "trailing stop" in pos["sell_reason"])

    print(f"""
  Capital inicial:          R$ {INITIAL:>10,.2f}
  Capital final:            R$ {final:>10,.2f}   {fin_pct:>+.2f}%
  IBOV buy-and-hold:                           {ibov_bh:>+.2f}%
  Alpha vs IBOV:                               {fin_pct-ibov_bh:>+.2f}pp

  Ganhos ≥ +{ACTIVATION}%:   60%: {hits1}/{n}  |  40%: {hits2}/{n}
  Saídas via trailing stop:  {trailing_exits}/{n*2}  posições
  Saídas via stop loss -{abs(STOP_LOSS)}%:  {stops}/{n*2}  posições
  Saídas no fim do período:  {n*2-trailing_exits-stops}/{n*2}  posições
  Carryovers executados:     {carries} ao longo dos {n} períodos
""")

    # Comparativo vs versões anteriores
    print("  ┌─────────────────────────────────────────────────────────────────┐")
    print("  │ COMPARATIVO DE VERSÕES                                          │")
    print("  │  v1  2% fixo + carryover sempre         → -2.1%  alpha +2.7pp  │")
    print("  │  v2  trailing 2% + sem carryover         → +2.2%  alpha +7.0pp  │")
    print("  │  v3  trailing 4% + stop -5% + sem carry  → +2.2%  alpha +7.1pp  │")
    print(f"  │  v4  trailing 4% + stop -8% + carry inteligente → {fin_pct:>+.1f}%  alpha {fin_pct-ibov_bh:>+.1f}pp  │")
    print("  └─────────────────────────────────────────────────────────────────┘")
    print()


if __name__ == "__main__":
    run()
