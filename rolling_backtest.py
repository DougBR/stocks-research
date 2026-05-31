"""
Walk-forward backtest:
  - A cada início de período de 2 semanas, roda o screener com dados disponíveis até aquela data
  - Escolhe top 2 ações por score técnico
  - Simula alocação 60-40 com regra: vende ao atingir +2%, ou segura para próximo período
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
IBOV = "^BVSP"
MIN_VOL = 500_000
TARGET = 0.02

# News/context relevant at each period start (manually curated from research)
NEWS = {
    1: {  # Feb 2
        "TOTS3": "JP Morgan favorita absoluta, alvo R$57 (+77%). Resultado 4T25 forte, buyback de 20M ações.",
        "JHSF3": "Lucro dobrou em 2025. Renda recorrente crescendo. Expansão em andamento.",
        "ENEV3": "Altíssima expectativa para leilão LRCAP de março. +111% em 2025.",
        "CSMG3": "Privatização em andamento, sinal verde da AMLP. Ação disparou.",
    },
    2: {  # Feb 16
        "TOTS3": "Mesma tese. Ainda caindo após pico de jan (narrativa risco de IA em ERPs).",
        "ENEV3": "Aneel divulga preços máximos do LRCAP abaixo do esperado. Ação cai 19% em fev.",
        "CSMG3": "Privatização avança, governo MG detalha operação. Ação sobe.",
        "JHSF3": "Sem notícias relevantes, tendência de alta mantida.",
    },
    3: {  # Mar 2
        "TOTS3": "Lucro +44% no 4T25 divulgado. Recompra anunciada. Ação começa a recuperar.",
        "ENEV3": "Leilão LRCAP realizado: Eneva vence 27% do volume. Ação +15% no dia.",
        "JHSF3": "Resultados 1T26 positivos. Anuncia compra de aeroporto na Flórida.",
        "CSMG3": "Privatização: proposta de piso de R$47,23. Processo em andamento.",
    },
    4: {  # Mar 16
        "JHSF3": "Rally forte em março/abril. Compra do Opa-Locka Airport confirmada.",
        "ENEV3": "Pós-LRCAP: BTG eleva alvo para R$31. Empresa flerta com R$50B de market cap.",
        "MILS3": "Bons resultados operacionais, sem evento específico.",
        "TEND3": "Tendências em incorporação de médio padrão positivas.",
    },
    5: {  # Mar 30
        "JHSF3": "Ação perto de máximas históricas. Rally de abr/mai em construção.",
        "MILS3": "Sem anúncio de aquisição ainda (vem só em mai/26).",
        "ENEV3": "Consolidação pós-LRCAP. BTG com alvo R$31.",
        "CSMG3": "Privatização: governo pede alterações, cronograma muda. Ação cai.",
    },
    6: {  # Apr 13
        "JHSF3": "Pico de valorização. Ação chegou a R$14+ neste período.",
        "MILS3": "Resultados 1T26 fortes: receita +11.8%, EBITDA +13.8%.",
        "TOTS3": "Recuperação técnica. JP Morgan mantém alvo R$57.",
        "ENEV3": "BTG projeta dividendos bilionários. Tese sólida.",
    },
    7: {  # Apr 27
        "JHSF3": "Reversão após pico. Ação começa a cair de R$13+.",
        "MILS3": "Especulações de interesse estrangeiro no setor de aluguel de equipamentos.",
        "TOTS3": "Ainda em recuperação técnica. Volume acima da média.",
        "CSMG3": "Privatização: processo relançado após falha na 1ª rodada.",
    },
    8: {  # May 11
        "JHSF3": "Queda continuada. Sem catalisador novo visível.",
        "MILS3": "25/mai: Loxam (francesa) anuncia compra do controle. Ação +15% mas travada em OPA.",
        "TOTS3": "Queda com o mercado. RSI em zona técnica interessante.",
        "ENEV3": "Consolidação. Tese de longo prazo intacta.",
        "CEAB3": "Resultados 1T26 surpresa: lucro +218%, EBITDA acima do esperado.",
    },
    9: {  # May 25
        "JHSF3": "Tentativa de recuperação. Fundamentos continuam sólidos.",
        "TOTS3": "RSI voltando à zona 50. EMA21 cross formando.",
        "CEAB3": "Jefferies inicia cobertura com compra, alvo R$15.",
        "CSMG3": "Bloomberg: privatização relançada após propostas abaixo do mínimo (28/mai).",
        "MILS3": "OPA em andamento. Travada próxima de R$16 (preço da OPA).",
    },
}


# ── Indicadores técnicos ────────────────────────────────────────────────────

def pct_change(close, days):
    target = close.index[-1] - pd.Timedelta(days=days)
    sub = close[close.index >= target]
    if len(sub) < 2: return None
    try:
        return (float(close.iloc[-1]) - float(sub.iloc[0])) / float(sub.iloc[0]) * 100
    except: return None

def calc_rsi(close, p=14):
    d = close.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, min_periods=p).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/p, min_periods=p).mean()
    rs = g / l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_ema(close, p):
    return close.ewm(span=p, adjust=False).mean()

def technicals_at(close, volume, ibov_1w, ibov_52w):
    if len(close) < 30: return None
    w1 = pct_change(close, 7);   m1 = pct_change(close, 30)
    m3 = pct_change(close, 90);  y1 = pct_change(close, 365)
    rsi_s = calc_rsi(close)
    rsi = float(rsi_s.iloc[-1]) if not rsi_s.empty else None
    rsi_rising = (rsi > float(rsi_s.iloc[-4])) if (rsi and len(rsi_s) >= 4) else None
    ema21 = calc_ema(close, 21)
    price = float(close.iloc[-1])
    above_ema = price > float(ema21.iloc[-1])
    cross_ema = above_ema and (len(close) >= 6 and float(close.iloc[-6]) < float(ema21.iloc[-6]))
    v10 = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else None
    v90 = float(volume.iloc[-90:].mean()) if len(volume) >= 90 else None
    vol_ratio = (v10 / v90) if (v10 and v90 and v90 > 0) else None
    accel = (w1 > m1/4) if (w1 and m1 and m1 != 0) else None
    score = 0
    if y1 and ibov_52w:
        d = y1 - ibov_52w
        if d > 50: score += 2
        elif d > 20: score += 1
    if w1 and ibov_1w:
        d = w1 - ibov_1w
        if d > 2: score += 2
        elif d > 0: score += 1
    if rsi:
        in_zone = 35 <= rsi <= 55
        if in_zone and rsi_rising: score += 2
        elif in_zone: score += 1
    if cross_ema: score += 2
    elif above_ema: score += 1
    if vol_ratio:
        if vol_ratio >= 1.5: score += 2
        elif vol_ratio >= 1.2: score += 1
    if accel: score += 1
    return {"price": price, "1W": w1, "1M": m1, "3M": m3, "52W": y1,
            "RSI": rsi, "rsi_rising": rsi_rising,
            "above_ema21": above_ema, "cross_ema21": cross_ema,
            "vol_ratio": vol_ratio, "accel": accel,
            "vs_ibov_52w": (y1 - ibov_52w) if (y1 and ibov_52w) else None,
            "score": score, "avg_vol": v10}


# ── Screener point-in-time ──────────────────────────────────────────────────

def screener_at(raw, period_start, top_n=5):
    """Run screener using only data available BEFORE period_start."""
    as_of = pd.Timestamp(period_start) - pd.Timedelta(days=1)
    try:
        ibov_close = raw["Close"][IBOV][:as_of].dropna()
        ibov_vol   = raw["Volume"][IBOV][:as_of].dropna() if IBOV in raw["Volume"] else pd.Series()
    except: return []

    ibov_1w  = pct_change(ibov_close, 7)
    ibov_52w = pct_change(ibov_close, 365)

    results = []
    for ticker in TICKERS_B3:
        sym = ticker + ".SA"
        try:
            close  = raw["Close"][sym][:as_of].dropna()
            volume = raw["Volume"][sym][:as_of].dropna()
        except: continue
        if len(close) < 30: continue
        avg_vol = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else 0
        if avg_vol < MIN_VOL: continue
        t = technicals_at(close, volume, ibov_1w, ibov_52w)
        if t is None: continue
        results.append({"ticker": ticker, **t})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


# ── Simulate one period ─────────────────────────────────────────────────────

def simulate_period(raw, ticker, p_start, p_end, capital, entry_price=None):
    """
    Simulate one stock for one period.
    If entry_price is given, position was carried from last period (same entry).
    Otherwise, buy at open of first trading day.
    Returns dict with outcome.
    """
    sym = ticker + ".SA"
    try:
        close  = raw["Close"][sym]
        high   = raw["High"][sym]
        open_  = raw["Open"][sym]
    except: return None

    mask = (close.index.date >= p_start) & (close.index.date <= p_end)
    close_p = close[mask].dropna()
    high_p  = high[mask].dropna()
    open_p  = open_[mask].dropna()

    if close_p.empty: return None

    # Entry
    carried = entry_price is not None
    if not carried:
        entry_price = float(open_p.iloc[0])
        shares = capital / entry_price
    else:
        shares = capital / entry_price  # recalculate shares from current capital at entry price

    target = entry_price * (1 + TARGET)
    entry_disp = entry_price

    # Check if 2% hit
    hit = False; hit_day = None; hit_idx = None
    for idx, (ts, h) in enumerate(high_p.items()):
        if float(h) >= target:
            hit = True; hit_day = ts.date(); hit_idx = idx; break

    if hit:
        new_capital = shares * target
        end_price   = target
        period_pct  = TARGET * 100
        new_entry   = None
        status      = f"+2.0% ✓ (dia {hit_idx+1}, {hit_day})"
    else:
        end_price   = float(close_p.iloc[-1])
        new_capital = shares * end_price
        period_pct  = (end_price - entry_price) / entry_price * 100
        new_entry   = entry_price  # carry over
        status      = f"segurou {period_pct:+.1f}% (alvo R${target:.2f})"

    return {
        "ticker": ticker, "carried": carried,
        "entry": entry_disp, "target": target,
        "hit": hit, "hit_day": hit_day, "hit_idx": hit_idx,
        "end_price": end_price, "period_pct": period_pct,
        "capital_in": capital, "capital_out": new_capital,
        "new_entry": new_entry, "status": status,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def build_periods():
    periods, s = [], date(2026, 2, 2)
    while s < date(2026, 5, 31):
        periods.append((s, min(s + timedelta(days=13), date(2026, 5, 29))))
        s += timedelta(days=14)
    return periods

def run():
    periods = build_periods()

    print("Baixando histórico completo (jan/2025 → hoje)...")
    syms = [t + ".SA" for t in TICKERS_B3] + [IBOV]
    raw = yf.download(syms, start="2025-01-01", end="2026-05-31",
                      auto_adjust=True, progress=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    INITIAL = 10_000.0
    total_capital = INITIAL

    # State: per-stock carryover entry prices
    carry = {}   # ticker -> (entry_price, capital_allocated)

    period_records = []

    print("\n" + "=" * 110)
    print("WALK-FORWARD BACKTEST — screener roda no início de cada período com dados disponíveis")
    print("=" * 110)

    for p_idx, (p_start, p_end) in enumerate(periods):
        partial = p_end >= date(2026, 5, 25)
        label   = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"

        # IBOV reference for this period
        ibov_mask = (raw["Close"][IBOV].index.date >= p_start) & \
                    (raw["Close"][IBOV].index.date <= p_end)
        ibov_s = raw["Close"][IBOV][ibov_mask].dropna()
        ibov_ret = (float(ibov_s.iloc[-1]) - float(ibov_s.iloc[0])) / float(ibov_s.iloc[0]) * 100 \
                    if len(ibov_s) >= 2 else None

        # Run screener
        top = screener_at(raw, p_start, top_n=5)
        if not top:
            continue

        pick1 = top[0]["ticker"]
        pick2 = top[1]["ticker"] if len(top) > 1 else pick1

        # Allocate capital
        # If carrying a stock, it keeps its allocated capital
        # New picks get fresh allocation from available cash
        available_cash = total_capital

        # Determine allocations
        alloc1 = round(available_cash * 0.60, 2)
        alloc2 = round(available_cash * 0.40, 2)

        # Use carry-over entry if same stock carried from last period
        entry1 = carry[pick1][0] if pick1 in carry else None
        entry2 = carry[pick2][0] if pick2 in carry else None

        # If carried, capital_in = whatever it was worth at end of last period
        cap1 = carry[pick1][1] if pick1 in carry else alloc1
        cap2 = carry[pick2][1] if pick2 in carry else alloc2

        r1 = simulate_period(raw, pick1, p_start, p_end, cap1, entry1)
        r2 = simulate_period(raw, pick2, p_start, p_end, cap2, entry2)

        if not r1 or not r2:
            continue

        # Update carry state
        carry = {}
        if r1["new_entry"]: carry[pick1] = (r1["new_entry"], r1["capital_out"])
        if r2["new_entry"]: carry[pick2] = (r2["new_entry"], r2["capital_out"])

        # Recalculate total (carried cash + active positions)
        # Cash from sold positions sits idle until next period
        sold_cash = (r1["capital_out"] if r1["hit"] else 0) + \
                    (r2["capital_out"] if r2["hit"] else 0)
        held_val  = (r1["capital_out"] if not r1["hit"] else 0) + \
                    (r2["capital_out"] if not r2["hit"] else 0)
        total_capital = r1["capital_out"] + r2["capital_out"]

        port_pct = (total_capital - INITIAL) / INITIAL * 100

        period_records.append({
            "idx": p_idx + 1, "start": p_start, "end": p_end, "partial": partial,
            "pick1": pick1, "r1": r1, "pick2": pick2, "r2": r2,
            "top5": [t["ticker"] for t in top],
            "total": total_capital, "port_pct": port_pct, "ibov_ret": ibov_ret,
        })

        # ── Print period ──────────────────────────────────────────────────
        print(f"\n{'─'*110}")
        star = "*" if partial else ""
        print(f"  PERÍODO {p_idx+1}{star}  [{label}]   IBOV: {ibov_ret:+.1f}%   Portfólio: R${total_capital:,.0f} ({port_pct:+.1f}%)")
        top5_str = ", ".join(t["ticker"] + f"({t['score']}pt)" for t in top)
        print(f"  Screener top 5: {top5_str}")
        print()

        def fmt_pick(r, weight, news_ticker):
            c = "✓" if r["hit"] else "·"
            n = NEWS.get(p_idx+1, {}).get(news_ticker, "")
            news_str = f"\n     📰 {n}" if n else ""
            carried_str = " [carregada]" if r["carried"] else ""
            return (f"  {weight}% {r['ticker']:6}{carried_str}  entrada R${r['entry']:.2f}  alvo R${r['target']:.2f}  "
                    f"→ {c} {r['status']}   capital: R${r['capital_in']:,.0f} → R${r['capital_out']:,.0f}"
                    f"{news_str}")

        print(fmt_pick(r1, 60, pick1))
        print()
        print(fmt_pick(r2, 40, pick2))

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n\n{'='*110}")
    print("RESUMO GERAL")
    print(f"{'='*110}")
    print(f"\n{'Per':>3}  {'Período':>12}  {'60% — Ação':>8}  {'Resultado':>30}  {'40% — Ação':>8}  {'Resultado':>30}  {'Portfólio':>10}  {'vs IBOV':>9}")
    print(f"{'─'*130}")

    ibov_open_val = None
    for rec in period_records:
        r1, r2 = rec["r1"], rec["r2"]
        star = "*" if rec["partial"] else " "
        label = f"{rec['start'].strftime('%d/%m')}–{rec['end'].strftime('%d/%m')}"

        if ibov_open_val is None:
            ibov_cum = 0.0
        else:
            pass

        r1_str = f"+2.0% (d{r1['hit_idx']+1})" if r1["hit"] else f"segurou {r1['period_pct']:+.1f}%"
        r2_str = f"+2.0% (d{r2['hit_idx']+1})" if r2["hit"] else f"segurou {r2['period_pct']:+.1f}%"

        ibov_str = f"{rec['ibov_ret']:+.1f}%" if rec["ibov_ret"] is not None else "N/A"
        print(f"{rec['idx']:>3}{star} {label:>12}  {r1['ticker']:>8}  {r1_str:>30}  {r2['ticker']:>8}  {r2_str:>30}  R${rec['total']:>8,.0f}  {ibov_str:>9}")

    print(f"{'─'*130}")

    # Cumulative IBOV buy-and-hold
    ibov_start = raw["Close"][IBOV][raw["Close"][IBOV].index.date >= periods[0][0]].dropna()
    ibov_end   = raw["Close"][IBOV][raw["Close"][IBOV].index.date <= periods[-1][1]].dropna()
    if len(ibov_start) and len(ibov_end):
        ibov_bh = (float(ibov_end.iloc[-1]) - float(ibov_start.iloc[0])) / float(ibov_start.iloc[0]) * 100
    else:
        ibov_bh = None

    final = period_records[-1]["total"] if period_records else INITIAL
    final_pct = (final - INITIAL) / INITIAL * 100

    print(f"\n  Capital inicial:        R$ {INITIAL:>10,.2f}")
    print(f"  Capital final:          R$ {final:>10,.2f}   {final_pct:>+.1f}%")
    if ibov_bh is not None:
        print(f"  IBOV buy-and-hold:                         {ibov_bh:>+.1f}%")
        print(f"  Alpha vs IBOV:                             {final_pct - ibov_bh:>+.1f}pp")

    hits1 = sum(1 for r in period_records if r["r1"]["hit"])
    hits2 = sum(1 for r in period_records if r["r2"]["hit"])
    n = len(period_records)
    print(f"\n  Meta +2% atingida:  posição 60%: {hits1}/{n} períodos  |  posição 40%: {hits2}/{n} períodos")
    print(f"  * período incompleto/em andamento\n")


if __name__ == "__main__":
    run()
