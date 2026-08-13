"""
Walk-forward backtest completo — Jan/2025 a Mai/2026
Estratégia v4:
  - Stop loss fixo: -8% da entrada
  - Trailing stop ativa em +4%: cruza 4%→stop 3.5%, N%→stop (N-1)%
  - Carryover inteligente: mantém posição se screener do próximo período ainda recomenda
  - Sem carryover → vende no fechamento do período

Saída: console + results/backtest_report.txt + results/backtest_periods.csv
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import csv, os, sys
import warnings
warnings.filterwarnings("ignore")

# ── Configuração ─────────────────────────────────────────────────────────────
PERIOD_START  = date(2020, 1, 6)   # primeira segunda-feira de jan/2020
PERIOD_END    = date(2026, 5, 28)
DOWNLOAD_FROM = "2019-01-01"        # lookback extra para cálculo de 52W
INITIAL       = 10_000.0
ACTIVATION    = 4
STOP_LOSS     = -8
MIN_VOL       = 500_000
RESULTS_DIR   = "results"
RUN_LABEL     = "2020_2026"         # used in output filenames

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


# ── Indicadores técnicos ──────────────────────────────────────────────────────

def pct_change(close, days):
    tgt = close.index[-1] - pd.Timedelta(days=days)
    sub = close[close.index >= tgt]
    if len(sub) < 2: return None
    try: return (float(close.iloc[-1]) - float(sub.iloc[0])) / float(sub.iloc[0]) * 100
    except: return None

def score_ticker(close, volume, ibov_1w, ibov_52w):
    if len(close) < 30: return None
    w1 = pct_change(close, 7); m1 = pct_change(close, 30); y1 = pct_change(close, 365)
    delta = close.diff()
    ag = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14).mean()
    rsi_s  = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    rsi    = float(rsi_s.iloc[-1]) if len(rsi_s) and not np.isnan(rsi_s.iloc[-1]) else None
    rsi_up = (rsi > float(rsi_s.iloc[-4])) if rsi and len(rsi_s) >= 4 else None
    ema21  = close.ewm(span=21, adjust=False).mean()
    price  = float(close.iloc[-1])
    above  = price > float(ema21.iloc[-1])
    cross  = above and len(close) >= 6 and float(close.iloc[-6]) < float(ema21.iloc[-6])
    v10 = float(volume.iloc[-10:].mean()) if len(volume) >= 10 else None
    v90 = float(volume.iloc[-90:].mean()) if len(volume) >= 90 else None
    vr  = (v10 / v90) if (v10 and v90 and v90 > 0) else None
    accel = (w1 > m1 / 4) if (w1 and m1 and m1 != 0) else None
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
    return {"score": s, "price": price, "1W": w1, "1M": m1, "52W": y1,
            "RSI": round(rsi, 1) if rsi else None,
            "cross_ema": cross, "above_ema": above,
            "vol_ratio": round(vr, 2) if vr else None,
            "vs_ibov_52w": round(y1 - ibov_52w, 1) if (y1 and ibov_52w) else None}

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
        t = score_ticker(cl, vo, ibov_1w, ibov_52w)
        if t is None: continue
        t["ticker"] = ticker
        results.append(t)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


# ── Trailing stop ─────────────────────────────────────────────────────────────

def trailing_stop_pct(milestone):
    if milestone < ACTIVATION: return None
    if milestone == ACTIVATION: return float(ACTIVATION) - 0.5
    return float(milestone - 1)


# ── Simulate one position ─────────────────────────────────────────────────────

def simulate(raw, ticker, p_start, p_end, capital, was_carried=False):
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
    stop_floor = entry * (1 + STOP_LOSS / 100)
    milestone  = 0; stop_pct = None; days_held = 0
    sold = False; sell_px = None; sell_dt = None; sell_why = None; sell_type = None

    for ts, row in df.iterrows():
        days_held += 1
        h = float(row["h"]); l = float(row["l"])
        nxt = max(milestone + 1, ACTIVATION)
        while h >= entry * (1 + nxt / 100):
            milestone = nxt; nxt += 1
        stop_pct = trailing_stop_pct(milestone)
        active_stop = entry * (1 + stop_pct / 100) if stop_pct is not None else stop_floor
        if l <= active_stop:
            sell_px = active_stop; sell_dt = ts.date()
            if stop_pct is not None:
                sell_why  = f"trailing +{stop_pct:.1f}% (máx +{milestone}%)"
                sell_type = "trailing"
            else:
                sell_why  = f"stop loss {STOP_LOSS}%"
                sell_type = "stop_loss"
            sold = True; break

    if not sold:
        sell_px   = float(df.iloc[-1]["c"])
        sell_dt   = df.index[-1].date()
        sell_type = "end_of_period"
        sell_why  = "fim do período" if milestone < ACTIVATION else f"fim período (trail +{stop_pct:.1f}% não hit)"

    gain_pct = (sell_px - entry) / entry * 100
    return {
        "ticker": ticker, "entry": round(entry, 2), "sell_price": round(sell_px, 2),
        "sell_date": sell_dt, "sell_reason": sell_why, "sell_type": sell_type,
        "max_milestone": milestone, "stop_pct": stop_pct,
        "gain_pct": round(gain_pct, 4), "capital_in": round(capital, 2),
        "capital_out": round(shares * sell_px, 2),
        "days_held": days_held, "survived": not sold, "was_carried": was_carried,
    }


# ── Build periods ─────────────────────────────────────────────────────────────

def build_periods():
    ps, s = [], PERIOD_START
    while s <= PERIOD_END:
        ps.append((s, min(s + timedelta(days=13), PERIOD_END)))
        s += timedelta(days=14)
    return ps


# ── Output helpers ────────────────────────────────────────────────────────────

class Tee:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log      = open(filepath, "w", encoding="utf-8")
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()


def save_csv(records, ibov_entry_price, raw):
    path = os.path.join(RESULTS_DIR, f"backtest_periods_{RUN_LABEL}.csv")
    fields = [
        "periodo","inicio","fim","parcial",
        "pick1","pick1_score","pick1_entrada","pick1_gain_pct","pick1_max_milestone",
        "pick1_exit_type","pick1_exit_reason","pick1_cap_in","pick1_cap_out","pick1_carried",
        "pick2","pick2_score","pick2_entrada","pick2_gain_pct","pick2_max_milestone",
        "pick2_exit_type","pick2_exit_reason","pick2_cap_in","pick2_cap_out","pick2_carried",
        "portfolio_valor","portfolio_pct_acum","ibov_periodo_pct","ibov_acum_pct",
        "carry_next","top5",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in records:
            r1, r2 = rec["r1"], rec["r2"]
            # IBOV cumulative
            ib_now = raw["Close"][IBOV][raw["Close"][IBOV].index.date <= rec["end"]].dropna()
            ibov_cum = (float(ib_now.iloc[-1]) - ibov_entry_price) / ibov_entry_price * 100 \
                       if len(ib_now) else 0
            w.writerow({
                "periodo":            rec["idx"],
                "inicio":             rec["start"].isoformat(),
                "fim":                rec["end"].isoformat(),
                "parcial":            "sim" if rec["partial"] else "nao",
                "pick1":              r1["ticker"],
                "pick1_score":        rec.get("score1", ""),
                "pick1_entrada":      r1["entry"],
                "pick1_gain_pct":     r1["gain_pct"],
                "pick1_max_milestone":r1["max_milestone"],
                "pick1_exit_type":    r1["sell_type"],
                "pick1_exit_reason":  r1["sell_reason"],
                "pick1_cap_in":       r1["capital_in"],
                "pick1_cap_out":      r1["capital_out"],
                "pick1_carried":      "sim" if r1["was_carried"] else "nao",
                "pick2":              r2["ticker"],
                "pick2_score":        rec.get("score2", ""),
                "pick2_entrada":      r2["entry"],
                "pick2_gain_pct":     r2["gain_pct"],
                "pick2_max_milestone":r2["max_milestone"],
                "pick2_exit_type":    r2["sell_type"],
                "pick2_exit_reason":  r2["sell_reason"],
                "pick2_cap_in":       r2["capital_in"],
                "pick2_cap_out":      r2["capital_out"],
                "pick2_carried":      "sim" if r2["was_carried"] else "nao",
                "portfolio_valor":    rec["capital"],
                "portfolio_pct_acum": round(rec["port_pct"], 4),
                "ibov_periodo_pct":   round(rec["ibov_r"], 4),
                "ibov_acum_pct":      round(ibov_cum, 4),
                "carry_next":         ";".join(rec["carry_next"]),
                "top5":               ";".join(rec["top5"]),
            })
    return path


def save_summary(records, ibov_bh, final, fin_pct, n):
    path = os.path.join(RESULTS_DIR, f"backtest_summary_{RUN_LABEL}.txt")

    positive  = [r for r in records if r["r1"]["gain_pct"] + r["r2"]["gain_pct"] > 0]
    negative  = [r for r in records if r["r1"]["gain_pct"] + r["r2"]["gain_pct"] <= 0]
    all_gains = [r["r1"]["gain_pct"] for r in records] + [r["r2"]["gain_pct"] for r in records]
    win_pos   = [g for g in all_gains if g > 0]
    loss_pos  = [g for g in all_gains if g <= 0]
    carries   = sum(len(r["carry_next"]) for r in records)
    trailing_exits = sum(1 for r in records
                         for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "trailing")
    stop_exits = sum(1 for r in records
                     for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "stop_loss")
    eop_exits  = sum(1 for r in records
                     for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "end_of_period")

    # Frequência de tickers
    from collections import Counter
    all_tickers = [r["r1"]["ticker"] for r in records] + [r["r2"]["ticker"] for r in records]
    ticker_freq = Counter(all_tickers).most_common(10)

    ticker_perf = {}
    for rec in records:
        for pos in [rec["r1"], rec["r2"]]:
            t = pos["ticker"]
            if t not in ticker_perf:
                ticker_perf[t] = []
            ticker_perf[t].append(pos["gain_pct"])
    ticker_avg = {t: (np.mean(v), len(v)) for t, v in ticker_perf.items()}

    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("BACKTEST COMPLETO — Jan/2025 a Mai/2026\n")
        f.write(f"Estratégia: Stop Loss {STOP_LOSS}% | Trailing Stop +{ACTIVATION}% | Carryover inteligente\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"PERÍODO: {PERIOD_START} → {PERIOD_END}\n")
        f.write(f"PERÍODOS TOTAIS: {n}\n\n")

        f.write("RESULTADO FINANCEIRO\n" + "-"*40 + "\n")
        f.write(f"  Capital inicial:     R$ {INITIAL:>10,.2f}\n")
        f.write(f"  Capital final:       R$ {final:>10,.2f}   ({fin_pct:>+.2f}%)\n")
        f.write(f"  IBOV buy-and-hold:                    ({ibov_bh:>+.2f}%)\n")
        f.write(f"  Alpha vs IBOV:                        ({fin_pct-ibov_bh:>+.2f}pp)\n\n")

        f.write("ESTATÍSTICAS DE PERÍODOS\n" + "-"*40 + "\n")
        f.write(f"  Períodos positivos (soma das 2):   {len(positive)}/{n} ({len(positive)/n*100:.0f}%)\n")
        f.write(f"  Períodos negativos (soma das 2):   {len(negative)}/{n} ({len(negative)/n*100:.0f}%)\n\n")

        f.write("ESTATÍSTICAS DE POSIÇÕES (todas as individuais)\n" + "-"*40 + "\n")
        f.write(f"  Total posições:              {len(all_gains)}\n")
        f.write(f"  Posições lucrativas:         {len(win_pos)} ({len(win_pos)/len(all_gains)*100:.0f}%)\n")
        f.write(f"  Posições com perda:          {len(loss_pos)} ({len(loss_pos)/len(all_gains)*100:.0f}%)\n")
        f.write(f"  Gain médio (lucrativas):     {np.mean(win_pos):>+.2f}%\n" if win_pos else "")
        f.write(f"  Loss médio (perdedoras):     {np.mean(loss_pos):>+.2f}%\n" if loss_pos else "")
        f.write(f"  Maior ganho individual:      {max(all_gains):>+.2f}%\n")
        f.write(f"  Maior perda individual:      {min(all_gains):>+.2f}%\n")
        f.write(f"  Gain médio geral/posição:    {np.mean(all_gains):>+.2f}%\n\n")

        f.write("TIPOS DE SAÍDA\n" + "-"*40 + "\n")
        total_pos = len(all_gains)
        f.write(f"  Trailing stop:       {trailing_exits:>3} / {total_pos} ({trailing_exits/total_pos*100:.0f}%)\n")
        f.write(f"  Stop loss {STOP_LOSS}%:    {stop_exits:>3} / {total_pos} ({stop_exits/total_pos*100:.0f}%)\n")
        f.write(f"  Fim do período:      {eop_exits:>3} / {total_pos} ({eop_exits/total_pos*100:.0f}%)\n")
        f.write(f"  Carryovers totais:   {carries}\n\n")

        f.write("TOP 10 TICKERS MAIS SELECIONADOS\n" + "-"*40 + "\n")
        for ticker, cnt in ticker_freq:
            avg, n_apps = ticker_avg[ticker]
            f.write(f"  {ticker:<8}  {cnt:>2}x  gain médio: {avg:>+.2f}%\n")

        f.write("\nDISTRIBUIÇÃO DE GANHOS POR FAIXA\n" + "-"*40 + "\n")
        buckets = [(-100,-8),(-8,-4),(-4,0),(0,2),(2,4),(4,7),(7,15),(15,100)]
        for lo, hi in buckets:
            cnt = sum(1 for g in all_gains if lo <= g < hi)
            bar = "█" * cnt
            f.write(f"  [{lo:>4}% a {hi:>4}%)  {bar}  ({cnt})\n")

        f.write("\n" + "=" * 70 + "\n")
    return path


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_path = os.path.join(RESULTS_DIR, f"backtest_report_{RUN_LABEL}.txt")
    tee = Tee(report_path)
    sys.stdout = tee

    periods = build_periods()
    print(f"Baixando histórico ({DOWNLOAD_FROM} → hoje) para {len(TICKERS_B3)} tickers...")
    syms = [t + ".SA" for t in TICKERS_B3] + [IBOV]
    raw  = yf.download(syms, start=DOWNLOAD_FROM, end="2026-06-01",
                       auto_adjust=True, progress=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    print(f"\nRodando screener para {len(periods)} períodos ({PERIOD_START} → {PERIOD_END})...")
    screeners = {}
    for i, (p_start, _) in enumerate(periods):
        screeners[p_start] = screener_at(raw, p_start, top_n=5)
        print(f"  [{i+1:2d}/{len(periods)}] {p_start}", end="\r")
    print()

    capital  = INITIAL
    carry    = {}
    records  = []

    w = 120
    print(f"\n{'='*w}")
    print(f"WALK-FORWARD BACKTEST  |  Stop {STOP_LOSS}%  |  Trailing +{ACTIVATION}%  |  Carryover inteligente")
    print(f"Período: {PERIOD_START} → {PERIOD_END}  |  Capital inicial: R${INITIAL:,.0f}")
    print(f"{'='*w}")

    ibov_entry_price = None

    for idx, (p_start, p_end) in enumerate(periods):
        partial = p_end >= date(2026, 5, 20)
        label   = f"{p_start.strftime('%d/%m/%y')}–{p_end.strftime('%d/%m/%y')}"

        top = screeners[p_start]
        if not top: continue
        pick1 = top[0]["ticker"]
        pick2 = top[1]["ticker"] if len(top) > 1 else top[0]["ticker"]
        score1 = top[0]["score"]
        score2 = top[1]["score"] if len(top) > 1 else top[0]["score"]

        p1_carried = pick1 in carry
        p2_carried = pick2 in carry

        if p1_carried and p2_carried:
            cap1, cap2 = carry[pick1], carry[pick2]
        elif p1_carried:
            cap1 = carry[pick1]; cap2 = max(capital - cap1, 0)
        elif p2_carried:
            cap2 = carry[pick2]; cap1 = max(capital - cap2, 0)
        else:
            cap1 = round(capital * 0.60, 2); cap2 = round(capital * 0.40, 2)

        r1 = simulate(raw, pick1, p_start, p_end, cap1, was_carried=p1_carried)
        r2 = simulate(raw, pick2, p_start, p_end, cap2, was_carried=p2_carried)
        if not r1 or not r2: continue

        capital  = r1["capital_out"] + r2["capital_out"]
        port_pct = (capital - INITIAL) / INITIAL * 100

        # Carryover decision
        carry = {}
        if idx + 1 < len(periods):
            next_top   = screeners.get(periods[idx+1][0], [])
            next_picks = [t["ticker"] for t in next_top[:2]]
            for r in [r1, r2]:
                if r["survived"] and r["ticker"] in next_picks:
                    carry[r["ticker"]] = r["capital_out"]

        # IBOV
        ibov_m = raw["Close"][IBOV]
        ibov_p = ibov_m[(ibov_m.index.date >= p_start) & (ibov_m.index.date <= p_end)].dropna()
        ibov_r = (float(ibov_p.iloc[-1]) - float(ibov_p.iloc[0])) / float(ibov_p.iloc[0]) * 100 \
                  if len(ibov_p) >= 2 else 0.0
        if ibov_entry_price is None and len(ibov_p):
            ibov_entry_price = float(ibov_p.iloc[0])

        records.append({"idx": idx+1, "start": p_start, "end": p_end, "partial": partial,
                         "pick1": pick1, "r1": r1, "score1": score1,
                         "pick2": pick2, "r2": r2, "score2": score2,
                         "top5": [t["ticker"] for t in top],
                         "carry_next": list(carry.keys()),
                         "capital": capital, "port_pct": port_pct, "ibov_r": ibov_r})

        # Print period
        star = "*" if partial else " "
        top5_str = " | ".join(f"{t['ticker']}({t['score']})" for t in top)
        ibov_cl_now = ibov_m[ibov_m.index.date <= p_end].dropna()
        ibov_cum = (float(ibov_cl_now.iloc[-1]) - ibov_entry_price) / ibov_entry_price * 100 \
                    if (ibov_entry_price and len(ibov_cl_now)) else 0
        print(f"\n{'─'*w}")
        print(f"  #{idx+1:>2}{star} [{label}]  IBOV período: {ibov_r:>+5.1f}%  IBOV acum: {ibov_cum:>+6.1f}%  "
              f"Portfólio: R${capital:>9,.0f} ({port_pct:>+6.1f}%)")
        print(f"  Top5: {top5_str}")
        if carry: print(f"  → carry: {', '.join(carry.keys())}")
        print()

        def show(r, wpct):
            mx   = r["max_milestone"]
            bar  = ("▓" * min(mx, 10) + "░" * max(0, 10 - mx))[:10]
            sym  = "✓" if r["gain_pct"] > 0 else ("✗" if r["gain_pct"] < -1 else "~")
            ctag = "©" if r["was_carried"] else " "
            ntag = "→©" if r["ticker"] in carry else "  "
            print(f"  {wpct}% {ctag}{r['ticker']:6} R${r['entry']:>7.2f} "
                  f"máx+{mx:>2}% [{bar}] "
                  f"{sym} {r['gain_pct']:>+6.2f}%  {r['sell_reason']:<42}  "
                  f"R${r['capital_in']:>8,.0f}→R${r['capital_out']:>8,.0f} {ntag}")
        show(r1, 60)
        show(r2, 40)

    # ── Final summary ─────────────────────────────────────────────────────────
    ib_cl   = raw["Close"][IBOV]
    ib_s    = ib_cl[ib_cl.index.date >= PERIOD_START].dropna()
    ib_e    = ib_cl[ib_cl.index.date <= PERIOD_END].dropna()
    ibov_bh = (float(ib_e.iloc[-1]) - float(ib_s.iloc[0])) / float(ib_s.iloc[0]) * 100 \
               if (len(ib_s) and len(ib_e)) else 0

    final   = records[-1]["capital"] if records else INITIAL
    fin_pct = (final - INITIAL) / INITIAL * 100
    n       = len(records)
    all_gains = [r["r1"]["gain_pct"] for r in records] + [r["r2"]["gain_pct"] for r in records]
    win_pos   = [g for g in all_gains if g > 0]
    loss_pos  = [g for g in all_gains if g < 0]
    trailing_exits = sum(1 for r in records
                         for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "trailing")
    stop_exits = sum(1 for r in records
                     for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "stop_loss")
    eop_exits  = sum(1 for r in records
                     for pos in [r["r1"], r["r2"]] if pos["sell_type"] == "end_of_period")
    carries    = sum(len(r["carry_next"]) for r in records)
    positive   = sum(1 for r in records if r["r1"]["gain_pct"] + r["r2"]["gain_pct"] > 0)

    from collections import Counter
    ticker_freq = Counter([r["r1"]["ticker"] for r in records] +
                           [r["r2"]["ticker"] for r in records]).most_common(10)

    print(f"\n\n{'='*w}")
    print(f"RESUMO FINAL — {n} períodos  ({PERIOD_START} → {PERIOD_END})")
    print(f"{'='*w}")
    print(f"""
  Capital inicial:           R$ {INITIAL:>10,.2f}
  Capital final:             R$ {final:>10,.2f}   {fin_pct:>+.2f}%
  IBOV buy-and-hold:                              {ibov_bh:>+.2f}%
  Alpha vs IBOV:                                  {fin_pct-ibov_bh:>+.2f}pp

  Períodos positivos:        {positive}/{n} ({positive/n*100:.0f}%)
  Gain médio / posição:      {np.mean(all_gains):>+.2f}%
  Maior ganho individual:    {max(all_gains):>+.2f}%
  Maior perda individual:    {min(all_gains):>+.2f}%
  Win rate (posições):       {len(win_pos)}/{len(all_gains)} ({len(win_pos)/len(all_gains)*100:.0f}%)

  Saídas trailing stop:      {trailing_exits}/{len(all_gains)} ({trailing_exits/len(all_gains)*100:.0f}%)
  Saídas stop loss {STOP_LOSS}%:   {stop_exits}/{len(all_gains)} ({stop_exits/len(all_gains)*100:.0f}%)
  Saídas fim do período:     {eop_exits}/{len(all_gains)} ({eop_exits/len(all_gains)*100:.0f}%)
  Carryovers executados:     {carries}

  Top tickers mais usados:""")
    for ticker, cnt in ticker_freq:
        gains = [pos["gain_pct"] for rec in records
                 for pos in [rec["r1"], rec["r2"]] if pos["ticker"] == ticker]
        print(f"    {ticker:<8} {cnt:>2}x  gain médio: {np.mean(gains):>+.2f}%  "
              f"({sum(1 for g in gains if g>0)}/{len(gains)} positivas)")

    print(f"\n  Distribuição de ganhos:")
    buckets = [(-100,-8),(-8,-4),(-4,0),(0,2),(2,4),(4,7),(7,15),(15,100)]
    for lo, hi in buckets:
        cnt = sum(1 for g in all_gains if lo <= g < hi)
        bar = "█" * cnt
        pct_str = f"{cnt/len(all_gains)*100:.0f}%"
        print(f"    [{lo:>5}% , {hi:>4}%)  {bar:<20} {cnt:>3} pos ({pct_str})")

    # Save files
    sys.stdout = tee.terminal  # restore stdout before saving
    tee.close()

    csv_path = save_csv(records, ibov_entry_price or 0, raw)
    sum_path = save_summary(records, ibov_bh, final, fin_pct, n)

    print(f"\nArquivos salvos:")
    print(f"  {report_path}   — relatório completo (texto)")
    print(f"  {csv_path}   — dados por período (CSV)")
    print(f"  {sum_path}   — resumo estatístico (texto)\n")


if __name__ == "__main__":
    run()
