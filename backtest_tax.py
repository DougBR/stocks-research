"""
Backtest walk-forward com imposto de renda aplicado:
  - 15% sobre ganho líquido mensal (netting de ganhos e perdas)
  - Loss carryforward conforme lei brasileira (Lei 11.033/2004)
  - Compara: estratégia pré-IR | estratégia pós-IR | IBOV pré-IR | IBOV pós-IR
  - Período: Jan/2025 → Mai/2026
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import csv, os
import warnings
warnings.filterwarnings("ignore")

PERIOD_START  = date(2025, 1, 6)
PERIOD_END    = date(2026, 5, 28)
DOWNLOAD_FROM = "2024-01-01"
INITIAL       = 10_000.0
ACTIVATION    = 4
STOP_LOSS     = -8
MIN_VOL       = 500_000
TAX_RATE      = 0.15
RESULTS_DIR   = "results"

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


# ── Indicators & screener (same as backtest_full.py) ─────────────────────────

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
    return {"score": s, "price": price}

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

def trailing_stop_pct(milestone):
    if milestone < ACTIVATION: return None
    if milestone == ACTIVATION: return float(ACTIVATION) - 0.5
    return float(milestone - 1)

def simulate(raw, ticker, p_start, p_end, capital, was_carried=False):
    sym = ticker + ".SA"
    try:
        op = raw["Open"][sym]; hi = raw["High"][sym]
        lo = raw["Low"][sym];  cl = raw["Close"][sym]
    except: return None
    mask = (cl.index.date >= p_start) & (cl.index.date <= p_end)
    df   = pd.DataFrame({"o": op[mask], "h": hi[mask], "l": lo[mask], "c": cl[mask]}).dropna()
    if df.empty: return None
    entry = float(df.iloc[0]["o"]); shares = capital / entry
    stop_floor = entry * (1 + STOP_LOSS / 100)
    milestone = 0; stop_pct = None
    sold = False; sell_px = None; sell_dt = None; sell_type = None
    for ts, row in df.iterrows():
        h = float(row["h"]); l = float(row["l"])
        nxt = max(milestone + 1, ACTIVATION)
        while h >= entry * (1 + nxt / 100): milestone = nxt; nxt += 1
        stop_pct   = trailing_stop_pct(milestone)
        active_stop = entry * (1 + stop_pct / 100) if stop_pct else stop_floor
        if l <= active_stop:
            sell_px = active_stop; sell_dt = ts.date()
            sell_type = "trailing" if stop_pct else "stop_loss"
            sold = True; break
    if not sold:
        sell_px = float(df.iloc[-1]["c"]); sell_dt = df.index[-1].date()
        sell_type = "end_of_period"
    gain_pct = (sell_px - entry) / entry * 100
    return {"ticker": ticker, "entry": entry, "sell_price": sell_px, "sell_date": sell_dt,
            "sell_type": sell_type, "max_milestone": milestone,
            "gain_pct": round(gain_pct, 6), "capital_in": round(capital, 2),
            "capital_out": round(shares * sell_px, 2),
            "survived": not sold, "was_carried": was_carried}

def build_periods():
    ps, s = [], PERIOD_START
    while s <= PERIOD_END:
        ps.append((s, min(s + timedelta(days=13), PERIOD_END)))
        s += timedelta(days=14)
    return ps


# ── Tax engine ────────────────────────────────────────────────────────────────

def apply_pending_taxes(capital, pending, loss_cf, before_month):
    """Deduct taxes for all months < before_month. Returns updated capital, loss_cf."""
    tax_paid = 0.0
    for month in sorted(list(pending.keys())):
        if month < before_month:
            pnl = pending.pop(month)
            if pnl > 0:
                effective = max(0.0, pnl - loss_cf)
                tax       = effective * TAX_RATE
                capital  -= tax
                tax_paid += tax
                loss_cf   = max(0.0, loss_cf - pnl)
            else:
                loss_cf  += abs(pnl)
    return capital, loss_cf, tax_paid

def compute_aftertax_curve(records):
    """
    Post-hoc after-tax computation using pre-tax simulation records.
    Assumes 60-40 split per period (carryovers=0 in our dataset).
    Returns list of dicts with per-period after-tax capital and tax paid.
    """
    capital   = INITIAL
    loss_cf   = 0.0
    pending   = {}   # {(year,month): net_gain_brl}
    total_tax = 0.0
    result    = []

    for rec in records:
        r1, r2   = rec["r1"], rec["r2"]
        p_start  = rec["start"]
        cur_m    = (p_start.year, p_start.month)

        # Apply taxes for completed months
        capital, loss_cf, tax_now = apply_pending_taxes(capital, pending, loss_cf, cur_m)
        total_tax += tax_now

        # Determine capital split (60-40, no carryover needed since all 0)
        # If carryover existed, we'd use rec's carry info — simplified here
        p1_carried = rec["r1"]["was_carried"]
        p2_carried = rec["r2"]["was_carried"]
        if p1_carried and p2_carried:
            # Both carried: keep proportions from original
            orig_total = rec["r1"]["capital_in"] + rec["r2"]["capital_in"]
            cap1 = capital * rec["r1"]["capital_in"] / orig_total if orig_total else capital * 0.6
            cap2 = capital * rec["r2"]["capital_in"] / orig_total if orig_total else capital * 0.4
        elif p1_carried:
            orig_total = rec["r1"]["capital_in"] + rec["r2"]["capital_in"]
            cap1 = capital * rec["r1"]["capital_in"] / orig_total if orig_total else capital * 0.6
            cap2 = capital - cap1
        elif p2_carried:
            orig_total = rec["r1"]["capital_in"] + rec["r2"]["capital_in"]
            cap2 = capital * rec["r2"]["capital_in"] / orig_total if orig_total else capital * 0.4
            cap1 = capital - cap2
        else:
            cap1 = capital * 0.60
            cap2 = capital * 0.40

        gain_brl_1 = cap1 * r1["gain_pct"] / 100
        gain_brl_2 = cap2 * r2["gain_pct"] / 100

        capital = capital + gain_brl_1 + gain_brl_2

        # Record P&L by sell month
        for gain_brl, r in [(gain_brl_1, r1), (gain_brl_2, r2)]:
            m = (r["sell_date"].year, r["sell_date"].month)
            pending[m] = pending.get(m, 0) + gain_brl

        result.append({"period": rec["idx"], "start": p_start, "end": rec["end"],
                        "capital_at": round(capital, 2), "tax_paid_so_far": round(total_tax, 2),
                        "cap1": round(cap1, 2), "cap2": round(cap2, 2),
                        "g1": r1["gain_pct"], "g2": r2["gain_pct"],
                        "tick1": r1["ticker"], "tick2": r2["ticker"]})

    # Final: pay remaining taxes
    for month in sorted(pending.keys()):
        pnl = pending.pop(month)
        if pnl > 0:
            effective  = max(0.0, pnl - loss_cf)
            tax        = effective * TAX_RATE
            capital   -= tax
            total_tax += tax
            loss_cf    = max(0.0, loss_cf - pnl)
        else:
            loss_cf   += abs(pnl)

    return result, capital, total_tax, loss_cf


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    periods = build_periods()

    print(f"Baixando histórico ({DOWNLOAD_FROM} → hoje)...")
    syms = [t + ".SA" for t in TICKERS_B3] + [IBOV]
    raw  = yf.download(syms, start=DOWNLOAD_FROM, end="2026-06-01",
                       auto_adjust=True, progress=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    print(f"Rodando screener para {len(periods)} períodos...")
    screeners = {}
    for i, (p_start, _) in enumerate(periods):
        screeners[p_start] = screener_at(raw, p_start, top_n=5)
        print(f"  [{i+1:2d}/{len(periods)}] {p_start}", end="\r")
    print()

    # ── Pre-tax simulation ───────────────────────────────────────────────────
    capital  = INITIAL
    carry    = {}
    records  = []

    for idx, (p_start, p_end) in enumerate(periods):
        top = screeners[p_start]
        if not top: continue
        pick1 = top[0]["ticker"]
        pick2 = top[1]["ticker"] if len(top) > 1 else top[0]["ticker"]

        p1_c = pick1 in carry; p2_c = pick2 in carry
        if p1_c and p2_c:
            cap1, cap2 = carry[pick1], carry[pick2]
        elif p1_c:
            cap1 = carry[pick1]; cap2 = max(capital - cap1, 0)
        elif p2_c:
            cap2 = carry[pick2]; cap1 = max(capital - cap2, 0)
        else:
            cap1 = round(capital * 0.60, 2); cap2 = round(capital * 0.40, 2)

        r1 = simulate(raw, pick1, p_start, p_end, cap1, was_carried=p1_c)
        r2 = simulate(raw, pick2, p_start, p_end, cap2, was_carried=p2_c)
        if not r1 or not r2: continue

        capital = r1["capital_out"] + r2["capital_out"]

        carry = {}
        if idx + 1 < len(periods):
            next_picks = [t["ticker"] for t in screeners.get(periods[idx+1][0], [])[:2]]
            for r in [r1, r2]:
                if r["survived"] and r["ticker"] in next_picks:
                    carry[r["ticker"]] = r["capital_out"]

        ibov_m = raw["Close"][IBOV]
        ibov_p = ibov_m[(ibov_m.index.date >= p_start) & (ibov_m.index.date <= p_end)].dropna()
        ibov_r = (float(ibov_p.iloc[-1]) - float(ibov_p.iloc[0])) / float(ibov_p.iloc[0]) * 100 \
                  if len(ibov_p) >= 2 else 0.0

        records.append({"idx": idx+1, "start": p_start, "end": p_end,
                         "partial": p_end >= date(2026, 5, 20),
                         "r1": r1, "r2": r2,
                         "top5": [t["ticker"] for t in top],
                         "carry_next": list(carry.keys()),
                         "capital_pt": capital,
                         "port_pct_pt": (capital - INITIAL) / INITIAL * 100,
                         "ibov_r": ibov_r})

    # ── After-tax computation ────────────────────────────────────────────────
    at_curve, capital_at_final, total_tax, _ = compute_aftertax_curve(records)
    at_by_period = {r["period"]: r for r in at_curve}

    # ── IBOV reference ───────────────────────────────────────────────────────
    ib_cl   = raw["Close"][IBOV]
    ib_s    = ib_cl[ib_cl.index.date >= PERIOD_START].dropna()
    ib_e    = ib_cl[ib_cl.index.date <= PERIOD_END].dropna()
    ibov_entry = float(ib_s.iloc[0])
    ibov_final = float(ib_e.iloc[-1])
    ibov_shares = INITIAL / ibov_entry

    # Pre-tax IBOV
    ibov_pt_gain   = ibov_shares * (ibov_final - ibov_entry)
    ibov_pt_cap    = INITIAL + ibov_pt_gain
    ibov_pt_pct    = ibov_pt_gain / INITIAL * 100

    # After-tax IBOV (single event at end, 15% on gain)
    ibov_at_tax    = max(0.0, ibov_pt_gain) * TAX_RATE
    ibov_at_cap    = ibov_pt_cap - ibov_at_tax
    ibov_at_pct    = (ibov_at_cap - INITIAL) / INITIAL * 100

    # After-tax IBOV cumulative curve per period
    ibov_pt_by_period = {}
    ibov_at_by_period = {}
    for rec in records:
        ib_p = ib_cl[ib_cl.index.date <= rec["end"]].dropna()
        if len(ib_p):
            ib_now    = float(ib_p.iloc[-1])
            g         = ibov_shares * (ib_now - ibov_entry)
            pt_cap    = INITIAL + g
            at_tax    = max(0.0, g) * TAX_RATE
            at_cap    = pt_cap - at_tax
            ibov_pt_by_period[rec["idx"]] = pt_cap
            ibov_at_by_period[rec["idx"]] = at_cap

    # ── Print table ──────────────────────────────────────────────────────────
    w = 128
    print(f"\n{'='*w}")
    print(f"COMPARATIVO COM IR (15% sobre ganho líquido mensal)  |  {PERIOD_START} → {PERIOD_END}")
    print(f"{'='*w}")

    hdr = (f"{'Per':>3}  {'Período':>14}  {'60%':>6} {'G60%':>7}  {'40%':>6} {'G40%':>7}"
           f"  {'Port.pré-IR':>11} {'Port.pós-IR':>11}  {'IBOV pré-IR':>11} {'IBOV pós-IR':>11}"
           f"  {'IR pago':>9}")
    print(hdr)
    print(f"{'─'*w}")

    prev_at = INITIAL
    for rec in records:
        r1, r2   = rec["r1"], rec["r2"]
        at       = at_by_period.get(rec["idx"])
        cap_at   = at["capital_at"]    if at else 0
        ib_pt    = ibov_pt_by_period.get(rec["idx"], INITIAL)
        ib_at    = ibov_at_by_period.get(rec["idx"], INITIAL)
        tax_paid = at["tax_paid_so_far"] if at else 0
        star     = "*" if rec["partial"] else " "
        label    = f"{rec['start'].strftime('%d/%m/%y')}–{rec['end'].strftime('%d/%m/%y')}"

        ppt  = (rec["capital_pt"] - INITIAL) / INITIAL * 100
        pat  = (cap_at - INITIAL)             / INITIAL * 100
        pipt = (ib_pt - INITIAL)              / INITIAL * 100
        piat = (ib_at - INITIAL)              / INITIAL * 100

        print(f"{rec['idx']:>3}{star} {label:>14}"
              f"  {r1['ticker']:>6} {r1['gain_pct']:>+6.2f}%"
              f"  {r2['ticker']:>6} {r2['gain_pct']:>+6.2f}%"
              f"  R${rec['capital_pt']:>8,.0f}({ppt:>+5.1f}%)"
              f"  R${cap_at:>8,.0f}({pat:>+5.1f}%)"
              f"  R${ib_pt:>8,.0f}({pipt:>+5.1f}%)"
              f"  R${ib_at:>8,.0f}({piat:>+5.1f}%)"
              f"  R${tax_paid:>7,.0f}")
        prev_at = cap_at

    print(f"{'─'*w}")

    # ── Final summary ────────────────────────────────────────────────────────
    cap_pt_final = records[-1]["capital_pt"]
    ppt_final    = (cap_pt_final - INITIAL) / INITIAL * 100
    pat_final    = (capital_at_final - INITIAL) / INITIAL * 100
    tax_drag     = ppt_final - pat_final

    print(f"""
{'='*w}
RESULTADO FINAL  ({len(records)} períodos)
{'='*w}

                        PRÉ-IR          PÓS-IR        Diferença (arrasto do IR)
  Estratégia:      R${cap_pt_final:>9,.2f} ({ppt_final:>+.2f}%)   R${capital_at_final:>9,.2f} ({pat_final:>+.2f}%)   -{tax_drag:.2f}pp
  IBOV B&H:        R${ibov_pt_cap:>9,.2f} ({ibov_pt_pct:>+.2f}%)   R${ibov_at_cap:>9,.2f} ({ibov_at_pct:>+.2f}%)   -{ibov_pt_pct-ibov_at_pct:.2f}pp

  IR total pago pela estratégia:   R$ {total_tax:>9,.2f}
  IR total pago pelo IBOV B&H:     R$ {ibov_at_tax:>9,.2f}

  Alpha (estratégia pré-IR  vs IBOV pré-IR):   {ppt_final  - ibov_pt_pct:>+.2f}pp
  Alpha (estratégia pós-IR  vs IBOV pós-IR):   {pat_final  - ibov_at_pct:>+.2f}pp
  Alpha (estratégia pós-IR  vs IBOV pré-IR):   {pat_final  - ibov_pt_pct:>+.2f}pp
""")

    # ── Observations ────────────────────────────────────────────────────────
    print("  OBSERVAÇÕES:")
    print(f"  • A estratégia girou o capital {len(records)*2} vezes em {len(records)} períodos — cada trade lucrativo gera evento tributário")
    print(f"  • IBOV paga IR apenas UMA vez ao final — benefício do diferimento de impostos")
    all_gains = [r["r1"]["gain_pct"] for r in records] + [r["r2"]["gain_pct"] for r in records]
    pos_gains = sum(r["capital_in"] * r["gain_pct"] / 100
                    for rec in records for r in [rec["r1"], rec["r2"]]
                    if r["gain_pct"] > 0)
    neg_gains = sum(r["capital_in"] * r["gain_pct"] / 100
                    for rec in records for r in [rec["r1"], rec["r2"]]
                    if r["gain_pct"] < 0)
    print(f"  • Ganhos brutos totais: R$ {pos_gains:>9,.2f}  |  Perdas totais: R$ {neg_gains:>9,.2f}")
    print(f"  • Ganho líquido bruto:  R$ {pos_gains+neg_gains:>9,.2f}")
    print(f"  • IR efetivamente pago: R$ {total_tax:>9,.2f}  ({total_tax/(pos_gains+neg_gains)*100:.1f}% do ganho líquido)")
    print(f"  • Taxa efetiva sobre o capital inicial: {total_tax/INITIAL*100:.2f}%")

    # ── Save files ────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "backtest_tax_comparison.csv")
    fields   = ["periodo","inicio","fim","tick1","g1_pct","tick2","g2_pct",
                 "capital_pretax","pct_pretax","capital_aftertax","pct_aftertax",
                 "ibov_pretax","ibov_aftertax","ir_acumulado"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=fields)
        w_csv.writeheader()
        for rec in records:
            at  = at_by_period.get(rec["idx"])
            cap_at = at["capital_at"] if at else 0
            tax_ac = at["tax_paid_so_far"] if at else 0
            w_csv.writerow({
                "periodo":         rec["idx"],
                "inicio":          rec["start"].isoformat(),
                "fim":             rec["end"].isoformat(),
                "tick1":           rec["r1"]["ticker"],
                "g1_pct":          round(rec["r1"]["gain_pct"], 4),
                "tick2":           rec["r2"]["ticker"],
                "g2_pct":          round(rec["r2"]["gain_pct"], 4),
                "capital_pretax":  round(rec["capital_pt"], 2),
                "pct_pretax":      round((rec["capital_pt"] - INITIAL) / INITIAL * 100, 4),
                "capital_aftertax":round(cap_at, 2),
                "pct_aftertax":    round((cap_at - INITIAL) / INITIAL * 100, 4),
                "ibov_pretax":     round(ibov_pt_by_period.get(rec["idx"], INITIAL), 2),
                "ibov_aftertax":   round(ibov_at_by_period.get(rec["idx"], INITIAL), 2),
                "ir_acumulado":    round(tax_ac, 2),
            })

    txt_path = os.path.join(RESULTS_DIR, "backtest_tax_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("BACKTEST COM IR — RESUMO\n")
        f.write(f"Período: {PERIOD_START} → {PERIOD_END}\n")
        f.write(f"Estratégia: Stop {STOP_LOSS}% | Trailing +{ACTIVATION}% | Carryover inteligente\n")
        f.write(f"IR: {TAX_RATE*100:.0f}% sobre ganho líquido mensal (netting + loss carryforward)\n\n")
        f.write(f"                   PRÉ-IR          PÓS-IR\n")
        f.write(f"Estratégia:   R${cap_pt_final:>9,.2f}({ppt_final:>+.2f}%)   R${capital_at_final:>9,.2f}({pat_final:>+.2f}%)\n")
        f.write(f"IBOV B&H:     R${ibov_pt_cap:>9,.2f}({ibov_pt_pct:>+.2f}%)   R${ibov_at_cap:>9,.2f}({ibov_at_pct:>+.2f}%)\n\n")
        f.write(f"Alpha pós-IR vs IBOV pós-IR:  {pat_final - ibov_at_pct:>+.2f}pp\n")
        f.write(f"Alpha pós-IR vs IBOV pré-IR:  {pat_final - ibov_pt_pct:>+.2f}pp\n\n")
        f.write(f"IR pago (estratégia): R$ {total_tax:>9,.2f}\n")
        f.write(f"IR pago (IBOV B&H):   R$ {ibov_at_tax:>9,.2f}\n")
        f.write(f"IR pago a mais:       R$ {total_tax - ibov_at_tax:>9,.2f}\n")

    print(f"\n  Arquivos salvos:")
    print(f"    {csv_path}")
    print(f"    {txt_path}\n")


if __name__ == "__main__":
    run()
