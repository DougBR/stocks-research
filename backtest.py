import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import warnings
warnings.filterwarnings("ignore")

INITIAL_CAPITAL = 10_000.0
WEIGHT_A = 0.60  # JHSF3
WEIGHT_B = 0.40  # TOTS3
TARGET_GAIN = 0.02

TICKERS = {"JHSF3": "JHSF3.SA", "TOTS3": "TOTS3.SA", "IBOV": "^BVSP"}

# 2-week periods starting Feb 2 2026
def build_periods(start=date(2026, 2, 2), end=date(2026, 5, 30)):
    periods = []
    s = start
    while s < end:
        e = s + timedelta(days=13)
        periods.append((s, min(e, end)))
        s += timedelta(days=14)
    return periods

def trading_days(df, start, end):
    return df[(df.index.date >= start) & (df.index.date <= end)]

def simulate_stock(df, periods, initial_capital):
    """
    Simulate one stock:
    - Buy at open of first trading day of each new entry
    - If High >= entry*1.02 on any day: sell at entry*1.02, sit in cash until next period
    - If period ends without hitting 2%: hold into next period (same entry_price)
    Returns list of period dicts and final capital.
    """
    capital = initial_capital
    shares = 0.0
    entry_price = None
    in_position = False
    results = []

    for i, (p_start, p_end) in enumerate(periods):
        period_df = trading_days(df, p_start, p_end)
        is_partial = (p_end >= date(2026, 5, 25))  # last partial period

        if period_df.empty:
            results.append(None)
            continue

        # Enter position at open of first trading day if not already in one
        first_open = float(period_df.iloc[0]["Open"])
        if not in_position:
            entry_price = first_open
            shares = capital / entry_price
            in_position = True
            bought_this_period = True
        else:
            bought_this_period = False

        target = entry_price * (1 + TARGET_GAIN)
        entry_price_display = entry_price  # save before potentially clearing below

        # Scan each day's High to see if 2% was hit
        hit = False
        hit_day = None
        hit_idx = None
        for idx, (ts, row) in enumerate(period_df.iterrows()):
            if float(row["High"]) >= target:
                hit = True
                hit_day = ts.date()
                hit_idx = idx
                break

        start_val = shares * entry_price
        if hit:
            sell_value = shares * target
            gain_pct = TARGET_GAIN * 100
            period_pct = gain_pct
            capital = sell_value
            in_position = False
            entry_price = None
            shares = 0.0
            status = f"VENDEU +2.0% em {hit_day} (dia {hit_idx+1})"
        else:
            end_price = float(period_df.iloc[-1]["Close"])
            current_val = shares * end_price
            period_pct = (end_price - entry_price) / entry_price * 100
            capital = current_val
            status = f"SEGUROU  ({period_pct:+.1f}% vs entrada)"

        results.append({
            "period": i + 1,
            "start": p_start,
            "end": p_end,
            "entry": entry_price_display,
            "target": target,
            "first_open": first_open,
            "bought_this_period": bought_this_period,
            "hit_2pct": hit,
            "hit_day": hit_day,
            "hit_day_idx": hit_idx,
            "period_pct": period_pct,
            "status": status,
            "capital_end": capital,
            "partial": is_partial,
        })

        # Restore entry for next iteration if still holding
        if not hit and in_position:
            entry_price = entry_price  # unchanged

    return results, capital


def ibov_return(df, start, end):
    d = trading_days(df, start, end)
    if len(d) < 2:
        return None
    return (float(d.iloc[-1]["Close"]) - float(d.iloc[0]["Open"])) / float(d.iloc[0]["Open"]) * 100


def run():
    print("\nBaixando dados OHLC diários...")
    raw = {}
    for name, sym in TICKERS.items():
        raw[name] = yf.Ticker(sym).history(start="2026-01-28", end="2026-05-30")
        raw[name].index = pd.to_datetime(raw[name].index).tz_localize(None)

    periods = build_periods()
    print(f"Períodos de 2 semanas: {len(periods)}\n")

    # --- Retrospective: period-by-period performance of each stock ---
    print("=" * 90)
    print("RETROSPECTIVA — DESEMPENHO POR PERÍODO (abertura → fechamento)")
    print("=" * 90)
    hdr = f"{'Per':>3}  {'Período':>22}  {'JHSF3 abertura':>14} {'Máx':>8} {'Mín':>8} {'Fech':>8} {'Ret%':>7}  {'TOTS3 abertura':>14} {'Máx':>8} {'Mín':>8} {'Fech':>8} {'Ret%':>7}  {'IBOV%':>7}"
    print(hdr)
    print("-" * 90)

    for i, (p_start, p_end) in enumerate(periods):
        jhsf_p = trading_days(raw["JHSF3"], p_start, p_end)
        tots_p = trading_days(raw["TOTS3"], p_start, p_end)
        ibov_p = trading_days(raw["IBOV"],  p_start, p_end)

        def stats(d):
            if d.empty:
                return None, None, None, None, None
            o  = float(d.iloc[0]["Open"])
            hi = float(d["High"].max())
            lo = float(d["Low"].min())
            cl = float(d.iloc[-1]["Close"])
            ret = (cl - o) / o * 100
            return o, hi, lo, cl, ret

        jo, jh, jl, jc, jr = stats(jhsf_p)
        to, th, tl, tc, tr = stats(tots_p)
        ib_ret = ibov_return(raw["IBOV"], p_start, p_end)

        label = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"
        partial = "*" if p_end >= date(2026, 5, 25) else " "
        def fn(v): return f"{v:8.2f}" if v else "     N/A"
        def fp(v): return f"{v:+7.1f}%" if v is not None else "    N/A"

        print(f"{i+1:>3}{partial} {label:>18}   {fn(jo)} {fn(jh)} {fn(jl)} {fn(jc)} {fp(jr)}   {fn(to)} {fn(th)} {fn(tl)} {fn(tc)} {fp(tr)}   {fp(ib_ret)}")

    print("-" * 90)
    print("* período incompleto\n")

    # --- Strategy simulation ---
    cap_jhsf_init = INITIAL_CAPITAL * WEIGHT_A
    cap_tots_init = INITIAL_CAPITAL * WEIGHT_B

    jhsf_res, jhsf_final = simulate_stock(raw["JHSF3"], periods, cap_jhsf_init)
    tots_res, tots_final  = simulate_stock(raw["TOTS3"], periods, cap_tots_init)

    print("=" * 90)
    print(f"SIMULAÇÃO ESTRATÉGIA  —  60% JHSF3 (R${cap_jhsf_init:,.0f})  +  40% TOTS3 (R${cap_tots_init:,.0f})  =  R${INITIAL_CAPITAL:,.0f}")
    print(f"Regra: vende se atingir +2% em qualquer momento. Segura se não atingir.")
    print("=" * 90)

    ibov_buy_hold_start = None
    ibov_shares = None

    header2 = (f"\n{'Per':>3}  {'Período':>22}"
               f"  {'JHSF3':>40}"
               f"  {'TOTS3':>40}"
               f"  {'Port. R$':>10}  {'Port.%':>7}  {'IBOV%':>7}")
    print(header2)
    print("-" * 145)

    portfolio_values = []
    ibov_entry = float(trading_days(raw["IBOV"], periods[0][0], periods[0][1]).iloc[0]["Open"])

    for i, (p_start, p_end) in enumerate(periods):
        jr = jhsf_res[i]
        tr = tots_res[i]
        if jr is None or tr is None:
            continue

        port_val = jr["capital_end"] + tr["capital_end"]
        port_pct = (port_val - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

        # IBOV buy-and-hold from period 1
        ibov_p = trading_days(raw["IBOV"], p_start, p_end)
        if not ibov_p.empty:
            ibov_now = float(ibov_p.iloc[-1]["Close"])
            ibov_bh_pct = (ibov_now - ibov_entry) / ibov_entry * 100
        else:
            ibov_bh_pct = 0

        partial = "*" if p_end >= date(2026, 5, 25) else " "
        label = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"

        def fstatus(r):
            return r["status"][:38].ljust(38) if r else " " * 38

        print(
            f"{i+1:>3}{partial} {label:>18}"
            f"  {fstatus(jr)}"
            f"  {fstatus(tr)}"
            f"  R${port_val:>8,.0f}  {port_pct:>+6.1f}%  {ibov_bh_pct:>+6.1f}%"
        )
        portfolio_values.append((p_start, port_val, port_pct, ibov_bh_pct))

    print("-" * 145)

    # --- Summary ---
    port_final = jhsf_final + tots_final
    port_total_pct = (port_final - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    # IBOV buy-and-hold final
    ibov_last = trading_days(raw["IBOV"], periods[-1][0], periods[-1][1])
    if not ibov_last.empty:
        ibov_final_pct = (float(ibov_last.iloc[-1]["Close"]) - ibov_entry) / ibov_entry * 100
    else:
        ibov_final_pct = 0

    jhsf_hits  = sum(1 for r in jhsf_res if r and r["hit_2pct"])
    tots_hits  = sum(1 for r in tots_res if r and r["hit_2pct"])
    valid_pers = sum(1 for r in jhsf_res if r is not None)

    print(f"\n{'RESUMO':=<90}")
    print(f"  Capital inicial:          R$ {INITIAL_CAPITAL:>10,.2f}")
    print(f"  Capital final:            R$ {port_final:>10,.2f}    {port_total_pct:>+.1f}%")
    print(f"  IBOV buy-and-hold:                             {ibov_final_pct:>+.1f}%")
    print(f"  Alpha vs IBOV:                                 {port_total_pct - ibov_final_pct:>+.1f}pp")
    print()
    print(f"  JHSF3 — 2% atingido em:  {jhsf_hits}/{valid_pers} períodos  |  Capital JHSF3: R${jhsf_final:>8,.2f}  ({(jhsf_final-cap_jhsf_init)/cap_jhsf_init*100:>+.1f}%)")
    print(f"  TOTS3 — 2% atingido em:  {tots_hits}/{valid_pers} períodos  |  Capital TOTS3: R${tots_final:>8,.2f}  ({(tots_final-cap_tots_init)/cap_tots_init*100:>+.1f}%)")
    print()

    # Period-by-period gain detail
    print(f"{'DETALHE POR PERÍODO':=<90}")
    print(f"{'Per':>3}  {'JHSF3':>52}  {'TOTS3':>52}  {'ΔPortfólio':>12}")
    print("-" * 125)
    prev_port = INITIAL_CAPITAL
    for i, (p_start, p_end) in enumerate(periods):
        jr = jhsf_res[i]
        tr = tots_res[i]
        if jr is None or tr is None:
            continue
        port_val = jr["capital_end"] + tr["capital_end"]
        delta = port_val - prev_port
        prev_port = port_val
        partial = "*" if p_end >= date(2026, 5, 25) else " "
        label = f"{p_start.strftime('%d/%m')}–{p_end.strftime('%d/%m')}"

        def det(r):
            if r["hit_2pct"]:
                return f"entrada R${r['entry']:>6.2f} → META +2% dia {r['hit_day_idx']+1:>2} ({r['hit_day']})"
            else:
                return f"entrada R${r['entry']:>6.2f} → segurou {r['period_pct']:>+5.1f}% no período"

        print(f"{i+1:>3}{partial} {label}  J: {det(jr):<45}  T: {det(tr):<45}  {delta:>+9.0f}")

    print("-" * 125)
    print(f"     * período incompleto / em andamento\n")


if __name__ == "__main__":
    run()
