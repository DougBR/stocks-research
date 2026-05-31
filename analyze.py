import yfinance as yf
from datetime import datetime, timedelta
import sys

def pct_change(start, end):
    if start and end and start != 0:
        return (end - start) / start * 100
    return None

def fmt(val, suffix=""):
    if val is None:
        return "N/A"
    return f"{val:+.2f}%{suffix}" if suffix == "" else f"{val}{suffix}"

def fmt_pct(val):
    if val is None:
        return "N/A"
    return f"{val:+.2f}%"

def fmt_num(val, decimals=2):
    if val is None or val != val:  # NaN check
        return "N/A"
    return f"{val:,.{decimals}f}"

def get_period_change(hist, days):
    if len(hist) < 2:
        return None
    target_date = hist.index[-1] - timedelta(days=days)
    past = hist[hist.index >= target_date]
    if len(past) == 0:
        return None
    start_price = past.iloc[0]["Close"]
    end_price = hist.iloc[-1]["Close"]
    return pct_change(float(start_price), float(end_price))

def analyze(ticker_symbol):
    symbol = ticker_symbol.upper()
    yf_symbol = symbol if symbol.endswith(".SA") else symbol + ".SA"

    print(f"\n{'='*55}")
    print(f"  ANÁLISE: {symbol}")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*55}")

    stock = yf.Ticker(yf_symbol)
    ibov = yf.Ticker("^BVSP")

    hist = stock.history(period="1y")
    hist_ibov = ibov.history(period="1y")

    if hist.empty:
        print(f"Ticker {yf_symbol} not found.")
        return

    info = stock.info

    # Current price
    current_price = float(hist.iloc[-1]["Close"])
    print(f"\n  Preço atual: R$ {fmt_num(current_price)}")

    # --- Price Performance ---
    print(f"\n  {'VARIAÇÃO':30} {'AÇÃO':>10} {'IBOV':>10}")
    print(f"  {'-'*52}")
    periods = [("1 Semana", 7), ("1 Mês", 30), ("3 Meses", 90), ("52 Semanas", 365)]
    for label, days in periods:
        stock_chg = get_period_change(hist, days)
        ibov_chg  = get_period_change(hist_ibov, days)
        s = fmt_pct(stock_chg) if stock_chg is not None else "N/A"
        i = fmt_pct(ibov_chg)  if ibov_chg  is not None else "N/A"
        print(f"  {label:30} {s:>10} {i:>10}")

    # --- Fundamentals ---
    print(f"\n  FUNDAMENTOS")
    print(f"  {'-'*52}")

    def g(key):
        v = info.get(key)
        return v if v and v == v else None  # filter NaN

    fields = [
        ("P/L (P/E Ratio)",          fmt_num(g("trailingPE"))),
        ("P/VP (P/B Ratio)",         fmt_num(g("priceToBook"))),
        ("EV/EBITDA",                fmt_num(g("enterpriseToEbitda"))),
        ("Dividend Yield",           f"{g('dividendYield')*100:.2f}%" if g("dividendYield") else "N/A"),
        ("ROE",                      f"{g('returnOnEquity')*100:.2f}%" if g("returnOnEquity") else "N/A"),
        ("Margem Líquida",           f"{g('profitMargins')*100:.2f}%" if g("profitMargins") else "N/A"),
        ("Receita (TTM)",            f"R$ {g('totalRevenue')/1e9:.2f}B" if g("totalRevenue") else "N/A"),
        ("Lucro Líquido",            f"R$ {g('netIncomeToCommon')/1e9:.2f}B" if g("netIncomeToCommon") else "N/A"),
        ("Dívida/Patrimônio",        fmt_num(g("debtToEquity"))),
        ("Market Cap",               f"R$ {g('marketCap')/1e9:.2f}B" if g("marketCap") else "N/A"),
        ("Volume médio (10d)",       f"{g('averageVolume10days'):,.0f}" if g("averageVolume10days") else "N/A"),
        ("Beta",                     fmt_num(g("beta"))),
    ]

    for label, value in fields:
        print(f"  {label:30} {value:>15}")

    # --- Company Info ---
    name = info.get("longName") or info.get("shortName") or symbol
    sector = info.get("sector", "N/A")
    industry = info.get("industry", "N/A")
    print(f"\n  EMPRESA: {name}")
    print(f"  Setor:   {sector}")
    print(f"  Ind.:    {industry}")
    print(f"\n{'='*55}\n")

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "JHSF3"
    analyze(ticker)
