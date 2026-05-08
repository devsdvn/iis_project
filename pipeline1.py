"""
Pipeline 1 — Individual Stock Analysis
Phases 1.1–1.10: data ingestion → cost of capital → quality → valuation
              → sentiment → technicals → gate → position sizing → report
"""
from __future__ import annotations
import logging, json, math, re
from datetime import datetime
from typing import Optional

import numpy  as np
import pandas as pd
import yfinance as yf
import feedparser
import statsmodels.api as sm
from scipy import stats

import config
from market_profile import MarketProfile
from database       import DatabaseManager, make_run_id
from data_fetchers  import (
    fetch_fred_series, fetch_worldbank_series, fetch_rbi_series,
    fetch_ff3_factors, fetch_cik_from_edgar, parse_edgar_geo_segment,
    fetch_bse_code, parse_bse_annual_report_geo_segment,
    load_nifty500_constituents,
)
from models import AIModel, safe_json_call

logger = logging.getLogger(__name__)


def _impute(value, fallback, run_id, ticker, variable, method, justification,
            flag, db: DatabaseManager, market=""):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        db.log_audit(run_id, ticker, variable, method, justification, flag, market)
        return fallback
    return value


def _safe_json_get(raw: str, key: str, default=None):
    try:
        if not raw:
            return default
        return json.loads(raw).get(key, default)
    except Exception:
        return default


def _compute_wacc(mp: MarketProfile, price_hist: pd.DataFrame,
                  info: dict, income_stmt: pd.DataFrame,
                  balance_sht: pd.DataFrame, run_id: str,
                  db: DatabaseManager, fred_key: str) -> dict:
    ticker = mp.yf_ticker

    if mp.market == "US":
        ff3 = fetch_ff3_factors()
        if ff3.empty:
            logger.warning("[P1.4] FF3 data empty; falling back to CAPM.")
            return _compute_wacc_capm(mp, price_hist, info, income_stmt,
                                       balance_sht, run_id, db, fred_key)

        stock_rets = price_hist["Close"].pct_change().dropna()
        stock_rets.index = pd.to_datetime(stock_rets.index).tz_localize(None).normalize()
        ff3.index        = pd.to_datetime(ff3.index).tz_localize(None).normalize()
        aligned = pd.concat([
            (stock_rets - ff3["RF"]).rename("excess"),
            ff3[["Mkt-RF", "SMB", "HML"]],
        ], axis=1).dropna()

        if len(aligned) < 60:
            db.log_audit(run_id, ticker, "FF3_ALIGNMENT", "CAPM_FALLBACK",
                         "Insufficient overlap for FF3 regression", "🟡", "US")
            return _compute_wacc_capm(mp, price_hist, info, income_stmt,
                                       balance_sht, run_id, db, fred_key)

        X = sm.add_constant(aligned[["Mkt-RF", "SMB", "HML"]])
        y = aligned["excess"]
        res = sm.OLS(y, X).fit()
        b_mkt, b_smb, b_hml = res.params[1], res.params[2], res.params[3]

        rf  = fetch_fred_series("DGS10", fred_key).iloc[-1] / 100
        erp = config.DAMODARAN_ERP["US"]
        Ke  = rf + b_mkt * erp + b_smb * config.FF3_SMB_PREMIUM + b_hml * config.FF3_HML_PREMIUM

    else:
        return _compute_wacc_capm(mp, price_hist, info, income_stmt,
                                   balance_sht, run_id, db, fred_key)

    return _finalize_wacc(Ke, b_mkt, info, income_stmt, run_id, db, ticker, mp.market)


def _compute_wacc_capm(mp, price_hist, info, income_stmt, balance_sht,
                        run_id, db, fred_key) -> dict:
    ticker = mp.yf_ticker

    if mp.market == "US":
        try:
            rf = float(fetch_fred_series("DGS10", fred_key).iloc[-1]) / 100
        except Exception:
            rf = 0.045
            db.log_audit(run_id, ticker, "RF_RATE", "HARDCODED",
                         "FRED DGS10 fetch failed; using 4.5%", "🟡", "US")
        mkt_hist  = yf.download("^GSPC", period="5y", progress=False)["Close"]
        mkt_rets  = mkt_hist.pct_change().dropna()
        erp_key   = "US"
    else:
        # ^INBMK dead on Yahoo. Use World Bank or hardcode 6.85%.
        try:
            wb_rate = fetch_worldbank_series("IN", "FR.INR.RINR")
            rf = float(wb_rate.iloc[-1]) + 0.05 if not wb_rate.empty else 0.0685
        except Exception:
            rf = 0.0685
        mkt_hist  = yf.download("^NSEI", period="5y", progress=False)["Close"]
        mkt_rets  = mkt_hist.pct_change().dropna()
        erp_key   = "IN"

    stock_rets = price_hist["Close"].pct_change().dropna()

    mkt_rets.index   = pd.to_datetime(mkt_rets.index).tz_localize(None).normalize()
    stock_rets.index = pd.to_datetime(stock_rets.index).tz_localize(None).normalize()

    aligned = pd.concat([stock_rets, mkt_rets], axis=1).dropna()
    aligned.columns = ["stock", "market"]
    aligned["stock_excess"]  = aligned["stock"]  - rf / 252
    aligned["market_excess"] = aligned["market"] - rf / 252

    if len(aligned) < 60:
        b_mkt = 1.0
        db.log_audit(run_id, ticker, "BETA", "SECTOR_MEDIAN",
                     "Insufficient return history; beta set to 1.0", "🟡", mp.market)
    else:
        X      = sm.add_constant(aligned["market_excess"])
        result = sm.OLS(aligned["stock_excess"], X).fit()
        b_mkt  = result.params[1]

    db.log_audit(run_id, ticker, "FF3_SMB_HML", "CAPM_FALLBACK",
                 "Ken French factors unavailable; single-factor CAPM used", "🟡", mp.market)

    erp = config.DAMODARAN_ERP[erp_key]
    Ke  = rf + b_mkt * erp
    return _finalize_wacc(Ke, b_mkt, info, income_stmt, run_id, db, ticker, mp.market)


def _finalize_wacc(Ke: float, b_mkt: float, info: dict,
                    income_stmt: pd.DataFrame, run_id: str,
                    db: DatabaseManager, ticker: str, market: str) -> dict:
    D = info.get("totalDebt", 0) or 0
    E = info.get("marketCap", 1) or 1

    try:
        interest_expense = float(income_stmt.loc["Interest Expense"].iloc[0]) \
                           if "Interest Expense" in income_stmt.index else 0
        pretax_income    = float(income_stmt.loc["Pretax Income"].iloc[0]) \
                           if "Pretax Income" in income_stmt.index else 1
        tax_expense      = float(income_stmt.loc["Income Tax Expense"].iloc[0]) \
                           if "Income Tax Expense" in income_stmt.index else 0
    except Exception:
        interest_expense, pretax_income, tax_expense = 0, 1, 0

    Kd       = (interest_expense / D) if D > 0 else 0.05
    tax_rate = min(max(tax_expense / pretax_income, 0), 0.5) if pretax_income != 0 else 0.25
    WACC     = (E / (E + D)) * Ke + (D / (E + D)) * Kd * (1 - tax_rate)

    return {"wacc": float(WACC), "Ke": float(Ke), "beta": float(b_mkt),
            "Kd": float(Kd), "tax_rate": float(tax_rate)}


def _compute_quality_metrics(mp: MarketProfile, info: dict,
                               income_stmt: pd.DataFrame, balance_sht: pd.DataFrame,
                               cash_flow: pd.DataFrame, run_id: str,
                               db: DatabaseManager) -> dict:
    ticker = mp.yf_ticker

    def get_val(df, *keys):
        for k in keys:
            if k in df.index:
                try:
                    v = float(df.loc[k].iloc[0])
                    if not math.isnan(v):
                        return v
                except Exception:
                    pass
        return None

    total_assets = total_equity = total_liab = ebit = revenue = None
    for _iter in range(3):
        total_assets  = get_val(balance_sht, "Total Assets")
        total_equity  = get_val(balance_sht, "Total Stockholder Equity",
                                "Stockholders Equity", "Common Stock Equity")
        total_liab    = get_val(balance_sht, "Total Liabilities Net Minority Interest",
                                "Total Liabilities")
        wc            = (get_val(balance_sht, "Working Capital") or
                         ((get_val(balance_sht, "Current Assets") or 0) -
                          (get_val(balance_sht, "Current Liabilities") or 0)))
        retained_earn = get_val(balance_sht, "Retained Earnings")
        ebit          = get_val(income_stmt, "EBIT", "Operating Income", "Ebit")
        revenue       = get_val(income_stmt, "Total Revenue")
        net_income    = get_val(income_stmt, "Net Income")
        total_debt    = info.get("totalDebt", 0) or 0
        cash          = info.get("totalCash", 0) or 0
        ebitda_val    = info.get("ebitda", 1) or 1
        fcf           = get_val(cash_flow, "Free Cash Flow")
        capex         = get_val(cash_flow, "Capital Expenditure")
        cfo           = get_val(cash_flow, "Operating Cash Flow",
                                "Total Cash From Operating Activities")

        total_assets  = _impute(total_assets, 1e9, run_id, ticker, "total_assets",
                                "SECTOR_MEDIAN", "Missing from balance sheet", "🟠", db, mp.market)
        total_equity  = _impute(total_equity, total_assets * 0.4, run_id, ticker,
                                "total_equity", "SECTOR_MEDIAN_RATIO", "", "🟠", db, mp.market)
        total_liab    = _impute(total_liab, total_assets - total_equity, run_id, ticker,
                                "total_liab", "RESIDUAL", "", "🟡", db, mp.market)
        ebit          = _impute(ebit, 0, run_id, ticker, "ebit", "ZERO_FILL", "", "🟡", db, mp.market)
        revenue       = _impute(revenue, 1, run_id, ticker, "revenue", "ZERO_FILL", "", "🟡", db, mp.market)

        core_vals = [total_assets, total_equity, total_liab, ebit, revenue]
        if all(v is not None and not (isinstance(v, float) and math.isnan(v))
               for v in core_vals):
            break

    try:
        pretax_inc  = get_val(income_stmt, "Pretax Income") or 1
        tax_exp     = get_val(income_stmt, "Income Tax Expense") or 0
        tax_rate    = min(max(tax_exp / pretax_inc, 0), 0.5) if pretax_inc != 0 else 0.25
    except Exception:
        tax_rate = 0.25

    nopat            = ebit * (1 - tax_rate)
    invested_capital = max(total_equity + total_debt - cash, 1)
    roic             = nopat / invested_capital

    rev_cagr = 0.0
    if "Total Revenue" in income_stmt.index and income_stmt.shape[1] >= 4:
        try:
            rev_now  = float(income_stmt.loc["Total Revenue"].iloc[0])
            rev_3y   = float(income_stmt.loc["Total Revenue"].iloc[
                             min(3, income_stmt.shape[1] - 1)])
            if rev_3y > 0:
                rev_cagr = (rev_now / rev_3y) ** (1 / 3) - 1
        except Exception:
            pass

    fcf_val    = fcf if fcf is not None else ((cfo or 0) - abs(capex or 0))
    fcf_margin = (fcf_val / revenue) if revenue and revenue != 0 else 0.0

    net_debt  = total_debt - cash
    nd_ebitda = (net_debt / ebitda_val) if ebitda_val != 0 else 0.0

    interest_exp = get_val(income_stmt, "Interest Expense") or 1
    icr          = ebit / abs(interest_exp) if interest_exp != 0 else 999.0

    ar   = get_val(balance_sht, "Net Receivables", "Accounts Receivable") or 0
    inv  = get_val(balance_sht, "Inventory") or 0
    ap   = get_val(balance_sht, "Accounts Payable") or 0
    cogs = get_val(income_stmt, "Cost Of Revenue", "Cost of Goods Sold") or revenue

    dso = (ar  / revenue * 365) if revenue else 0
    dio = (inv / cogs    * 365) if cogs    else 0
    dpo = (ap  / cogs    * 365) if cogs    else 0
    ccc = dso + dio - dpo

    if mp.market == "US":
        altman_z = _altman_z_us(info, balance_sht, income_stmt,
                                  total_assets, total_equity, total_liab,
                                  wc, retained_earn, ebit)
        z_model  = "Altman 1968/2000 (US)"
    else:
        altman_z = _altman_z_double_prime(balance_sht, income_stmt,
                                           total_assets, total_equity, total_liab,
                                           wc, retained_earn, ebit)
        z_model  = "Altman Z'' 1995 (IN)"

    return {
        "roic": float(roic), "rev_cagr": float(rev_cagr),
        "fcf_margin": float(fcf_margin), "nd_ebitda": float(nd_ebitda),
        "icr": float(icr), "ccc": float(ccc),
        "altman_z": float(altman_z), "z_model": z_model,
        "net_debt": float(net_debt), "fcf": float(fcf_val or 0),
        "ebit": float(ebit), "revenue": float(revenue),
        "total_assets": float(total_assets), "total_equity": float(total_equity),
        "tax_rate": float(tax_rate),
    }


def _altman_z_us(info, balance_sht, income_stmt,
                  ta, te, tl, wc, re_earn, ebit) -> float:
    mktcap = info.get("marketCap", te) or te
    rev    = float(income_stmt.loc["Total Revenue"].iloc[0]) \
             if "Total Revenue" in income_stmt.index else 0
    X1 = wc          / ta if ta else 0
    X2 = (re_earn or 0) / ta if ta else 0
    X3 = ebit        / ta if ta else 0
    X4 = mktcap      / tl if tl else 0
    X5 = rev         / ta if ta else 0
    return 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5


def _altman_z_double_prime(balance_sht, income_stmt,
                            ta, te, tl, wc, re_earn, ebit) -> float:
    X1 = wc          / ta if ta else 0
    X2 = (re_earn or 0) / ta if ta else 0
    X3 = ebit        / ta if ta else 0
    X4 = te          / tl if tl else 1
    return 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4


def _valuation_dcf_monte_carlo(mp: MarketProfile, metrics: dict, wacc: float,
                                 gdp_growth: float, tg_penalty: float,
                                 cash_flow: pd.DataFrame, info: dict,
                                 run_id: str, db: DatabaseManager,
                                 analyst_y1_growth: Optional[float] = None) -> dict:
    fcf = metrics.get("fcf", 0)
    if fcf <= 0:
        fcf = max(metrics.get("ebit", 0) * 0.75, 1e6)
        db.log_audit(run_id, mp.yf_ticker, "FCF", "NOPAT_PROXY",
                     "Negative/zero FCF; EBIT*(1-t) used as proxy", "🟠", mp.market)

    shares   = info.get("sharesOutstanding", 1) or 1
    net_debt = metrics.get("net_debt", 0)

    terminal_growth = min(gdp_growth + tg_penalty, wacc - 0.01)
    terminal_growth = max(terminal_growth, 0.005)

    if analyst_y1_growth is not None:
        base_growth = analyst_y1_growth
    else:
        base_growth = metrics.get("rev_cagr", 0.05)
        db.log_audit(run_id, mp.yf_ticker, "DCF_GROWTH", "REV_CAGR",
                     "Analyst estimates unavailable; using historical rev_cagr", "🟡", mp.market)

    n_sims  = config.DCF_N_SIMS
    n_years = config.DCF_N_YEARS
    rng     = np.random.default_rng(42)

    iv_scenarios = []
    for _ in range(n_sims):
        growth_rate = rng.normal(base_growth, abs(base_growth) * 0.3)
        wacc_sim    = rng.normal(wacc, wacc * 0.15)
        wacc_sim    = max(wacc_sim, terminal_growth + 0.01)

        pv    = 0.0
        fcf_t = fcf
        for t in range(1, n_years + 1):
            fcf_t *= (1 + growth_rate)
            pv    += fcf_t / (1 + wacc_sim) ** t

        tv  = fcf_t * (1 + terminal_growth) / (wacc_sim - terminal_growth)
        pv += tv / (1 + wacc_sim) ** n_years

        equity_value = (pv - net_debt) / shares
        iv_scenarios.append(equity_value)

    iv_arr  = np.array(iv_scenarios)
    iv_bear = float(np.percentile(iv_arr, 10))
    iv_base = float(np.percentile(iv_arr, 50))
    iv_bull = float(np.percentile(iv_arr, 90))
    return {"iv_bear": iv_bear, "iv_base": iv_base, "iv_bull": iv_bull}


def _valuation_relative_multiples(mp: MarketProfile, info: dict,
                                    metrics: dict, run_id: str,
                                    db: DatabaseManager) -> Optional[float]:
    mktcap   = info.get("marketCap", 0) or 0
    shares   = info.get("sharesOutstanding", 1) or 1
    ebitda   = info.get("ebitda", 0) or 0
    fcf      = metrics.get("fcf", 0)
    sector   = info.get("sector", "")

    if mp.market == "US":
        sector_pe   = _us_sector_median_pe(sector)
        sector_ev   = _us_sector_median_ev_ebitda(sector)
        sector_pfcf = 20.0
    else:
        sector_pe   = 22.0
        sector_ev   = 12.0
        sector_pfcf = 18.0

    eps    = info.get("trailingEps", 0) or 0
    iv_pe  = (eps * sector_pe) if eps and sector_pe else None
    iv_ev  = ((ebitda * sector_ev - metrics.get("net_debt", 0)) / shares) \
             if ebitda and shares else None
    iv_pfcf= ((fcf * sector_pfcf) / shares) if fcf and shares and sector_pfcf else None

    valid = [v for v in [iv_pe, iv_ev, iv_pfcf] if v and v > 0]
    return float(np.mean(valid)) if valid else None


def _us_sector_median_pe(sector: str) -> float:
    MEDIANS = {
        "Technology": 28.0, "Health Care": 22.0, "Financials": 14.0,
        "Consumer Discretionary": 20.0, "Industrials": 18.0,
        "Consumer Staples": 18.0, "Energy": 14.0, "Materials": 16.0,
        "Real Estate": 30.0, "Utilities": 16.0, "Communication Services": 20.0,
    }
    return MEDIANS.get(sector, 18.0)


def _us_sector_median_ev_ebitda(sector: str) -> float:
    MEDIANS = {
        "Technology": 20.0, "Health Care": 14.0, "Financials": 10.0,
        "Consumer Discretionary": 12.0, "Industrials": 12.0,
        "Consumer Staples": 13.0, "Energy": 8.0, "Materials": 9.0,
        "Real Estate": 18.0, "Utilities": 12.0, "Communication Services": 10.0,
    }
    return MEDIANS.get(sector, 12.0)


def _valuation_ddm(info: dict, wacc: float, gdp_growth: float,
                    tg_penalty: float) -> Optional[float]:
    div_yield = info.get("dividendYield", 0) or 0
    
    # API Bug Fix: Scale down anomalous whole numbers
    if div_yield > 0.30: 
        div_yield = div_yield / 100
        
    if div_yield < 0.015:
        return None
        
    price = info.get("currentPrice", info.get("regularMarketPrice", 0)) or 0
    
    # Prefer the explicit cash dividend rate if available
    dividend = info.get("dividendRate") or (price * div_yield)
    
    g = min(gdp_growth + tg_penalty, wacc - 0.01)
    g = max(g, 0.005)
    
    if wacc <= g:
        return None
        
    return dividend * (1 + g) / (wacc - g)


def _compute_technicals(price_hist: pd.DataFrame) -> dict:
    close  = price_hist["Close"].dropna()
    volume = price_hist["Volume"].dropna() \
             if "Volume" in price_hist.columns else pd.Series()

    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.rolling(14).mean()
    avg_l = loss.rolling(14).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    rsi   = float((100 - 100 / (1 + rs)).iloc[-1])

    ema12       = close.ewm(span=12, adjust=False).mean()
    ema26       = close.ewm(span=26, adjust=False).mean()
    macd_line   = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist   = float((macd_line - signal_line).iloc[-1])

    obv_series  = np.array([])
    obv_dir     = "N/A"
    obv_divergence = False
    if not volume.empty and len(volume) == len(close):
        obv_series = np.where(
            close.values[1:] > close.values[:-1],
            volume.values[1:],
            np.where(close.values[1:] < close.values[:-1],
                     -volume.values[1:], 0)
        ).cumsum()
        obv_val = float(obv_series[-1]) if len(obv_series) > 0 else 0.0
        if len(obv_series) >= 20:
            obv_dir = "UP" if obv_series[-1] > obv_series[-20] else "DOWN"
            price_up_20   = float(close.iloc[-1]) > float(close.iloc[-21]) \
                            if len(close) >= 21 else False
            obv_up_20     = obv_series[-1] > obv_series[-20]
            obv_divergence = price_up_20 and not obv_up_20
        else:
            obv_val = float(obv_series[-1]) if len(obv_series) > 0 else 0.0
    else:
        obv_val = 0.0

    sma50  = float(close.rolling(50 ).mean().iloc[-1]) if len(close) >= 50  else float(close.mean())
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else float(close.mean())

    bb_mid   = close.rolling(20).mean()
    bb_std   = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width_series = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan)
    bb_width  = float(bb_width_series.dropna().iloc[-1])
    hist_bw   = bb_width_series.dropna().iloc[-252:]
    bb_pctile = float(stats.percentileofscore(hist_bw.values, bb_width)) \
                if len(hist_bw) > 5 else 50.0

    if "High" in price_hist.columns and "Low" in price_hist.columns:
        high = price_hist["High"].dropna()
        low  = price_hist["Low"].dropna()
        prev_close = close.shift(1)
        tr  = pd.concat([high - low, (high - prev_close).abs(),
                         (low  - prev_close).abs()], axis=1).max(axis=1)
        atr = float(tr.ewm(com=13, adjust=False).mean().iloc[-1])
    else:
        atr = float(close.std())

    current_price = float(close.iloc[-1])

    tech_flag = "CLEAR"
    if rsi > 70 and obv_divergence:
        tech_flag = "HOLD_FOR_ENTRY"

    return {
        "rsi": rsi, "macd_hist": macd_hist, "obv": obv_val, "obv_dir": obv_dir,
        "sma50": sma50, "sma200": sma200, "bb_width": bb_width,
        "bb_pctile": bb_pctile, "atr": atr, "tech_flag": tech_flag,
        "current_price": current_price,
    }


def _sentiment_analysis(mp: MarketProfile, ai_model: AIModel) -> dict:
    ticker = mp.yf_ticker
    base   = ticker.replace(".NS", "").replace(".BO", "")
    headlines = []

    if mp.market == "US":
        url = f"https://finance.yahoo.com/rss/headline?s={base}"
        try:
            feed = feedparser.parse(url)
            for e in feed.entries[:30]:
                text = e.get("title", "")
                if e.get("summary"):
                    text += " " + ". ".join(e["summary"].split(". ")[:2])
                headlines.append(text)
        except Exception:
            pass
    else:
        urls = [
            f"https://economictimes.indiatimes.com/markets/stocks/rssfeeds/{base}.cms",
            f"https://news.google.com/rss/search?q={base}+NSE+stock",
            config.INDIA_NEWS_RSS_MAP["market"],
        ]
        for i, url in enumerate(urls):
            try:
                feed  = feedparser.parse(url)
                limit = 10 if i == 2 else 30
                for e in feed.entries[:limit]:
                    text = e.get("title", "")
                    if e.get("summary"):
                        text += " " + ". ".join(e["summary"].split(". ")[:2])
                    headlines.append(text)
            except Exception:
                pass

    if not headlines:
        return {"sentiment_score": 0.0, "key_drivers": [],
                "risk_flags": [], "material_events": []}

    headlines_text = "\n".join(f"- {h}" for h in headlines[:30])
    return safe_json_call(
        model         = ai_model,
        system_prompt = "You are a quantitative investment analyst specialising in news-based sentiment.",
        user_prompt   = (
            f"Analyse these recent news headlines for {ticker} ({mp.market} market). "
            f"Return ONLY valid JSON:\n"
            f'{{"sentiment_score": float(-1.0 to 1.0), '
            f'"key_drivers": ["str"], "risk_flags": ["str"], "material_events": ["str"]}}\n\n'
            f"Headlines:\n{headlines_text}"
        ),
        schema_keys   = ["sentiment_score", "key_drivers", "risk_flags", "material_events"],
        max_tokens    = 500,
    )


def _ai_investment_thesis(ticker: str, mp: MarketProfile,
                           metrics_bundle: dict, ai_model: AIModel) -> str:
    bundle_text = json.dumps(metrics_bundle, indent=2, default=str)[:3000]
    prompt = (
        f"Given this data for {ticker} ({mp.market} market, reporting in {mp.currency}), "
        f"write a 150-word investment thesis for a portfolio manager. "
        f"Cover: valuation gap, quality assessment, risk factors, and recommended action. "
        f"Be specific with numbers. Return only the narrative text.\n\nData:\n{bundle_text}"
    )
    try:
        return ai_model.call(
            system_prompt = "You are a senior equity research analyst.",
            user_prompt   = prompt,
            max_tokens    = 300,
        )
    except Exception as e:
        logger.error(f"AI thesis call failed: {e}")
        return "Investment thesis unavailable."


def _kelly_position_size(iv_bull: float, iv_bear: float,
                          current_price: float, sentiment_score: float) -> float:
    if current_price <= 0 or iv_bull <= 0 or iv_bear <= 0:
        return 0.0
    upside   = (iv_bull - current_price) / current_price
    downside = (current_price - iv_bear) / current_price
    if upside <= 0:
        return 0.0
    kelly_f = (upside - downside) / upside
    half_k  = kelly_f * config.HALF_KELLY_FRACTION
    half_k *= (1 + sentiment_score * 0.1)
    return float(min(max(half_k, 0.0), config.MAX_POSITION_SIZE))


def _determine_signal(composite_iv: float, current_price: float, roic: float,
                       wacc: float, altman_z: float, altman_threshold: float,
                       sentiment_score: float, has_red_flag: bool) -> str:
    if has_red_flag:
        return "REVIEW_PENDING"
    if altman_z < altman_threshold:
        return "REJECT"
    if sentiment_score < -0.5:
        return "REJECT"
    if roic < wacc:
        return "REJECT"
    mos = (composite_iv - current_price) / current_price if current_price else 0
    if composite_iv > current_price * 1.20 and roic > wacc and sentiment_score > -0.3:
        return "STRONG_BUY"
    if 0.0 < mos < 0.20:
        return "WATCHLIST"
    return "REJECT"


def run_pipeline_1(mp: MarketProfile, db: DatabaseManager,
                    ai_model: AIModel, fred_key: str = "",
                    lite_mode_override: bool = False) -> dict:
    ticker = mp.yf_ticker
    run_id = make_run_id()
    logger.info(f"[P1] Starting — {ticker} ({mp.market}), run_id={run_id}")

    prior      = db.get_prior_analysis(ticker, market=mp.market)
    days_since = float("inf")
    if prior:
        try:
            days_since = (datetime.utcnow() -
                          datetime.fromisoformat(prior["timestamp"])).days
        except Exception:
            pass

    lite_mode = lite_mode_override or (days_since < config.LITE_MODE_DAYS)
    if lite_mode and prior:
        logger.info(f"[P1] LITE MODE — {ticker} analysed {days_since:.0f} days ago.")
        tk         = yf.Ticker(ticker)
        price_hist = tk.history(period="6mo")
        if not price_hist.empty:
            techs = _compute_technicals(price_hist)
            db.upsert_technical_snap(ticker, techs, mp.market)
            prior.update(techs)
        return prior

    logger.info(f"[P1.2] Data ingestion — {ticker}")
    tk = yf.Ticker(ticker)
    try:
        price_hist  = tk.history(period="5y")
        income_stmt = tk.financials
        balance_sht = tk.balance_sheet
        cash_flow   = tk.cashflow
        info        = tk.info or {}
    except Exception as e:
        logger.error(f"[P1.2] yfinance fetch failed for {ticker}: {e}")
        return {"ticker": ticker, "signal": "REVIEW_PENDING",
                "narrative": f"Data fetch error: {e}", "market": mp.market}

    analyst_y1_growth: Optional[float] = None
    try:
        est_df = tk.earnings_estimate
        if isinstance(est_df, pd.DataFrame) and not est_df.empty:
            growth_col = [c for c in est_df.columns if "growth" in c.lower()]
            if growth_col:
                g_val = est_df[growth_col[0]].mean()
                if not math.isnan(float(g_val)):
                    analyst_y1_growth = float(g_val)
    except Exception:
        pass
    if analyst_y1_growth is None:
        logger.info(f"[P1.2] Analyst growth estimate unavailable for {ticker}; "
                    "rev_cagr will be used in DCF.")

    if mp.market == "US":
        gdp_growth = 0.023
        try:
            gdp_series = fetch_fred_series("A191RL1Q225SBEA", fred_key)
            gdp_growth = float(gdp_series.iloc[-1]) / 100
        except Exception:
            db.log_audit(run_id, ticker, "GDP_GROWTH", "HARDCODED",
                         "FRED GDP fetch failed; using 2.3% default", "🟡", "US")
    else:
        gdp_growth = 0.065
        try:
            wb_gdp = fetch_worldbank_series("IN", "NY.GDP.MKTP.KD.ZG")
            if len(wb_gdp) > 0:
                gdp_growth = float(wb_gdp.iloc[-1])
        except Exception:
            db.log_audit(run_id, ticker, "GDP_GROWTH", "HARDCODED",
                         "World Bank GDP fetch failed; using 6.5% default", "🟡", "IN")

    if mp.market == "US":
        cik = fetch_cik_from_edgar(ticker.replace(".NS", "").replace(".BO", ""))
        geo = parse_edgar_geo_segment(cik)
        if geo == {"Domestic": 1.0}:
            db.log_audit(run_id, ticker, "GEO_REVENUE", "PROXY_BRIDGED",
                         "EDGAR geo parse failed; 100% domestic assumed", "🟠", "US")
    else:
        bse_code = fetch_bse_code(ticker)
        geo      = parse_bse_annual_report_geo_segment(bse_code)
        if geo == {"India": 1.0}:
            country = info.get("country", "India")
            geo = {country: 1.0}
            db.log_audit(run_id, ticker, "GEO_REVENUE", "PROXY_BRIDGED",
                         "BSE filing parse failed; yf.country used as 100% domestic",
                         "🟠", "IN")
    db.upsert_geo_exposure(ticker, geo, mp.market)

    db.upsert_stock_universe(
        ticker      = ticker,
        sector      = info.get("sector", "Unknown"),
        industry    = info.get("industry", "Unknown"),
        geo_primary = list(geo.keys())[0] if geo else "Unknown",
        market      = mp.market,
        currency    = mp.currency,
        exchange    = mp.exchange,
    )

    logger.info(f"[P1.3] Macro regime overlay — {ticker}")
    raw_sector = info.get("sector", "Unknown")
    sector_key = (config.NIFTY_SECTOR_MAP.get(raw_sector, raw_sector)
                  if mp.market == "IN" else raw_sector)
    regime     = db.get_sector_signal(sector_key, market=mp.market)

    tg_penalty = 0.0
    if regime:
        extra_raw    = regime.get("extra_json", "") or ""
        p_expansion  = float(_safe_json_get(extra_raw, "p_expansion",  0.5) or 0.5)
        p_contraction= float(_safe_json_get(extra_raw, "p_contraction", 0.2) or 0.2)
        p_transition = float(_safe_json_get(extra_raw, "p_transition",  0.3) or 0.3)
        if p_expansion > 0.60:
            tg_penalty = 0.0
        else:
            tg_penalty = (p_contraction * -0.0200) + (p_transition * -0.0100)

    logger.info(f"[P1.4] Cost of capital — {ticker}")
    wacc_dict = _compute_wacc(mp, price_hist, info, income_stmt, balance_sht,
                               run_id, db, fred_key)
    wacc = wacc_dict["wacc"]
    beta = wacc_dict["beta"]

    logger.info(f"[P1.5] Quality metrics — {ticker}")
    metrics  = _compute_quality_metrics(mp, info, income_stmt, balance_sht,
                                         cash_flow, run_id, db)
    roic     = metrics["roic"]
    altman_z = metrics["altman_z"]
    z_model  = metrics["z_model"]

    logger.info(f"[P1.6] Valuation — {ticker}")
    dcf_ivs = _valuation_dcf_monte_carlo(
        mp, metrics, wacc, gdp_growth, tg_penalty,
        cash_flow, info, run_id, db,
        analyst_y1_growth=analyst_y1_growth,
    )
    iv_bear = dcf_ivs["iv_bear"]
    iv_base = dcf_ivs["iv_base"]
    iv_bull = dcf_ivs["iv_bull"]

    rel_iv = _valuation_relative_multiples(mp, info, metrics, run_id, db)
    ddm_iv = _valuation_ddm(info, wacc, gdp_growth, tg_penalty)

    if ddm_iv and ddm_iv > 0:
        composite_iv = (0.30 * iv_base +
                        0.30 * (rel_iv if rel_iv and rel_iv > 0 else iv_base) +
                        0.40 * ddm_iv)
    else:
        composite_iv = (0.60 * iv_base +
                        0.40 * (rel_iv if rel_iv and rel_iv > 0 else iv_base))

    valid_close = price_hist["Close"].dropna()
    current_price = (float(valid_close.iloc[-1]) if not valid_close.empty
                     else (info.get("currentPrice") or info.get("regularMarketPrice") or 0))

    upside = (composite_iv - current_price) / current_price if current_price else 0
    mos    = upside

    logger.info(f"[P1.7] Sentiment analysis — {ticker}")
    sentiment_result = _sentiment_analysis(mp, ai_model)
    sentiment_score  = float(sentiment_result.get("sentiment_score") or 0.0)

    logger.info(f"[P1.8] Technical analysis — {ticker}")
    techs = _compute_technicals(price_hist)
    db.upsert_technical_snap(ticker, techs, mp.market)

    logger.info(f"[P1.9] Decision gate — {ticker}")
    altman_threshold = config.ALTMAN_SAFE_IN if mp.market == "IN" else config.ALTMAN_SAFE_US
    audit_flags      = db.get_audit_flags(run_id)
    has_red_flag     = any(f["flag_colour"] == "🔴" for f in audit_flags)

    signal = _determine_signal(
        composite_iv     = composite_iv,
        current_price    = current_price,
        roic             = roic,
        wacc             = wacc,
        altman_z         = altman_z,
        altman_threshold = altman_threshold,
        sentiment_score  = sentiment_score,
        has_red_flag     = has_red_flag,
    )

    position_size = _kelly_position_size(iv_bull, iv_bear, current_price, sentiment_score)

    delta_vs_prior = {}
    if prior:
        for key in ["composite_iv", "wacc", "roic", "sentiment_score", "altman_z"]:
            old     = prior.get(key)
            new_val = locals().get(key)
            if old and new_val:
                try:
                    delta_vs_prior[key] = float(new_val) - float(old)
                except Exception:
                    pass

    metrics_bundle = {
        "ticker": ticker, "market": mp.market, "currency": mp.currency,
        "signal": signal, "current_price": current_price,
        "composite_iv": composite_iv, "iv_base": iv_base,
        "iv_bear": iv_bear, "iv_bull": iv_bull,
        "upside": upside, "mos": mos,
        "wacc": wacc, "roic": roic, "spread": roic - wacc,
        "altman_z": altman_z, "z_model": z_model,
        "nd_ebitda": metrics["nd_ebitda"], "icr": metrics["icr"],
        "ccc": metrics["ccc"], "rev_cagr": metrics["rev_cagr"],
        "fcf_margin": metrics["fcf_margin"],
        "sentiment_score": sentiment_score,
        "risk_flags": sentiment_result.get("risk_flags", []),
        "cycle_phase": regime.get("cycle_phase", "N/A") if regime else "N/A",
        "sector_recommendation": regime.get("recommendation", "N/A") if regime else "N/A",
        "val_score": regime.get("val_score", 0.0) if regime else 0.0,
        **techs,
    }

    logger.info(f"[P1.10] AI investment thesis — {ticker}")
    narrative = _ai_investment_thesis(ticker, mp, metrics_bundle, ai_model)

    analysis_record = {
        "ticker": ticker, "run_id": run_id, "market": mp.market, "currency": mp.currency,
        "sector": info.get("sector", "Unknown"),
        "signal": signal, "tech_flag": techs["tech_flag"],
        "current_price": current_price,
        "composite_iv": composite_iv, "iv_base": iv_base,
        "iv_bear": iv_bear, "iv_bull": iv_bull,
        "upside": upside, "mos": mos,
        "wacc": wacc, "roic": roic, "ff3_beta": beta,
        "altman_z": altman_z, "z_model": z_model,
        "nd_ebitda": metrics["nd_ebitda"], "icr": metrics["icr"],
        "ccc": metrics["ccc"], "rev_cagr": metrics["rev_cagr"],
        "fcf_margin": metrics["fcf_margin"],
        "sentiment_score": sentiment_score,
        "sentiment_detail": sentiment_result,
        "delta_vs_prior": delta_vs_prior,
        "position_size": position_size,
        "narrative": narrative,
        "geo_exposure": geo,
        "cycle_phase": regime.get("cycle_phase") if regime else None,
        "p_expansion": _safe_json_get(
            regime.get("extra_json", "") if regime else "", "p_expansion"
        ),
        "sector_recommendation": regime.get("recommendation") if regime else None,
        "val_score": regime.get("val_score") if regime else None,
        "audit_flags": audit_flags,
        **techs,
    }

    db.upsert_stock_analysis(ticker, run_id, analysis_record)
    logger.info(f"[P1] Complete — {ticker} | Signal: {signal}")
    return analysis_record


def format_p1_report(a: dict) -> str:
    curr_sym = "₹" if a.get("currency") == "INR" else "$"
    flags_summary = "\n  ".join(
        f"{f['flag_colour']} {f['variable']} — {f['imputation_method']}: {f['justification']}"
        for f in a.get("audit_flags", [])
    ) or "None"

    ts_raw = a.get("timestamp") or datetime.utcnow().isoformat()
    try:
        ts_display = datetime.fromisoformat(ts_raw).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        ts_display = str(ts_raw)

    return f"""
╔══════════════════════════════════════════════════════════╗
║         STOCK ANALYSIS REPORT — {a.get('ticker',''):<10} [{a.get('market','')}]       ║
╚══════════════════════════════════════════════════════════╝
Market: {a.get('market')}   Currency: {a.get('currency')}
Run ID: {a.get('run_id')}   |   {ts_display}

SIGNAL:     {a.get('signal')}
TECH FLAG:  {a.get('tech_flag')}
ENTRY PRICE RECOMMENDATION: {curr_sym}{a.get('iv_base', 0):.2f}

VALUATION
  Composite IV:  {curr_sym}{a.get('composite_iv', 0):.2f}  (Base: {curr_sym}{a.get('iv_base', 0):.2f} | Bear: {curr_sym}{a.get('iv_bear', 0):.2f} | Bull: {curr_sym}{a.get('iv_bull', 0):.2f})
  Current Price: {curr_sym}{a.get('current_price', 0):.2f}
  Implied Upside: {a.get('upside', 0):.1%}
  Margin of Safety: {a.get('mos', 0):.1%}

QUALITY METRICS
  WACC: {a.get('wacc', 0):.2%}  |  ROIC: {a.get('roic', 0):.2%}  |  Spread: {(a.get('roic',0)-a.get('wacc',0)):.2%}
  Revenue CAGR 3Y: {a.get('rev_cagr', 0):.2%}  |  FCF Margin: {a.get('fcf_margin', 0):.2%}
  Net Debt/EBITDA: {a.get('nd_ebitda', 0):.2f}x  |  Interest Coverage: {a.get('icr', 0):.2f}x
  Altman Z-Score: {a.get('altman_z', 0):.2f} [{a.get('z_model', '')}]
  CCC: {a.get('ccc', 0):.0f} days

TECHNICALS
  RSI(14): {a.get('rsi', 0):.1f}  |  MACD Hist: {a.get('macd_hist', 0):+.3f}
  SMA50/200: {a.get('sma50', 0):.2f} / {a.get('sma200', 0):.2f}  |  ATR: {a.get('atr', 0):.2f}
  BB Width Percentile: {a.get('bb_pctile', 0):.0f}th  |  OBV Trend: {a.get('obv_dir', 'N/A')}

MACRO CONTEXT (from P3)
  Cycle Phase: {a.get('cycle_phase', 'N/A')}
  Sector Signal: {a.get('sector_recommendation', 'N/A')}  |  Val Score: {a.get('val_score', 0.0) or 0.0:+.3f}

SENTIMENT
  Score: {a.get('sentiment_score', 0):+.2f}  |  Material Events: {a.get('sentiment_detail', {}).get('material_events', [])}
  Key Risk Flags: {a.get('sentiment_detail', {}).get('risk_flags', [])}

INVESTMENT THESIS
{a.get('narrative', 'N/A')}

DATA QUALITY
  {flags_summary}
  Audit Log: iis_memory.db → audit_log table, run_id={a.get('run_id')}
══════════════════════════════════════════════════════════
""".strip()