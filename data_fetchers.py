"""
All external data fetching — FRED, RBI, World Bank, BSE/NSE, SEC EDGAR,
Ken French, Nifty 500 constituents, sector PE/PB.
"""
from __future__ import annotations
import io, json, logging, os, re, time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional

import pandas as pd
import numpy  as np
import requests
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_fred_series(series_id: str, fred_key: str) -> pd.Series:
    import fredapi
    fred = fredapi.Fred(api_key=fred_key)
    data = fred.get_series(series_id)
    return data.dropna()


def fetch_rbi_series(series_id: str) -> pd.Series:
    url = f"https://api.rbi.org.in/api/v1/SeriesData?seriesId={series_id}"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data    = resp.json()
        records = data.get("seriesData", [])
        if not records:
            raise ValueError("Empty RBI response")
        df = pd.DataFrame(records)
        df["date"]  = pd.to_datetime(df["date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna().set_index("date")["value"].sort_index()
        proxy = df.dropna() / 100
        proxy.index = pd.to_datetime(proxy.index).tz_localize(None)
        return proxy
        
    except Exception as e:
        logger.warning(f"RBI DBIE fetch failed for {series_id}: {e}. Using hardcoded fallback.")
        # ^INBMK is dead on Yahoo. Return flat Series at current RBI policy rate ~6.5%.
        
        # FIX: Use tz-naive 'today().normalize()' instead of 'utcnow()'
        idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=60, freq="MS")
        fallback_series = pd.Series(0.065, index=idx)
        
        # BULLETPROOF SAFEGUARD: Strip any timezone just in case
        if fallback_series.index.tz is not None:
            fallback_series.index = fallback_series.index.tz_localize(None)
            
        return fallback_series


def fetch_worldbank_series(country_code: str, indicator: str) -> pd.Series:
    url = (f"https://api.worldbank.org/v2/country/{country_code}"
           f"/indicator/{indicator}?format=json&mrv=30&per_page=30")
    try:
        resp    = requests.get(url, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        records = payload[1] if len(payload) > 1 else []
        if not records:
            raise ValueError("Empty World Bank response")
        rows = [(r["date"], r["value"]) for r in records if r["value"] is not None]
        s    = pd.Series(dict(rows), name=indicator, dtype=float)
        s.index = pd.to_datetime(s.index, format="%Y")
        s = s.sort_index().dropna().resample("MS").ffill()
        return s / 100
    except Exception as e:
        logger.warning(f"World Bank fetch failed for {country_code}/{indicator}: {e}")
        return pd.Series(dtype=float)


_NIFTY500_CACHE: Optional[pd.DataFrame] = None
_NIFTY500_CACHE_TS: Optional[datetime]  = None
NIFTY500_CACHE_DAYS = 30

def load_nifty500_constituents() -> pd.DataFrame:
    global _NIFTY500_CACHE, _NIFTY500_CACHE_TS
    cache_file = "nifty500_constituents.csv"

    if _NIFTY500_CACHE is not None and _NIFTY500_CACHE_TS is not None:
        if (datetime.utcnow() - _NIFTY500_CACHE_TS).days < NIFTY500_CACHE_DAYS:
            return _NIFTY500_CACHE

    if os.path.exists(cache_file):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_file))
        if (datetime.utcnow() - mtime).days < NIFTY500_CACHE_DAYS:
            df = pd.read_csv(cache_file)
            _NIFTY500_CACHE    = df
            _NIFTY500_CACHE_TS = mtime
            return df

    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip() for c in df.columns]
        df.to_csv(cache_file, index=False)
        _NIFTY500_CACHE    = df
        _NIFTY500_CACHE_TS = datetime.utcnow()
        logger.info("Nifty 500 constituents refreshed from NSE.")
        return df
    except Exception as e:
        logger.warning(f"Nifty 500 download failed: {e}. Using empty DataFrame.")
        return pd.DataFrame(columns=["Symbol", "Company Name", "Industry"])


# Maps Nifty sector ETF index symbol → tradeable NSE ETF ticker on yfinance
_NIFTY_SECTOR_TO_ETF = {
    "^CNXIT":      "ITBEES.NS",
    "^NSEBANK":    "BANKBEES.NS",
    "^CNXAUTO":    "AUTOIETF.NS",
    "^CNXPHARMA":  "PHARMABEES.NS",
    "^CNXFMCG":    "FMCGIETF.NS",
    "^CNXMETAL":   "METALIETF.NS",
    "^CNXREALTY":  "NIFTYREITY.NS",
    "^CNXENERGY":  "ENERGIETF.NS",
    "^CNXINFRA":   "INFRABEES.NS",
    "^CNXPSUBANK": "PSUBNKBEES.NS",
    "^CNXCONSUM":  "CONSUMBEES.NS",
}

# Top 5 constituents per sector as fallback when ETF info is missing
_NIFTY_SECTOR_CONSTITUENTS = {
    "^CNXIT":      ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS"],
    "^NSEBANK":    ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
    "^CNXAUTO":    ["MARUTI.NS", "M&M.NS", "TATAMOTORS.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS"],
    "^CNXPHARMA":  ["SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "APOLLOHOSP.NS"],
    "^CNXFMCG":    ["HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "DABUR.NS"],
    "^CNXMETAL":   ["TATASTEEL.NS", "HINDALCO.NS", "JSWSTEEL.NS", "COALINDIA.NS", "VEDL.NS"],
    "^CNXREALTY":  ["DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "PRESTIGE.NS", "PHOENIXLTD.NS"],
    "^CNXENERGY":  ["RELIANCE.NS", "ONGC.NS", "BPCL.NS", "IOC.NS", "NTPC.NS"],
    "^CNXINFRA":   ["LT.NS", "ADANIPORTS.NS", "POWERGRID.NS", "NTPC.NS", "ADANIGREEN.NS"],
    "^CNXPSUBANK": ["SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS"],
    "^CNXCONSUM":  ["HINDUNILVR.NS", "ITC.NS", "TITAN.NS", "TATACONSUM.NS", "PIDILITIND.NS"],
}


def _fetch_pe_pb_from_etf(etf_ticker: str) -> tuple:
    """Try to get PE and PB from a tradeable ETF's yfinance info. Returns (pe, pb) or (None, None)."""
    try:
        info = yf.Ticker(etf_ticker).info
        pe   = info.get("trailingPE") or info.get("forwardPE")
        pb   = info.get("priceToBook")
        if pe and pb:
            return float(pe), float(pb)
    except Exception:
        pass
    return None, None


def _fetch_pe_pb_from_constituents(tickers: list) -> tuple:
    """Compute market-cap-weighted PE and PB from a list of stock tickers."""
    pe_list, pb_list, cap_list = [], [], []
    for t in tickers:
        try:
            info   = yf.Ticker(t).info
            pe     = info.get("trailingPE")
            pb     = info.get("priceToBook")
            mktcap = info.get("marketCap", 0) or 0
            if pe and pb and mktcap > 0:
                pe_list.append(float(pe))
                pb_list.append(float(pb))
                cap_list.append(float(mktcap))
        except Exception:
            continue
    if not pe_list:
        return None, None
    weights = np.array(cap_list) / sum(cap_list)
    w_pe    = float(np.dot(weights, pe_list))
    w_pb    = float(np.dot(weights, pb_list))
    return w_pe, w_pb


def fetch_nse_sector_pe(sector_index_symbol: str) -> pd.Series:
    """
    Fetch current sector PE via:
      1. Tradeable NSE ETF yfinance info
      2. Weighted average of top constituents
      3. Empty Series (caller uses hardcoded prior)
    Returns a single-point Series so callers can use .iloc[-1].
    """
    # Try ETF first
    etf = _NIFTY_SECTOR_TO_ETF.get(sector_index_symbol)
    if etf:
        pe, _ = _fetch_pe_pb_from_etf(etf)
        if pe:
            logger.info(f"PE for {sector_index_symbol} from ETF {etf}: {pe:.1f}")
            return pd.Series([pe], index=[pd.Timestamp.utcnow()])

    # Try constituents
    constituents = _NIFTY_SECTOR_CONSTITUENTS.get(sector_index_symbol, [])
    if constituents:
        pe, _ = _fetch_pe_pb_from_constituents(constituents)
        if pe:
            logger.info(f"PE for {sector_index_symbol} from constituents: {pe:.1f}")
            return pd.Series([pe], index=[pd.Timestamp.utcnow()])

    logger.warning(f"PE fetch failed for {sector_index_symbol}; will use prior.")
    return pd.Series(dtype=float)


def fetch_nse_sector_pb(sector_index_symbol: str) -> pd.Series:
    """Same cascade as fetch_nse_sector_pe but for PB ratio."""
    etf = _NIFTY_SECTOR_TO_ETF.get(sector_index_symbol)
    if etf:
        _, pb = _fetch_pe_pb_from_etf(etf)
        if pb:
            return pd.Series([pb], index=[pd.Timestamp.utcnow()])

    constituents = _NIFTY_SECTOR_CONSTITUENTS.get(sector_index_symbol, [])
    if constituents:
        _, pb = _fetch_pe_pb_from_constituents(constituents)
        if pb:
            return pd.Series([pb], index=[pd.Timestamp.utcnow()])

    return pd.Series(dtype=float)


def compute_weighted_ev_ebitda(constituents: list[str], market: str = "US") -> float:
    ev_list, mktcap_list = [], []
    for t in constituents[:10]:
        try:
            info   = yf.Ticker(t).info
            ev     = info.get("enterpriseValue", 0) or 0
            ebitda = info.get("ebitda", 0) or 0
            mktcap = info.get("marketCap", 0) or 0
            if ebitda > 0 and mktcap > 0:
                ev_list.append(ev / ebitda)
                mktcap_list.append(mktcap)
        except Exception:
            continue
    if not ev_list:
        return float("nan")
    weights = np.array(mktcap_list) / sum(mktcap_list)
    return float(np.dot(weights, ev_list[:len(weights)]))


def fetch_cik_from_edgar(ticker: str) -> Optional[str]:
    try:
        resp = requests.get(
            f"https://www.sec.gov/cgi-bin/browse-edgar?company=&CIK={ticker}"
            f"&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany",
            timeout=15, headers={"User-Agent": "iis-system research@iis.com"},
        )
        match = re.search(r"CIK=(\d+)", resp.text)
        return match.group(1) if match else None
    except Exception as e:
        logger.warning(f"CIK lookup failed for {ticker}: {e}")
        return None


def parse_edgar_geo_segment(cik: Optional[str]) -> dict:
    if not cik:
        return {"Domestic": 1.0}
    try:
        url  = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
        resp = requests.get(url, timeout=20,
                            headers={"User-Agent": "iis-system research@iis.com"})
        resp.raise_for_status()
        facts = resp.json()
        gaap  = facts.get("facts", {}).get("us-gaap", {})

        geo_concepts = [
            k for k in gaap
            if "Geographic" in k and ("Revenue" in k or "Revenues" in k)
        ]

        geo: dict = {}
        for concept in geo_concepts[:5]:
            units  = gaap[concept].get("units", {}).get("USD", [])
            if units:
                latest = max(units, key=lambda x: x.get("end", ""), default=None)
                if latest:
                    label = (concept
                             .replace("RevenueFrom", "")
                             .replace("Revenues", "")
                             .replace("Revenue", "")
                             .replace("Geographic", "")
                             .strip())
                    geo[label] = latest.get("val", 0)
        if geo:
            total = sum(geo.values())
            return {k: v / total for k, v in geo.items() if total > 0}
    except Exception as e:
        logger.warning(f"EDGAR geo parse failed for CIK {cik}: {e}")
    return {"Domestic": 1.0}


def fetch_bse_code(ticker: str) -> Optional[str]:
    base = ticker.replace(".NS", "").replace(".BO", "")
    try:
        url  = f"https://www.nseindia.com/api/quote-equity?symbol={base}"
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0",
                              "Accept-Language": "en-US,en;q=0.9"})
        sess.get("https://www.nseindia.com", timeout=10)
        resp = sess.get(url, timeout=15)
        data = resp.json()
        return str(data.get("info", {}).get("isin", ""))
    except Exception as e:
        logger.warning(f"BSE code lookup failed for {ticker}: {e}")
        return None


def parse_bse_annual_report_geo_segment(bse_code: Optional[str]) -> dict:
    if not bse_code:
        return {"India": 1.0}
    return {"India": 1.0}


def fetch_spy_sector_weights() -> dict:
    try:
        json_url = ("https://www.ssga.com/library-content/products/fund-data/"
                    "etfs/us/holdings-daily-us-en-spy.xlsx")
        df = pd.read_excel(json_url, skiprows=3)
        if "GICS Sector" in df.columns and "Weight" in df.columns:
            wts = df.groupby("GICS Sector")["Weight"].sum()
            return (wts / wts.sum()).to_dict()
    except Exception:
        pass
    return {
        "Information Technology": 0.29, "Health Care": 0.13,
        "Financials": 0.13, "Consumer Discretionary": 0.10,
        "Industrials": 0.09, "Communication Services": 0.09,
        "Consumer Staples": 0.06, "Energy": 0.04,
        "Real Estate": 0.025, "Materials": 0.025, "Utilities": 0.025,
    }


def fetch_nifty50_sector_weights() -> dict:
    return {
        "Banking": 0.28, "IT": 0.15, "Energy": 0.12,
        "FMCG": 0.09, "Auto": 0.08, "Pharma": 0.07,
        "Metals": 0.05, "Infrastructure": 0.06,
        "Realty": 0.03, "PSU Banks": 0.04, "Consumption": 0.03,
    }


def fetch_acwi_sector_weights() -> dict:
    return {
        "Information Technology": 0.24, "Financials": 0.16,
        "Health Care": 0.11, "Consumer Discretionary": 0.11,
        "Industrials": 0.10, "Communication Services": 0.08,
        "Consumer Staples": 0.07, "Energy": 0.05,
        "Materials": 0.04, "Real Estate": 0.03, "Utilities": 0.03,
    }


def fetch_vt_mktcap_weights(universe: list[str]) -> dict:
    caps = {}
    for t in universe:
        try:
            caps[t] = yf.Ticker(t).info.get("marketCap", 0) or 0
        except Exception:
            caps[t] = 0
    total = sum(caps.values())
    if total == 0:
        n = len(universe)
        return {t: 1.0 / n for t in universe}
    return {t: v / total for t, v in caps.items()}


def fetch_nifty500_mktcap_weights(universe: list[str]) -> dict:
    return fetch_vt_mktcap_weights(universe)


def fetch_ff3_factors() -> pd.DataFrame:
    import pandas_datareader.data as web
    try:
        ff3 = web.DataReader(
            "F-F_Research_Data_Factors_daily", "famafrench", start="2018-01-01"
        )[0]
        return ff3 / 100
    except Exception as e:
        logger.warning(f"Fama-French data fetch failed: {e}")
        return pd.DataFrame()