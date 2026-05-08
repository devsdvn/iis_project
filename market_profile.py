"""
Market Resolution Layer — runs before any pipeline executes.
Identifies US / NSE (India) / BSE (India) from ticker suffix.
"""
from __future__ import annotations
import config


class MarketProfile:
    """
    Routing spine of the dual-market system.
    Instantiated once per ticker, passed to all pipeline functions.
    """

    def __init__(self, ticker_raw: str):
        t = ticker_raw.upper().strip()

        if t.endswith(".NS"):
            self.market          = "IN"
            self.exchange        = "NSE"
            self.yf_ticker       = t
            self.currency        = "INR"
            self.benchmark       = "^NSEI"
            self.rf_source       = "IN_GSEC_10Y"
            self.sector_indices  = config.NIFTY_SECTOR_ETF_MAP
            self.news_feeds      = config.INDIA_NEWS_RSS_MAP
            self.macro_source    = "RBI_MOSPI"
            self.filing_source   = "BSE_NSE"

        elif t.endswith(".BO"):
            self.market          = "IN"
            self.exchange        = "BSE"
            self.yf_ticker       = t
            self.currency        = "INR"
            self.benchmark       = "^BSESN"
            self.rf_source       = "IN_GSEC_10Y"
            self.sector_indices  = config.NIFTY_SECTOR_ETF_MAP
            self.news_feeds      = config.INDIA_NEWS_RSS_MAP
            self.macro_source    = "RBI_MOSPI"
            self.filing_source   = "BSE_NSE"

        else:
            self.market          = "US"
            self.exchange        = "NYSE/NASDAQ"
            self.yf_ticker       = t
            self.currency        = "USD"
            self.benchmark       = "SPY"
            self.rf_source       = "DGS10"
            self.sector_indices  = config.US_SECTOR_ETF_MAP
            self.news_feeds      = config.US_NEWS_RSS_MAP
            self.macro_source    = "FRED"
            self.filing_source   = "SEC_EDGAR"

        self.ticker = t

    def __repr__(self):
        return (f"MarketProfile(ticker={self.yf_ticker}, market={self.market}, "
                f"exchange={self.exchange}, currency={self.currency})")