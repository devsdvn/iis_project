"""
Institutional Investment Intelligence System v3.1
All configuration constants — market maps, sector maps, API keys from env.
"""
import json, os
from dotenv import load_dotenv

load_dotenv()

FRED_API_KEY        = os.getenv("FRED_API_KEY", "")
ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "")

AI_PROVIDER         = os.getenv("AI_PROVIDER", "anthropic")
AI_MODEL_NAME       = os.getenv("AI_MODEL_NAME", "claude-sonnet-4-20250514")

DB_PATH = os.getenv("DB_PATH", "iis_memory.db")

US_SECTOR_ETF_MAP = {
    "XLK":  "Technology",
    "XLF":  "Financials",
    "XLE":  "Energy",
    "XLV":  "Health Care",
    "XLI":  "Industrials",
    "XLP":  "Consumer Staples",
    "XLU":  "Utilities",
    "XLB":  "Materials",
    "XLRE": "Real Estate",
    "XLC":  "Communication Services",
    "XLY":  "Consumer Discretionary",
}

NIFTY_SECTOR_ETF_MAP = {
    "^CNXIT":      "IT",
    "^NSEBANK":    "Banking",
    "^CNXAUTO":    "Auto",
    "^CNXPHARMA":  "Pharma",
    "^CNXFMCG":    "FMCG",
    "^CNXMETAL":   "Metals",
    "^CNXREALTY":  "Realty",
    "^CNXENERGY":  "Energy",
    "^CNXINFRA":   "Infrastructure",
    "^CNXPSUBANK": "PSU Banks",
    "^CNXCONSUM":  "Consumption",
}

US_NEWS_RSS_MAP = {
    "market": "https://finance.yahoo.com/rss/topstories",
    "sector": "https://news.google.com/rss/search?q={sector}+stocks+US",
}

INDIA_NEWS_RSS_MAP = {
    "market": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "sector": "https://news.google.com/rss/search?q={sector}+India+stocks",
    "alt":    "https://www.moneycontrol.com/rss/marketreports.xml",
}

US_SECTOR_ROTATION_TABLE = {
    "Early Expansion": {"overweight": ["Technology", "Financials"],
                        "underweight": ["Utilities", "Consumer Staples"]},
    "Mid Expansion":   {"overweight": ["Industrials", "Materials"],
                        "underweight": ["Energy", "Real Estate"]},
    "Late Expansion":  {"overweight": ["Energy", "Materials"],
                        "underweight": ["Technology", "Financials"]},
    "Contraction":     {"overweight": ["Consumer Staples", "Health Care", "Utilities"],
                        "underweight": ["Technology", "Industrials"]},
    "Trough":          {"overweight": ["Financials", "Real Estate", "Industrials"],
                        "underweight": ["Consumer Staples"]},
}

INDIA_SECTOR_ROTATION_TABLE = {
    "Early Expansion": {"overweight": ["Banking", "Auto"],
                        "underweight": ["IT", "Pharma"]},
    "Mid Expansion":   {"overweight": ["IT", "Infrastructure"],
                        "underweight": ["FMCG", "Utilities"]},
    "Late Expansion":  {"overweight": ["FMCG", "Pharma"],
                        "underweight": ["Auto", "Realty"]},
    "Contraction":     {"overweight": ["FMCG", "Pharma", "IT"],
                        "underweight": ["Realty", "Metals", "Auto"]},
    "Trough":          {"overweight": ["PSU Banks", "Infrastructure", "Metals"],
                        "underweight": ["FMCG"]},
}

INDIA_SECTOR_KEYWORD_MAP = {
    "IT":             ["IT stocks India", "Infosys TCS", "software exports India", "Nifty IT"],
    "Banking":        ["bank nifty", "banking stocks India", "RBI rate", "NPA India"],
    "Auto":           ["auto sales India", "EV India", "SIAM data", "Maruti Suzuki"],
    "Pharma":         ["pharma stocks India", "USFDA India", "generic drugs export"],
    "FMCG":           ["FMCG India", "rural demand India", "Hindustan Unilever"],
    "Metals":         ["steel India", "Tata Steel", "metal stocks", "commodity India"],
    "Realty":         ["real estate India", "DLF", "housing sales India"],
    "Energy":         ["oil India", "ONGC Reliance", "energy stocks India"],
    "Infrastructure": ["infra India", "capex India", "L&T", "government spending"],
    "PSU Banks":      ["SBI PNB", "PSU bank stocks", "government bank India"],
    "Consumption":    ["consumer spending India", "discretionary India"],
}

US_SECTOR_KEYWORD_MAP = {
    "Energy":                 ["oil price", "energy stocks", "XLE", "crude oil"],
    "Technology":             ["tech stocks", "semiconductor", "software earnings", "XLK"],
    "Financials":             ["bank earnings", "interest rates", "XLF", "credit"],
    "Health Care":            ["pharma FDA", "biotech", "healthcare reform", "XLV"],
    "Industrials":            ["manufacturing PMI", "industrial output", "XLI", "capex"],
    "Consumer Staples":       ["consumer staples", "XLP", "retail sales"],
    "Utilities":              ["utility stocks", "XLU", "electricity rates"],
    "Materials":              ["commodities", "XLB", "mining stocks"],
    "Real Estate":            ["REIT", "housing market", "XLRE", "mortgage rates"],
    "Communication Services": ["media stocks", "telecom", "XLC", "streaming"],
    "Consumer Discretionary": ["retail earnings", "consumer spending", "discretionary"],
}

NIFTY_SECTOR_MAP = {
    "Technology":             "IT",
    "Financial Services":     "Banking",
    "Consumer Cyclical":      "Auto",
    "Healthcare":             "Pharma",
    "Consumer Defensive":     "FMCG",
    "Basic Materials":        "Metals",
    "Real Estate":            "Realty",
    "Energy":                 "Energy",
    "Industrials":            "Infrastructure",
    "Utilities":              "Infrastructure",
    "Communication Services": "IT",
}

DAMODARAN_ERP = {
    "US": 0.0472,
    "IN": 0.0920,
}

FF3_SMB_PREMIUM = 0.025
FF3_HML_PREMIUM = 0.030

ALTMAN_SAFE_US = 1.81
ALTMAN_SAFE_IN = 2.60

LITE_MODE_DAYS            = 21
P3_STALENESS_HOURS        = 24
PYTRENDS_SLEEP_SEC        = 2
REBALANCE_THRESHOLD       = 0.05
WEIGHT_DRIFT_ALERT        = 0.035
HALF_KELLY_FRACTION       = 0.5
MAX_POSITION_SIZE         = 0.10
GEO_CONCENTRATION_LIMIT   = 0.40
MIXED_PORTFOLIO_THRESHOLD = 0.70

BL_RISK_AVERSION = 2.5
BL_TAU           = 0.05

DCF_N_SIMS   = 1000
CVAR_MC_SIMS = 10000
DCF_N_YEARS  = 5

RISK_REDUCTION_MAX_ITER = 20
RISK_REDUCTION_STEP     = 0.02

_IPS_DEFAULTS = {
    "max_beta":          1.3,
    "max_cvar_99":       0.025,
    "max_drawdown":     -0.20,
    "sector_cap":        0.35,
    "max_var_99":        0.03,
    "max_portfolio_vol": 0.20,
}

def load_ips() -> dict:
    try:
        with open("ips.json", "r") as f:
            data = json.load(f)
        return {**_IPS_DEFAULTS, **data}
    except Exception:
        return _IPS_DEFAULTS.copy()

IPS = load_ips()