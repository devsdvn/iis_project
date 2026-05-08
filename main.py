"""
Institutional Investment Intelligence System v3.1 — Dual-Market Architecture
Entry points: run_stock(ticker) | run_portfolio()
"""
from __future__ import annotations
import argparse, logging, os, sys
from typing import Optional

import config
from database       import DatabaseManager
from market_profile import MarketProfile
from models         import get_model
from mcp_client     import get_mcp_client
from pipeline3      import run_pipeline_3
from pipeline1      import run_pipeline_1, format_p1_report
from pipeline2      import run_pipeline_2, format_p2_report

logging.basicConfig(
    level    = logging.INFO,
    format   = "%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("iis.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("IIS")


def run_pipeline_0() -> DatabaseManager:
    logger.info("[P0] Initialising database...")
    db = DatabaseManager(config.DB_PATH)
    logger.info("[P0] Database ready.")
    return db


def run_stock(ticker_raw: str,
              ai_provider:   Optional[str] = None,
              ai_model_name: Optional[str] = None) -> dict:
    logger.info(f"═══ RUN STOCK: {ticker_raw} ═══")
    db       = run_pipeline_0()
    mp       = MarketProfile(ticker_raw)
    ai_model = get_model(ai_provider, ai_model_name)
    fred_key = config.FRED_API_KEY

    logger.info(f"[MAIN] Running P3 for market={mp.market}...")
    run_pipeline_3(mp, db, ai_model, fred_key)

    logger.info(f"[MAIN] Running P1 for {mp.yf_ticker}...")
    analysis = run_pipeline_1(mp, db, ai_model, fred_key)

    print("\n" + format_p1_report(analysis))
    return analysis


def run_portfolio(live_mcp:      bool = False,
                  stub_holdings: Optional[list[dict]] = None,
                  ai_provider:   Optional[str] = None,
                  ai_model_name: Optional[str] = None) -> dict:
    logger.info("═══ RUN PORTFOLIO ═══")
    db       = run_pipeline_0()
    ai_model = get_model(ai_provider, ai_model_name)
    fred_key = config.FRED_API_KEY

    mcp          = get_mcp_client(live=live_mcp, holdings=stub_holdings or [])
    holdings_objs= mcp.call("get_portfolio_holdings")

    if not holdings_objs:
        logger.error("MCP returned empty holdings. Exiting.")
        return {}

    holdings_raw = [h.to_dict() for h in holdings_objs]
    profiles     = {h["ticker"]: MarketProfile(h["ticker"]) for h in holdings_raw}

    markets_present = set(mp.market for mp in profiles.values())
    for market in markets_present:
        sample_mp = next(mp for mp in profiles.values() if mp.market == market)
        logger.info(f"[MAIN] Running P3 for market={market}...")
        run_pipeline_3(sample_mp, db, ai_model, fred_key)

    analyses: dict[str, dict] = {}
    for holding in holdings_raw:
        t  = holding["ticker"]
        mp = profiles[t]
        logger.info(f"[MAIN] Running P1 for {t}...")
        try:
            analyses[t] = run_pipeline_1(mp, db, ai_model, fred_key)
        except Exception as e:
            logger.error(f"[MAIN] P1 failed for {t}: {e}. Continuing with "
                         f"remaining tickers.")
            analyses[t] = {
                "ticker":    t,
                "signal":    "REVIEW_PENDING",
                "narrative": f"P1 error: {e}",
                "market":    mp.market,
                "sector":    "Unknown",
            }

    if not analyses:
        logger.error("All P1 runs failed. Cannot proceed to P2.")
        return {"signal": "REVIEW_PENDING", "error": "All P1 analyses failed"}

    logger.info("[MAIN] Running P2 (portfolio engine)...")
    report = run_pipeline_2(holdings_raw, profiles, analyses, db, ai_model, fred_key)

    print("\n" + format_p2_report(report))
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Institutional Investment Intelligence System v3.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py stock AAPL
  python main.py stock RELIANCE.NS
  python main.py portfolio
  python main.py portfolio --live-mcp
  python main.py portfolio --stub-holdings '[{"ticker":"AAPL","shares":100,"avg_cost":170.0,"current_price":195.0,"weight":0.5,"market":"US"}]'
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    stock_p = sub.add_parser("stock", help="Analyse a single stock")
    stock_p.add_argument("ticker")
    stock_p.add_argument("--ai-provider", default=None)
    stock_p.add_argument("--ai-model",    default=None)

    port_p = sub.add_parser("portfolio", help="Full portfolio optimisation")
    port_p.add_argument("--live-mcp", action="store_true")
    port_p.add_argument("--stub-holdings", default=None, type=str)
    port_p.add_argument("--ai-provider",   default=None)
    port_p.add_argument("--ai-model",      default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.command == "stock":
        run_stock(
            ticker_raw    = args.ticker,
            ai_provider   = args.ai_provider,
            ai_model_name = args.ai_model,
        )
    elif args.command == "portfolio":
        stub = None
        if args.stub_holdings:
            import json
            stub = json.loads(args.stub_holdings)
        run_portfolio(
            live_mcp      = args.live_mcp,
            stub_holdings = stub,
            ai_provider   = args.ai_provider,
            ai_model_name = args.ai_model,
        )