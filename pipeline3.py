"""
Pipeline 3 — Sector Rotation & Macro Intelligence
Phases: 3.1 HMM cycle, 3.2 pytrends momentum, 3.3 AI news,
        3.4 valuation gate, 3.5 DB + AI briefing
"""
from __future__ import annotations
import logging, time, json
from datetime import datetime
from typing import Optional

import numpy  as np
import pandas as pd
import yfinance as yf
import feedparser
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

import config
from market_profile import MarketProfile
from database       import DatabaseManager
from data_fetchers  import (
    fetch_fred_series, fetch_rbi_series, fetch_worldbank_series,
    fetch_nse_sector_pe, fetch_nse_sector_pb, compute_weighted_ev_ebitda,
)
from models import AIModel, safe_json_call

logger = logging.getLogger(__name__)


def _phase_3_1_hmm(mp: MarketProfile, fred_key: str) -> dict:
    logger.info(f"[P3.1] HMM cycle fit — market={mp.market}")

    if mp.market == "US":
        pmi    = fetch_fred_series("NAPM",        fred_key)
        spread = fetch_fred_series("T10Y2Y",       fred_key)
        credit = fetch_fred_series("BAMLC0A0CMEY", fred_key)
        lei    = fetch_fred_series("USSLIND",      fred_key)
        claims = fetch_fred_series("ICSA",         fred_key)
        series_list = [pmi, spread, credit, lei, claims]
        labels      = ["PMI", "Spread", "Credit", "LEI", "Claims"]
    else:
        # India 10Y G-Sec: ^INBMK is dead. Use World Bank bond yield indicator
        # or hardcoded ~6.85% flat series as fallback.
        try:
            gsec_raw = fetch_worldbank_series("IN", "FR.INR.RINR")
            # FR.INR.RINR = real interest rate; add ~5% inflation to approximate nominal
            gsec_10y = (gsec_raw + 0.05).resample("MS").last().dropna()
            if gsec_10y.empty:
                raise ValueError("Empty World Bank series")
        except Exception:
            # FIX: Use tz-naive 'today().normalize()' instead of 'utcnow()'
            idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=60, freq="MS")
            gsec_10y = pd.Series(0.0685, index=idx)
            
        # BULLETPROOF SAFEGUARD: Strip any timezone from the final series
        if gsec_10y.index.tz is not None:
            gsec_10y.index = gsec_10y.index.tz_localize(None)

        repo_rate    = fetch_rbi_series("FBIL_OVERNIGHT_MIBOR")
        spread    = (gsec_10y.resample("MS").last() - repo_rate.resample("MS").last()).dropna()
        india_cpi    = fetch_worldbank_series("IN", "FP.CPI.TOTL.ZG")
        india_iip    = fetch_worldbank_series("IN", "NV.IND.MANF.ZS")
        india_unrate = fetch_worldbank_series("IN", "SL.UEM.TOTL.ZS")
        series_list  = [spread, repo_rate, india_cpi, india_iip, india_unrate]
        labels       = ["Spread", "RepoRate", "CPI", "IIP", "Unemployment"]

    df = pd.concat(series_list, axis=1)
    df.columns = labels
    df = df.resample("MS").last().ffill().dropna().iloc[-24:]

    if len(df) < 6:
        logger.warning("[P3.1] Insufficient macro data; defaulting to Mid Expansion.")
        return {"cycle_phase": "Mid Expansion",
                "p_expansion": 0.5, "p_contraction": 0.2, "p_transition": 0.3}

    scaler = StandardScaler()
    X      = scaler.fit_transform(df.values)

    try:
        model = GaussianHMM(n_components=3, covariance_type="diag",
                            n_iter=200, random_state=42)
        model.fit(X)
        posteriors    = model.predict_proba(X)
        last_post     = posteriors[-1]

        means    = model.means_
        rank_idx = np.argsort(means[:, 0])
        state_map = {
            rank_idx[0]: "Contraction",
            rank_idx[1]: "Transition",
            rank_idx[2]: "Expansion",
        }

        dominant_state = int(np.argmax(last_post))
        dominant_label = state_map.get(dominant_state, "Mid Expansion")

        if dominant_label == "Expansion":
            credit_level = df.iloc[-1, 1] if df.shape[1] > 1 else 0
            credit_mean  = df.iloc[:, 1].mean() if df.shape[1] > 1 else 0
            if credit_level < credit_mean * 0.9:
                cycle_phase = "Early Expansion"
            elif credit_level < credit_mean * 1.1:
                cycle_phase = "Mid Expansion"
            else:
                cycle_phase = "Late Expansion"
        elif dominant_label == "Contraction":
            trend_window = df.iloc[-3:, 0].mean() if len(df) >= 3 else df.iloc[-1, 0]
            cycle_phase = "Trough" if trend_window < df.iloc[:, 0].quantile(0.2) \
                          else "Contraction"
        else:
            cycle_phase = "Mid Expansion"

        p_exp  = float(sum(last_post[i] for i in range(3)
                           if state_map.get(i) == "Expansion"))
        p_con  = float(sum(last_post[i] for i in range(3)
                           if state_map.get(i) == "Contraction"))
        p_tran = float(sum(last_post[i] for i in range(3)
                           if state_map.get(i) == "Transition"))

        return {"cycle_phase": cycle_phase,
                "p_expansion": p_exp, "p_contraction": p_con, "p_transition": p_tran}

    except Exception as e:
        logger.warning(f"[P3.1] HMM fit failed: {e}. Defaulting to Mid Expansion.")
        return {"cycle_phase": "Mid Expansion",
                "p_expansion": 0.5, "p_contraction": 0.2, "p_transition": 0.3}


def _phase_3_2_trend(mp: MarketProfile) -> dict:
    logger.info(f"[P3.2] Trend momentum scan — market={mp.market}")
    from pytrends.request import TrendReq

    sector_map     = (config.INDIA_SECTOR_KEYWORD_MAP if mp.market == "IN"
                      else config.US_SECTOR_KEYWORD_MAP)
    sector_indices = mp.sector_indices
    benchmark      = mp.benchmark

    try:
        bench_hist = yf.download(benchmark, period="6mo", progress=False)["Close"]
        bench_3m   = float((bench_hist.iloc[-1] / bench_hist.iloc[-63] - 1)
                           if len(bench_hist) >= 63 else 0.0)
    except Exception:
        bench_3m = 0.0

    import random
    
    # Replace these IP addresses with a working proxy from a free proxy list
    # Format is "http://IP_ADDRESS:PORT"
    # MY_PROXY = "http://103.155.217.202:8080" 
    
    # pytrends = TrendReq(
    #     hl="en-US", tz=330, timeout=(10, 25),
    #     requests_args={
    #         "proxies": {
    #             "http": MY_PROXY,
    #             "https": MY_PROXY
    #         },
    #         "headers": {
    #             "User-Agent": (
    #                 "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    #                 "AppleWebKit/537.36 (KHTML, like Gecko) "
    #                 "Chrome/122.0.0.0 Safari/537.36"
    #             )
    #         }
    #     },
    # )
    # results  = {}

    pytrends = TrendReq(
        hl="en-US", tz=330, timeout=(10, 25),
        requests_args={
            "headers": {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                )
            }
        },
    )
    for sector, keywords in sector_map.items():
        results = {}
        trend_4w = 0.0
        trend_12w = 0.0
        trend_mom = 0.0
        trend_zscore = 0.0
        # try:
        #     pytrends.build_payload(
        #         keywords[:5], cat=0,
        #         timeframe="today 12-m",
        #         geo="IN" if mp.market == "IN" else "US",
        #     )
        #     df_trends = pytrends.interest_over_time()
        #     if not df_trends.empty and "isPartial" in df_trends.columns:
        #         df_trends = df_trends.drop(columns=["isPartial"])

        #     if not df_trends.empty and len(df_trends) >= 16:
        #         avg_series = df_trends.mean(axis=1)

        #         trend_4w  = float(avg_series.iloc[-4:].mean())
        #         trend_12w = float(avg_series.iloc[-16:-4].mean())

        #         if trend_12w != 0:
        #             trend_mom = (trend_4w / trend_12w) - 1.0
        #         else:
        #             trend_mom = 0.0

        #         baseline      = avg_series.iloc[:-4]
        #         rolling_mean  = float(baseline.mean())
        #         rolling_std   = float(baseline.std())
        #         trend_zscore  = ((trend_4w - rolling_mean) / rolling_std
        #                          if rolling_std > 0 else 0.0)
        #     else:
        #         trend_4w = trend_12w = trend_mom = trend_zscore = 0.0
        # except Exception as e:
        #     logger.warning(f"pytrends failed for sector {sector}: {e}")
        #     trend_4w = trend_12w = trend_mom = trend_zscore = 0.0


        index_sym = next((sym for sym, name in sector_indices.items()
                          if name == sector), None)
        price_mom = 0.0
        if index_sym:
            try:
                idx_hist = yf.download(index_sym, period="6mo", progress=False)["Close"]
                if len(idx_hist) >= 63:
                    price_mom = float(idx_hist.iloc[-1] / idx_hist.iloc[-63] - 1) - bench_3m
            except Exception:
                pass

        if trend_zscore > 1.5 and price_mom < 0:
            classification = "NON-PRICED-IN"
        elif trend_zscore > 1.5 and price_mom > 0:
            classification = "PRICED-IN"
        elif trend_zscore < -1.0:
            classification = "DETERIORATING"
        else:
            classification = "FADING"

        results[sector] = {
            "trend_4w":       trend_4w,
            "trend_12w":      trend_12w,
            "trend_momentum": trend_mom,
            "trend_zscore":   trend_zscore,
            "price_momentum": price_mom,
            "classification": classification,
        }

        time.sleep(config.PYTRENDS_SLEEP_SEC)

    return results


def _phase_3_3_ai_news(sector: str, mp: MarketProfile, ai_model: AIModel) -> dict:
    logger.info(f"[P3.3] AI news synthesis — sector={sector}, market={mp.market}")
    headlines = []

    if mp.market == "US":
        for url in [config.US_NEWS_RSS_MAP["market"],
                    config.US_NEWS_RSS_MAP["sector"].format(
                        sector=sector.replace(" ", "+"))]:
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:20]:
                    text = entry.get("title", "")
                    if entry.get("summary"):
                        text += " " + ". ".join(entry["summary"].split(". ")[:2])
                    headlines.append(text)
            except Exception:
                pass
    else:
        for url in [
            config.INDIA_NEWS_RSS_MAP["market"],
            config.INDIA_NEWS_RSS_MAP["sector"].format(sector=sector.replace(" ", "+")),
            config.INDIA_NEWS_RSS_MAP["alt"],
        ]:
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:20]:
                    text = entry.get("title", "")
                    if entry.get("summary"):
                        text += " " + ". ".join(entry["summary"].split(". ")[:2])
                    headlines.append(text)
            except Exception:
                pass

    seen, unique = set(), []
    for h in headlines:
        key = h[:60]
        if key not in seen:
            seen.add(key)
            unique.append(h)

    headlines_text = "\n".join(f"- {h}" for h in unique[:30])

    return safe_json_call(
        model         = ai_model,
        system_prompt = "You are a quantitative investment analyst.",
        user_prompt   = (
            f"Review these {sector} headlines from the {mp.market} market. "
            f"Return ONLY valid JSON matching this schema exactly:\n"
            f'{{"fundamental_driver": bool, "driver_description": "str", '
            f'"estimated_duration_quarters": int, "confidence": "low|medium|high", '
            f'"risk_factors": ["str"]}}\n\nHeadlines:\n{headlines_text}'
        ),
        schema_keys   = ["fundamental_driver", "driver_description",
                         "estimated_duration_quarters", "confidence", "risk_factors"],
        max_tokens    = 400,
    )


def _phase_3_4_valuation(sector: str, mp: MarketProfile, db: DatabaseManager) -> float:
    if mp.market == "US":
        etf_sym = next((sym for sym, name in config.US_SECTOR_ETF_MAP.items()
                        if name == sector), None)
        if etf_sym:
            try:
                info      = yf.Ticker(etf_sym).info
                holdings  = yf.Ticker(etf_sym).funds_top_holdings
                if holdings is not None and not holdings.empty:
                    constituents = list(holdings.index[:10])
                else:
                    constituents = []
                forward_pe = info.get("forwardPE") or info.get("trailingPE") or 18.0
                pb_ratio   = info.get("priceToBook") or 3.0
                ev_ebitda  = (compute_weighted_ev_ebitda(constituents, "US")
                              if constituents else float("nan"))
                if np.isnan(ev_ebitda):
                    ev_ebitda = 12.0
            except Exception:
                forward_pe, pb_ratio, ev_ebitda = 18.0, 3.0, 12.0
        else:
            forward_pe, pb_ratio, ev_ebitda = 18.0, 3.0, 12.0
        hist_avg = _get_sector_hist_avg_us(sector, db)
    else:
        index_sym = next((sym for sym, name in config.NIFTY_SECTOR_ETF_MAP.items()
                          if name == sector), None)
        pe_series  = fetch_nse_sector_pe(index_sym) if index_sym else pd.Series(dtype=float)
        pb_series  = fetch_nse_sector_pb(index_sym) if index_sym else pd.Series(dtype=float)
        forward_pe = float(pe_series.iloc[-1]) if len(pe_series) > 0 else 22.0
        pb_ratio   = float(pb_series.iloc[-1]) if len(pb_series) > 0 else 3.5
        ev_ebitda  = 12.0
        hist_avg   = _get_sector_hist_avg_india(sector, pe_series, pb_series)

    ten_y_pe = hist_avg.get("pe", forward_pe * 1.1)
    ten_y_ev = hist_avg.get("ev", ev_ebitda * 1.1)
    ten_y_pb = hist_avg.get("pb", pb_ratio * 1.1)

    val_score = (
        0.40 * ((ten_y_pe - forward_pe) / ten_y_pe if ten_y_pe != 0 else 0) +
        0.40 * ((ten_y_ev - ev_ebitda)  / ten_y_ev  if ten_y_ev  != 0 else 0) +
        0.20 * ((ten_y_pb - pb_ratio)   / ten_y_pb  if ten_y_pb  != 0 else 0)
    )
    return float(val_score)


def _get_sector_hist_avg_us(sector: str, db: DatabaseManager) -> dict:
    PRIORS = {
        "Technology":             {"pe": 24.0, "ev": 18.0, "pb": 6.0},
        "Financials":             {"pe": 14.0, "ev": 10.0, "pb": 1.5},
        "Energy":                 {"pe": 16.0, "ev": 8.0,  "pb": 1.8},
        "Health Care":            {"pe": 20.0, "ev": 14.0, "pb": 4.0},
        "Industrials":            {"pe": 18.0, "ev": 12.0, "pb": 3.0},
        "Consumer Discretionary": {"pe": 20.0, "ev": 12.0, "pb": 4.0},
        "Consumer Staples":       {"pe": 18.0, "ev": 13.0, "pb": 4.5},
        "Utilities":              {"pe": 16.0, "ev": 12.0, "pb": 1.5},
        "Materials":              {"pe": 16.0, "ev": 9.0,  "pb": 2.0},
        "Real Estate":            {"pe": 30.0, "ev": 18.0, "pb": 2.5},
        "Communication Services": {"pe": 20.0, "ev": 10.0, "pb": 3.0},
    }
    return PRIORS.get(sector, {"pe": 18.0, "ev": 12.0, "pb": 3.0})


def _get_sector_hist_avg_india(sector: str,
                                pe_series: pd.Series,
                                pb_series: pd.Series) -> dict:
    # Research-backed 10Y average priors per sector (last resort only;
    # live yfinance ETF/constituent data is attempted first in data_fetchers).
    INDIA_PRIORS = {
        "Banking":        {"pe": 18.0, "ev": 10.0, "pb": 2.2},
        "IT":             {"pe": 26.0, "ev": 18.0, "pb": 7.0},
        "Auto":           {"pe": 20.0, "ev": 12.0, "pb": 3.5},
        "Pharma":         {"pe": 28.0, "ev": 16.0, "pb": 4.5},
        "FMCG":           {"pe": 38.0, "ev": 28.0, "pb": 9.0},
        "Metals":         {"pe": 12.0, "ev": 7.0,  "pb": 1.8},
        "Realty":         {"pe": 30.0, "ev": 22.0, "pb": 3.5},
        "Energy":         {"pe": 14.0, "ev": 9.0,  "pb": 1.6},
        "Infrastructure": {"pe": 22.0, "ev": 14.0, "pb": 3.0},
        "PSU Banks":      {"pe": 10.0, "ev": 6.0,  "pb": 1.2},
        "Consumption":    {"pe": 32.0, "ev": 20.0, "pb": 6.0},
    }
    prior  = INDIA_PRIORS.get(sector, {"pe": 22.0, "ev": 12.0, "pb": 3.5})
    pe_10y = float(pe_series.mean()) if len(pe_series) > 12 else None
    pb_10y = float(pb_series.mean()) if len(pb_series) > 12 else None
    return {
        "pe": pe_10y if pe_10y else prior["pe"],
        "ev": prior["ev"],
        "pb": pb_10y if pb_10y else prior["pb"],
    }


def _phase_3_5_briefing(all_signals: dict, mp: MarketProfile,
                         ai_model: AIModel, db: DatabaseManager) -> str:
    signals_text = json.dumps(all_signals, indent=2, default=str)[:3000]
    prompt = (
        f"Write a 120-word sector rotation briefing note for a portfolio manager "
        f"based on this {mp.market} market data. "
        f"Cover: dominant cycle phase, top 2 sectors to overweight, top 1 to underweight, "
        f"and key risk. No JSON.\n\nData:\n{signals_text}"
    )
    try:
        return ai_model.call(
            system_prompt = "You are a senior portfolio strategist.",
            user_prompt   = prompt,
            max_tokens    = 250,
        )
    except Exception as e:
        logger.error(f"AI briefing call failed: {e}")
        return "Sector briefing unavailable."


def run_pipeline_3(mp: MarketProfile, db: DatabaseManager,
                   ai_model: AIModel, fred_key: str = ""):
    logger.info(f"[P3] Starting sector rotation pipeline — market={mp.market}")

    age_hours = db.get_sector_signal_age_hours(mp.market)
    skip_slow = age_hours < config.P3_STALENESS_HOURS

    cycle_data  = _phase_3_1_hmm(mp, fred_key)
    cycle_phase = cycle_data["cycle_phase"]

    rotation_table  = (config.INDIA_SECTOR_ROTATION_TABLE if mp.market == "IN"
                       else config.US_SECTOR_ROTATION_TABLE)
    optimal_sectors = rotation_table.get(cycle_phase, {})
    sector_map      = (config.INDIA_SECTOR_KEYWORD_MAP if mp.market == "IN"
                       else config.US_SECTOR_KEYWORD_MAP)

    if not skip_slow:
        trend_results = _phase_3_2_trend(mp)
    else:
        logger.info("[P3] Sector signals fresh — skipping pytrends.")
        trend_results = {s: {"trend_zscore": 0.0, "price_momentum": 0.0,
                              "classification": "FADING",
                              "trend_4w": 0.0, "trend_12w": 0.0,
                              "trend_momentum": 0.0}
                         for s in sector_map}

    all_signals: dict = {}
    ips_sector_cap = config.IPS.get("sector_cap", 0.35)

    for sector in sector_map:
        trend_info     = trend_results.get(sector, {})
        classification = trend_info.get("classification", "FADING")

        news_result = {}
        if classification == "NON-PRICED-IN":
            news_result = _phase_3_3_ai_news(sector, mp, ai_model)

        news_score = 1.0 if news_result.get("fundamental_driver") else 0.0
        if news_result.get("confidence") == "low":
            news_score *= 0.5
        elif news_result.get("confidence") == "high":
            news_score *= 1.5

        val_score = _phase_3_4_valuation(sector, mp, db)

        overweight_sectors  = optimal_sectors.get("overweight", [])
        underweight_sectors = optimal_sectors.get("underweight", [])

        if val_score > 0:
            recommendation        = "INCREASE"
            suggested_weight_delta = min(0.05, ips_sector_cap)
        elif val_score < -0.10 and classification == "FADING":
            recommendation        = "REDUCE"
            suggested_weight_delta = -0.05
        else:
            recommendation        = "HOLD"
            suggested_weight_delta = 0.0

        if sector in overweight_sectors and recommendation != "REDUCE":
            recommendation = "INCREASE"
            suggested_weight_delta = max(suggested_weight_delta,
                                         min(0.05, ips_sector_cap))
        elif sector in underweight_sectors and recommendation != "INCREASE":
            recommendation = "REDUCE"
            suggested_weight_delta = min(suggested_weight_delta, -0.05)

        signal_record = {
            "cycle_phase":           cycle_phase,
            "trend_score":           trend_info.get("trend_zscore", 0.0),
            "news_score":            news_score,
            "val_score":             val_score,
            "recommendation":        recommendation,
            "suggested_weight_delta": suggested_weight_delta,
            "driver_description":    news_result.get("driver_description", ""),
            "briefing_note":         "",
            "extra": {
                "p_expansion":        cycle_data.get("p_expansion"),
                "p_contraction":      cycle_data.get("p_contraction"),
                "p_transition":       cycle_data.get("p_transition"),
                "trend_4w":           trend_info.get("trend_4w"),
                "trend_12w":          trend_info.get("trend_12w"),
                "price_momentum":     trend_info.get("price_momentum"),
                "classification":     classification,
                "risk_factors":       news_result.get("risk_factors", []),
                "estimated_quarters": news_result.get("estimated_duration_quarters"),
                "confidence":         news_result.get("confidence"),
            },
        }
        all_signals[sector] = signal_record

    briefing = _phase_3_5_briefing(all_signals, mp, ai_model, db)

    for sector, sig in all_signals.items():
        sig["briefing_note"] = briefing
        db.upsert_sector_signal(sector, mp.market, sig)

    logger.info(f"[P3] Complete — {len(all_signals)} sector signals for {mp.market}.")
    return {
        "cycle_phase": cycle_phase,
        "cycle_data":  cycle_data,
        "signals":     all_signals,
        "briefing":    briefing,
    }