"""
Pipeline 2 — Portfolio Optimization Engine
Phases 2.1–2.7: MCP ingestion → returns → Ledoit-Wolf →
risk metrics → Risk Reduction Loop → BHB attribution → Black-Litterman → report
"""
from __future__ import annotations
import json, logging, math
from datetime import datetime
from typing import Optional

import numpy  as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from scipy.stats    import pearsonr
from sklearn.covariance import LedoitWolf

import config
from market_profile import MarketProfile
from database       import DatabaseManager, make_run_id
from data_fetchers  import (
    fetch_spy_sector_weights, fetch_nifty50_sector_weights,
    fetch_acwi_sector_weights, fetch_vt_mktcap_weights,
    fetch_nifty500_mktcap_weights, fetch_fred_series,
)
from models import AIModel

logger = logging.getLogger(__name__)


def _update_fx_rates(db: DatabaseManager):
    try:
        rate_df     = yf.download("USDINR=X", period="5d", progress=False)["Close"].dropna()
        inr_per_usd = float(rate_df.iloc[-1])
        db.upsert_fx_rate("USD", "INR", inr_per_usd)
        db.upsert_fx_rate("INR", "USD", 1.0 / inr_per_usd)
    except Exception as e:
        logger.warning(f"FX rate update failed: {e}; using fallback 83.33 INR/USD")
        db.upsert_fx_rate("USD", "INR", 83.33)
        db.upsert_fx_rate("INR", "USD", 1.0 / 83.33)


def _to_base_currency(value: float, currency: str,
                       base: str, db: DatabaseManager) -> float:
    if currency == base:
        return value
    rate = db.get_fx_rate(currency, base)
    return value * rate


def _phase_2_1_ingest(holdings_raw: list[dict],
                       profiles: dict[str, MarketProfile],
                       db: DatabaseManager,
                       fred_key: str = "") -> dict:
    _update_fx_rates(db)
    base = "USD"

    nav = sum(
        _to_base_currency(h["shares"] * h["current_price"],
                          profiles[h["ticker"]].currency, base, db)
        for h in holdings_raw
    )

    tickers = [h["ticker"] for h in holdings_raw]
    weights = [
        _to_base_currency(h["shares"] * h["current_price"],
                          profiles[h["ticker"]].currency, base, db) / nav
        for h in holdings_raw
    ]

    us_w = sum(w for t, w in zip(tickers, weights) if profiles[t].market == "US")
    in_w = sum(w for t, w in zip(tickers, weights) if profiles[t].market == "IN")

    if us_w > config.MIXED_PORTFOLIO_THRESHOLD:
        benchmark = "SPY"
    elif in_w > config.MIXED_PORTFOLIO_THRESHOLD:
        benchmark = "^NSEI"
    else:
        benchmark = "ACWI"

    rf_annual = 0.045
    try:
        if fred_key:
            rf_annual = float(fetch_fred_series("DGS10", fred_key).iloc[-1]) / 100
    except Exception:
        pass

    return {
        "tickers":      tickers,
        "weights":      weights,
        "nav":          nav,
        "nav_currency": base,
        "us_weight":    us_w,
        "in_weight":    in_w,
        "benchmark":    benchmark,
        "holdings_raw": holdings_raw,
        "rf_annual":    rf_annual,
    }


def _phase_2_2_returns(port_data: dict,
                        profiles: dict[str, MarketProfile],
                        db: DatabaseManager,
                        run_id: str) -> pd.DataFrame:
    tickers   = port_data["tickers"]
    benchmark = port_data["benchmark"]
    us_w      = port_data["us_weight"]
    in_w      = port_data["in_weight"]

    sector_etf_syms = (list(config.US_SECTOR_ETF_MAP.keys()) +
                       list(config.NIFTY_SECTOR_ETF_MAP.keys()))
    all_tickers = list(dict.fromkeys(tickers + [benchmark] + sector_etf_syms))

    try:
        raw = yf.download(all_tickers, period="3y",
                           auto_adjust=True, progress=False)["Close"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=all_tickers[0])
        returns_df = raw.pct_change().dropna(how="all")
    except Exception as e:
        logger.error(f"Return history download failed: {e}")
        return pd.DataFrame()

    if us_w > 0 and in_w > 0:
        try:
            fx_df  = yf.download("USDINR=X", period="3y",
                                  progress=False)["Close"].pct_change().dropna()
            fx_df.index    = pd.to_datetime(fx_df.index).tz_localize(None).normalize()
            returns_df.index = pd.to_datetime(returns_df.index).tz_localize(None).normalize()
            for t in tickers:
                if profiles[t].market == "IN" and t in returns_df.columns:
                    aligned_fx       = fx_df.reindex(returns_df.index).fillna(0)
                    returns_df[t]    = returns_df[t] - aligned_fx
        except Exception as e:
            logger.warning(f"FX return normalisation failed: {e}")

    for t in tickers:
        if t not in returns_df.columns:
            continue
        null_frac = returns_df[t].isna().mean()
        if null_frac > 0.30 and benchmark in returns_df.columns:
            both = pd.concat([returns_df[t].dropna(),
                               returns_df[benchmark]], axis=1).dropna()
            if len(both) > 20:
                try:
                    r_val, _ = pearsonr(both.iloc[:, 0], both.iloc[:, 1])
                    r_sq     = r_val ** 2
                except Exception:
                    r_sq = 0.0
                if r_sq >= 0.85:
                    returns_df[t] = returns_df[t].fillna(returns_df[benchmark])
                    logger.warning(f"[P2.2] {t} >30% missing; proxy-bridged "
                                   f"to {benchmark} (R²={r_sq:.2f}). 🟠")
                    db.log_audit(run_id, t, "PROXY_BRIDGE", "BENCHMARK_PROXY",
                                 f"R²={r_sq:.2f} ≥ 0.85; proxy applied", "🟠", "")
                else:
                    logger.warning(f"[P2.2] {t} >30% missing but R²={r_sq:.2f} "
                                   f"< 0.85; proxy bridge REFUSED. 🔴")
                    db.log_audit(run_id, t, "PROXY_BRIDGE", "REFUSED",
                                 f"R²={r_sq:.2f} below 0.85 threshold", "🔴", "")
            else:
                returns_df[t] = returns_df[t].fillna(returns_df[benchmark])
                logger.warning(f"[P2.2] {t} >30% missing; proxy-bridged "
                               "(insufficient data for R² check). 🟠")
                db.log_audit(run_id, t, "PROXY_BRIDGE", "BENCHMARK_PROXY",
                             "Insufficient overlap for R² check; proxy applied", "🟠", "")

    return returns_df.dropna(how="all", axis=1)


def _phase_2_3_covariance(returns_df: pd.DataFrame,
                           tickers: list[str]) -> np.ndarray:
    stock_rets = returns_df[[t for t in tickers if t in returns_df.columns]].dropna()
    lw = LedoitWolf().fit(stock_rets.values)
    return lw.covariance_


def _phase_2_4_risk(returns_df: pd.DataFrame, tickers: list[str],
                     weights: list[float], benchmark: str,
                     rf_annual: float = 0.045) -> dict:
    stock_rets = returns_df[[t for t in tickers if t in returns_df.columns]].dropna()

    w = np.array(weights[:stock_rets.shape[1]])
    if w.sum() > 0:
        w = w / w.sum()

    dropped = [t for t in tickers if t not in returns_df.columns]
    if dropped:
        logger.warning(f"[P2.4] {len(dropped)} tickers dropped from returns matrix "
                       f"(no data): {dropped}. Weights redistributed proportionally. 🟠")

    port_rets   = stock_rets.values @ w
    bench_rets  = (returns_df[benchmark].dropna()
                   .reindex(stock_rets.index).fillna(0).values
                   if benchmark in returns_df.columns else np.zeros(len(port_rets)))

    ann         = 252
    rf_daily    = rf_annual / ann
    port_mean   = port_rets.mean() * ann
    port_std    = port_rets.std()  * math.sqrt(ann)

    sharpe = (port_mean - rf_annual) / port_std if port_std > 0 else 0.0

    downside    = port_rets[port_rets < rf_daily]
    sortino_std = downside.std() * math.sqrt(ann)
    sortino     = (port_mean - rf_annual) / sortino_std if sortino_std > 0 else 0.0

    if bench_rets.std() > 0:
        beta = np.cov(port_rets, bench_rets)[0, 1] / np.var(bench_rets)
    else:
        beta = 1.0

    treynor     = (port_mean - rf_annual) / beta if beta != 0 else 0.0
    bench_mean  = bench_rets.mean() * ann
    alpha       = port_mean - (rf_annual + beta * (bench_mean - rf_annual))

    sorted_rets = np.sort(port_rets)
    cutoff_idx  = max(int(len(sorted_rets) * 0.01), 1)
    cvar_hist   = float(-sorted_rets[:cutoff_idx].mean())

    n_sims   = config.CVAR_MC_SIMS
    lw_cov   = LedoitWolf().fit(stock_rets.values).covariance_
    sim_rets = np.random.multivariate_normal(
        stock_rets.mean().values, lw_cov, size=n_sims
    ) @ w
    sim_sorted = np.sort(sim_rets)
    cvar_mc    = float(-sim_sorted[:int(n_sims * 0.01)].mean())

    cumulative  = (1 + pd.Series(port_rets)).cumprod()
    rolling_max = cumulative.cummax()
    drawdowns   = cumulative / rolling_max - 1
    max_dd      = float(drawdowns.min())

    calmar        = port_mean / abs(max_dd) if max_dd != 0 else 0.0
    active_rets   = port_rets - bench_rets[:len(port_rets)]
    te            = active_rets.std() * math.sqrt(ann)
    active_return = active_rets.mean() * ann
    info_ratio    = active_return / te if te > 0 else 0.0

    df_roll  = pd.DataFrame({"port": port_rets, "bench": bench_rets[:len(port_rets)]})
    roll_cov = df_roll["port"].rolling(63).cov(df_roll["bench"])
    roll_var = df_roll["bench"].rolling(63).var()
    valid    = (roll_cov / roll_var).dropna()
    beta_rolling = float(valid.iloc[-1]) if len(valid) > 0 else beta

    return {
        "sharpe": sharpe, "sortino": sortino, "treynor": treynor,
        "alpha": alpha, "beta": beta, "beta_rolling": beta_rolling,
        "cvar_hist": cvar_hist, "cvar_mc": cvar_mc,
        "max_dd": max_dd, "calmar": calmar,
        "te": te, "info_ratio": info_ratio, "active_return": active_return,
        "port_mean": port_mean, "port_std": port_std,
        "lw_cov": lw_cov,
        "w": w,
    }


def _phase_2_5_bhb(port_data: dict,
                    analyses: dict[str, dict],
                    profiles: dict[str, MarketProfile],
                    benchmark: str,
                    returns_df: pd.DataFrame) -> dict:
    if benchmark == "SPY":
        bench_wts = fetch_spy_sector_weights()
    elif benchmark == "^NSEI":
        bench_wts = fetch_nifty50_sector_weights()
    else:
        bench_wts = fetch_acwi_sector_weights()

    NIFTY_TO_GICS = {v: k for k, v in config.NIFTY_SECTOR_MAP.items()}

    tickers = port_data["tickers"]
    weights = port_data["weights"]

    port_sector_wts: dict[str, float]       = {}
    sector_ticker_map: dict[str, list]      = {}

    for t, w in zip(tickers, weights):
        a       = analyses.get(t, {})
        raw_sec = a.get("sector", "Unknown")

        if profiles[t].market == "IN":
            nifty_candidate = config.NIFTY_SECTOR_MAP.get(raw_sec)
            if nifty_candidate:
                gics_sec = raw_sec
            else:
                gics_sec = NIFTY_TO_GICS.get(raw_sec, raw_sec)
        else:
            gics_sec = raw_sec

        port_sector_wts[gics_sec] = port_sector_wts.get(gics_sec, 0) + w
        sector_ticker_map.setdefault(gics_sec, []).append((t, w))

    port_sector_rets: dict[str, float] = {}
    for sec, t_w_list in sector_ticker_map.items():
        sec_rets, sec_wts = [], []
        for t, w in t_w_list:
            if t in returns_df.columns:
                sec_rets.append(float(returns_df[t].mean() * 252))
                sec_wts.append(w)
        if sec_rets:
            total_sw = sum(sec_wts)
            port_sector_rets[sec] = sum(r * ww / total_sw
                                        for r, ww in zip(sec_rets, sec_wts))

    bench_sector_rets: dict[str, float] = {}
    if benchmark == "SPY":
        for etf_sym, sec_name in config.US_SECTOR_ETF_MAP.items():
            if etf_sym in returns_df.columns:
                bench_sector_rets[sec_name] = float(returns_df[etf_sym].mean() * 252)
    elif benchmark == "^NSEI":
        for idx_sym, sec_name in config.NIFTY_SECTOR_ETF_MAP.items():
            if idx_sym in returns_df.columns:
                bench_sector_rets[sec_name] = float(returns_df[idx_sym].mean() * 252)

    bench_overall = (float(returns_df[benchmark].mean() * 252)
                     if benchmark in returns_df.columns else 0.10)

    all_sectors     = set(list(bench_wts.keys()) + list(port_sector_wts.keys()))
    alloc_effect = select_effect = interact_effect = 0.0
    contrib_by_sector = {}

    for sec in all_sectors:
        wp = port_sector_wts.get(sec, 0.0)
        wb = bench_wts.get(sec, 0.0)
        rp = port_sector_rets.get(sec, bench_overall)
        rb = bench_sector_rets.get(sec, bench_overall)

        alloc    = (wp - wb) * (rb - bench_overall)
        select   = wb * (rp - rb)
        interact = (wp - wb) * (rp - rb)

        alloc_effect   += alloc
        select_effect  += select
        interact_effect += interact

        contrib_by_sector[sec] = {
            "port_weight":  wp, "bench_weight": wb,
            "active_weight": wp - wb,
            "alloc": alloc, "select": select, "interact": interact,
        }

    alpha_by_ticker = [(t, analyses[t].get("upside", 0))
                       for t in tickers if t in analyses]
    alpha_by_ticker.sort(key=lambda x: x[1], reverse=True)
    top_contributors = alpha_by_ticker[:3]
    top_detractors   = alpha_by_ticker[-3:]

    def _weighted_avg(key, info_key=None):
        total_w, total_wv = 0.0, 0.0
        for t, w in zip(tickers, weights):
            a   = analyses.get(t, {})
            val = a.get(key)
            if val is None and info_key:
                logger.debug(f"[P2.5] Live yfinance fallback for {t}.{info_key}")
                try:
                    info = yf.Ticker(t).info
                    val  = info.get(info_key)
                except Exception:
                    pass
            try:
                if val is not None and not math.isnan(float(val)):
                    total_wv += float(val) * w
                    total_w  += w
            except (TypeError, ValueError):
                pass
        return total_wv / total_w if total_w > 0 else 0.0

    port_pe        = _weighted_avg("pe",       "trailingPE")
    port_fwd_pe    = _weighted_avg("fwd_pe",   "forwardPE")
    port_ev_ebitda = _weighted_avg("ev_ebitda")
    port_pfcf      = _weighted_avg("pfcf")
    port_pb        = _weighted_avg("pb",       "priceToBook")

    return {
        "alloc_effect":      alloc_effect,
        "select_effect":     select_effect,
        "interact_effect":   interact_effect,
        "total_active":      alloc_effect + select_effect + interact_effect,
        "contrib_by_sector": contrib_by_sector,
        "top_contributors":  top_contributors,
        "top_detractors":    top_detractors,
        "port_pe":           port_pe,
        "port_fwd_pe":       port_fwd_pe,
        "port_ev_ebitda":    port_ev_ebitda,
        "port_pfcf":         port_pfcf,
        "port_pb":           port_pb,
        "sector_weights":    port_sector_wts,
        "benchmark_weights": bench_wts,
    }


def _phase_2_6_bl_optimize(port_data: dict,
                             cov_matrix: np.ndarray,
                             analyses: dict[str, dict],
                             sector_signals_us: list[dict],
                             sector_signals_in: list[dict],
                             profiles: dict[str, MarketProfile],
                             db: DatabaseManager,
                             stock_cols: Optional[list] = None) -> dict:
    tickers   = port_data["tickers"]
    n_full    = len(tickers)
    benchmark = port_data["benchmark"]
    rf_annual = port_data.get("rf_annual", 0.045)

    # BUG #2 FIX: operate BL only on stock_cols to match cov_matrix dimensions.
    tickers_bl = stock_cols if stock_cols is not None else tickers
    n          = len(tickers_bl)

    if benchmark == "SPY":
        w_mkt_dict = fetch_vt_mktcap_weights(tickers_bl)
    elif benchmark == "^NSEI":
        w_mkt_dict = fetch_nifty500_mktcap_weights(tickers_bl)
    else:
        w_mkt_dict = fetch_vt_mktcap_weights(tickers_bl)

    w_mkt = np.array([w_mkt_dict.get(t, 1.0 / n) for t in tickers_bl])
    w_mkt = w_mkt / w_mkt.sum()

    sigma = cov_matrix * 252   # shape (n × n) — consistent with tickers_bl
    lam   = config.BL_RISK_AVERSION
    tau   = config.BL_TAU
    pi    = lam * sigma @ w_mkt  # now always compatible

    P_rows, Q_vals, omega_diags = [], [], []

    for i, t in enumerate(tickers_bl):
        a = analyses.get(t, {})
        if a.get("signal") == "STRONG_BUY":
            view_vec    = np.zeros(n)
            view_vec[i] = 1.0
            target_ret  = float(a.get("upside", 0.10))
            P_rows.append(view_vec)
            Q_vals.append(target_ret)
            omega_diags.append(tau * float(sigma[i, i]))

    # BUG #4 FIX: map Nifty sector names → GICS before matching analyses[t]["sector"].
    nifty_to_gics = {v: k for k, v in config.NIFTY_SECTOR_MAP.items()}

    for sig_list in [sector_signals_us, sector_signals_in]:
        for sig in sig_list:
            rec      = sig.get("recommendation", "HOLD")
            val_score= float(sig.get("val_score", 0.0) or 0.0)
            sector   = sig.get("sector", "")

            if rec not in ("INCREASE", "REDUCE"):
                continue

            gics_sector = nifty_to_gics.get(sector, sector)
            sector_tickers = [
                t for t in tickers_bl
                if analyses.get(t, {}).get("sector") == gics_sector
            ]
            if not sector_tickers:
                continue

            n_in_sector = len(sector_tickers)
            eq_weight   = 1.0 / n_in_sector
            view_vec    = np.zeros(n)
            for t in sector_tickers:
                if t in tickers_bl:
                    view_vec[tickers_bl.index(t)] = eq_weight

            q_val = abs(val_score) * 0.15
            if rec == "REDUCE":
                q_val = -q_val

            idxs = [tickers_bl.index(t) for t in sector_tickers if t in tickers_bl]
            avg_var = float(np.mean([sigma[i, i] for i in idxs])) if idxs else sigma[0, 0]

            P_rows.append(view_vec)
            Q_vals.append(q_val)
            omega_diags.append(tau * avg_var)

    if not P_rows:
        # Map w_mkt back to full tickers space for consistent output.
        bl_full = _map_bl_to_full(w_mkt, tickers_bl, tickers, port_data["weights"])
        return {"bl_weights": list(bl_full), "views_count": 0, "tickers": tickers,
                "signal": "MAINTAIN_STATUS_QUO"}

    P         = np.array(P_rows)
    Q         = np.array(Q_vals)
    Omega     = np.diag(omega_diags)

    tau_sigma     = tau * sigma
    tau_sigma_inv = np.linalg.inv(tau_sigma)
    Omega_inv     = np.linalg.inv(Omega)

    M_inv = tau_sigma_inv + P.T @ Omega_inv @ P
    M     = np.linalg.inv(M_inv)
    mu_bl = M @ (tau_sigma_inv @ pi + P.T @ Omega_inv @ Q)
    sigma_bl = sigma + M

    def neg_sharpe(w):
        port_ret = w @ mu_bl
        port_var = w @ sigma_bl @ w
        return -(port_ret - rf_annual) / math.sqrt(port_var) if port_var > 0 else 0.0

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds      = [(0.0, config.MAX_POSITION_SIZE)] * n
    result      = minimize(neg_sharpe, x0=w_mkt, method="SLSQP",
                           bounds=bounds, constraints=constraints,
                           options={"maxiter": 500, "ftol": 1e-10})

    opt_weights_bl = result.x if result.success else w_mkt

    # Compute Sharpe in tickers_bl space.
    curr_w_bl = np.array([port_data["weights"][tickers.index(t)]
                           for t in tickers_bl if t in tickers])
    if curr_w_bl.sum() > 0:
        curr_w_bl = curr_w_bl / curr_w_bl.sum()
    current_sharpe = -neg_sharpe(curr_w_bl)
    optimal_sharpe = -neg_sharpe(opt_weights_bl)

    # BUG #2 FIX: map optimised weights back to full tickers space.
    opt_weights = _map_bl_to_full(opt_weights_bl, tickers_bl, tickers, port_data["weights"])

    if optimal_sharpe - current_sharpe < 0.05:
        return {
            "bl_weights":     list(np.array(port_data["weights"])),
            "views_count":    len(Q_vals),
            "tickers":        tickers,
            "signal":         "MAINTAIN_STATUS_QUO",
            "current_sharpe": current_sharpe,
            "optimal_sharpe": optimal_sharpe,
        }

    weight_deltas    = opt_weights - np.array(port_data["weights"][:n_full])
    rebalance_needed = np.any(np.abs(weight_deltas) > config.REBALANCE_THRESHOLD)
    signal           = "EXECUTE_REBALANCE" if rebalance_needed else "MAINTAIN_STATUS_QUO"

    trade_list = []
    for i, t in enumerate(tickers):
        delta_w = float(weight_deltas[i]) if i < len(weight_deltas) else 0.0
        if abs(delta_w) > config.REBALANCE_THRESHOLD:
            nav       = port_data["nav"]
            dollar_val= abs(delta_w) * nav
            curr_price= next(
                (h["current_price"] for h in port_data.get("holdings_raw", [])
                 if h["ticker"] == t), 1.0
            )
            shares = dollar_val / curr_price if curr_price > 0 else 0
            trade_list.append({
                "ticker":       t,
                "market":       profiles[t].market,
                "action":       "BUY" if delta_w > 0 else "SELL",
                "shares":       round(shares),
                "dollar_value": dollar_val,
                "delta_weight": delta_w,
            })

    def _get_adv(t):
        try:
            return yf.Ticker(t).info.get("averageVolume", 0) or 0
        except Exception:
            return 0

    trade_list.sort(key=lambda x: _get_adv(x["ticker"]), reverse=True)

    drift_alerts = [
        t for t, cw, ow in zip(tickers, port_data["weights"], opt_weights)
        if abs(cw - ow) > config.WEIGHT_DRIFT_ALERT
    ]

    return {
        "bl_weights":     list(opt_weights),
        "views_count":    len(Q_vals),
        "tickers":        tickers,
        "signal":         signal,
        "current_sharpe": current_sharpe,
        "optimal_sharpe": optimal_sharpe,
        "trade_list":     trade_list,
        "weight_deltas":  dict(zip(tickers, weight_deltas.tolist())),
        "drift_alerts":   drift_alerts,
    }


def _map_bl_to_full(bl_weights: np.ndarray, tickers_bl: list,
                     tickers_full: list, current_weights: list) -> np.ndarray:
    """Map BL-optimised weights from stock_cols space back to full tickers space."""
    full = np.array(current_weights, dtype=float)
    bl_sum = sum(current_weights[tickers_full.index(t)]
                 for t in tickers_bl if t in tickers_full)
    for i, t in enumerate(tickers_bl):
        if t in tickers_full:
            full[tickers_full.index(t)] = bl_weights[i] * bl_sum
    total = full.sum()
    if total > 0:
        full /= total
    return full


def _ai_portfolio_briefing(metrics_bundle: dict, ai_model: AIModel) -> str:
    bundle_text   = json.dumps(metrics_bundle, indent=2, default=str)[:4000]
    us_w          = metrics_bundle.get("us_weight", 0)
    in_w          = metrics_bundle.get("in_weight", 0)
    mkt_breakdown = f"{us_w:.0%} US, {in_w:.0%} India"
    prompt = (
        f"Write a 200-word portfolio manager briefing note. "
        f"The portfolio contains {mkt_breakdown} holdings. "
        f"Cover: portfolio health (with specific numbers), top risk factors, "
        f"key attribution drivers (allocation vs selection), sector rotation recommendations "
        f"for each market, geographic concentration alerts, "
        f"FX exposure if mixed-currency, and recommended action. "
        f"Be precise. No JSON.\n\nData:\n{bundle_text}"
    )
    try:
        return ai_model.call(
            system_prompt = "You are a senior portfolio manager with 20 years of global equity experience.",
            user_prompt   = prompt,
            max_tokens    = 400,
        )
    except Exception as e:
        logger.error(f"AI portfolio briefing failed: {e}")
        return "Portfolio briefing unavailable."


def run_pipeline_2(holdings_raw: list[dict],
                    profiles: dict[str, MarketProfile],
                    analyses: dict[str, dict],
                    db: DatabaseManager,
                    ai_model: AIModel,
                    fred_key: str = "") -> dict:
    run_id = make_run_id()
    logger.info(f"[P2] Starting portfolio engine — {len(holdings_raw)} holdings, "
                f"run_id={run_id}")

    port_data = _phase_2_1_ingest(holdings_raw, profiles, db, fred_key)
    tickers   = port_data["tickers"]
    weights   = port_data["weights"]
    benchmark = port_data["benchmark"]
    rf_annual = port_data["rf_annual"]

    returns_df = _phase_2_2_returns(port_data, profiles, db, run_id)
    if returns_df.empty:
        return {"signal": "REVIEW_PENDING", "error": "Return history unavailable"}

    stock_cols = [t for t in tickers if t in returns_df.columns]
    cov_matrix = _phase_2_3_covariance(returns_df, stock_cols)

    # BUG #3 FIX: build index mapping from stock_cols space → tickers space.
    cols_to_ticker_idx = {
        i: tickers.index(t) for i, t in enumerate(stock_cols) if t in tickers
    }

    ips         = config.IPS
    w_risky     = np.array(weights, dtype=float)
    cash_weight = 0.0
    logger.info("[P2] Starting Risk Reduction Loop (Decision Node 2.2)...")

    for _rr_iter in range(config.RISK_REDUCTION_MAX_ITER):
        risky_sum = w_risky.sum()
        if risky_sum > 0:
            w_norm = w_risky * (1.0 - cash_weight) / risky_sum
        else:
            w_norm = w_risky

        risk_metrics = _phase_2_4_risk(
            returns_df, tickers, list(w_norm), benchmark, rf_annual
        )

        # BUG #5 FIX: include port_std > max_portfolio_vol in breach check.
        breached = (
            risk_metrics["beta"]     > ips["max_beta"]            or
            risk_metrics["cvar_hist"]> ips["max_cvar_99"]         or
            risk_metrics["max_dd"]   < ips["max_drawdown"]        or
            risk_metrics["port_std"] > ips["max_portfolio_vol"]
        )

        if not breached:
            weights = list(w_norm)
            port_data["weights"] = weights
            logger.info(f"[P2] Risk constraints satisfied after {_rr_iter} reduction(s).")
            break

        lw_cov   = risk_metrics.get("lw_cov", cov_matrix)
        w_arr    = risk_metrics.get("w", w_risky[:len(stock_cols)])
        port_std = risk_metrics["port_std"] / math.sqrt(252)
        if port_std > 0 and len(w_arr) > 0:
            marginal_cvar = (lw_cov @ w_arr) / port_std * w_arr
        else:
            break

        top_idx    = int(np.argmax(marginal_cvar))
        step       = config.RISK_REDUCTION_STEP

        # BUG #3 FIX: map top_idx from stock_cols space to tickers space.
        ticker_idx = cols_to_ticker_idx.get(top_idx, -1)
        if ticker_idx >= 0:
            reduction              = min(step, w_risky[ticker_idx])
            w_risky[ticker_idx]   -= reduction
            cash_weight            = min(cash_weight + reduction, 0.50)
            logger.info(
                f"[P2] RR iter {_rr_iter+1}: reduced {tickers[ticker_idx]} "
                f"by {reduction:.2%}; cash={cash_weight:.2%}"
            )
        else:
            break
    else:
        logger.warning("[P2] Risk Reduction Loop: max iterations hit. "
                       "Some constraints may not be satisfied.")
        weights          = list(w_norm)
        port_data["weights"] = weights
        risk_metrics     = _phase_2_4_risk(
            returns_df, tickers, weights, benchmark, rf_annual
        )

    attribution = _phase_2_5_bhb(port_data, analyses, profiles, benchmark, returns_df)

    sector_sig_us = db.get_all_sector_signals("US")
    sector_sig_in = db.get_all_sector_signals("IN")
    bl_result     = _phase_2_6_bl_optimize(
        port_data, cov_matrix, analyses,
        sector_sig_us, sector_sig_in, profiles, db,
        stock_cols=stock_cols,
    )

    agg_geo    = {}
    for t, w_i in zip(tickers, weights):
        geo_data = db.get_geo_exposure(t, profiles[t].market)
        for region, frac in geo_data.items():
            agg_geo[region] = agg_geo.get(region, 0.0) + w_i * frac
    geo_flags = {r: p for r, p in agg_geo.items()
                 if p > config.GEO_CONCENTRATION_LIMIT}
    if geo_flags:
        logger.warning(f"[P2] Geographic concentration alert: {geo_flags}")

    prior_snap     = db.get_latest_portfolio_snapshot()
    refresh_deltas = {}

    # BUG #6 FIX: extend refresh_deltas to all stored performance metrics.
    _SNAP_TO_RM = {
        "cvar_99":        "cvar_hist",
        "max_drawdown":   "max_dd",
        "tracking_error": "te",
    }
    if prior_snap:
        for key in ["sharpe", "alpha", "beta", "cvar_99", "sortino", "treynor",
                    "info_ratio", "max_drawdown", "calmar", "tracking_error",
                    "active_return"]:
            prior_val = prior_snap.get(key)
            curr_key  = _SNAP_TO_RM.get(key, key)
            curr_val  = risk_metrics.get(curr_key)
            if prior_val is not None and curr_val is not None:
                try:
                    refresh_deltas[key] = float(curr_val) - float(prior_val)
                except Exception:
                    pass

    try:
        fx_rate_usd_inr = db.get_fx_rate("USD", "INR")
    except Exception:
        fx_rate_usd_inr = 83.33

    metrics_bundle = {
        "run_id":           run_id,
        "nav":              port_data["nav"],
        "nav_currency":     port_data["nav_currency"],
        "us_weight":        port_data["us_weight"],
        "in_weight":        port_data["in_weight"],
        "benchmark":        benchmark,
        "fx_rate_usd_inr":  fx_rate_usd_inr,
        "cash_weight":      cash_weight,
        **{k: v for k, v in risk_metrics.items()
           if k not in ("lw_cov", "w")},
        "alloc_effect":     attribution["alloc_effect"],
        "select_effect":    attribution["select_effect"],
        "interact_effect":  attribution["interact_effect"],
        "top_contributors": attribution["top_contributors"],
        "top_detractors":   attribution["top_detractors"],
        "port_pe":          attribution["port_pe"],
        "port_fwd_pe":      attribution["port_fwd_pe"],
        "port_ev_ebitda":   attribution["port_ev_ebitda"],
        "port_pfcf":        attribution["port_pfcf"],
        "port_pb":          attribution["port_pb"],
        "signal":           bl_result.get("signal"),
        "trade_list":       bl_result.get("trade_list", []),
        "drift_alerts":     bl_result.get("drift_alerts", []),
        "refresh_deltas":   refresh_deltas,
        "geo_weights":      agg_geo,
        "geo_flags":        geo_flags,
        "sector_signals_us": [{"sector": s["sector"], "rec": s["recommendation"]}
                               for s in sector_sig_us],
        "sector_signals_in": [{"sector": s["sector"], "rec": s["recommendation"]}
                               for s in sector_sig_in],
    }

    briefing = _ai_portfolio_briefing(metrics_bundle, ai_model)

    db.snapshot_portfolio(run_id, {
        "holdings":         holdings_raw,
        "nav":              port_data["nav"],
        "nav_currency":     port_data["nav_currency"],
        "sharpe":           risk_metrics["sharpe"],
        "sortino":          risk_metrics["sortino"],
        "treynor":          risk_metrics["treynor"],
        "alpha":            risk_metrics["alpha"],
        "beta":             risk_metrics["beta"],
        "cvar_99":          risk_metrics["cvar_hist"],
        "info_ratio":       risk_metrics["info_ratio"],
        "max_drawdown":     risk_metrics["max_dd"],
        "calmar":           risk_metrics["calmar"],
        "tracking_error":   risk_metrics["te"],
        "active_return":    risk_metrics["active_return"],
        "attribution_json": attribution["contrib_by_sector"],
        "sector_weights":   attribution["sector_weights"],
        "geo_weights":      agg_geo,
        "market_breakdown": {"US": port_data["us_weight"],
                             "IN": port_data["in_weight"]},
    })

    sector_note_us = next((s["briefing_note"] for s in sector_sig_us
                           if s.get("briefing_note")), "N/A")
    sector_note_in = next((s["briefing_note"] for s in sector_sig_in
                           if s.get("briefing_note")), "N/A")

    new_positions  = []
    exit_positions = []
    if prior_snap:
        prior_holdings = json.loads(prior_snap.get("holdings_json", "[]"))
        prior_tickers  = {h.get("ticker") for h in prior_holdings}
        curr_tickers   = set(tickers)
        new_positions  = list(curr_tickers - prior_tickers)
        exit_positions = list(prior_tickers - curr_tickers)

    full_result = {
        "run_id":          run_id,
        "port_data":       port_data,
        "risk_metrics":    {k: v for k, v in risk_metrics.items()
                            if k not in ("lw_cov", "w")},
        "attribution":     attribution,
        "bl_result":       bl_result,
        "briefing":        briefing,
        "sector_note_us":  sector_note_us,
        "sector_note_in":  sector_note_in,
        "new_positions":   new_positions,
        "exit_positions":  exit_positions,
        "refresh_deltas":  refresh_deltas,
        "fx_rate_usd_inr": fx_rate_usd_inr,
        "geo_weights":     agg_geo,
        "geo_flags":       geo_flags,
        "strong_buy_analyses": {t: a for t, a in analyses.items()
                                 if a.get("signal") == "STRONG_BUY"},
    }
    logger.info(f"[P2] Complete — Signal: {bl_result.get('signal')}")
    return full_result


def format_p2_report(r: dict) -> str:
    pd_  = r["port_data"]
    rm   = r["risk_metrics"]
    attr = r["attribution"]
    bl   = r["bl_result"]
    us_w = pd_.get("us_weight", 0)
    in_w = pd_.get("in_weight", 0)
    nav  = pd_.get("nav", 0)

    trades_str = "\n  ".join(
        f"{t['ticker']} [{t['market']}] | {t['action']} | {t['shares']} shares | "
        f"${t['dollar_value']:,.0f} | Δweight: {t['delta_weight']:+.2%}"
        for t in bl.get("trade_list", [])
    ) or "No trades required."

    sw      = attr.get("sector_weights", {})
    bw      = attr.get("benchmark_weights", {})
    all_secs= sorted(set(list(sw.keys()) + list(bw.keys())))
    sector_tbl = "\n    ".join(
        f"{s:<28} | port: {sw.get(s,0):.1%} | bench: {bw.get(s,0):.1%} | "
        f"active: {(sw.get(s,0)-bw.get(s,0)):+.1%}"
        for s in all_secs
    )

    geo_str = "\n  ".join(
        f"{region}: {pct:.1%}" + (" ⚠️  CONCENTRATION" if pct > config.GEO_CONCENTRATION_LIMIT else "")
        for region, pct in sorted(r.get("geo_weights", {}).items(),
                                   key=lambda x: -x[1])
    ) or "N/A"

    delta_str = "\n  ".join(
        f"{k}: {v:+.4f}" for k, v in r.get("refresh_deltas", {}).items()
    ) or "No prior snapshot."

    return f"""
╔══════════════════════════════════════════════════════════════════╗
║              PORTFOLIO ANALYSIS REPORT                          ║
╚══════════════════════════════════════════════════════════════════╝
Run ID: {r['run_id']}   |   {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}
NAV: ${nav:,.0f} USD   |   Cash Reserve: {r['port_data'].get('cash_weight', 0):.1%}
Market Composition: US {us_w:.0%}  |  India {in_w:.0%}
FX Rate: 1 USD = {r.get('fx_rate_usd_inr', 83.33):.2f} INR

SIGNAL: {bl.get('signal', 'N/A')}

TRADE LIST (execution order by liquidity):
  {trades_str}

PERFORMANCE METRICS
  Sharpe: {rm['sharpe']:.3f}  |  Sortino: {rm['sortino']:.3f}  |  Treynor: {rm['treynor']:.3f}
  Jensen α: {rm['alpha']:+.3f}  |  Portfolio β: {rm['beta']:.3f}  |  Rolling β (63d): {rm['beta_rolling']:.3f}
  Info Ratio: {rm['info_ratio']:.3f}  |  Tracking Error: {rm['te']:.2%}
  Active Return: {rm['active_return']:+.2%}
  99% CVaR (Hist): {rm['cvar_hist']:.2%}  |  99% CVaR (MC): {rm['cvar_mc']:.2%}
  Max Drawdown: {rm['max_dd']:.2%}  |  Calmar: {rm['calmar']:.3f}
  Benchmark: {pd_.get('benchmark')}

PORTFOLIO VALUATION
  P/E: {attr['port_pe']:.1f}x  |  Fwd P/E: {attr['port_fwd_pe']:.1f}x  |  EV/EBITDA: {attr['port_ev_ebitda']:.1f}x
  P/FCF: {attr['port_pfcf']:.1f}x  |  P/B: {attr['port_pb']:.2f}x

ATTRIBUTION (Brinson-Hood-Beebower)
  Allocation Effect:  {attr['alloc_effect']:+.3%}
  Selection Effect:   {attr['select_effect']:+.3%}
  Interaction Effect: {attr['interact_effect']:+.3%}
  Top Contributors: {[t for t, _ in attr['top_contributors']]}
  Top Detractors:   {[t for t, _ in attr['top_detractors']]}

SECTOR WEIGHTS (GICS-harmonised)
    {sector_tbl}

GEOGRAPHIC EXPOSURE
  {geo_str}

REFRESH DELTAS
  {delta_str}
  New positions:    {r.get('new_positions', [])}
  Exited positions: {r.get('exit_positions', [])}
  Drift alerts:     {bl.get('drift_alerts', [])}

PORTFOLIO BRIEFING
{r.get('briefing', 'N/A')}

SECTOR ROTATION — US
{r.get('sector_note_us', 'N/A')}

SECTOR ROTATION — INDIA
{r.get('sector_note_in', 'N/A')}

PER-STOCK THESES (STRONG_BUY only)
{chr(10).join(f"  {t}: {a.get('narrative','N/A')[:200]}..." for t, a in r.get('strong_buy_analyses', {}).items()) or "  None."}
══════════════════════════════════════════════════════════════════
""".strip()