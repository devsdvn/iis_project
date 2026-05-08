"""
Pipeline 0 — Memory & State Layer
SQLite database manager with all 8 tables and full CRUD interface.
"""
from __future__ import annotations
import sqlite3, json, logging, uuid
from datetime import datetime
from typing import Optional, Any
import config

logger = logging.getLogger(__name__)


class DatabaseManager:
    def __init__(self, db_path: str = config.DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS stock_universe (
                ticker      TEXT PRIMARY KEY,
                sector      TEXT,
                industry    TEXT,
                geo_primary TEXT,
                market      TEXT,
                currency    TEXT,
                exchange    TEXT
            );

            CREATE TABLE IF NOT EXISTS stock_analyses (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker          TEXT NOT NULL,
                run_id          TEXT NOT NULL,
                timestamp       TEXT NOT NULL,
                iv_bear         REAL,
                iv_base         REAL,
                iv_bull         REAL,
                composite_iv    REAL,
                signal          TEXT,
                wacc            REAL,
                roic            REAL,
                sentiment_score REAL,
                delta_vs_prior  TEXT,
                altman_z        REAL,
                ff3_beta        REAL,
                narrative       TEXT,
                market          TEXT,
                currency        TEXT,
                extra_json      TEXT
            );

            CREATE TABLE IF NOT EXISTS technical_snaps (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker    TEXT,
                date      TEXT,
                rsi       REAL,
                macd_hist REAL,
                obv       REAL,
                sma50     REAL,
                sma200    REAL,
                bb_width  REAL,
                atr       REAL,
                market    TEXT
            );

            CREATE TABLE IF NOT EXISTS portfolio_snaps (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id                TEXT,
                timestamp             TEXT,
                holdings_json         TEXT,
                nav                   REAL,
                nav_currency          TEXT,
                sharpe                REAL,
                alpha                 REAL,
                beta                  REAL,
                cvar_99               REAL,
                sector_weights_json   TEXT,
                geo_weights_json      TEXT,
                market_breakdown_json TEXT,
                sortino               REAL,
                treynor               REAL,
                info_ratio            REAL,
                max_drawdown          REAL,
                calmar                REAL,
                tracking_error        REAL,
                active_return         REAL,
                attribution_json      TEXT
            );

            CREATE TABLE IF NOT EXISTS sector_signals (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                sector                TEXT,
                timestamp             TEXT,
                cycle_phase           TEXT,
                trend_score           REAL,
                news_score            REAL,
                val_score             REAL,
                recommendation        TEXT,
                suggested_weight_delta REAL,
                driver_description    TEXT,
                briefing_note         TEXT,
                market                TEXT,
                extra_json            TEXT,
                UNIQUE(sector, market)
            );

            CREATE TABLE IF NOT EXISTS geo_exposure (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker      TEXT,
                region      TEXT,
                revenue_pct REAL,
                market      TEXT,
                timestamp   TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id            TEXT,
                ticker            TEXT,
                variable          TEXT,
                imputation_method TEXT,
                justification     TEXT,
                flag_colour       TEXT,
                market            TEXT,
                timestamp         TEXT
            );

            CREATE TABLE IF NOT EXISTS fx_rates (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                base_currency  TEXT,
                quote_currency TEXT,
                rate           REAL,
                timestamp      TEXT,
                UNIQUE(base_currency, quote_currency)
            );
            """)

            for col_def in [
                "sortino REAL", "treynor REAL", "info_ratio REAL",
                "max_drawdown REAL", "calmar REAL", "tracking_error REAL",
                "active_return REAL", "attribution_json TEXT",
            ]:
                try:
                    conn.execute(f"ALTER TABLE portfolio_snaps ADD COLUMN {col_def}")
                except Exception:
                    pass

            try:
                conn.execute(
                    "ALTER TABLE sector_signals ADD COLUMN suggested_weight_delta REAL"
                )
            except Exception:
                pass

        logger.info(f"Database initialised at {self.db_path}")

    def upsert_stock_universe(self, ticker: str, sector: str, industry: str,
                               geo_primary: str, market: str, currency: str,
                               exchange: str):
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO stock_universe
                (ticker,sector,industry,geo_primary,market,currency,exchange)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(ticker) DO UPDATE SET
                    sector=excluded.sector, industry=excluded.industry,
                    geo_primary=excluded.geo_primary, market=excluded.market,
                    currency=excluded.currency, exchange=excluded.exchange
            """, (ticker, sector, industry, geo_primary, market, currency, exchange))

    def upsert_stock_analysis(self, ticker: str, run_id: str, data: dict):
        ts    = datetime.utcnow().isoformat()
        extra = json.dumps({k: v for k, v in data.items()
                            if k not in ("ticker","run_id","market","currency",
                                         "signal","wacc","roic","sentiment_score",
                                         "delta_vs_prior","altman_z","ff3_beta",
                                         "narrative","iv_bear","iv_base","iv_bull",
                                         "composite_iv")})
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO stock_analyses
                (ticker,run_id,timestamp,iv_bear,iv_base,iv_bull,composite_iv,
                 signal,wacc,roic,sentiment_score,delta_vs_prior,altman_z,
                 ff3_beta,narrative,market,currency,extra_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                ticker, run_id, ts,
                data.get("iv_bear"), data.get("iv_base"), data.get("iv_bull"),
                data.get("composite_iv"), data.get("signal"),
                data.get("wacc"), data.get("roic"), data.get("sentiment_score"),
                json.dumps(data.get("delta_vs_prior", {})),
                data.get("altman_z"), data.get("ff3_beta"),
                data.get("narrative"), data.get("market"), data.get("currency"),
                extra,
            ))

    def get_prior_analysis(self, ticker: str, market: str = "") -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute("""
                SELECT * FROM stock_analyses
                WHERE ticker=? AND market=?
                ORDER BY timestamp DESC LIMIT 1
            """, (ticker, market)).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                extra = json.loads(d.pop("extra_json", "{}") or "{}")
                d.update(extra)
            except Exception:
                pass
            return d

    def upsert_technical_snap(self, ticker: str, data: dict, market: str):
        ts = datetime.utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO technical_snaps
                (ticker,date,rsi,macd_hist,obv,sma50,sma200,bb_width,atr,market)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (
                ticker, ts,
                data.get("rsi"), data.get("macd_hist"), data.get("obv"),
                data.get("sma50"), data.get("sma200"), data.get("bb_width"),
                data.get("atr"), market,
            ))

    def upsert_sector_signal(self, sector: str, market: str, data: dict):
        ts    = datetime.utcnow().isoformat()
        extra = json.dumps(data.get("extra", {}))
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO sector_signals
                (sector,timestamp,cycle_phase,trend_score,news_score,val_score,
                 recommendation,suggested_weight_delta,driver_description,
                 briefing_note,market,extra_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(sector,market) DO UPDATE SET
                    timestamp=excluded.timestamp,
                    cycle_phase=excluded.cycle_phase,
                    trend_score=excluded.trend_score,
                    news_score=excluded.news_score,
                    val_score=excluded.val_score,
                    recommendation=excluded.recommendation,
                    suggested_weight_delta=excluded.suggested_weight_delta,
                    driver_description=excluded.driver_description,
                    briefing_note=excluded.briefing_note,
                    extra_json=excluded.extra_json
            """, (
                sector, ts,
                data.get("cycle_phase"), data.get("trend_score"),
                data.get("news_score"), data.get("val_score"),
                data.get("recommendation"),
                data.get("suggested_weight_delta", 0.0),
                data.get("driver_description"),
                data.get("briefing_note"), market, extra,
            ))

    def get_sector_signal(self, sector: str, market: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sector_signals WHERE sector=? AND market=?",
                (sector, market)
            ).fetchone()
            return dict(row) if row else None

    def get_all_sector_signals(self, market: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sector_signals WHERE market=? ORDER BY sector",
                (market,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_sector_signal_age_hours(self, market: str) -> float:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(timestamp) as ts FROM sector_signals WHERE market=?",
                (market,)
            ).fetchone()
            if not row or not row["ts"]:
                return float("inf")
            last = datetime.fromisoformat(row["ts"])
            return (datetime.utcnow() - last).total_seconds() / 3600

    def snapshot_portfolio(self, run_id: str, data: dict):
        ts = datetime.utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO portfolio_snaps
                (run_id,timestamp,holdings_json,nav,nav_currency,sharpe,alpha,beta,
                 cvar_99,sector_weights_json,geo_weights_json,market_breakdown_json,
                 sortino,treynor,info_ratio,max_drawdown,calmar,tracking_error,
                 active_return,attribution_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                run_id, ts,
                json.dumps(data.get("holdings", [])),
                data.get("nav"), data.get("nav_currency", "USD"),
                data.get("sharpe"), data.get("alpha"), data.get("beta"),
                data.get("cvar_99"),
                json.dumps(data.get("sector_weights", {})),
                json.dumps(data.get("geo_weights", {})),
                json.dumps(data.get("market_breakdown", {})),
                data.get("sortino"), data.get("treynor"), data.get("info_ratio"),
                data.get("max_drawdown"), data.get("calmar"),
                data.get("tracking_error"), data.get("active_return"),
                json.dumps(data.get("attribution_json", {})),
            ))

    def get_latest_portfolio_snapshot(self) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM portfolio_snaps ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def upsert_geo_exposure(self, ticker: str, geo: dict, market: str):
        ts = datetime.utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("DELETE FROM geo_exposure WHERE ticker=? AND market=?",
                         (ticker, market))
            for region, pct in geo.items():
                conn.execute("""
                    INSERT INTO geo_exposure (ticker,region,revenue_pct,market,timestamp)
                    VALUES (?,?,?,?,?)
                """, (ticker, region, float(pct), market, ts))

    def get_geo_exposure(self, ticker: str, market: str) -> dict:
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT region, revenue_pct FROM geo_exposure
                WHERE ticker=? AND market=?
            """, (ticker, market)).fetchall()
            return {r["region"]: r["revenue_pct"] for r in rows}

    def log_audit(self, run_id: str, ticker: str, variable: str,
                  imputation_method: str, justification: str,
                  flag_colour: str, market: str = ""):
        ts = datetime.utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO audit_log
                (run_id,ticker,variable,imputation_method,justification,
                 flag_colour,market,timestamp)
                VALUES (?,?,?,?,?,?,?,?)
            """, (run_id, ticker, variable, imputation_method,
                  justification, flag_colour, market, ts))

    def get_audit_flags(self, run_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE run_id=? ORDER BY timestamp",
                (run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_fx_rate(self, base: str, quote: str, rate: float):
        ts = datetime.utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO fx_rates (base_currency,quote_currency,rate,timestamp)
                VALUES (?,?,?,?)
                ON CONFLICT(base_currency,quote_currency) DO UPDATE SET
                    rate=excluded.rate, timestamp=excluded.timestamp
            """, (base, quote, rate, ts))

    def get_fx_rate(self, base: str, quote: str) -> float:
        if base == quote:
            return 1.0
        with self._conn() as conn:
            row = conn.execute("""
                SELECT rate FROM fx_rates
                WHERE base_currency=? AND quote_currency=?
            """, (base, quote)).fetchone()
            if row:
                return row["rate"]
        raise ValueError(f"FX rate {base}/{quote} not found. Run pipeline first.")


def make_run_id() -> str:
    return f"RUN-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8].upper()}"