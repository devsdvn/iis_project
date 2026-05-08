"""
MCP Client — abstraction over the brokerage MCP connector.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Holding:
    ticker:        str
    shares:        float
    avg_cost:      float
    current_price: float
    weight:        float
    market:        str

    def to_dict(self) -> dict:
        return {
            "ticker":        self.ticker,
            "shares":        self.shares,
            "avg_cost":      self.avg_cost,
            "current_price": self.current_price,
            "weight":        self.weight,
            "market":        self.market,
        }


class BaseMCPClient:
    def call(self, method: str, **kwargs) -> Any:
        raise NotImplementedError


class MCPStubClient(BaseMCPClient):
    def __init__(self, holdings: list[dict] | None = None):
        self._holdings = holdings or []

    def call(self, method: str, **kwargs) -> Any:
        if method == "get_portfolio_holdings":
            return [Holding(**h) for h in self._holdings]
        raise ValueError(f"Unknown MCP method: {method}")


class LiveMCPClient(BaseMCPClient):
    def __init__(self, endpoint: str, api_key: str):
        self.endpoint    = endpoint
        self.api_key     = api_key
        self._id_counter = 0

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    def call(self, method: str, **kwargs) -> Any:
        import requests
        payload = {
            "jsonrpc": "2.0",
            "method":  method,
            "params":  kwargs,
            "id":      self._next_id(),
        }
        resp = requests.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        if "error" in data:
            raise RuntimeError(f"MCP JSON-RPC error: {data['error']}")
        result = data.get("result", data)

        if method == "get_portfolio_holdings":
            return [Holding(**h) for h in result]
        return result


def get_mcp_client(live: bool = False, **kwargs) -> BaseMCPClient:
    if live:
        import os
        return LiveMCPClient(
            endpoint=os.getenv("MCP_ENDPOINT", ""),
            api_key =os.getenv("MCP_API_KEY", ""),
        )
    return MCPStubClient(**kwargs)