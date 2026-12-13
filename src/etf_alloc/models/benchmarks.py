"""机构常见静态对比基准策略（等权 EW、经典股债 60/40、中国固收+ 80/20）。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from etf_alloc.config import ProjectConfig
from etf_alloc.models.base import BaseAllocator, normalize_weights


class EqualWeightAllocator(BaseAllocator):
    """全资产等权基准（1/N）。"""

    def __init__(self, strategy_name: str = "EW_8Assets") -> None:
        self._name = strategy_name

    @property
    def name(self) -> str:
        return self._name

    def target_weights(
        self,
        as_of_date: pd.Timestamp,
        returns_history: pd.DataFrame,
        macro_state: dict[str, Any] | None = None,
        current_weights: pd.Series | None = None,
    ) -> pd.Series:
        assets = list(returns_history.columns)
        n = len(assets)
        if n == 0:
            raise ValueError("returns_history 至少需要包含一只资产")
        return pd.Series(1.0 / n, index=assets, dtype=float)


class StaticWeightAllocator(BaseAllocator):
    """按固定比例配置目标权重的基准策略。"""

    def __init__(self, strategy_name: str, weight_map: dict[str, float]) -> None:
        self._name = strategy_name
        self._weight_map = dict(weight_map)

    @property
    def name(self) -> str:
        return self._name

    def target_weights(
        self,
        as_of_date: pd.Timestamp,
        returns_history: pd.DataFrame,
        macro_state: dict[str, Any] | None = None,
        current_weights: pd.Series | None = None,
    ) -> pd.Series:
        assets = list(returns_history.columns)
        return normalize_weights(self._weight_map, assets=assets, allow_short=False)


def build_default_benchmarks(config: ProjectConfig) -> list[BaseAllocator]:
    """根据配置构建三大核心机构基准策略。"""
    strategies: list[BaseAllocator] = [EqualWeightAllocator("EW_8Assets")]
    for bm_name, w_map in config.backtest.benchmarks.items():
        strategies.append(StaticWeightAllocator(bm_name, w_map))
    return strategies
