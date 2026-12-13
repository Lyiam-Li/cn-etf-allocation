"""统一配置策略接口与权重校验工具。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


def normalize_weights(
    weights: pd.Series | dict[str, float],
    assets: list[str],
    allow_short: bool = False,
) -> pd.Series:
    """将策略输出权重对齐至资产列表并执行合规校验与归一化。"""
    s = pd.Series(weights, dtype=float).reindex(assets).fillna(0.0)
    if not np.isfinite(s.to_numpy()).all():
        raise ValueError("目标权重包含非有限数值 (NaN/Inf)")
    if not allow_short:
        # 容忍微小的数值求解浮点误差（如 -1e-12），截断归零
        if (s < -1e-8).any():
            raise ValueError(f"多头约束下出现负权重: {s[s < -1e-8].to_dict()}")
        s = s.clip(lower=0.0)
    total = float(s.sum())
    if total <= 0.0:
        raise ValueError("目标权重之和必须大于 0")
    return s / total


class BaseAllocator(ABC):
    """大类资产配置策略统一基类。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略名称，用于结果落库与对比展示。"""

    @abstractmethod
    def target_weights(
        self,
        as_of_date: pd.Timestamp,
        returns_history: pd.DataFrame,
        macro_state: dict[str, Any] | None = None,
        current_weights: pd.Series | None = None,
    ) -> pd.Series:
        """基于截止 as_of_date（含）的已知历史数据计算目标权重。"""
