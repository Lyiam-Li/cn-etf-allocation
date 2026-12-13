"""历史窗口截取、样本/Ledoit-Wolf 协方差收缩与预期收益估计模块。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def slice_window(
    returns_history: pd.DataFrame,
    lookback_days: int,
    exclude_assets: Sequence[str] | None = None,
) -> pd.DataFrame:
    """截取最近 lookback_days 个交易日并剔除不参与风险优化的资产（如现金）。"""
    cols = [c for c in returns_history.columns if not exclude_assets or c not in exclude_assets]
    sub = returns_history[cols].dropna(how="any")
    if lookback_days > 0 and len(sub) > lookback_days:
        sub = sub.iloc[-lookback_days:]
    if len(sub) < 20:
        raise ValueError(f"有效估计窗口长度不足: {len(sub)} 行")
    return sub


def estimate_covariance(
    returns_window: pd.DataFrame,
    method: str = "ledoit_wolf",
    annualize: bool = True,
) -> pd.DataFrame:
    """估计资产协方差矩阵，支持样本协方差与 Ledoit-Wolf 收缩估计。"""
    assets = list(returns_window.columns)
    x = returns_window.to_numpy(dtype=float)

    if method == "sample":
        cov = np.cov(x, rowvar=False, ddof=1)
    elif method == "ledoit_wolf":
        cov = LedoitWolf(assume_centered=False).fit(x).covariance_
    else:
        raise ValueError(f"不支持的协方差估计方法: {method}")

    cov = np.atleast_2d(cov).astype(float)
    if annualize:
        cov = cov * 252.0

    # 数值对称化并确保严格正定
    cov = 0.5 * (cov + cov.T)
    min_eig = float(np.linalg.eigvalsh(cov).min())
    if min_eig < 1e-12:
        cov = cov + (1e-10 - min_eig) * np.eye(len(assets))

    return pd.DataFrame(cov, index=assets, columns=assets)


def estimate_expected_returns(
    returns_window: pd.DataFrame,
    annualize: bool = True,
) -> pd.Series:
    """估计资产年化样本均值收益率。"""
    mu = returns_window.mean(axis=0)
    if annualize:
        mu = mu * 252.0
    return mu.astype(float)
