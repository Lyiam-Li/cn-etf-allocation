"""层次风险平价（Hierarchical Risk Parity, HRP）配置算法模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from etf_alloc.models.base import BaseAllocator, normalize_weights
from etf_alloc.models.covariance import estimate_covariance, slice_window


def corr_distance_matrix(cov: np.ndarray) -> np.ndarray:
    """将协方差矩阵转化为满足度量性质的相关性距离矩阵 d_ij = sqrt(0.5 * (1 - rho_ij))。"""
    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(dist, 0.0)
    return 0.5 * (dist + dist.T)


def get_cluster_var(cov: np.ndarray, cluster_indices: list[int]) -> float:
    """计算资产子簇内部基于逆方差加权的组合方差。"""
    sub_cov = cov[np.ix_(cluster_indices, cluster_indices)]
    inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-16)
    w_ivp = inv_diag / inv_diag.sum()
    return float(w_ivp @ sub_cov @ w_ivp)


def solve_hrp(cov: np.ndarray, linkage_method: str = "ward") -> np.ndarray:
    """执行 HRP 三步算法（层次聚类 -> 准对角化重排 -> 递归二分权重分配）。"""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0], dtype=float)

    # 1. 层次树聚类
    dist = corr_distance_matrix(cov)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method=linkage_method)

    # 2. 准对角化排序
    sort_ix = [int(i) for i in leaves_list(link)]

    # 3. 自顶向下递归二分
    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [sort_ix]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left_ix = cluster[:split]
            right_ix = cluster[split:]
            var_left = get_cluster_var(cov, left_ix)
            var_right = get_cluster_var(cov, right_ix)
            denom = var_left + var_right
            alpha = 0.5 if denom <= 1e-18 else (1.0 - var_left / denom)
            weights[left_ix] *= alpha
            weights[right_ix] *= 1.0 - alpha
            if len(left_ix) > 1:
                next_clusters.append(left_ix)
            if len(right_ix) > 1:
                next_clusters.append(right_ix)
        clusters = next_clusters

    return weights / weights.sum()


class HRPAllocator(BaseAllocator):
    """层次风险平价（HRP）多资产配置策略。"""

    def __init__(
        self,
        strategy_name: str = "HRP_Ward",
        cov_method: str = "ledoit_wolf",
        linkage_method: str = "ward",
        lookback_days: int = 252,
        exclude_assets: tuple[str, ...] = ("511880",),
    ) -> None:
        self._name = strategy_name
        self.cov_method = cov_method
        self.linkage_method = linkage_method
        self.lookback_days = lookback_days
        self.exclude_assets = exclude_assets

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
        all_assets = list(returns_history.columns)
        win = slice_window(returns_history, self.lookback_days, exclude_assets=self.exclude_assets)
        active_assets = list(win.columns)
        cov = estimate_covariance(win, method=self.cov_method, annualize=True).to_numpy(dtype=float)

        w_active = solve_hrp(cov, linkage_method=self.linkage_method)
        out = pd.Series(0.0, index=all_assets, dtype=float)
        out.loc[active_assets] = w_active
        return normalize_weights(out, assets=all_assets, allow_short=False)
