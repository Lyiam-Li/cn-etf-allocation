"""均值-方差组合优化器（Max Sharpe / Min Variance，支持 Ledoit-Wolf 与换手惩罚）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from etf_alloc.models.base import BaseAllocator, normalize_weights
from etf_alloc.models.covariance import (
    estimate_covariance,
    estimate_expected_returns,
    slice_window,
)


def _solve_min_var(
    cov: np.ndarray,
    min_w: float,
    max_w: float,
    w_prev: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n) if w_prev is None else np.clip(w_prev, min_w, max_w)
    w0 = w0 / w0.sum()

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        cw = cov @ w
        val = 0.5 * float(w @ cw)
        grad = cw.copy()
        if turnover_penalty > 0.0 and w_prev is not None:
            diff = w - w_prev
            val += turnover_penalty * float(diff @ diff)
            grad += 2.0 * turnover_penalty * diff
        return val, grad

    res = minimize(
        obj_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=[(min_w, max_w)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success or not np.isfinite(res.x).all():
        return w0
    w_opt = np.clip(res.x, min_w, max_w)
    return w_opt / w_opt.sum()


def _solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    rf_annual: float,
    min_w: float,
    max_w: float,
    w_prev: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray:
    # 熊市保护：当所有资产历史样本均值均低于无风险利率时，
    # 最小化负夏普会反向放大波动率，此时稳健退化为最小方差组合。
    if float(np.max(mu)) <= rf_annual + 1e-4:
        return _solve_min_var(cov, min_w, max_w, w_prev=w_prev, turnover_penalty=turnover_penalty)

    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n) if w_prev is None else np.clip(w_prev, min_w, max_w)
    w0 = w0 / w0.sum()

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        cw = cov @ w
        var = max(float(w @ cw), 1e-16)
        vol = np.sqrt(var)
        excess = float(w @ mu) - rf_annual
        neg_sharpe = -excess / vol
        grad = -(mu * vol - excess * (cw / vol)) / var

        if turnover_penalty > 0.0 and w_prev is not None:
            diff = w - w_prev
            neg_sharpe += turnover_penalty * float(diff @ diff)
            grad += 2.0 * turnover_penalty * diff
        return neg_sharpe, grad

    res = minimize(
        obj_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=[(min_w, max_w)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success or not np.isfinite(res.x).all():
        return _solve_min_var(cov, min_w, max_w, w_prev=w_prev, turnover_penalty=turnover_penalty)
    w_opt = np.clip(res.x, min_w, max_w)
    return w_opt / w_opt.sum()


class MVOAllocator(BaseAllocator):
    """均值-方差配置策略（支持 Max Sharpe / Min Variance、收缩估计与换手率正则化）。"""

    def __init__(
        self,
        strategy_name: str,
        objective: str = "max_sharpe",
        cov_method: str = "ledoit_wolf",
        lookback_days: int = 252,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        turnover_penalty: float = 0.0,
        rf_annual: float = 0.02,
        exclude_assets: tuple[str, ...] = ("511880",),
    ) -> None:
        if objective not in {"max_sharpe", "min_var"}:
            raise ValueError(f"不支持的 MVO 目标函数: {objective}")
        self._name = strategy_name
        self.objective = objective
        self.cov_method = cov_method
        self.lookback_days = lookback_days
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.turnover_penalty = turnover_penalty
        self.rf_annual = rf_annual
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

        w_prev_arr: np.ndarray | None = None
        if current_weights is not None:
            sub_prev = current_weights.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)
            if sub_prev.sum() > 0:
                w_prev_arr = sub_prev / sub_prev.sum()

        if self.objective == "min_var":
            w_active = _solve_min_var(
                cov,
                min_w=self.min_weight,
                max_w=self.max_weight,
                w_prev=w_prev_arr,
                turnover_penalty=self.turnover_penalty,
            )
        else:
            mu = estimate_expected_returns(win, annualize=True).to_numpy(dtype=float)
            w_active = _solve_max_sharpe(
                mu,
                cov,
                rf_annual=self.rf_annual,
                min_w=self.min_weight,
                max_w=self.max_weight,
                w_prev=w_prev_arr,
                turnover_penalty=self.turnover_penalty,
            )

        out = pd.Series(0.0, index=all_assets, dtype=float)
        out.loc[active_assets] = w_active
        return normalize_weights(out, assets=all_assets, allow_short=False)
