"""风险平价（ERC / 风险预算）凸优化求解器与 Euler 风险分解模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from etf_alloc.models.base import BaseAllocator, normalize_weights
from etf_alloc.models.covariance import estimate_covariance, slice_window


def compute_risk_contributions(
    weights: np.ndarray,
    cov: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """基于欧拉齐次定理计算组合总波动、边际(MRC)、成分(CRC)与百分比风险贡献(PRC)。"""
    w = np.asarray(weights, dtype=float)
    cw = cov @ w
    var = max(float(w @ cw), 1e-18)
    port_vol = float(np.sqrt(var))
    mrc = cw / port_vol
    crc = w * mrc
    prc = crc / port_vol
    return port_vol, mrc, crc, prc


def solve_risk_parity(
    cov: np.ndarray,
    risk_budget: np.ndarray | None = None,
    max_weight: float | None = None,
) -> np.ndarray:
    """求解等风险贡献（ERC）或指定风险预算（RB）权重向量。"""
    n = cov.shape[0]
    b = np.full(n, 1.0 / n, dtype=float) if risk_budget is None else np.asarray(risk_budget, dtype=float)
    b = b / b.sum()

    diag_std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    x0 = (b / diag_std)
    x0 = x0 / x0.sum()

    if max_weight is None:
        # 预处理：将问题变换到相关性矩阵空间 y_i = sigma_i * x_i，
        # 彻底消除股/债/货币跨数量级波动率带来的病态条件数，再采用严格凸对数障碍求解。
        corr = cov / np.outer(diag_std, diag_std)
        corr = 0.5 * (corr + corr.T)
        y0 = np.sqrt(b)

        def obj_and_grad(y: np.ndarray) -> tuple[float, np.ndarray]:
            cy = corr @ y
            val = 0.5 * float(y @ cy) - float(np.sum(b * np.log(y)))
            grad = cy - (b / y)
            return val, grad

        res = minimize(
            obj_and_grad,
            y0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-10, None)] * n,
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 1000},
        )
        y_opt = np.maximum(res.x, 1e-12)
        x_opt = y_opt / diag_std
        w_opt = x_opt / x_opt.sum()
        _, _, _, prc = compute_risk_contributions(w_opt, cov)
        if not res.success and float(np.max(np.abs(prc - b))) > 1e-4:
            raise RuntimeError(f"风险平价凸优化未收敛: {res.message}")
        return w_opt

    # 存在单资产权重上限约束时，直接最小化百分比风险贡献偏离平方和
    w0 = np.clip(x0, 0.0, max_weight)
    w0 = w0 / w0.sum()

    def sse_obj(w: np.ndarray) -> float:
        _, _, _, prc = compute_risk_contributions(w, cov)
        diff = prc - b
        return float(np.sum(diff * diff))

    res = minimize(
        sse_obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError(f"带上限的风险平价求解未收敛: {res.message}")
    w_opt = np.clip(res.x, 0.0, max_weight)
    return w_opt / w_opt.sum()


class RiskParityAllocator(BaseAllocator):
    """风险平价 / 自定义风险预算资产配置策略。"""

    def __init__(
        self,
        strategy_name: str = "RiskParity_ERC",
        cov_method: str = "ledoit_wolf",
        lookback_days: int = 252,
        risk_budget: dict[str, float] | None = None,
        max_weight: float | None = None,
        exclude_assets: tuple[str, ...] = ("511880",),
    ) -> None:
        self._name = strategy_name
        self.cov_method = cov_method
        self.lookback_days = lookback_days
        self.risk_budget = risk_budget
        self.max_weight = max_weight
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

        budget_arr: np.ndarray | None = None
        if self.risk_budget is not None:
            budget_arr = np.array([float(self.risk_budget.get(a, 1.0)) for a in active_assets], dtype=float)

        w_active = solve_risk_parity(cov, risk_budget=budget_arr, max_weight=self.max_weight)
        out = pd.Series(0.0, index=all_assets, dtype=float)
        out.loc[active_assets] = w_active
        return normalize_weights(out, assets=all_assets, allow_short=False)
