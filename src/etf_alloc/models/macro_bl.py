"""分域宏观动态风险平价、Black-Litterman 贝叶斯融合与受限固收+策略模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from etf_alloc.backtest.constraints import (
    apply_premium_brake,
    apply_vol_targeting,
    project_fixed_income_plus_constraints,
)
from etf_alloc.models.base import BaseAllocator, normalize_weights
from etf_alloc.models.covariance import estimate_covariance, slice_window
from etf_alloc.models.risk_parity import solve_risk_parity


def _extract_macro_fields(macro_state: dict[str, Any] | None) -> tuple[float, float, float, dict[str, float]]:
    if not macro_state:
        return 0.0, 0.0, 0.0, {}
    g = float(macro_state.get("cn_growth_score", 0.0) or 0.0)
    b = float(macro_state.get("cn_bond_score", 0.0) or 0.0)
    u = float(macro_state.get("us_rate_score", 0.0) or 0.0)
    prems = macro_state.get("premiums") or {}
    return g, b, u, prems


def _domain_risk_budget(
    active_assets: list[str],
    cn_growth: float,
    cn_bond: float,
    us_rate: float,
    max_tilt: float,
    premiums: dict[str, float],
    premium_threshold: float,
    premium_max_haircut: float,
) -> pd.Series:
    """按境内外分域规则生成有界风险预算（中国经济管境内，美债利率管美股黄金）。"""
    b = pd.Series(1.0, index=active_assets, dtype=float)
    for code in ("510300", "510500", "159920"):
        if code in b.index:
            b.loc[code] = 1.0 + max_tilt * cn_growth
    if "510880" in b.index:
        b.loc["510880"] = 1.0 - 0.5 * max_tilt * cn_growth + 0.5 * max_tilt * cn_bond
    if "511260" in b.index:
        b.loc["511260"] = 1.0 + max_tilt * cn_bond
    for code in ("513100", "518880"):
        if code in b.index:
            b.loc[code] = 1.0 + max_tilt * us_rate

    b = b.clip(lower=0.25)
    b = b / b.sum()
    if premium_threshold > 0.0:
        b = apply_premium_brake(
            b,
            premiums=premiums,
            threshold=premium_threshold,
            max_haircut=premium_max_haircut,
        )
    return b


class MacroTiltedRPAllocator(BaseAllocator):
    """分域宏观动态风险预算策略（在稳健 Risk Parity 上施加有界宏观倾斜与高溢价刹车）。"""

    def __init__(
        self,
        strategy_name: str = "Macro_Domain_RP",
        cov_method: str = "ledoit_wolf",
        lookback_days: int = 252,
        max_tilt: float = 0.20,
        premium_threshold: float = 0.05,
        premium_max_haircut: float = 0.50,
        exclude_assets: tuple[str, ...] = ("511880",),
    ) -> None:
        self._name = strategy_name
        self.cov_method = cov_method
        self.lookback_days = lookback_days
        self.max_tilt = max_tilt
        self.premium_threshold = premium_threshold
        self.premium_max_haircut = premium_max_haircut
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

        g, b_cn, u_us, prems = _extract_macro_fields(macro_state)
        budget_s = _domain_risk_budget(
            active_assets,
            cn_growth=g,
            cn_bond=b_cn,
            us_rate=u_us,
            max_tilt=self.max_tilt,
            premiums=prems,
            premium_threshold=self.premium_threshold,
            premium_max_haircut=self.premium_max_haircut,
        )
        w_active = solve_risk_parity(cov, risk_budget=budget_s.to_numpy(dtype=float))
        out = pd.Series(0.0, index=all_assets, dtype=float)
        out.loc[active_assets] = w_active
        return normalize_weights(out, assets=all_assets, allow_short=False)


def solve_black_litterman(
    cov: np.ndarray,
    w_prior: np.ndarray,
    P: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    delta: float = 2.5,
    tau: float = 0.05,
    confidence: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Black-Litterman 贝叶斯后验收益与后验协方差解析求解。"""
    pi = delta * (cov @ w_prior)
    if P is None or Q is None or len(P) == 0:
        return pi, cov.copy()

    tau_cov = tau * cov
    omega_diag = np.maximum(np.diag(P @ tau_cov @ P.T), 1e-10) / max(confidence, 1e-4)
    omega_inv = np.diag(1.0 / omega_diag)
    tau_cov_inv = np.linalg.inv(tau_cov)

    prec = tau_cov_inv + P.T @ omega_inv @ P
    rhs = tau_cov_inv @ pi + P.T @ omega_inv @ Q
    mu_bl = np.linalg.solve(prec, rhs)
    cov_bl = cov + np.linalg.inv(prec)
    cov_bl = 0.5 * (cov_bl + cov_bl.T)
    return mu_bl, cov_bl


class BlackLittermanAllocator(BaseAllocator):
    """分域 Black-Litterman 贝叶斯观点融合策略（先验锚定风险平价 + 温和宏观观点 + 换手惩罚）。"""

    def __init__(
        self,
        strategy_name: str = "Macro_Domain_BL",
        cov_method: str = "ledoit_wolf",
        lookback_days: int = 252,
        delta: float = 2.5,
        tau: float = 0.05,
        view_scale: float = 0.015,
        confidence: float = 0.50,
        max_weight: float = 0.45,
        turnover_penalty: float = 0.20,
        premium_threshold: float = 0.05,
        exclude_assets: tuple[str, ...] = ("511880",),
    ) -> None:
        self._name = strategy_name
        self.cov_method = cov_method
        self.lookback_days = lookback_days
        self.delta = delta
        self.tau = tau
        self.view_scale = view_scale
        self.confidence = confidence
        self.max_weight = max_weight
        self.turnover_penalty = turnover_penalty
        self.premium_threshold = premium_threshold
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
        n = len(active_assets)
        cov = estimate_covariance(win, method=self.cov_method, annualize=True).to_numpy(dtype=float)

        # 以风险平价组合作为先验均衡锚，反推隐含均衡收益 Pi
        w_prior = solve_risk_parity(cov)
        pi = self.delta * (cov @ w_prior)

        g, b_cn, u_us, prems = _extract_macro_fields(macro_state)
        idx_map = {a: i for i, a in enumerate(active_assets)}
        p_rows: list[np.ndarray] = []
        q_vals: list[float] = []

        # 观点 1（中国增长信用域）：顺周期权益 vs 红利低波相对观点
        cyc = [c for c in ("510300", "510500", "159920") if c in idx_map]
        if abs(g) > 1e-12 and cyc and "510880" in idx_map:
            row = np.zeros(n, dtype=float)
            for c in cyc:
                row[idx_map[c]] = 1.0 / len(cyc)
            row[idx_map["510880"]] = -1.0
            p_rows.append(row)
            q_vals.append(self.view_scale * g)

        # 观点 2（中国利率边际方向）：十年国债绝对温和观点
        if abs(b_cn) > 1e-12 and "511260" in idx_map:
            row = np.zeros(n, dtype=float)
            row[idx_map["511260"]] = 1.0
            p_rows.append(row)
            q_vals.append(float(pi[idx_map["511260"]]) + self.view_scale * b_cn)

        # 观点 3（美国利率边际方向）：境外纳指与黄金篮子
        offshore = [c for c in ("513100", "518880") if c in idx_map]
        if abs(u_us) > 1e-12 and offshore:
            row = np.zeros(n, dtype=float)
            for c in offshore:
                row[idx_map[c]] = 1.0 / len(offshore)
            p_rows.append(row)
            pi_avg = float(np.mean([pi[idx_map[c]] for c in offshore]))
            q_vals.append(pi_avg + self.view_scale * u_us)

        # 观点 4（场内高溢价风险折减）：溢价超过阈值时施加负收益修正
        for code, prem in prems.items():
            if code in idx_map and np.isfinite(prem) and prem > self.premium_threshold:
                row = np.zeros(n, dtype=float)
                row[idx_map[code]] = 1.0
                p_rows.append(row)
                penalty = min(0.03, (prem - self.premium_threshold) * 0.15)
                q_vals.append(float(pi[idx_map[code]]) - penalty)

        P = np.vstack(p_rows) if p_rows else None
        Q = np.asarray(q_vals, dtype=float) if q_vals else None
        mu_bl, cov_bl = solve_black_litterman(
            cov,
            w_prior=w_prior,
            P=P,
            Q=Q,
            delta=self.delta,
            tau=self.tau,
            confidence=self.confidence,
        )

        w_prev_arr: np.ndarray | None = None
        if current_weights is not None:
            sub = current_weights.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)
            if sub.sum() > 0:
                w_prev_arr = sub / sub.sum()

        w0 = np.clip(w_prior, 0.0, self.max_weight)
        w0 = w0 / w0.sum()

        def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            cw = cov_bl @ w
            val = 0.5 * self.delta * float(w @ cw) - float(w @ mu_bl)
            grad = self.delta * cw - mu_bl
            if self.turnover_penalty > 0.0 and w_prev_arr is not None:
                diff = w - w_prev_arr
                val += self.turnover_penalty * float(diff @ diff)
                grad += 2.0 * self.turnover_penalty * diff
            return val, grad

        res = minimize(
            obj_and_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, self.max_weight)] * n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w_active = w0 if (not res.success or not np.isfinite(res.x).all()) else np.clip(res.x, 0.0, self.max_weight)
        w_active = w_active / w_active.sum()

        out = pd.Series(0.0, index=all_assets, dtype=float)
        out.loc[active_assets] = w_active
        return normalize_weights(out, assets=all_assets, allow_short=False)


class MacroFIPlusConstrainedAllocator(BaseAllocator):
    """机构级「固收+」策略：宏观动态风险预算 + 合同比例红线 + 4% 目标波动率现金刹车。"""

    def __init__(
        self,
        strategy_name: str = "Macro_FIPlus_Constrained",
        cov_method: str = "ledoit_wolf",
        lookback_days: int = 252,
        max_tilt: float = 0.20,
        target_vol: float = 0.04,
        bond_cash_min: float = 0.70,
        equity_max: float = 0.25,
        single_equity_max: float = 0.10,
        gold_max: float = 0.10,
        premium_threshold: float = 0.05,
        premium_max_haircut: float = 0.50,
    ) -> None:
        self._name = strategy_name
        self.cov_method = cov_method
        self.lookback_days = lookback_days
        self.target_vol = target_vol
        self.bond_cash_min = bond_cash_min
        self.equity_max = equity_max
        self.single_equity_max = single_equity_max
        self.gold_max = gold_max
        self.premium_threshold = premium_threshold
        self.premium_max_haircut = premium_max_haircut
        self._base_macro_rp = MacroTiltedRPAllocator(
            strategy_name="_base_macro_rp",
            cov_method=cov_method,
            lookback_days=lookback_days,
            max_tilt=max_tilt,
            premium_threshold=premium_threshold,
            premium_max_haircut=premium_max_haircut,
            exclude_assets=("511880",),
        )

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
        # 1. 宏观分域动态风险平价生成基础意图配置
        w_raw = self._base_macro_rp.target_weights(
            as_of_date,
            returns_history,
            macro_state=macro_state,
            current_weights=current_weights,
        )
        # 2. 投影至「固收+」合同比例约束（债+货 >= 70%，权益 <= 25%，单只权益 <= 10%，黄金 <= 10%）
        w_contract = project_fixed_income_plus_constraints(
            w_raw,
            bond_cash_min=self.bond_cash_min,
            equity_max=self.equity_max,
            single_equity_max=self.single_equity_max,
            gold_max=self.gold_max,
        )
        # 3. 事前目标波动率刹车：超标时按比例缩减风险资产，余额切入货币 ETF 511880
        win_full = slice_window(returns_history, self.lookback_days, exclude_assets=None)
        cov_full = estimate_covariance(win_full, method=self.cov_method, annualize=True)
        w_final = apply_vol_targeting(
            w_contract,
            cov_full=cov_full,
            target_vol=self.target_vol,
            cash_asset="511880",
        )
        return normalize_weights(w_final, assets=all_assets, allow_short=False)
