"""机构级组合约束与实盘风控刹车模块（固收+合同比例红线、目标波动率、QDII高溢价折减）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

BOND_CASH_ASSETS = ("511260", "511880")
EQUITY_ASSETS = ("510300", "510500", "510880", "159920", "513100")
GOLD_ASSETS = ("518880",)


def apply_premium_brake(
    values: pd.Series,
    premiums: dict[str, float] | None,
    threshold: float = 0.05,
    max_haircut: float = 0.50,
) -> pd.Series:
    """对二级市场高溢价 ETF 执行风控折减，避免在溢价泡沫高位接盘。"""
    s = values.astype(float).copy()
    if not premiums:
        total = float(s.sum())
        return s / total if total > 0 else s

    for code, prem in premiums.items():
        if code in s.index and np.isfinite(prem) and prem > threshold:
            excess = prem - threshold
            # 溢价每高出阈值 1%，削减 5% 预算/权重，封顶削减 max_haircut
            haircut = min(max_haircut, excess * 5.0)
            s.loc[code] = s.loc[code] * (1.0 - haircut)

    total = float(s.sum())
    return s / total if total > 0 else values


def project_fixed_income_plus_constraints(
    weights: pd.Series,
    bond_cash_min: float = 0.70,
    equity_max: float = 0.25,
    single_equity_max: float = 0.10,
    gold_max: float = 0.10,
) -> pd.Series:
    """将任意原始权重欧氏投影至「固收+」基金合同约束可行域内。"""
    assets = list(weights.index)
    w0 = weights.to_numpy(dtype=float)
    n = len(assets)

    idx_bc = [i for i, a in enumerate(assets) if a in BOND_CASH_ASSETS]
    idx_eq = [i for i, a in enumerate(assets) if a in EQUITY_ASSETS]
    idx_gd = [i for i, a in enumerate(assets) if a in GOLD_ASSETS]

    bounds: list[tuple[float, float]] = []
    for a in assets:
        if a in EQUITY_ASSETS:
            bounds.append((0.0, single_equity_max))
        elif a in GOLD_ASSETS:
            bounds.append((0.0, gold_max))
        else:
            bounds.append((0.0, 1.0))

    constraints: list[dict[str, object]] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ]
    if idx_bc:
        constraints.append({"type": "ineq", "fun": lambda w: float(np.sum(w[idx_bc])) - bond_cash_min})
    if idx_eq:
        constraints.append({"type": "ineq", "fun": lambda w: equity_max - float(np.sum(w[idx_eq]))})

    # 构造严格可行的初始点
    init = np.zeros(n, dtype=float)
    if idx_bc:
        init[idx_bc] = 1.0 / len(idx_bc)
    else:
        init[:] = 1.0 / n

    res = minimize(
        lambda w: 0.5 * float(np.sum((w - w0) ** 2)),
        init,
        jac=lambda w: w - w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w_proj = init if (not res.success or not np.isfinite(res.x).all()) else res.x
    w_proj = np.clip(w_proj, [b[0] for b in bounds], [b[1] for b in bounds])
    w_proj = w_proj / w_proj.sum()
    return pd.Series(w_proj, index=assets, dtype=float)


def apply_vol_targeting(
    weights: pd.Series,
    cov_full: pd.DataFrame,
    target_vol: float = 0.04,
    cash_asset: str = "511880",
) -> pd.Series:
    """目标波动率风控刹车：当组合事前年化波动超标时，等比缩减风险仓位并切入货币 ETF。"""
    assets = list(weights.index)
    if cash_asset not in assets or target_vol <= 0.0:
        return weights

    cov_aligned = cov_full.reindex(index=assets, columns=assets).fillna(0.0).to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    sigma_hat = float(np.sqrt(max(0.0, float(w @ cov_aligned @ w))))

    if sigma_hat <= target_vol:
        return weights

    scale = target_vol / sigma_hat
    out = weights.copy()
    non_cash = [a for a in assets if a != cash_asset]
    freed = float(out[non_cash].sum()) * (1.0 - scale)
    out[non_cash] = out[non_cash] * scale
    out[cash_asset] = float(out[cash_asset]) + freed
    return out / float(out.sum())
