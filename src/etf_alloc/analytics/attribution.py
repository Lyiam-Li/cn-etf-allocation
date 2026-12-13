"""多期收益归因（Carino 链接法）、欧拉风险贡献分解与分年度绩效表模块。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from etf_alloc.models.risk_parity import compute_risk_contributions

if TYPE_CHECKING:
    from etf_alloc.backtest.engine import BacktestResult


def compute_carino_return_attribution(
    result: BacktestResult,
    returns_wide: pd.DataFrame,
) -> pd.Series:
    """使用 Carino 精确对数链接法，将全样本多期收益拆解到每只资产与交易成本拖累。"""
    assets = list(result.weights_df.columns)
    oos_df = result.daily_df.iloc[1:].reset_index(drop=True)
    oos_dates = pd.to_datetime(oos_df["trade_date"])

    ret_sub = returns_wide.reindex(oos_dates)[assets].to_numpy(dtype=float)
    w_prev = result.weights_df.iloc[:-1].to_numpy(dtype=float)

    daily_asset_contrib = w_prev * ret_sub
    net_rets = oos_df["daily_return"].to_numpy(dtype=float)
    gross_rets = oos_df["gross_return"].to_numpy(dtype=float)
    daily_cost_drag = net_rets - gross_rets

    nav_start = float(result.daily_df["nav"].iloc[0])
    nav_end = float(result.daily_df["nav"].iloc[-1])
    total_oos_ret = (nav_end / nav_start) - 1.0

    big_k = (
        np.log1p(total_oos_ret) / total_oos_ret
        if abs(total_oos_ret) > 1e-10
        else 1.0
    )
    small_k = np.where(
        np.abs(net_rets) > 1e-10,
        np.log1p(net_rets) / np.where(np.abs(net_rets) > 1e-10, net_rets, 1.0),
        1.0,
    )
    weights_link = small_k / big_k

    linked_assets = (weights_link[:, None] * daily_asset_contrib).sum(axis=0)
    linked_cost = float((weights_link * daily_cost_drag).sum())

    out = pd.Series(linked_assets, index=assets, dtype=float)
    out["tx_cost_drag"] = linked_cost
    out["oos_total_return"] = total_oos_ret
    return out


def compute_euler_risk_attribution(
    result: BacktestResult,
    returns_wide: pd.DataFrame,
) -> pd.DataFrame:
    """基于欧拉齐次定理计算平均持仓下的边际(MRC)、成分(CRC)与百分比风险贡献(PRC)。"""
    assets = list(result.weights_df.columns)
    oos_dates = pd.to_datetime(result.daily_df.iloc[1:]["trade_date"])
    ret_sub = returns_wide.reindex(oos_dates)[assets].dropna(how="any")

    cov = np.cov(ret_sub.to_numpy(dtype=float), rowvar=False, ddof=1) * 252.0
    cov = 0.5 * (cov + cov.T)

    w_avg = result.weights_df.mean(axis=0).to_numpy(dtype=float)
    w_avg = w_avg / w_avg.sum()

    _, mrc, crc, prc = compute_risk_contributions(w_avg, cov)
    return pd.DataFrame({
        "etf_code": assets,
        "weight_pct": w_avg * 100.0,
        "mrc_pct": mrc * 100.0,
        "crc_pct": crc * 100.0,
        "prc_pct": prc * 100.0,
    })


def compute_capital_vs_risk_summary(
    results: list[BacktestResult],
    returns_wide: pd.DataFrame,
    asset_class_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """汇总各策略的逐 ETF 百分比风险贡献(PRC)与大类资产“资金占比 vs 风险占比”对照表。"""
    prc_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []

    def _macro_bucket(raw_cls: str) -> str:
        if raw_cls in {"Equity", "CrossBorder"}:
            return "Equity"
        return raw_cls

    buckets = ["Equity", "Bond", "Commodity", "Cash"]

    for res in results:
        euler = compute_euler_risk_attribution(res, returns_wide)
        euler["bucket"] = euler["etf_code"].map(lambda c: _macro_bucket(asset_class_map.get(c, "Other")))

        prc_dict = {r["etf_code"]: round(float(r["prc_pct"]), 2) for _, r in euler.iterrows()}
        prc_rows.append({"strategy": res.strategy_name, **prc_dict})

        grp = euler.groupby("bucket")[["weight_pct", "prc_pct"]].sum()
        row: dict[str, object] = {"strategy": res.strategy_name}
        for b in buckets:
            w_val = float(grp.loc[b, "weight_pct"]) if b in grp.index else 0.0
            r_val = float(grp.loc[b, "prc_pct"]) if b in grp.index else 0.0
            row[f"{b}_Cap%"] = round(w_val, 2)
            row[f"{b}_Risk%"] = round(r_val, 2)
        class_rows.append(row)

    return pd.DataFrame(prc_rows), pd.DataFrame(class_rows)


def compute_annual_returns_table(results: list[BacktestResult]) -> pd.DataFrame:
    """计算各策略分自然年度收益率（%），首年按样本外起点至年末计。"""
    rows: list[dict[str, object]] = []
    for res in results:
        s = res.daily_df.copy()
        s["dt"] = pd.to_datetime(s["trade_date"])
        nav = s.set_index("dt")["nav"]
        yr_end = nav.resample("YE").last()
        yr_ret = yr_end.pct_change()
        yr_ret.iloc[0] = (yr_end.iloc[0] / float(nav.iloc[0])) - 1.0

        row: dict[str, object] = {"strategy": res.strategy_name}
        for dt_idx, val in yr_ret.items():
            row[str(dt_idx.year)] = round(float(val) * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)
