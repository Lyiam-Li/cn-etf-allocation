"""组合绩效指标计算与多策略横向对比汇总。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from etf_alloc.backtest.engine import BacktestResult


def compute_performance_metrics(
    daily_df: pd.DataFrame,
    rf_annual: float = 0.02,
    initial_nav: float = 1.0,
) -> dict[str, float]:
    """根据逐日回测净值流水计算核心机构级绩效指标。"""
    if len(daily_df) < 2:
        raise ValueError("回测样本长度至少需要 2 个交易日")

    oos = daily_df.iloc[1:]
    n_days = len(oos)
    years = n_days / 252.0

    final_nav = float(daily_df["nav"].iloc[-1])
    total_return = (final_nav / initial_nav) - 1.0
    cagr = (final_nav / initial_nav) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    r = oos["daily_return"].to_numpy(dtype=float)
    mean_ann_ret = float(np.mean(r) * 252.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = (mean_ann_ret - rf_annual) / ann_vol if ann_vol > 1e-12 else np.nan

    rf_daily = rf_annual / 252.0
    downside = np.minimum(0.0, r - rf_daily)
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = (mean_ann_ret - rf_annual) / downside_vol if downside_vol > 1e-12 else np.nan

    max_drawdown = float(daily_df["drawdown"].min())
    calmar = cagr / abs(max_drawdown) if max_drawdown < -1e-12 else np.nan

    # 样本外再平衡单边年化换手率（不含首日建仓，单独以 cum_tx_cost_bps 反映总交易成本）
    ann_turnover_one_way = float(0.5 * oos["turnover"].sum() * (252.0 / n_days))
    cum_tx_cost_bps = float(daily_df["tx_cost"].sum() * 10000.0)
    rebalance_count = int(oos["rebalanced"].sum())

    nav_series = daily_df.set_index(pd.to_datetime(daily_df["trade_date"]))["nav"]
    monthly_ret = nav_series.resample("ME").last().pct_change().dropna()
    monthly_win_rate = float((monthly_ret > 0).mean()) if not monthly_ret.empty else np.nan

    return {
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "ann_turnover_one_way": ann_turnover_one_way,
        "cum_tx_cost_bps": cum_tx_cost_bps,
        "rebalance_count": float(rebalance_count),
        "monthly_win_rate": monthly_win_rate,
    }


def format_metrics_table(results: list[BacktestResult]) -> pd.DataFrame:
    """将多组回测结果格式化为适合打印与导出的横向对比表。"""
    rows: list[dict[str, object]] = []
    for res in results:
        m = res.metrics
        rows.append({
            "strategy": res.strategy_name,
            "freq": res.params.rebalance_freq,
            "fee_bps": res.params.fee_bps_one_way,
            "band_pct": round(res.params.no_trade_band * 100.0, 2),
            "lag": res.params.execution_lag,
            "total_ret_pct": round(m["total_return"] * 100.0, 2),
            "cagr_pct": round(m["cagr"] * 100.0, 2),
            "ann_vol_pct": round(m["ann_vol"] * 100.0, 2),
            "sharpe": round(m["sharpe"], 3) if np.isfinite(m["sharpe"]) else np.nan,
            "sortino": round(m["sortino"], 3) if np.isfinite(m["sortino"]) else np.nan,
            "max_dd_pct": round(m["max_drawdown"] * 100.0, 2),
            "calmar": round(m["calmar"], 3) if np.isfinite(m["calmar"]) else np.nan,
            "ann_to_1w_pct": round(m["ann_turnover_one_way"] * 100.0, 2),
            "tx_cost_bps": round(m["cum_tx_cost_bps"], 1),
            "rebal_cnt": int(m["rebalance_count"]),
            "m_win_pct": round(m["monthly_win_rate"] * 100.0, 1) if np.isfinite(m["monthly_win_rate"]) else np.nan,
        })
    return pd.DataFrame(rows)
