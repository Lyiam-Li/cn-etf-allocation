"""Milestone 2 回测引擎、仓位漂移、交易成本、缓冲带与基准策略单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_alloc.backtest.engine import BacktestParams, run_backtest, save_backtest_to_db
from etf_alloc.config import load_config
from etf_alloc.data.db import get_connection
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar
from etf_alloc.models.base import BaseAllocator
from etf_alloc.models.benchmarks import EqualWeightAllocator, build_default_benchmarks


def test_exact_drift_turnover_and_cost_accounting():
    """手工核对 2 资产 3 交易日的仓位漂移、双边换手率与防 2x 扣费公式。"""
    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01"])
    rets = pd.DataFrame(
        {
            "A": [0.00, 0.10, 0.00],
            "B": [0.00, -0.10, 0.00],
        },
        index=dates,
    )
    # 设定 2024-01-31 为月末调仓日，2024-01-30 为第 0 天建仓日
    cal = pd.DataFrame(
        {
            "trade_date": ["2024-01-30", "2024-01-31", "2024-02-01"],
            "is_open": [1, 1, 1],
            "is_week_end": [0, 0, 0],
            "is_month_end": [0, 1, 0],
            "is_quarter_end": [0, 0, 0],
        }
    )
    ew = EqualWeightAllocator("EW_Test")
    # 单边费率 100 bps (1%)，方便手工校验
    params = BacktestParams(
        rebalance_freq="M",
        fee_bps_one_way=100.0,
        no_trade_band=0.0,
        execution_lag=0,
        charge_initial_entry=True,
    )
    res = run_backtest(ew, rets, calendar_df=cal, params=params, start_date="2024-01-30")

    # Day 0: 建仓 50/50，双边建仓换手 1.0，扣费 1.0% -> NAV = 0.99
    assert np.isclose(res.daily_df.loc[0, "nav"], 0.99, atol=1e-12)
    assert np.isclose(res.daily_df.loc[0, "tx_cost"], 0.01, atol=1e-12)

    # Day 1 (2024-01-31): A=+10%, B=-10% -> gross_ret=0.0, 漂移权重 A=0.55, B=0.45
    # 调回 0.50/0.50 -> 双边换手 |0.50-0.55| + |0.50-0.45| = 0.10
    # 交易成本 = 双边换手 0.10 * 单边费率 0.01 = 0.001 (10 bps，而非 2x 的 0.002)
    assert np.isclose(res.daily_df.loc[1, "gross_return"], 0.0, atol=1e-12)
    assert np.isclose(res.daily_df.loc[1, "turnover"], 0.10, atol=1e-12)
    assert np.isclose(res.daily_df.loc[1, "tx_cost"], 0.001, atol=1e-12)
    assert np.isclose(res.daily_df.loc[1, "nav"], 0.99 * (1.0 - 0.001), atol=1e-12)
    assert np.allclose(res.weights_df.iloc[1].to_numpy(), [0.5, 0.5], atol=1e-12)


def test_no_trade_band_skips_small_drift():
    """验证漂移偏离未超过缓冲带阈值时跳过交易且零换手。"""
    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-29"])
    # 01-31 偏离仅 1%（< 2%），02-29 累计偏离超过 2%
    rets = pd.DataFrame(
        {
            "A": [0.00, 0.02, 0.10],
            "B": [0.00, -0.02, -0.10],
        },
        index=dates,
    )
    cal = pd.DataFrame(
        {
            "trade_date": ["2024-01-30", "2024-01-31", "2024-02-29"],
            "is_open": [1, 1, 1],
            "is_week_end": [0, 0, 0],
            "is_month_end": [0, 1, 1],
            "is_quarter_end": [0, 0, 0],
        }
    )
    ew = EqualWeightAllocator("EW_Band")
    res = run_backtest(
        ew,
        rets,
        calendar_df=cal,
        params=BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, no_trade_band=0.02),
    )
    # 01-31 最大偏离 = 0.01 <= 0.02 -> 跳过调仓
    assert res.daily_df.loc[1, "rebalanced"] == 0
    assert np.isclose(res.daily_df.loc[1, "turnover"], 0.0, atol=1e-12)
    assert np.isclose(res.weights_df.iloc[1, 0], 0.51, atol=1e-12)
    # 02-29 累计偏离显著 > 0.02 -> 触发调仓回 0.50
    assert res.daily_df.loc[2, "rebalanced"] == 1
    assert np.allclose(res.weights_df.iloc[2].to_numpy(), [0.5, 0.5], atol=1e-12)


def test_execution_lag_delays_trade_by_one_day():
    """验证 execution_lag=1 时信号日仅计算权重，延迟到次日收盘成交。"""
    class FlipAllocator(BaseAllocator):
        @property
        def name(self) -> str:
            return "Flip"

        def target_weights(self, as_of_date, returns_history, macro_state=None, current_weights=None):
            if as_of_date <= pd.Timestamp("2024-01-30"):
                return pd.Series({"A": 1.0, "B": 0.0})
            return pd.Series({"A": 0.0, "B": 1.0})

    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    rets = pd.DataFrame(
        {
            "A": [0.00, 0.00, 0.05, 0.00],
            "B": [0.00, 0.00, 0.00, 0.10],
        },
        index=dates,
    )
    cal = pd.DataFrame(
        {
            "trade_date": [d.strftime("%Y-%m-%d") for d in dates],
            "is_open": [1, 1, 1, 1],
            "is_week_end": [0, 0, 0, 0],
            "is_month_end": [0, 1, 0, 0],
            "is_quarter_end": [0, 0, 0, 0],
        }
    )
    res = run_backtest(
        FlipAllocator(),
        rets,
        calendar_df=cal,
        params=BacktestParams(rebalance_freq="M", fee_bps_one_way=0.0, execution_lag=1, charge_initial_entry=False),
    )
    # 01-31 产生切换到 B 的信号，但 lag=1 所以 01-31 收盘仍持有 A=1.0
    assert res.daily_df.loc[1, "rebalanced"] == 0
    assert np.isclose(res.weights_df.iloc[1]["A"], 1.0)
    # 02-01 白天吃到 A 的 +5% 收益，收盘时才执行切换到 B=1.0
    assert np.isclose(res.daily_df.loc[2, "gross_return"], 0.05)
    assert res.daily_df.loc[2, "rebalanced"] == 1
    assert np.isclose(res.weights_df.iloc[2]["B"], 1.0)
    # 02-02 白天吃到 B 的 +10% 收益
    assert np.isclose(res.daily_df.loc[3, "gross_return"], 0.10)


def test_engine_never_passes_future_returns():
    """验证回测引擎在任意调仓日传入的历史切片最大日期严格等于当前决策日。"""
    seen_max_dates: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    class SpyAllocator(BaseAllocator):
        @property
        def name(self) -> str:
            return "Spy"

        def target_weights(self, as_of_date, returns_history, macro_state=None, current_weights=None):
            seen_max_dates.append((as_of_date, returns_history.index.max()))
            n = len(returns_history.columns)
            return pd.Series(1.0 / n, index=returns_history.columns)

    cfg = load_config("configs/default.yaml")
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)

    run_backtest(
        SpyAllocator(),
        ret_wide,
        calendar_df=cal_df,
        params=BacktestParams(rebalance_freq="Q", fee_bps_one_way=5.0),
        start_date=cfg.backtest.oos_start_date,
    )
    assert len(seen_max_dates) > 30
    for as_of_dt, hist_max_dt in seen_max_dates:
        assert hist_max_dt == as_of_dt


def test_real_db_benchmarks_and_persistence():
    """验证三大机构基准在真实数据库上跑通、风险排序合理且可幂等落库。"""
    cfg = load_config("configs/default.yaml")
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    params = BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=cfg.backtest.rf_annual)

    results = {}
    for bm in build_default_benchmarks(cfg):
        res = run_backtest(bm, ret_wide, calendar_df=cal_df, params=params, start_date=cfg.backtest.oos_start_date)
        save_backtest_to_db(cfg.db_path, res)
        results[bm.name] = res

    assert set(results.keys()) == {
        "EW_8Assets",
        "Classic_60_40",
        "Plain_FIPlus_80_20",
        "FixedIncomePlus_80_20",
    }
    assert results["FixedIncomePlus_80_20"].metrics["ann_vol"] < results["Classic_60_40"].metrics["ann_vol"]
    assert results["Plain_FIPlus_80_20"].metrics["ann_vol"] < results["Classic_60_40"].metrics["ann_vol"]
    assert results["FixedIncomePlus_80_20"].metrics["max_drawdown"] > results["Classic_60_40"].metrics["max_drawdown"]

    with get_connection(cfg.db_path) as conn:
        for res in results.values():
            cnt = conn.execute(
                "SELECT COUNT(*) AS n FROM bt_portfolio_daily WHERE run_id = ?",
                (res.run_id,),
            ).fetchone()["n"]
            assert cnt == len(res.daily_df)
